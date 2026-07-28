"""API contract tests against a small model trained on the synthetic fixtures.

The service is exercised through its real request path -- feature-store lookup,
model bundle, decision policy -- with only the startup wiring replaced, so these
tests cover the same code that runs in production.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedKFold

from home_credit.features.aggregate import compute_aggregate_blocks, merge_blocks
from home_credit.features.preprocessor import CreditPreprocessor
from home_credit.models.estimator import cross_validate
from home_credit.models.metrics import fit_calibrator, select_threshold
from home_credit.models.pyfunc import ModelBundle, load_local_bundle_model
from home_credit.serving.feature_store import FeatureStore, UnknownApplicantError

API_KEY = "test-key"


@pytest.fixture(scope="module")
def model_cfg():
    return OmegaConf.create(
        {
            "name": "lightgbm",
            "categorical_support": "native",
            "estimator": {
                "_target_": "lightgbm.LGBMClassifier",
                "objective": "binary",
                "n_estimators": 40,
                "num_leaves": 7,
                "learning_rate": 0.1,
                "min_child_samples": 5,
                "random_state": 0,
                "verbose": -1,
            },
            "fit": {"early_stopping_rounds": None, "log_evaluation_period": None},
        }
    )


@pytest.fixture(scope="module")
def trained(application_train, raw_tables, model_cfg, tmp_path_factory):
    """Build features, fit the preprocessor, train folds, assemble a bundle."""
    blocks = compute_aggregate_blocks(raw_tables)
    train_frame = merge_blocks(application_train, blocks)

    preprocessor = CreditPreprocessor(missing_threshold=90.0, corr_threshold=0.99).fit(train_frame)
    y = train_frame["TARGET"]
    X = preprocessor.transform(train_frame)

    result = cross_validate(
        X,
        y,
        model_cfg=model_cfg,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
        categorical_features=preprocessor.categorical_features_,
        collect_importance=False,
    )
    calibrator = fit_calibrator(result.oof_scores, y.to_numpy())
    policy = select_threshold(y.to_numpy(), result.oof_scores, strategy="cost")

    bundle = ModelBundle(
        preprocessor=preprocessor,
        fold_models=result.fold_models,
        model_name="lightgbm",
        categorical_support="native",
        calibrator=calibrator,
        policy=policy,
        metadata={"run_id": "test-run"},
    )
    path = bundle.save(tmp_path_factory.mktemp("model") / "model_bundle.joblib")

    online = train_frame.drop(columns=["TARGET"])
    store = FeatureStore(online, id_column="SK_ID_CURR")
    return bundle, path, store, train_frame


@pytest.fixture
def client(trained, monkeypatch):
    """Wire the service state directly, bypassing registry startup."""
    from home_credit.serving import app as app_module

    bundle, path, store, _ = trained
    cfg = OmegaConf.create(
        {
            "data": {"id_column": "SK_ID_CURR"},
            "serving": {
                "explain": {"enabled": True, "top_k": 3},
                "log_predictions": False,
                "prediction_log": "/dev/null",
                "api": {"max_batch_size": 5},
            },
        }
    )
    state = app_module.state
    state.cfg = cfg
    state.model = load_local_bundle_model(path)
    state.bundle = bundle
    state.store = store
    state.model_version = "test-version"
    state.explainer = None
    state.errors = []

    monkeypatch.setattr(
        app_module, "_load_model", lambda cfg: (state.model, bundle, "test-version")
    )
    # No context manager: lifespan must not run and overwrite the state above.
    return TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("HC_API_KEYS", API_KEY)


def auth(key: str = API_KEY) -> dict:
    return {"X-API-Key": key}


def test_health_needs_no_auth(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_reports_loaded_components(client):
    response = client.get("/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["model_loaded"] is True
    assert payload["feature_store_loaded"] is True


def test_predict_requires_a_key(client):
    assert client.post("/predict", json={"sk_id_curr": 100001}).status_code == 401


def test_predict_rejects_a_wrong_key(client):
    response = client.post("/predict", json={"sk_id_curr": 100001}, headers=auth("nope"))
    assert response.status_code == 401


def test_predict_returns_a_calibrated_decision(client, trained):
    _, _, store, _ = trained
    sk_id = int(store.get_many([store._frame.index[0]])["SK_ID_CURR"].iloc[0])

    response = client.post("/predict", json={"sk_id_curr": sk_id}, headers=auth())
    assert response.status_code == 200

    payload = response.json()
    assert payload["sk_id_curr"] == sk_id
    assert 0.0 <= payload["probability"] <= 1.0
    assert payload["decision"] in {"approve", "review", "decline"}
    assert payload["review_threshold"] <= payload["decline_threshold"]
    assert payload["model_version"] == "test-version"


def test_decision_matches_the_policy_bands(client, trained):
    bundle, _, store, _ = trained
    sk_id = int(store._frame["SK_ID_CURR"].iloc[3])

    payload = client.post("/predict", json={"sk_id_curr": sk_id}, headers=auth()).json()
    assert payload["decision"] == bundle.policy.decide(payload["probability"])


def test_unknown_applicant_returns_404(client):
    response = client.post("/predict", json={"sk_id_curr": 999_999_999}, headers=auth())
    assert response.status_code == 404
    assert "Unknown applicant" in response.json()["detail"]


def test_batch_prediction_preserves_request_order(client, trained):
    _, _, store, _ = trained
    ids = [int(i) for i in store._frame["SK_ID_CURR"].iloc[:4]]

    response = client.post("/predict/batch", json={"sk_id_curr": ids}, headers=auth())
    assert response.status_code == 200

    payload = response.json()
    assert payload["count"] == len(ids)
    assert [p["sk_id_curr"] for p in payload["predictions"]] == ids


def test_batch_over_the_limit_is_rejected(client, trained):
    _, _, store, _ = trained
    ids = [int(i) for i in store._frame["SK_ID_CURR"].iloc[:6]]
    response = client.post("/predict/batch", json={"sk_id_curr": ids}, headers=auth())
    assert response.status_code == 413


def test_metrics_endpoint_exposes_prometheus_counters(client, trained):
    _, _, store, _ = trained
    sk_id = int(store._frame["SK_ID_CURR"].iloc[0])
    client.post("/predict", json={"sk_id_curr": sk_id}, headers=auth())

    body = client.get("/metrics").text
    assert "hc_predictions_total" in body
    assert "hc_request_seconds" in body


def test_online_and_offline_paths_agree(trained):
    """The API and the batch job must produce identical scores for a row.

    Both load the same bundle, so any divergence means a transform has leaked
    outside the model artifact.
    """
    _, path, store, train_frame = trained
    model = load_local_bundle_model(path)

    sk_id = int(store._frame["SK_ID_CURR"].iloc[0])
    online_row = store.get(sk_id)
    offline_row = train_frame[train_frame["SK_ID_CURR"] == sk_id].drop(columns=["TARGET"])

    online_score = model.predict(online_row)["score"].iloc[0]
    offline_score = model.predict(offline_row)["score"].iloc[0]
    assert online_score == pytest.approx(offline_score, abs=1e-12)


def test_feature_store_rejects_unknown_ids(trained):
    _, _, store, _ = trained
    with pytest.raises(UnknownApplicantError, match="Unknown applicant"):
        store.get_many([-1])


def test_fold_ensemble_differs_from_a_single_fold(trained):
    """Averaging the folds is the point; a single fold is not the same thing."""
    bundle, path, _, train_frame = trained
    model = load_local_bundle_model(path)

    sample = train_frame.drop(columns=["TARGET"]).head(20)
    ensemble = model.predict(sample)["score"].to_numpy()

    X = bundle.preprocessor.transform(sample)
    single = bundle.fold_models[0].predict_proba(X)[:, 1]

    assert not np.allclose(ensemble, single)
    assert len(bundle.fold_models) == 3
