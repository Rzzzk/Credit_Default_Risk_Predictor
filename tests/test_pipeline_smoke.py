"""End-to-end pipeline smoke test on generated data.

Runs every stage as a subprocess, exactly as ``dvc repro`` and CI do, against a
throwaway project root. Marked ``slow``; ``make test-fast`` skips it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from home_credit.data.synthetic import write_dataset

pytestmark = pytest.mark.slow


def run_stage(module: str, project_root: Path, *overrides: str) -> subprocess.CompletedProcess:
    """Invoke a pipeline entrypoint against an isolated project root."""
    env = {
        **os.environ,
        "PROJECT_ROOT": str(project_root),
        # The config tree lives in the real repo; only the data paths are redirected.
        "HC_CONFIG_DIR": str(Path(__file__).resolve().parents[1] / "conf"),
    }
    result = subprocess.run(
        [sys.executable, "-m", module, *overrides],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            f"{module} failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
        )
    return result


@pytest.fixture(scope="module")
def project_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("pipeline")
    # find_project_root walks up for pyproject.toml; PROJECT_ROOT wins, but the
    # marker keeps the directory self-describing.
    (root / "pyproject.toml").write_text("[project]\nname = 'smoke'\n")
    write_dataset(root / "data" / "raw", n_train=600, n_test=150, seed=11)
    return root


def test_full_pipeline_runs_end_to_end(project_root):
    run_stage(
        "home_credit.pipelines.build_features",
        project_root,
        "preprocess.corr_sample_size=400",
        "train.reference_sample_size=100",
    )
    assert (project_root / "data" / "processed" / "train_features.parquet").exists()
    assert (project_root / "models" / "preprocessor.joblib").exists()
    assert (project_root / "data" / "features" / "online_features.parquet").exists()

    run_stage("home_credit.pipelines.validate", project_root)
    validation = json.loads((project_root / "reports" / "validation.json").read_text())
    assert validation["application_train"]["status"] == "ok"

    run_stage(
        "home_credit.pipelines.train",
        project_root,
        "cv.n_splits=2",
        "model.estimator.n_estimators=40",
        "model.fit.early_stopping_rounds=10",
        "mlflow.register=false",
    )
    metrics = json.loads((project_root / "reports" / "metrics.json").read_text())
    assert 0.0 <= metrics["oof_auc"] <= 1.0
    assert metrics["review_threshold"] <= metrics["decline_threshold"]
    assert metrics["n_features"] > 0

    run_stage("home_credit.pipelines.batch_predict", project_root, "batch.drift.enabled=false")
    submission = pd.read_csv(project_root / "data" / "submission" / "submission.csv")
    assert list(submission.columns) == ["SK_ID_CURR", "TARGET"]
    assert submission["SK_ID_CURR"].is_unique
    assert submission["TARGET"].between(0, 1).all()
    assert len(submission) == 150


def test_changing_a_threshold_changes_the_feature_count(project_root, tmp_path):
    """Proof that the Hydra config actually drives the pipeline.

    Same data, one overridden parameter, different resulting feature space.
    """
    strict_root = tmp_path / "strict"
    strict_root.mkdir()
    (strict_root / "pyproject.toml").write_text("[project]\nname = 'strict'\n")
    write_dataset(strict_root / "data" / "raw", n_train=600, n_test=150, seed=11)

    run_stage(
        "home_credit.pipelines.build_features",
        strict_root,
        "preprocess.corr_sample_size=400",
        "train.reference_sample_size=100",
        "preprocess.missing_threshold=10.0",
    )

    from home_credit.features.preprocessor import CreditPreprocessor

    lenient = CreditPreprocessor.load(project_root / "models" / "preprocessor.joblib")
    strict = CreditPreprocessor.load(strict_root / "models" / "preprocessor.joblib")

    assert len(strict.feature_names_) < len(lenient.feature_names_)
