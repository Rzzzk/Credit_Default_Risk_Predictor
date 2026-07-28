"""FastAPI prediction service.

Loads the promoted model once at startup from the MLflow registry alias, so a
promotion reaches production by restarting the service -- no image rebuild. If
the registry is unreachable the local bundle is used instead, which keeps the
container serving in an air-gapped environment.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse
from omegaconf import DictConfig
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from home_credit import __version__
from home_credit.serving.config import load_serving_config
from home_credit.serving.explain import Explainer
from home_credit.serving.feature_store import FeatureStore, UnknownApplicantError
from home_credit.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    ReadinessResponse,
)
from home_credit.serving.security import ApiKeyValidator, make_dependency

logger = logging.getLogger(__name__)

PREDICTIONS = Counter("hc_predictions_total", "Predictions served, by decision", ["decision"])
REQUEST_LATENCY = Histogram("hc_request_seconds", "Request latency in seconds", ["endpoint"])
ERRORS = Counter("hc_errors_total", "Errors served, by kind", ["kind"])


@dataclass
class ServiceState:
    """Everything loaded once at startup and shared across requests."""

    cfg: DictConfig | None = None
    model: Any | None = None
    bundle: Any | None = None
    explainer: Explainer | None = None
    store: FeatureStore | None = None
    model_version: str = "unknown"
    errors: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.model is not None and self.store is not None


state = ServiceState()


def _load_model(cfg: DictConfig) -> tuple[Any, Any, str]:
    """Return ``(model, bundle, version)``, preferring the registry."""
    import mlflow

    from home_credit.models.pyfunc import ModelBundle, load_local_bundle_model

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    uri = cfg.serving.model_uri
    try:
        model = mlflow.pyfunc.load_model(uri)
        version = getattr(model.metadata, "model_uuid", None) or uri
        bundle = None
        try:
            # Unwrapping gives access to the preprocessor and fold models, which
            # is what the SHAP explainer needs.
            bundle = model.unwrap_python_model().bundle
        except Exception as exc:
            logger.warning("Could not unwrap the registry model for explanations: %s", exc)
        logger.info("Model loaded from the registry: %s", uri)
        return model, bundle, str(version)
    except Exception as exc:
        bundle_path = Path(cfg.paths.models) / "model_bundle.joblib"
        logger.warning("Registry load failed (%s); falling back to %s", exc, bundle_path)
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Neither {uri} nor {bundle_path} is available; the service cannot start."
            ) from exc
        model = load_local_bundle_model(bundle_path)
        version = str((ModelBundle.load(bundle_path).metadata or {}).get("run_id", "local-bundle"))
        return model, model.bundle, version


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    cfg = load_serving_config()
    state.cfg = cfg

    try:
        state.model, state.bundle, state.model_version = _load_model(cfg)
    except Exception as exc:
        state.errors.append(f"model: {exc}")
        logger.exception("Model failed to load; the service will report not_ready.")

    try:
        state.store = FeatureStore.from_parquet(
            cfg.serving.feature_store_path, id_column=cfg.data.id_column
        )
    except Exception as exc:
        state.errors.append(f"feature_store: {exc}")
        logger.exception("Feature store failed to load; the service will report not_ready.")

    if state.bundle is not None and cfg.serving.explain.enabled:
        state.explainer = Explainer.try_build(state.bundle)

    yield

    logger.info("Shutting down.")


def create_app() -> FastAPI:
    cfg = load_serving_config()
    validator = ApiKeyValidator(cfg.serving.api.api_keys)
    require_key = make_dependency(validator)

    app = FastAPI(
        title=cfg.serving.api.title,
        version=__version__,
        description=(
            "Credit default risk scoring. Applicants are scored by id; the "
            "aggregate credit-history features are resolved server-side."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(UnknownApplicantError)
    async def _unknown_applicant(request: Request, exc: UnknownApplicantError):
        ERRORS.labels(kind="unknown_applicant").inc()
        # KeyError.__str__ wraps its message in quotes; args[0] is the clean text.
        detail = exc.args[0] if exc.args else "Unknown applicant id."
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": detail})

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        """Liveness: the process is up. Never touches the model."""
        return HealthResponse(status="ok", version=__version__)

    @app.get("/ready", response_model=ReadinessResponse, tags=["ops"])
    async def ready() -> JSONResponse:
        """Readiness: the model and feature store are loaded and usable."""
        payload = ReadinessResponse(
            status="ready" if state.ready else "not_ready",
            model_loaded=state.model is not None,
            feature_store_loaded=state.store is not None,
            model_version=state.model_version if state.model else None,
            feature_rows=len(state.store) if state.store else None,
            detail="; ".join(state.errors) or None,
        )
        code = status.HTTP_200_OK if state.ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content=payload.model_dump())

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["scoring"],
        dependencies=[Depends(require_key)],
    )
    async def predict(request: PredictionRequest) -> PredictionResponse:
        with REQUEST_LATENCY.labels(endpoint="predict").time():
            results = _score([request.sk_id_curr], request.explain)
        return results[0]

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["scoring"],
        dependencies=[Depends(require_key)],
    )
    async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
        max_size = int(state.cfg.serving.api.max_batch_size) if state.cfg else 1000
        if len(request.sk_id_curr) > max_size:
            ERRORS.labels(kind="batch_too_large").inc()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Batch of {len(request.sk_id_curr)} exceeds the limit of {max_size}.",
            )
        with REQUEST_LATENCY.labels(endpoint="predict_batch").time():
            results = _score(request.sk_id_curr, request.explain)
        return BatchPredictionResponse(predictions=results, count=len(results))

    return app


def _score(ids: list[int], explain: bool | None) -> list[PredictionResponse]:
    """Shared scoring path for the single and batch endpoints."""
    if not state.ready:
        ERRORS.labels(kind="not_ready").inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service is not ready; see /ready for details.",
        )

    cfg = state.cfg
    features = state.store.get_many(ids)
    predictions = state.model.predict(features)
    predictions = pd.DataFrame(predictions).reset_index(drop=True)

    want_explanations = cfg.serving.explain.enabled if explain is None else explain
    explanations: list[list[dict]] | None = None
    if want_explanations and state.explainer is not None:
        try:
            explanations = state.explainer.top_features(features, k=int(cfg.serving.explain.top_k))
        except Exception as exc:
            logger.warning("Explanation failed: %s", exc)

    policy = state.bundle.policy if state.bundle is not None else None
    decline = float(policy.decline_threshold) if policy else 0.5
    review = float(policy.review_threshold) if policy else 0.5

    responses: list[PredictionResponse] = []
    for position, sk_id in enumerate(ids):
        row = predictions.iloc[position]
        decision = str(row.get("decision", "review"))
        PREDICTIONS.labels(decision=decision).inc()
        responses.append(
            PredictionResponse(
                sk_id_curr=int(sk_id),
                probability=float(row["probability"]),
                score=float(row["score"]),
                decision=decision,
                decline_threshold=decline,
                review_threshold=review,
                model_version=state.model_version,
                top_features=explanations[position] if explanations else None,
            )
        )

    _log_predictions(responses)
    return responses


def _log_predictions(responses: list[PredictionResponse]) -> None:
    """Append served predictions for later drift and performance analysis.

    Without this there is no record of what the model actually decided in
    production, and no way to measure its performance once labels arrive.
    """
    cfg = state.cfg
    if cfg is None or not cfg.serving.log_predictions:
        return
    try:
        path = Path(cfg.serving.prediction_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(
            [
                {
                    "timestamp": time.time(),
                    "sk_id_curr": r.sk_id_curr,
                    "probability": r.probability,
                    "score": r.score,
                    "decision": r.decision,
                    "model_version": r.model_version,
                }
                for r in responses
            ]
        )
        if path.exists():
            frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
        frame.to_parquet(path, index=False)
    except Exception as exc:
        logger.warning("Could not append to the prediction log: %s", exc)


app = create_app()
