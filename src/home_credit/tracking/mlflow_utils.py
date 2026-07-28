"""MLflow setup, logging helpers and the model-promotion gate."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf

from home_credit.pipelines._common import data_revision, flatten_config, git_revision

logger = logging.getLogger(__name__)

#: MLflow rejects parameter values longer than this.
_MAX_PARAM_LENGTH = 500


def setup_mlflow(cfg: DictConfig) -> None:
    """Point the client at the configured store and experiment."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    logger.info(
        "MLflow tracking at %s (experiment %r)",
        cfg.mlflow.tracking_uri,
        cfg.mlflow.experiment_name,
    )


def lineage_tags(cfg: DictConfig) -> dict[str, str]:
    """Tags that let a registered model be traced back to code and data.

    Without these a production prediction cannot be tied to the commit and the
    dataset revision that produced it.
    """
    tags = {"model_name": str(cfg.model.name)}
    if (sha := git_revision()) is not None:
        tags["git_sha"] = sha
    if (md5 := data_revision(cfg.paths.root)) is not None:
        tags["data_md5"] = md5
    return tags


def log_config(cfg: DictConfig) -> None:
    """Log the fully resolved config as both flat params and a YAML artifact."""
    flat = flatten_config(cfg)
    params = {
        k: str(v)[:_MAX_PARAM_LENGTH]
        for k, v in flat.items()
        # Absolute paths are noise in the params table; the YAML artifact keeps them.
        if not k.startswith("paths.") and v is not None
    }
    for chunk_start in range(0, len(params), 100):  # MLflow caps batch size
        mlflow.log_params(dict(list(params.items())[chunk_start : chunk_start + 100]))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "resolved_config.yaml"
        path.write_text(OmegaConf.to_yaml(cfg, resolve=True))
        mlflow.log_artifact(str(path), artifact_path="config")


def log_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    payload = {
        f"{prefix}{k}": float(v)
        for k, v in metrics.items()
        if isinstance(v, int | float) and v == v  # drop NaN
    }
    if payload:
        mlflow.log_metrics(payload)


def log_dict_artifact(payload: dict[str, Any], filename: str, artifact_path: str = "") -> None:
    mlflow.log_dict(payload, f"{artifact_path}/{filename}" if artifact_path else filename)


# -- registry ------------------------------------------------------------


def promote_model(
    model_name: str,
    version: str | int,
    metric_value: float,
    *,
    alias: str = "champion",
    challenger_alias: str = "challenger",
    metric_key: str = "oof_auc",
    min_improvement: float = 0.0005,
    client: MlflowClient | None = None,
) -> dict[str, Any]:
    """Promote a new version to ``alias`` only if it beats the incumbent.

    This is the gate that keeps a worse model out of production. A version that
    fails the gate is still registered and tagged ``challenger_alias`` so it can
    be inspected, but nothing serving it changes.

    Returns a summary describing what happened and why.
    """
    client = client or MlflowClient()

    incumbent = None
    try:
        incumbent = client.get_model_version_by_alias(model_name, alias)
    except Exception:
        logger.info("No %r alias on %s yet; this version becomes the first.", alias, model_name)

    if incumbent is None:
        client.set_registered_model_alias(model_name, alias, version)
        return {
            "promoted": True,
            "reason": "no incumbent",
            "alias": alias,
            "version": str(version),
            "challenger_metric": metric_value,
            "champion_metric": None,
        }

    champion_metric = None
    try:
        champion_metric = client.get_run(incumbent.run_id).data.metrics.get(metric_key)
    except Exception as exc:
        logger.warning("Could not read incumbent metric: %s", exc)

    if champion_metric is None:
        client.set_registered_model_alias(model_name, alias, version)
        return {
            "promoted": True,
            "reason": f"incumbent has no {metric_key}",
            "alias": alias,
            "version": str(version),
            "challenger_metric": metric_value,
            "champion_metric": None,
        }

    improvement = metric_value - champion_metric
    if improvement >= min_improvement:
        client.set_registered_model_alias(model_name, alias, version)
        outcome = {
            "promoted": True,
            "reason": f"{metric_key} improved by {improvement:.5f} (>= {min_improvement})",
        }
    else:
        client.set_registered_model_alias(model_name, challenger_alias, version)
        outcome = {
            "promoted": False,
            "reason": (
                f"{metric_key} improved by only {improvement:.5f} "
                f"(< {min_improvement}); kept version {incumbent.version} as {alias}"
            ),
        }

    outcome.update(
        {
            "alias": alias if outcome["promoted"] else challenger_alias,
            "version": str(version),
            "challenger_metric": metric_value,
            "champion_metric": champion_metric,
        }
    )
    logger.info("Promotion gate: %s", outcome["reason"])
    return outcome
