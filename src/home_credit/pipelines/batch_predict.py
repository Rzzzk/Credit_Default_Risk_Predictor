"""Batch scoring: the offline half of deployment.

Loads the promoted model from the MLflow registry (falling back to the local
bundle), scores an input frame in chunks, writes the scored parquet plus a
Kaggle-format submission, runs the drift check against the training reference
and logs the whole thing as an MLflow run.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from home_credit.models.pyfunc import load_local_bundle_model, normalize_input_frame
from home_credit.monitoring.drift import run_drift_check
from home_credit.pipelines._common import (
    configure_logging,
    entrypoint,
    read_parquet,
    write_parquet,
)
from home_credit.tracking.mlflow_utils import lineage_tags, setup_mlflow

logger = logging.getLogger(__name__)


def load_model(cfg: DictConfig):
    """Prefer the registry alias; fall back to the local bundle."""
    uri = cfg.serving.model_uri
    try:
        model = mlflow.pyfunc.load_model(uri)
        logger.info("Loaded model from the registry: %s", uri)
        return model
    except Exception as exc:
        bundle_path = Path(cfg.paths.models) / "model_bundle.joblib"
        logger.warning("Could not load %s (%s); falling back to %s", uri, exc, bundle_path)
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Neither the registry alias {uri} nor {bundle_path} is available. "
                "Run the training pipeline first."
            ) from exc
        return load_local_bundle_model(bundle_path)


def score_in_chunks(model, frame: pd.DataFrame, chunk_size: int) -> pd.DataFrame:
    """Score a frame in slices so peak memory stays bounded.

    Each chunk is normalised to the declared input types first: a registry-loaded
    pyfunc enforces its signature *before* handing control to the model, so the
    coercion cannot happen inside ``predict``.
    """
    outputs = []
    for start in range(0, len(frame), chunk_size):
        chunk = normalize_input_frame(frame.iloc[start : start + chunk_size])
        outputs.append(model.predict(chunk))
        logger.info(
            "Scored %s / %s rows", f"{min(start + chunk_size, len(frame)):,}", f"{len(frame):,}"
        )
    return pd.concat(outputs, ignore_index=True)


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    setup_mlflow(cfg)

    paths, batch = cfg.paths, cfg.batch
    frame = read_parquet(batch.input_path)
    logger.info("Scoring %s rows from %s", f"{len(frame):,}", batch.input_path)

    model = load_model(cfg)

    with mlflow.start_run(run_name="batch-predict") as run:
        mlflow.set_tags({**lineage_tags(cfg), "stage": "batch_scoring"})
        mlflow.log_params(
            {
                "input_path": str(batch.input_path),
                "model_uri": str(cfg.serving.model_uri),
                "chunk_size": int(batch.chunk_size),
                "rows": len(frame),
            }
        )

        predictions = score_in_chunks(model, frame, int(batch.chunk_size))
        scored = pd.concat(
            [
                frame[[cfg.data.id_column]].reset_index(drop=True),
                predictions.reset_index(drop=True),
            ],
            axis=1,
        )
        write_parquet(scored, batch.scored_path)

        # Kaggle scores on rank, so the raw model score is submitted; isotonic
        # calibration is monotone but introduces ties that can cost a little AUC.
        submission_column = "score" if batch.submission_score == "raw" else "probability"
        submission = scored[[cfg.data.id_column, submission_column]].rename(
            columns={submission_column: cfg.data.target_column}
        )
        submission_path = Path(batch.submission_path)
        submission_path.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(submission_path, index=False)
        logger.info("Submission written to %s (%s rows)", submission_path, f"{len(submission):,}")

        distribution = {
            "mean_score": float(scored["score"].mean()),
            "mean_probability": float(scored["probability"].mean()),
            "p05_probability": float(np.percentile(scored["probability"], 5)),
            "p95_probability": float(np.percentile(scored["probability"], 95)),
        }
        if "decision" in scored.columns:
            shares = scored["decision"].value_counts(normalize=True)
            distribution.update({f"share_{k}": float(v) for k, v in shares.items()})
        mlflow.log_metrics(distribution)
        logger.info("Score distribution: %s", json.dumps(distribution, indent=2))

        # -- drift ---------------------------------------------------------
        drift_summary: dict = {"enabled": False}
        if batch.drift.enabled and Path(batch.drift.reference_path).exists():
            reference = read_parquet(batch.drift.reference_path)
            drift_summary = run_drift_check(
                reference.drop(columns=[cfg.data.target_column], errors="ignore"),
                frame,
                report_path=batch.drift.report_path,
            )
            drift_summary["enabled"] = True
            mlflow.log_metrics(
                {
                    "drift_share": drift_summary["drift_share"],
                    "drift_max_psi": drift_summary["max_psi"],
                    "drift_columns": drift_summary["columns_drifted"],
                }
            )
            mlflow.log_dict(drift_summary, "monitoring/drift_summary.json")
            if Path(batch.drift.report_path).exists():
                mlflow.log_artifact(str(batch.drift.report_path), artifact_path="monitoring")
        else:
            logger.info("Drift check skipped (disabled or no reference sample).")

        summary_path = Path(paths.reports) / "batch_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "rows": len(scored),
                    "run_id": run.info.run_id,
                    **distribution,
                    "drift": drift_summary,
                },
                indent=2,
                default=str,
            )
        )

        if (
            drift_summary.get("enabled")
            and drift_summary["drift_share"] > batch.drift.fail_on_share
        ):
            logger.error(
                "Drift share %.2f exceeds the configured limit %.2f; predictions were still "
                "written but should not be trusted without investigation.",
                drift_summary["drift_share"],
                batch.drift.fail_on_share,
            )
            sys.exit(2)


if __name__ == "__main__":
    main()
