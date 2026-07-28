"""Evaluation stage: global explainability and a human-readable model report.

Separate from training so it can be re-run against any registered model version
without retraining, and so ``dvc repro`` can invalidate it independently.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from omegaconf import DictConfig

from home_credit.models.factory import prepare_features
from home_credit.models.pyfunc import ModelBundle
from home_credit.pipelines._common import configure_logging, entrypoint, read_parquet
from home_credit.tracking.mlflow_utils import setup_mlflow

logger = logging.getLogger(__name__)


def shap_summary(
    bundle: ModelBundle, frame, sample_size: int, output_path: Path, seed: int
) -> bool:
    """Global SHAP summary over a sample of the training rows."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed; skipping the global summary.")
        return False

    sample = frame.sample(min(sample_size, len(frame)), random_state=seed)
    transformed = bundle.preprocessor.transform(sample)
    X = prepare_features(
        transformed, bundle.categorical_support, bundle.preprocessor.categorical_features_
    )

    try:
        explainer = shap.TreeExplainer(bundle.fold_models[0])
        values = explainer.shap_values(X)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[..., -1]

        plt.figure(figsize=(9, 8))
        shap.summary_plot(values, X, max_display=25, show=False)
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close()
        logger.info("SHAP summary written to %s", output_path)
        return True
    except Exception as exc:
        logger.warning("SHAP summary failed: %s", exc)
        return False


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    setup_mlflow(cfg)

    paths = cfg.paths
    bundle_path = Path(paths.models) / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"{bundle_path} not found. Run the training pipeline first.")

    bundle = ModelBundle.load(bundle_path)
    frame = read_parquet(paths.train_features)

    metrics_path = Path(paths.metrics)
    training_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    figures_dir = Path(paths.figures)
    shap_path = figures_dir / "shap_summary.png"
    produced = shap_summary(bundle, frame, 2000, shap_path, cfg.seed)

    report = {
        "model": bundle.model_name,
        "n_features": len(bundle.feature_names),
        "n_categorical": len(bundle.preprocessor.categorical_features_),
        "fold_models": len(bundle.fold_models),
        "calibrated": bundle.calibrator is not None,
        "policy": bundle.policy.to_dict() if bundle.policy else None,
        "preprocessor": bundle.preprocessor.summary(),
        "training_metrics": training_metrics,
        "lineage": bundle.metadata,
        "shap_summary": str(shap_path) if produced else None,
    }
    report_path = Path(paths.reports) / "model_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str))
    logger.info("Model report written to %s", report_path)

    run_id = (bundle.metadata or {}).get("run_id")
    if run_id:
        # Attach to the originating training run so everything stays together.
        with mlflow.start_run(run_id=run_id):
            if produced:
                mlflow.log_artifact(str(shap_path), artifact_path="figures")
            mlflow.log_artifact(str(report_path), artifact_path="reports")


if __name__ == "__main__":
    main()
