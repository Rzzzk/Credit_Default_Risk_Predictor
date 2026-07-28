"""Training pipeline: cross-validate, calibrate, evaluate, register, gate.

Everything a run produces -- resolved config, per-fold and out-of-fold metrics,
figures, fairness report, decision policy and the deployable model bundle --
lands in one MLflow run tagged with the git SHA and the DVC data hash.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import mlflow
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

from home_credit.features.preprocessor import CreditPreprocessor
from home_credit.models.estimator import cross_validate
from home_credit.models.metrics import (
    apply_calibrator,
    calibration_bins,
    fit_calibrator,
    select_threshold,
)
from home_credit.models.pyfunc import ModelBundle, log_pyfunc_model
from home_credit.monitoring.fairness import evaluate_fairness
from home_credit.pipelines._common import configure_logging, entrypoint, read_parquet
from home_credit.tracking import plots
from home_credit.tracking.mlflow_utils import (
    lineage_tags,
    log_config,
    log_metrics,
    promote_model,
    setup_mlflow,
)

logger = logging.getLogger(__name__)


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    setup_mlflow(cfg)

    paths, data = cfg.paths, cfg.data
    frame = read_parquet(paths.train_features)
    preprocessor = CreditPreprocessor.load(paths.preprocessor)

    y = frame[data.target_column]
    X = preprocessor.transform(frame)
    logger.info("Training on %s rows x %s features", f"{len(X):,}", X.shape[1])

    cv = instantiate(cfg.cv)

    with mlflow.start_run(run_name=f"{cfg.model.name}-{cfg.cv.n_splits}fold") as run:
        mlflow.set_tags(lineage_tags(cfg))
        log_config(cfg)
        mlflow.log_params({f"preprocess.{k}": v for k, v in preprocessor.summary().items()})

        result = cross_validate(
            X,
            y,
            model_cfg=cfg.model,
            cv=cv,
            categorical_features=preprocessor.categorical_features_,
        )

        # -- metrics -----------------------------------------------------
        log_metrics(result.oof_metrics, prefix="oof_")
        mlflow.log_metrics(
            {
                "mean_fold_auc": result.mean_fold_auc(),
                "fold_auc_std": result.fold_auc_std(),
            }
        )
        for fold, metrics in enumerate(result.fold_metrics, start=1):
            mlflow.log_metric("fold_auc", metrics["auc"], step=fold)
        best_iters = [b for b in result.best_iterations if b is not None]
        if best_iters:
            mlflow.log_metric("mean_best_iteration", float(np.mean(best_iters)))

        # -- calibration and decision policy ------------------------------
        calibrator = None
        method = cfg.train.calibration.method
        probabilities = result.oof_scores
        if cfg.train.calibration.enabled:
            calibrator = fit_calibrator(result.oof_scores, y.to_numpy(), method=method)
            probabilities = apply_calibrator(calibrator, result.oof_scores, method)
            mlflow.log_metrics(
                {
                    "oof_mean_raw_score": float(np.mean(result.oof_scores)),
                    "oof_mean_calibrated": float(np.mean(probabilities)),
                    "actual_default_rate": float(y.mean()),
                }
            )

        policy = select_threshold(
            y.to_numpy(),
            probabilities,
            strategy=cfg.train.threshold.strategy,
            false_negative_cost=cfg.train.threshold.false_negative_cost,
            false_positive_cost=cfg.train.threshold.false_positive_cost,
            review_band=cfg.train.threshold.review_band,
            fixed_value=cfg.train.threshold.fixed_value,
        )
        mlflow.log_metrics(
            {
                "decline_threshold": policy.decline_threshold,
                "review_threshold": policy.review_threshold,
            }
        )
        mlflow.log_dict(policy.to_dict(), "policy/decision_policy.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)

            # -- figures --------------------------------------------------
            artifacts = cfg.mlflow.log_artifacts
            if artifacts.feature_importance and result.importance is not None:
                mlflow.log_artifact(
                    str(
                        plots.feature_importance_plot(
                            result.importance, tmpdir / "feature_importance.png"
                        )
                    ),
                    artifact_path="figures",
                )
                result.importance.groupby("feature")["importance"].mean().sort_values(
                    ascending=False
                ).to_csv(tmpdir / "feature_importance.csv")
                mlflow.log_artifact(str(tmpdir / "feature_importance.csv"), artifact_path="figures")

            if artifacts.roc_curve:
                mlflow.log_artifact(
                    str(
                        plots.roc_plot(
                            y.to_numpy(), result.oof_scores, result.oof_auc, tmpdir / "roc.png"
                        )
                    ),
                    artifact_path="figures",
                )

            if artifacts.calibration_curve and calibrator is not None:
                prob_true, prob_pred = calibration_bins(y.to_numpy(), probabilities)
                mlflow.log_artifact(
                    str(
                        plots.calibration_plot(
                            prob_true,
                            prob_pred,
                            tmpdir / "calibration.png",
                            base_rate=float(y.mean()),
                        )
                    ),
                    artifact_path="figures",
                )

            # -- fairness -------------------------------------------------
            if cfg.train.fairness.enabled:
                fairness = evaluate_fairness(
                    frame,
                    y.to_numpy(),
                    probabilities,
                    policy.decline_threshold,
                    attributes=list(cfg.train.fairness.attributes),
                    age_column=cfg.train.fairness.age_column,
                    bins=list(cfg.train.fairness.age_bins),
                )
                for attribute, payload in fairness.items():
                    report = payload["report"]
                    report.to_csv(tmpdir / f"fairness_{attribute}.csv", index=False)
                    mlflow.log_artifact(
                        str(tmpdir / f"fairness_{attribute}.csv"), artifact_path="fairness"
                    )
                    mlflow.log_metric(
                        f"fairness_{attribute}_approval_ratio",
                        payload["disparate_impact"].get("ratio", float("nan")),
                    )
                    if not report.empty:
                        mlflow.log_artifact(
                            str(
                                plots.group_metric_plot(
                                    report,
                                    tmpdir / f"fairness_{attribute}.png",
                                    group_column="group",
                                    value_column="decline_rate",
                                    title=f"Decline rate by {attribute}",
                                    xlabel="Share of applicants declined",
                                    reference=float(
                                        (probabilities >= policy.decline_threshold).mean()
                                    ),
                                )
                            ),
                            artifact_path="fairness",
                        )

            # -- the deployable artifact ----------------------------------
            bundle = ModelBundle(
                preprocessor=preprocessor,
                fold_models=result.fold_models,
                model_name=cfg.model.name,
                categorical_support=cfg.model.categorical_support,
                calibrator=calibrator,
                calibration_method=method,
                policy=policy,
                metadata={
                    "oof_auc": result.oof_auc,
                    "run_id": run.info.run_id,
                    **lineage_tags(cfg),
                },
            )
            bundle.save(Path(paths.models) / "model_bundle.joblib")

            model_info = log_pyfunc_model(
                bundle,
                bundle_dir=tmpdir,
                input_example=frame.drop(columns=[data.target_column], errors="ignore").head(5),
                registered_model_name=(
                    cfg.mlflow.registered_model_name if cfg.mlflow.register else None
                ),
            )

        # -- promotion gate ----------------------------------------------
        promotion = {"promoted": False, "reason": "registration disabled"}
        if cfg.mlflow.register and cfg.mlflow.promotion.enabled:
            version = getattr(model_info, "registered_model_version", None)
            if version is None:
                logger.warning("Model was not registered; skipping the promotion gate.")
            else:
                promotion = promote_model(
                    cfg.mlflow.registered_model_name,
                    version,
                    result.oof_auc,
                    alias=cfg.mlflow.promotion.alias,
                    challenger_alias=cfg.mlflow.promotion.challenger_alias,
                    metric_key=cfg.mlflow.promotion.metric,
                    min_improvement=cfg.mlflow.promotion.min_improvement,
                )
        mlflow.log_dict(promotion, "policy/promotion.json")

        # -- metrics file for DVC ----------------------------------------
        summary = {
            "model": cfg.model.name,
            "oof_auc": result.oof_auc,
            "mean_fold_auc": result.mean_fold_auc(),
            "fold_auc_std": result.fold_auc_std(),
            **{f"oof_{k}": v for k, v in result.oof_metrics.items()},
            "decline_threshold": policy.decline_threshold,
            "review_threshold": policy.review_threshold,
            "n_features": len(preprocessor.feature_names_),
            "promoted": promotion.get("promoted"),
            "run_id": run.info.run_id,
        }
        metrics_path = Path(paths.metrics)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2))

        logger.info("Training complete: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
