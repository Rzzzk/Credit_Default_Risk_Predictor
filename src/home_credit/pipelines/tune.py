"""Optuna hyperparameter search, logged to MLflow as nested runs.

The search space lives in ``conf/tune/optuna.yaml`` keyed by model name, so
tuning a different algorithm is ``model=xgboost`` on the command line and
nothing else. Optuna is driven directly rather than through the Hydra sweeper
plugin, which buys explicit control over nested-run logging and fold-level
pruning.

Trials run on a stratified subsample with fewer folds; the winning parameters
are written to ``conf/model/<name>_tuned.yaml`` so the full-data training run
picks them up with ``model=<name>_tuned``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import optuna
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import StratifiedKFold, train_test_split

from home_credit.features.preprocessor import CreditPreprocessor
from home_credit.models.estimator import cross_validate
from home_credit.pipelines._common import configure_logging, entrypoint, read_parquet
from home_credit.tracking.mlflow_utils import lineage_tags, log_config, setup_mlflow

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest(trial: optuna.Trial, name: str, spec: DictConfig) -> Any:
    """Translate one search-space entry into an Optuna suggestion."""
    kind = spec["type"]
    if kind == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
    raise ValueError(f"Unsupported search-space type {kind!r} for {name!r}")


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    setup_mlflow(cfg)

    model_name = cfg.model.name
    space = cfg.tune.search_spaces.get(model_name)
    if space is None:
        raise KeyError(
            f"No search space for model {model_name!r}; add one under tune.search_spaces."
        )

    frame = read_parquet(cfg.paths.train_features)
    preprocessor = CreditPreprocessor.load(cfg.paths.preprocessor)
    y_full = frame[cfg.data.target_column]
    X_full = preprocessor.transform(frame)
    del frame

    # Subsample so a 30-trial study is affordable; the winner is retrained on
    # everything by the train pipeline.
    if cfg.tune.subsample and cfg.tune.subsample < len(X_full):
        X, _, y, _ = train_test_split(
            X_full,
            y_full,
            train_size=int(cfg.tune.subsample),
            stratify=y_full,
            random_state=cfg.seed,
        )
        logger.info("Tuning on a stratified subsample of %s rows", f"{len(X):,}")
    else:
        X, y = X_full, y_full
    del X_full, y_full

    cv = StratifiedKFold(n_splits=int(cfg.tune.n_splits), shuffle=True, random_state=cfg.seed)

    def objective(trial: optuna.Trial) -> float:
        params = {name: suggest(trial, name, spec) for name, spec in space.items()}

        def report_fold(fold: int, metrics: dict[str, float]) -> None:
            trial.report(metrics["auc"], step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned

        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            result = cross_validate(
                X,
                y,
                model_cfg=cfg.model,
                cv=cv,
                categorical_features=preprocessor.categorical_features_,
                param_overrides=params,
                on_fold_end=report_fold,
                collect_importance=False,
            )
            mlflow.log_metric("oof_auc", result.oof_auc)
            mlflow.log_metric("mean_fold_auc", result.mean_fold_auc())
        return result.oof_auc

    with mlflow.start_run(run_name=f"tune-{model_name}") as parent:
        mlflow.set_tags({**lineage_tags(cfg), "stage": "tuning"})
        log_config(cfg)

        study = optuna.create_study(
            direction=cfg.tune.direction,
            sampler=instantiate(cfg.tune.sampler),
            pruner=instantiate(cfg.tune.pruner),
            study_name=f"{model_name}-{parent.info.run_id[:8]}",
        )
        study.optimize(
            objective,
            n_trials=int(cfg.tune.n_trials),
            timeout=cfg.tune.timeout,
            gc_after_trial=True,
        )

        best = study.best_trial
        logger.info("Best trial %d: %s = %.5f", best.number, cfg.tune.metric, best.value)
        logger.info("Best params: %s", best.params)

        mlflow.log_metric(f"best_{cfg.tune.metric}", best.value)
        mlflow.log_params({f"best.{k}": v for k, v in best.params.items()})
        mlflow.log_dict(
            {
                "best_value": best.value,
                "best_params": best.params,
                "n_trials": len(study.trials),
                "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            },
            "tuning/best_trial.json",
        )

        # Emit a ready-to-use Hydra config so the full run is `model=<name>_tuned`.
        tuned = OmegaConf.to_container(cfg.model, resolve=False)
        tuned["name"] = model_name  # keep the library dispatch key unchanged
        tuned["estimator"].update(best.params)
        tuned_path = Path(cfg.paths.root) / "conf" / "model" / f"{model_name}_tuned.yaml"
        header = (
            f"# Generated by home_credit.pipelines.tune from MLflow run {parent.info.run_id}.\n"
            f"# Best {cfg.tune.metric} = {best.value:.5f} over {len(study.trials)} trials.\n"
            f"# Use with: python -m home_credit.pipelines.train model={model_name}_tuned\n"
        )
        tuned_path.write_text(header + OmegaConf.to_yaml(OmegaConf.create(tuned)))
        mlflow.log_artifact(str(tuned_path), artifact_path="tuning")
        logger.info("Tuned config written to %s", tuned_path)


if __name__ == "__main__":
    main()
