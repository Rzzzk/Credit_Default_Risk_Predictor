"""Cross-validated training producing a fold ensemble and out-of-fold scores.

The notebook trained five folds but predicted with only the last one. Keeping
every fold model and averaging their predictions costs nothing extra at training
time and is both more accurate and more stable.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from home_credit.models.factory import (
    best_iteration,
    build_estimator,
    feature_importance,
    fit_estimator,
    prepare_features,
)
from home_credit.models.metrics import classification_metrics

logger = logging.getLogger(__name__)


@dataclass
class CVResult:
    """Everything a training run produces."""

    fold_models: list[Any]
    oof_scores: np.ndarray
    fold_metrics: list[dict[str, float]] = field(default_factory=list)
    oof_metrics: dict[str, float] = field(default_factory=dict)
    importance: pd.DataFrame | None = None
    best_iterations: list[int | None] = field(default_factory=list)

    @property
    def oof_auc(self) -> float:
        return self.oof_metrics.get("auc", float("nan"))

    def mean_fold_auc(self) -> float:
        return (
            float(np.mean([m["auc"] for m in self.fold_metrics]))
            if self.fold_metrics
            else float("nan")
        )

    def fold_auc_std(self) -> float:
        return (
            float(np.std([m["auc"] for m in self.fold_metrics]))
            if self.fold_metrics
            else float("nan")
        )


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_cfg: DictConfig,
    cv,
    categorical_features: list[str],
    param_overrides: dict[str, Any] | None = None,
    on_fold_end: Callable[[int, dict[str, float]], None] | None = None,
    collect_importance: bool = True,
) -> CVResult:
    """Train ``cv.get_n_splits()`` models and assemble out-of-fold predictions.

    Args:
        X: Preprocessed feature frame (output of ``CreditPreprocessor.transform``).
        y: Binary target.
        model_cfg: The ``model`` config group.
        cv: An instantiated splitter, e.g. ``StratifiedKFold``.
        categorical_features: Column names the preprocessor marked categorical.
        param_overrides: Estimator params to override (used by the Optuna study).
        on_fold_end: Called with ``(fold_index, fold_metrics)`` after each fold;
            the tuner uses it to report intermediate values for pruning.
        collect_importance: Accumulate per-fold feature importance.
    """
    model_name = model_cfg.name
    support = model_cfg.categorical_support
    X_model = prepare_features(X, support, categorical_features)

    oof_scores = np.zeros(len(X_model), dtype=float)
    fold_models: list[Any] = []
    fold_metrics: list[dict[str, float]] = []
    best_iters: list[int | None] = []
    importances: list[pd.DataFrame] = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X_model, y), start=1):
        X_train, y_train = X_model.iloc[train_idx], y.iloc[train_idx]
        X_valid, y_valid = X_model.iloc[valid_idx], y.iloc[valid_idx]

        estimator = build_estimator(model_cfg, **(param_overrides or {}))
        estimator = fit_estimator(
            estimator,
            model_name,
            X_train,
            y_train,
            X_valid,
            y_valid,
            model_cfg.fit,
            categorical_features,
        )

        fold_scores = estimator.predict_proba(X_valid)[:, 1]
        oof_scores[valid_idx] = fold_scores

        metrics = classification_metrics(y_valid.to_numpy(), fold_scores)
        fold_metrics.append(metrics)
        best_iters.append(best_iteration(estimator, model_name))
        fold_models.append(estimator)

        if collect_importance:
            block = feature_importance(estimator, list(X_model.columns))
            block["fold"] = fold
            importances.append(block)

        logger.info(
            "Fold %d/%d | AUC %.5f | best_iter %s",
            fold,
            cv.get_n_splits(),
            metrics["auc"],
            best_iters[-1],
        )
        if on_fold_end is not None:
            on_fold_end(fold, metrics)

        del X_train, y_train, X_valid, y_valid
        gc.collect()

    result = CVResult(
        fold_models=fold_models,
        oof_scores=oof_scores,
        fold_metrics=fold_metrics,
        oof_metrics=classification_metrics(y.to_numpy(), oof_scores),
        importance=pd.concat(importances, ignore_index=True) if importances else None,
        best_iterations=best_iters,
    )
    logger.info(
        "OOF AUC %.5f (mean fold %.5f +/- %.5f)",
        result.oof_auc,
        result.mean_fold_auc(),
        result.fold_auc_std(),
    )
    return result


def predict_fold_ensemble(
    fold_models: list[Any],
    X: pd.DataFrame,
    *,
    categorical_support: str,
    categorical_features: list[str],
) -> np.ndarray:
    """Mean predicted probability across the fold models."""
    X_model = prepare_features(X, categorical_support, categorical_features)
    predictions = np.column_stack([m.predict_proba(X_model)[:, 1] for m in fold_models])
    return predictions.mean(axis=1)
