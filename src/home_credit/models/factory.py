"""Model construction and the per-library fitting differences.

Each supported estimator needs slightly different handling for early stopping
and categorical features. Those differences are isolated here so the CV loop in
:mod:`home_credit.models.estimator` stays library-agnostic.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

#: How a model consumes the preprocessor's categorical columns.
NATIVE = "native"  # pandas `category` dtype passed straight through
CODES = "codes"  # integer codes, -1 for missing


def build_estimator(model_cfg: DictConfig, **overrides: Any):
    """Instantiate the estimator described by ``model_cfg.estimator``."""
    estimator = instantiate(model_cfg.estimator, _convert_="all")
    if overrides:
        estimator.set_params(**overrides)
    return estimator


def prepare_features(
    X: pd.DataFrame, categorical_support: str, categorical_features: list[str]
) -> pd.DataFrame:
    """Adapt the preprocessor's output to what this estimator accepts."""
    if categorical_support == NATIVE:
        return X
    if categorical_support == CODES:
        X = X.copy()
        for col in categorical_features:
            if col in X.columns and isinstance(X[col].dtype, pd.CategoricalDtype):
                X[col] = X[col].cat.codes.astype(np.int32)
        return X
    raise ValueError(f"Unknown categorical_support: {categorical_support!r}")


def fit_estimator(
    estimator,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    fit_cfg: DictConfig,
    categorical_features: list[str],
):
    """Fit with early stopping using whichever API this library exposes."""
    rounds = fit_cfg.get("early_stopping_rounds")
    period = fit_cfg.get("log_evaluation_period")

    if model_name == "lightgbm":
        import lightgbm as lgb

        callbacks = []
        if rounds:
            callbacks.append(lgb.early_stopping(rounds, verbose=False))
        if period:
            callbacks.append(lgb.log_evaluation(period))
        estimator.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="auc",
            callbacks=callbacks,
        )

    elif model_name == "xgboost":
        # early_stopping_rounds lives on the XGBClassifier constructor.
        estimator.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=period or False,
        )

    elif model_name == "catboost":
        cat_indices = [
            X_train.columns.get_loc(c) for c in categorical_features if c in X_train.columns
        ]
        estimator.fit(
            X_train,
            y_train,
            eval_set=(X_valid, y_valid),
            cat_features=cat_indices,
            early_stopping_rounds=rounds,
            verbose=period or False,
        )

    else:
        # sklearn-style estimators have no eval set.
        estimator.fit(X_train, y_train)

    return estimator


def best_iteration(estimator, model_name: str) -> int | None:
    """Number of trees actually kept after early stopping, when applicable."""
    for attr in ("best_iteration_", "best_iteration", "best_ntree_limit"):
        value = getattr(estimator, attr, None)
        if value is not None and not callable(value):
            return int(value)
    if model_name == "catboost":
        try:
            return int(estimator.get_best_iteration())
        except Exception:
            return None
    return None


def feature_importance(estimator, feature_names: list[str]) -> pd.DataFrame:
    """Per-feature importance, falling back to |coef| for linear models."""
    values = getattr(estimator, "feature_importances_", None)

    if values is None and hasattr(estimator, "named_steps"):
        final = list(estimator.named_steps.values())[-1]
        values = getattr(final, "feature_importances_", None)
        if values is None and hasattr(final, "coef_"):
            values = np.abs(np.ravel(final.coef_))

    if values is None:
        logger.warning("Estimator exposes no feature importance; returning zeros")
        values = np.zeros(len(feature_names))

    return pd.DataFrame({"feature": feature_names, "importance": np.asarray(values, dtype=float)})
