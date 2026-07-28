"""The fitted, serialisable preprocessing artifact.

This is the piece the notebook pipeline lacked. Notebook 02 fitted its cleaning
(missing-rate drop, correlation drop, ``cat.codes`` encoding) on the *train*
frame, and notebook 03 re-derived ``cat.codes`` independently on the *test*
frame. Because ``cat.codes`` numbers categories by the order they appear in the
frame it is called on, the same category string could receive different integer
codes in train and test -- silently corrupting every prediction.

:class:`CreditPreprocessor` fits once on train and stores every decision it
made (kept columns, category orderings, name mapping, feature order). Training
folds, the test set, batch scoring and the online API all call ``transform`` on
the *same* fitted object, so training/serving skew is structurally impossible.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_]+")


def sanitize_column_names(columns) -> dict[str, str]:
    """Map raw column names to LightGBM-safe names, disambiguating collisions.

    LightGBM rejects column names containing JSON-special characters. Naive
    substitution can collapse two distinct names onto one (``"A-B"`` and
    ``"A_B"`` both become ``"A_B"``), so collisions get a numeric suffix.
    """
    mapping: dict[str, str] = {}
    seen: dict[str, int] = {}
    for col in columns:
        clean = _INVALID_NAME_CHARS.sub("_", str(col))
        if clean in seen:
            seen[clean] += 1
            clean = f"{clean}_{seen[clean]}"
        else:
            seen[clean] = 0
        mapping[col] = clean
    return mapping


def _correlation_matrix(values: np.ndarray) -> np.ndarray:
    """Pearson correlation via a single matmul, NaNs mean-imputed.

    ``DataFrame.corr()`` uses pairwise-complete observations, which on a
    700-column frame is prohibitively slow. For a redundancy filter, mean
    imputation followed by a standardised matmul is equivalent enough and runs
    in seconds.
    """
    means = np.nanmean(values, axis=0)
    inds = np.where(np.isnan(values))
    values[inds] = np.take(means, inds[1])

    centered = values - values.mean(axis=0)
    stds = centered.std(axis=0)
    stds[stds == 0] = 1.0  # constant columns -> zero correlation, handled separately
    standardized = centered / stds
    return (standardized.T @ standardized) / len(standardized)


class CreditPreprocessor(BaseEstimator, TransformerMixin):
    """Fit-once/transform-everywhere preprocessing for the Home Credit frame.

    Fitting records, in order:

    1. ``name_mapping_`` -- raw name -> LightGBM-safe name.
    2. ``dropped_missing_`` -- columns above ``missing_threshold`` percent null.
    3. ``dropped_constant_`` -- zero-variance columns.
    4. ``dropped_correlated_`` -- columns whose absolute correlation with an
       earlier surviving column exceeds ``corr_threshold``.
    5. ``categories_`` -- the fixed category ordering per categorical column.
    6. ``feature_names_`` -- the canonical output column order.

    Args:
        missing_threshold: Drop columns with a higher percentage of nulls.
        corr_threshold: Drop columns correlated above this with a kept column.
        corr_sample_size: Rows sampled for the correlation matrix (``None`` uses
            all rows).
        id_column: Identifier column, excluded from features.
        target_column: Label column, excluded from features.
        random_state: Seed for the correlation sample.
    """

    def __init__(
        self,
        missing_threshold: float = 75.0,
        corr_threshold: float = 0.95,
        corr_sample_size: int | None = 50_000,
        id_column: str = ID_COLUMN,
        target_column: str = TARGET_COLUMN,
        random_state: int = 42,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.corr_threshold = corr_threshold
        self.corr_sample_size = corr_sample_size
        self.id_column = id_column
        self.target_column = target_column
        self.random_state = random_state

    # -- fitting ---------------------------------------------------------

    def _strip_reserved(self, X: pd.DataFrame) -> pd.DataFrame:
        reserved = [c for c in (self.id_column, self.target_column) if c in X.columns]
        return X.drop(columns=reserved)

    def fit(self, X: pd.DataFrame, y=None) -> CreditPreprocessor:
        X = self._strip_reserved(X)

        self.name_mapping_ = sanitize_column_names(X.columns)
        X = X.rename(columns=self.name_mapping_)

        missing_pct = X.isna().mean() * 100
        self.dropped_missing_ = sorted(missing_pct[missing_pct > self.missing_threshold].index)
        X = X.drop(columns=self.dropped_missing_)
        logger.info(
            "Dropped %d columns above %.1f%% missing",
            len(self.dropped_missing_),
            self.missing_threshold,
        )

        self.dropped_constant_, self.dropped_correlated_ = self._fit_redundancy_filters(X)
        X = X.drop(columns=self.dropped_constant_ + self.dropped_correlated_)

        categorical = [
            c
            for c in X.columns
            if isinstance(X[c].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(X[c])
        ]
        # Sorted, explicit categories make the code assignment deterministic and
        # independent of row order -- this is the fix for the notebook's bug.
        self.categories_ = {
            col: sorted(pd.Series(X[col].dropna().unique()).astype(str).tolist())
            for col in categorical
        }
        self.categorical_features_ = list(self.categories_)
        self.feature_names_ = list(X.columns)

        logger.info(
            "Preprocessor fitted: %d features (%d categorical)",
            len(self.feature_names_),
            len(self.categorical_features_),
        )
        return self

    def _fit_redundancy_filters(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        if not numeric_cols:
            return [], []

        frame = X[numeric_cols]
        if self.corr_sample_size and len(frame) > self.corr_sample_size:
            frame = frame.sample(self.corr_sample_size, random_state=self.random_state)

        values = frame.to_numpy(dtype=np.float64, copy=True)
        stds = np.nanstd(values, axis=0)
        constant_mask = ~np.isfinite(stds) | (stds == 0)
        constant = [numeric_cols[i] for i in np.flatnonzero(constant_mask)]

        keep_idx = np.flatnonzero(~constant_mask)
        if len(keep_idx) < 2:
            return sorted(constant), []

        kept_cols = [numeric_cols[i] for i in keep_idx]
        corr = np.abs(_correlation_matrix(values[:, keep_idx]))
        # Upper triangle only: keep the first column of each correlated pair.
        upper = np.triu(corr, k=1)
        correlated_mask = (upper > self.corr_threshold).any(axis=0)
        correlated = [kept_cols[i] for i in np.flatnonzero(correlated_mask)]

        logger.info(
            "Dropped %d constant and %d columns correlated above %.2f",
            len(constant),
            len(correlated),
            self.corr_threshold,
        )
        return sorted(constant), sorted(correlated)

    # -- transforming ----------------------------------------------------

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted transform. Never re-derives anything from ``X``."""
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("CreditPreprocessor must be fitted before calling transform().")

        X = self._strip_reserved(X)
        X = X.rename(columns={k: v for k, v in self.name_mapping_.items() if k in X.columns})

        missing_cols = [c for c in self.feature_names_ if c not in X.columns]
        if missing_cols:
            logger.warning(
                "%d expected features absent from input; filling with NaN (e.g. %s)",
                len(missing_cols),
                missing_cols[:5],
            )

        # Reindex first so column set and order are canonical, then apply the
        # stored category orderings. Unseen categories become NaN, which every
        # supported model treats as missing.
        X = X.reindex(columns=self.feature_names_)
        for col, categories in self.categories_.items():
            # astype(str) turns NaN into "nan", which is absent from `categories`
            # and therefore lands back as NaN -- the behaviour we want.
            X[col] = pd.Categorical(X[col].astype("object").astype("str"), categories=categories)

        return X

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_, dtype=object)

    def to_codes(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the transformed frame with categoricals as integer codes.

        For estimators without native categorical support (logistic regression,
        plain XGBoost). ``-1`` denotes missing/unseen.
        """
        X = X.copy()
        for col in self.categorical_features_:
            if col in X.columns:
                X[col] = X[col].cat.codes.astype(np.int32)
        return X

    # -- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Preprocessor saved to %s", path)
        return path

    @staticmethod
    def load(path: str | Path) -> CreditPreprocessor:
        return joblib.load(Path(path))

    def summary(self) -> dict[str, Any]:
        """Compact description for logging to MLflow."""
        return {
            "n_features": len(self.feature_names_),
            "n_categorical": len(self.categorical_features_),
            "n_dropped_missing": len(self.dropped_missing_),
            "n_dropped_constant": len(self.dropped_constant_),
            "n_dropped_correlated": len(self.dropped_correlated_),
            "missing_threshold": self.missing_threshold,
            "corr_threshold": self.corr_threshold,
        }
