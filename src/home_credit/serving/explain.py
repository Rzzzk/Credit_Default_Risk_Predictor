"""Per-prediction explanations.

A declined credit application generally has to come with a reason. SHAP values
against the first fold model give the features that pushed this applicant's
score up or down, which is the raw material for an adverse-action notice.

Explanations are best-effort: if the estimator is not tree-based, or SHAP fails
for any reason, the API still serves predictions with ``top_features`` omitted
rather than failing the request.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from home_credit.models.factory import prepare_features

logger = logging.getLogger(__name__)


class Explainer:
    """Wraps a SHAP ``TreeExplainer`` over the fold ensemble's first model."""

    def __init__(self, bundle: Any) -> None:
        import shap

        self.bundle = bundle
        # One fold model is enough: the folds agree closely on attribution, and
        # explaining all five would multiply per-request latency for no gain.
        self.explainer = shap.TreeExplainer(bundle.fold_models[0])
        logger.info("SHAP explainer ready (%s)", bundle.model_name)

    @classmethod
    def try_build(cls, bundle: Any) -> Explainer | None:
        try:
            return cls(bundle)
        except Exception as exc:
            logger.warning("Explanations unavailable for %s: %s", bundle.model_name, exc)
            return None

    def _shap_matrix(self, X: pd.DataFrame) -> np.ndarray:
        values = self.explainer.shap_values(X)
        if isinstance(values, list):
            # Older SHAP returns one array per class for binary classifiers.
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[..., -1]
        return values

    def top_features(self, raw_frame: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        """Top-``k`` contributions per row, largest absolute effect first."""
        preprocessor = self.bundle.preprocessor
        transformed = preprocessor.transform(raw_frame)
        X = prepare_features(
            transformed, self.bundle.categorical_support, preprocessor.categorical_features_
        )

        matrix = self._shap_matrix(X)
        names = list(X.columns)
        results: list[list[dict]] = []

        for row_idx in range(len(X)):
            contributions = matrix[row_idx]
            order = np.argsort(np.abs(contributions))[::-1][:k]
            results.append(
                [
                    {
                        "feature": names[i],
                        "value": _json_safe(transformed.iloc[row_idx, i]),
                        "contribution": float(contributions[i]),
                    }
                    for i in order
                ]
            )
        return results


def _json_safe(value: Any) -> float | str | None:
    """Coerce a cell to something the response model can carry."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, int | float | np.integer | np.floating):
        return None if pd.isna(value) else float(value)
    return str(value)
