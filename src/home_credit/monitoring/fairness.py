"""Group fairness checks.

Consumer credit scoring is a regulated decision. A model can hit a strong AUC
while approving one protected group at a materially lower rate than another, and
nothing in the training metrics would reveal it. These checks run on the
out-of-fold predictions so the numbers land in MLflow beside the AUC.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


def age_bands(days_birth: pd.Series, bins: list[int]) -> pd.Series:
    """Turn the negative ``DAYS_BIRTH`` column into readable age bands."""
    years = (-pd.to_numeric(days_birth, errors="coerce") / 365.25).astype(float)
    edges = [-np.inf, *bins, np.inf]
    labels = [f"<{bins[0]}"] + [f"{a}-{b}" for a, b in pairwise(bins)] + [f"{bins[-1]}+"]
    return pd.cut(years, bins=edges, labels=labels, right=False)


def group_report(
    groups: pd.Series,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    decline_threshold: float,
    *,
    min_group_size: int = 100,
) -> pd.DataFrame:
    """Per-group volume, outcome rate, mean score, decline rate and AUC."""
    frame = pd.DataFrame(
        {
            "group": groups.astype(str).to_numpy(),
            "y": np.asarray(y_true).reshape(-1),
            "p": np.asarray(probabilities, dtype=float).reshape(-1),
        }
    )
    frame["declined"] = (frame["p"] >= decline_threshold).astype(int)

    rows = []
    for name, block in frame.groupby("group", observed=True):
        if len(block) < min_group_size:
            continue
        try:
            # A group with a single outcome class has no defined AUC.
            single_class = block["y"].min() == block["y"].max()
            auc = float("nan") if single_class else float(roc_auc_score(block["y"], block["p"]))
        except ValueError:
            auc = float("nan")
        rows.append(
            {
                "group": name,
                "n": len(block),
                "actual_default_rate": float(block["y"].mean()),
                "mean_probability": float(block["p"].mean()),
                "decline_rate": float(block["declined"].mean()),
                "auc": auc,
            }
        )

    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def disparate_impact(report: pd.DataFrame, column: str = "decline_rate") -> dict[str, float]:
    """Ratio of the most- to least-favourably treated group.

    The four-fifths rule of thumb treats a selection-rate ratio below 0.8 as
    evidence of adverse impact worth investigating. Reported, never enforced --
    an automated gate here would be the wrong call.
    """
    if report.empty or report[column].max() == 0:
        return {"ratio": float("nan"), "min": float("nan"), "max": float("nan")}

    favourable = 1.0 - report[column]  # approval rate
    ratio = float(favourable.min() / favourable.max()) if favourable.max() else float("nan")
    return {
        "ratio": ratio,
        "min": float(report[column].min()),
        "max": float(report[column].max()),
        "spread": float(report[column].max() - report[column].min()),
    }


def evaluate_fairness(
    features: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    decline_threshold: float,
    *,
    attributes: list[str],
    age_column: str | None = None,
    bins: list[int] | None = None,
) -> dict[str, dict]:
    """Run the group report for every configured protected attribute."""
    results: dict[str, dict] = {}

    for attribute in attributes:
        if attribute not in features.columns:
            logger.warning("Fairness attribute %s absent from features; skipping", attribute)
            continue
        report = group_report(features[attribute], y_true, probabilities, decline_threshold)
        results[attribute] = {
            "report": report,
            "disparate_impact": disparate_impact(report),
        }

    if age_column and age_column in features.columns and bins:
        report = group_report(
            age_bands(features[age_column], bins), y_true, probabilities, decline_threshold
        )
        results["AGE_BAND"] = {"report": report, "disparate_impact": disparate_impact(report)}

    for name, payload in results.items():
        logger.info(
            "Fairness %s: decline-rate spread %.4f, approval-rate ratio %.3f",
            name,
            payload["disparate_impact"].get("spread", float("nan")),
            payload["disparate_impact"].get("ratio", float("nan")),
        )
    return results
