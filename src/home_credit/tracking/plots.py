"""Diagnostic figures logged as MLflow artifacts.

Every figure here is one or two series, so identity never rests on colour alone:
single-series plots are named by their title, reference lines are neutral grey
and labelled, and values are direct-labelled where the count is small enough to
read. Colours are taken in fixed slot order from the validated categorical
palette; slots 1-3 are the set certified for all-pairs use.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never displayed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

logger = logging.getLogger(__name__)

# Categorical slots 1-3 of the reference palette, in fixed order.
SERIES_1 = "#2a78d6"  # blue
SERIES_2 = "#eb6834"  # orange
SERIES_3 = "#1baf7a"  # aqua

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e3e2df"


def _style_axes(ax, *, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    """Recessive grid and axes; ink stays in text tokens, never a series colour."""
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, fontsize=13, fontweight="600", color=TEXT_PRIMARY, pad=12, loc="left")
    ax.set_xlabel(xlabel, fontsize=10, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, fontsize=10, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure written to %s", path)
    return path


def feature_importance_plot(importance: pd.DataFrame, path: str | Path, top_n: int = 25) -> Path:
    """Horizontal bars of mean importance across folds -- magnitude, one series."""
    ranked = (
        importance.groupby("feature")["importance"].mean().sort_values(ascending=False).head(top_n)
    )
    ranked = ranked.iloc[::-1]  # largest at the top after barh

    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.28 * len(ranked))))
    ax.barh(ranked.index, ranked.to_numpy(), color=SERIES_1, height=0.62)
    _style_axes(
        ax,
        xlabel="Mean importance across folds",
        title=f"Top {len(ranked)} features",
    )
    ax.grid(axis="y", visible=False)

    span = ranked.max() or 1.0
    for y, value in enumerate(ranked.to_numpy()):
        ax.text(
            value + span * 0.01,
            y,
            f"{value:,.0f}",
            va="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    ax.set_xlim(0, span * 1.12)
    return _save(fig, path)


def roc_plot(y_true: np.ndarray, scores: np.ndarray, auc: float, path: str | Path) -> Path:
    """ROC curve against a neutral, labelled chance line."""
    fpr, tpr, _ = roc_curve(y_true, scores)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", alpha=0.6)
    ax.annotate(
        "Random",
        xy=(0.62, 0.58),
        fontsize=9,
        color=TEXT_SECONDARY,
        rotation=45,
        rotation_mode="anchor",
    )
    ax.plot(fpr, tpr, color=SERIES_1, linewidth=2)
    _style_axes(
        ax,
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"ROC curve  ·  AUC {auc:.5f}",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return _save(fig, path)


def calibration_plot(
    prob_true: np.ndarray, prob_pred: np.ndarray, path: str | Path, base_rate: float | None = None
) -> Path:
    """Observed vs predicted default rate, against the perfect-calibration line."""
    fig, ax = plt.subplots(figsize=(6, 6))
    limit = float(max(prob_true.max(), prob_pred.max()) * 1.1) or 1.0

    ax.plot([0, limit], [0, limit], color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", alpha=0.6)
    ax.annotate(
        "Perfect calibration", xy=(limit * 0.42, limit * 0.46), fontsize=9, color=TEXT_SECONDARY
    )
    ax.plot(prob_pred, prob_true, color=SERIES_1, linewidth=2, marker="o", markersize=5)

    if base_rate is not None:
        ax.axhline(base_rate, color=SERIES_2, linewidth=1.2, linestyle=":")
        ax.annotate(
            f"Base rate {base_rate:.3f}",
            xy=(limit * 0.02, base_rate + limit * 0.015),
            fontsize=9,
            color=TEXT_SECONDARY,
        )

    _style_axes(
        ax,
        xlabel="Mean predicted probability",
        ylabel="Observed default rate",
        title="Calibration (quantile bins)",
    )
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    return _save(fig, path)


def group_metric_plot(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    group_column: str,
    value_column: str,
    title: str,
    xlabel: str,
    reference: float | None = None,
) -> Path:
    """Per-group bars used for the fairness checks -- magnitude, one series."""
    ordered = frame.sort_values(value_column)

    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.45 * len(ordered))))
    ax.barh(
        ordered[group_column].astype(str),
        ordered[value_column].to_numpy(),
        color=SERIES_1,
        height=0.55,
    )

    if reference is not None:
        ax.axvline(reference, color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", alpha=0.7)
        ax.annotate(
            f"Overall {reference:.3f}",
            xy=(reference, -0.6),
            fontsize=9,
            color=TEXT_SECONDARY,
            ha="center",
        )

    _style_axes(ax, xlabel=xlabel, title=title)
    ax.grid(axis="y", visible=False)

    span = ordered[value_column].max() or 1.0
    for y, value in enumerate(ordered[value_column].to_numpy()):
        ax.text(
            value + span * 0.01, y, f"{value:.3f}", va="center", fontsize=8, color=TEXT_SECONDARY
        )
    ax.set_xlim(0, span * 1.15)
    return _save(fig, path)
