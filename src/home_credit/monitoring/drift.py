"""Data-drift detection for scored batches.

Credit labels arrive months after the decision, so classification metrics cannot
tell you the model has gone stale. Comparing the feature distribution of each
scored batch against the training reference is the signal that arrives in time
to act on.

Evidently is an optional dependency; when it is not installed the pipeline falls
back to a self-contained population-stability-index calculation rather than
skipping the check.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Conventional PSI reading: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant.
PSI_DRIFT_THRESHOLD = 0.25


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI between two distributions, for numeric or categorical input."""
    ref = reference.dropna()
    cur = current.dropna()
    if len(ref) < 2 or len(cur) < 2:
        return float("nan")

    if pd.api.types.is_numeric_dtype(ref):
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        ref_share = np.histogram(ref, bins=edges)[0] / len(ref)
        cur_share = np.histogram(cur, bins=edges)[0] / len(cur)
    else:
        categories = ref.astype(str).value_counts(normalize=True)
        current_counts = cur.astype(str).value_counts(normalize=True)
        aligned = current_counts.reindex(categories.index, fill_value=0.0)
        ref_share, cur_share = categories.to_numpy(), aligned.to_numpy()

    # Floor both sides so an empty bucket does not produce an infinite term.
    epsilon = 1e-6
    ref_share = np.clip(ref_share, epsilon, None)
    cur_share = np.clip(cur_share, epsilon, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    threshold: float = PSI_DRIFT_THRESHOLD,
) -> pd.DataFrame:
    """Per-column PSI, sorted worst first."""
    columns = columns or [c for c in reference.columns if c in current.columns]
    rows = [
        {"column": col, "psi": population_stability_index(reference[col], current[col])}
        for col in columns
    ]
    frame = pd.DataFrame(rows)
    frame["drifted"] = frame["psi"] > threshold
    return frame.sort_values("psi", ascending=False).reset_index(drop=True)


def evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, output_path: str | Path
) -> bool:
    """Write an Evidently drift report. Returns False when unavailable."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        logger.info("Evidently not installed; using the built-in PSI report only.")
        return False

    try:
        definition = DataDefinition()
        ref_ds = Dataset.from_pandas(reference, data_definition=definition)
        cur_ds = Dataset.from_pandas(current, data_definition=definition)

        report = Report(metrics=[DataDriftPreset()])
        result = report.run(reference_data=ref_ds, current_data=cur_ds)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(output_path))
        logger.info("Evidently drift report written to %s", output_path)
        return True
    except Exception as exc:
        logger.warning("Evidently report failed (%s); PSI report still produced.", exc)
        return False


def run_drift_check(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    report_path: str | Path,
    max_columns: int = 120,
    threshold: float = PSI_DRIFT_THRESHOLD,
) -> dict:
    """Compare a scored batch to the training reference.

    Evidently on 800 columns is slow and produces an unreadable report, so the
    comparison is limited to the columns with the most variance in the
    reference -- the ones whose movement actually matters.
    """
    shared = [c for c in reference.columns if c in current.columns]
    numeric = [c for c in shared if pd.api.types.is_numeric_dtype(reference[c])]
    ranked = reference[numeric].std(numeric_only=True).sort_values(ascending=False)
    selected = list(ranked.head(max_columns).index)
    selected += [c for c in shared if c not in numeric][: max(0, max_columns - len(selected))]

    psi = psi_report(reference[selected], current[selected], threshold=threshold)
    drifted = psi["drifted"].sum()
    share = float(drifted / len(psi)) if len(psi) else 0.0

    evidently_report(reference[selected], current[selected], report_path)

    summary = {
        "columns_checked": len(psi),
        "columns_drifted": int(drifted),
        "drift_share": share,
        "max_psi": float(psi["psi"].max()) if len(psi) else float("nan"),
        "top_drifted": psi.head(10).to_dict(orient="records"),
    }
    logger.info(
        "Drift: %d/%d columns above PSI %.2f (%.1f%%)",
        drifted,
        len(psi),
        threshold,
        100 * share,
    )
    return summary
