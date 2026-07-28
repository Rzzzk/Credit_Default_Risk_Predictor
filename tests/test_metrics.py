"""Tests for calibration, the decision policy and the fairness report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from home_credit.models.metrics import (
    apply_calibrator,
    classification_metrics,
    fit_calibrator,
    select_threshold,
)
from home_credit.monitoring.drift import population_stability_index, psi_report
from home_credit.monitoring.fairness import age_bands, disparate_impact, group_report


@pytest.fixture
def scored():
    """Imbalanced scores that rank well but are badly scaled -- like a GBDT's."""
    rng = np.random.default_rng(3)
    n = 4000
    y = (rng.random(n) < 0.08).astype(int)
    raw = np.clip(rng.normal(0.35, 0.15, n) + 0.25 * y, 0.001, 0.999)
    return y, raw


def test_classification_metrics_cover_the_credit_set(scored):
    y, raw = scored
    metrics = classification_metrics(y, raw)

    assert set(metrics) == {"auc", "gini", "pr_auc", "ks", "brier", "log_loss"}
    assert 0.5 < metrics["auc"] <= 1.0
    assert metrics["gini"] == pytest.approx(2 * metrics["auc"] - 1)
    assert 0 <= metrics["ks"] <= 1


def test_calibration_aligns_mean_probability_with_base_rate(scored):
    """The notebook's model predicted ~0.4 against an 8% default rate."""
    y, raw = scored
    assert abs(raw.mean() - y.mean()) > 0.2, "fixture should start badly calibrated"

    calibrator = fit_calibrator(raw, y, method="isotonic")
    calibrated = apply_calibrator(calibrator, raw, "isotonic")

    assert calibrated.mean() == pytest.approx(y.mean(), abs=0.01)
    assert calibrated.min() >= 0.0
    assert calibrated.max() <= 1.0


def test_calibration_is_monotone_so_ranking_survives(scored):
    y, raw = scored
    calibrator = fit_calibrator(raw, y, method="isotonic")
    calibrated = apply_calibrator(calibrator, raw, "isotonic")

    order = np.argsort(raw)
    assert np.all(np.diff(calibrated[order]) >= -1e-9)


def test_cost_threshold_responds_to_the_cost_ratio(scored):
    y, raw = scored
    calibrator = fit_calibrator(raw, y, method="isotonic")
    probabilities = apply_calibrator(calibrator, raw, "isotonic")

    expensive_defaults = select_threshold(
        y, probabilities, strategy="cost", false_negative_cost=20.0, false_positive_cost=1.0
    )
    cheap_defaults = select_threshold(
        y, probabilities, strategy="cost", false_negative_cost=2.0, false_positive_cost=1.0
    )

    # Treating a missed default as costlier should decline more readily.
    assert expensive_defaults.decline_threshold <= cheap_defaults.decline_threshold


def test_policy_bands_are_ordered_and_decide_correctly(scored):
    y, raw = scored
    policy = select_threshold(y, raw, strategy="cost", review_band=0.05)

    assert policy.review_threshold <= policy.decline_threshold
    assert policy.decide(policy.decline_threshold + 0.01) == "decline"
    assert policy.decide(max(policy.review_threshold, 0.0) + 1e-9) in {"review", "decline"}
    assert policy.decide(0.0) == "approve"


def test_fixed_strategy_is_respected(scored):
    y, raw = scored
    policy = select_threshold(y, raw, strategy="fixed", fixed_value=0.42)
    assert policy.decline_threshold == pytest.approx(0.42)


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(size=5000))
    assert population_stability_index(values, values) == pytest.approx(0.0, abs=1e-6)


def test_psi_detects_a_shifted_distribution():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(2.5, 1, 5000))
    assert population_stability_index(reference, shifted) > 0.25


def test_psi_report_flags_only_the_drifted_column():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"stable": rng.normal(size=3000), "moving": rng.normal(size=3000)})
    current = pd.DataFrame(
        {"stable": rng.normal(size=3000), "moving": rng.normal(3.0, 1.0, size=3000)}
    )

    report = psi_report(reference, current)
    flagged = set(report.loc[report["drifted"], "column"])
    assert flagged == {"moving"}


def test_age_bands_convert_negative_days_to_readable_labels():
    days = pd.Series([-7300, -14600, -21900])  # 20, 40, 60 years
    bands = age_bands(days, [25, 35, 45, 55, 65])
    assert list(bands.astype(str)) == ["<25", "35-45", "55-65"]


def test_group_report_and_disparate_impact():
    rng = np.random.default_rng(5)
    n = 2000
    groups = pd.Series(rng.choice(["M", "F"], n))
    y = (rng.random(n) < 0.1).astype(int)
    # Give one group systematically higher scores.
    probabilities = np.where(groups == "M", rng.uniform(0.1, 0.5, n), rng.uniform(0.0, 0.2, n))

    report = group_report(groups, y, probabilities, decline_threshold=0.2)
    assert set(report["group"]) == {"M", "F"}
    assert (report["n"] > 0).all()

    impact = disparate_impact(report)
    assert 0 <= impact["ratio"] <= 1
    assert impact["spread"] > 0
