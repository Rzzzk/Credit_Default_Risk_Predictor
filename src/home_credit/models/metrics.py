"""Evaluation metrics and the deployment decision rule.

AUC ranks applicants; it does not tell an underwriter what to do. The threshold
helpers here turn scores into approve / review / decline decisions using an
explicit cost ratio, and the calibration helpers make the reported probability
mean what a reader will assume it means.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics plus calibration quality."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "pr_auc": float(average_precision_score(y_true, scores)),
        # Kolmogorov-Smirnov: the classic credit-scoring separation statistic.
        "ks": float(np.max(tpr - fpr)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
        "log_loss": float(log_loss(y_true, np.clip(scores, 1e-6, 1 - 1e-6))),
    }


# -- calibration ---------------------------------------------------------


def fit_calibrator(scores: np.ndarray, y_true: np.ndarray, method: str = "isotonic"):
    """Fit a probability calibrator on out-of-fold scores.

    Gradient-boosted trees on an 8%-positive target produce well-ranked but
    badly scaled scores. Serving those raw as "probability of default" misleads
    every downstream consumer, so the API returns calibrated values instead.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(scores, y_true)
    elif method == "sigmoid":
        calibrator = LogisticRegression(C=1e10, solver="lbfgs")
        calibrator.fit(scores.reshape(-1, 1), y_true)
    else:
        raise ValueError(f"Unknown calibration method: {method!r}")

    logger.info(
        "Calibrator (%s) fitted: mean score %.4f -> mean calibrated %.4f (actual rate %.4f)",
        method,
        scores.mean(),
        apply_calibrator(calibrator, scores, method).mean(),
        float(np.mean(y_true)),
    )
    return calibrator


def apply_calibrator(calibrator, scores: np.ndarray, method: str = "isotonic") -> np.ndarray:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if calibrator is None:
        return scores
    if method == "sigmoid":
        return calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
    return calibrator.predict(scores)


def calibration_bins(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10):
    """Observed vs predicted default rate per bin, for the reliability plot."""
    prob_true, prob_pred = calibration_curve(
        y_true, np.clip(probabilities, 0, 1), n_bins=n_bins, strategy="quantile"
    )
    return prob_true, prob_pred


# -- decision rule -------------------------------------------------------


@dataclass(frozen=True)
class DecisionPolicy:
    """The rule the API applies to a calibrated probability."""

    decline_threshold: float
    review_threshold: float
    false_negative_cost: float
    false_positive_cost: float
    expected_cost: float

    def decide(self, probability: float) -> str:
        if probability >= self.decline_threshold:
            return "decline"
        if probability >= self.review_threshold:
            return "review"
        return "approve"

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    strategy: str = "cost",
    false_negative_cost: float = 10.0,
    false_positive_cost: float = 1.0,
    review_band: float = 0.05,
    fixed_value: float = 0.5,
    n_candidates: int = 500,
) -> DecisionPolicy:
    """Choose the decline threshold on out-of-fold probabilities.

    ``cost``  minimises ``FN_cost * false_negatives + FP_cost * false_positives``.
    ``f1``    maximises F1.
    ``fixed`` uses ``fixed_value`` unchanged.

    Applicants scoring within ``review_band`` below the decline threshold are
    routed to manual review rather than auto-approved.
    """
    y_true = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)

    if strategy == "fixed":
        best_threshold, best_cost = fixed_value, float("nan")
    else:
        candidates = np.quantile(probabilities, np.linspace(0.01, 0.99, n_candidates))
        candidates = np.unique(candidates)
        positives = y_true == 1

        if strategy == "cost":
            costs = [
                false_negative_cost * np.sum(positives & (probabilities < t))
                + false_positive_cost * np.sum(~positives & (probabilities >= t))
                for t in candidates
            ]
            best_idx = int(np.argmin(costs))
            best_threshold, best_cost = float(candidates[best_idx]), float(costs[best_idx])
        elif strategy == "f1":
            scores = []
            for t in candidates:
                predicted = probabilities >= t
                tp = np.sum(predicted & positives)
                denominator = (
                    2 * tp + np.sum(predicted & ~positives) + np.sum(~predicted & positives)
                )
                scores.append(2 * tp / denominator if denominator else 0.0)
            best_idx = int(np.argmax(scores))
            best_threshold, best_cost = float(candidates[best_idx]), float(-scores[best_idx])
        else:
            raise ValueError(f"Unknown threshold strategy: {strategy!r}")

    policy = DecisionPolicy(
        decline_threshold=best_threshold,
        review_threshold=max(0.0, best_threshold - review_band),
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
        expected_cost=best_cost,
    )
    logger.info(
        "Decision policy: decline >= %.4f, review >= %.4f (strategy=%s)",
        policy.decline_threshold,
        policy.review_threshold,
        strategy,
    )
    return policy
