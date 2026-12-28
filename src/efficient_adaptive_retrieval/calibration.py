"""Calibration and uncertainty for the routing decision.

The threshold router asks: *is BM25's normalised top-1 margin below tau?*
This module asks the probabilistic version of the same question: *given
cheap per-query features available before the dense stage runs, what is
the probability that escalating to fusion actually helps this query, and
how well calibrated is that probability?*

Components (numpy only, deterministic):

* :class:`LogisticRouter` -- L2-regularised logistic regression trained by
  full-batch gradient descent on standardised features. It predicts
  ``P(fusion nDCG@10 > BM25 nDCG@10)`` from routing features.
* :class:`RidgeGainRegressor` -- ridge regression predicting the signed
  nDCG@10 gain of fusion, for expected-utility routing
  (escalate when predicted gain exceeds the escalation penalty ``lambda``).
* Platt scaling and isotonic regression (pool-adjacent-violators) as
  post-hoc calibrators, fitted on out-of-fold predictions from the tuning
  split so the held-out split is never used to fit them.
* Calibration metrics: expected/maximum calibration error (ECE/MCE),
  Brier score, log loss, AUROC, average precision, and reliability bins.
* Split-conformal prediction intervals for the fusion gain, using
  out-of-fold residuals on the tuning split; empirical coverage is then
  measured on the held-out split.

Nothing here sees held-out labels at fit time: callers fit on a tuning
split and evaluate on a disjoint split (see ``cross_dataset.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Features available *before* the dense stage runs (from the BM25 stage and
# the query itself). Order is part of the recorded results; do not reorder.
FEATURE_NAMES = (
    "margin",            # (s1 - s2) / s1 of BM25
    "evidence",          # top BM25 score / sum of query-term IDF
    "seen_fraction",     # fraction of distinct query terms in the vocabulary
    "log_query_len",     # log1p(distinct non-stopword query terms)
    "log_top_bm25",      # log1p(top BM25 score)
    "log_postings",      # log1p(BM25 postings visited)
)


def routing_features(run: Any) -> np.ndarray:
    """Feature vector for one ``beir_real.QueryRun`` (pre-dense information)."""
    top_bm25 = run.bm25[0][1] if run.bm25 else 0.0
    return np.array([
        run.margin,
        run.evidence,
        run.seen_fraction,
        math.log1p(run.query_len),
        math.log1p(max(top_bm25, 0.0)),
        math.log1p(run.postings),
    ], dtype=float)


def feature_matrix(runs: dict[str, Any], qids: list[str]) -> np.ndarray:
    """Stack :func:`routing_features` for ``qids`` in the given order."""
    if not qids:
        return np.empty((0, len(FEATURE_NAMES)))
    return np.vstack([routing_features(runs[q]) for q in qids])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass
class LogisticRouter:
    """L2-regularised logistic regression on standardised features.

    Trained by deterministic full-batch gradient descent with a fixed
    step schedule; no randomness, so refits on the same data are identical.
    """

    l2: float = 1.0
    n_iter: int = 2000
    lr: float = 0.5
    mean_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale_: np.ndarray = field(default_factory=lambda: np.ones(0))
    coef_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticRouter:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
            raise ValueError("x must be (n, d) and y length n, n >= 1")
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("y must be binary 0/1")
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale_ = np.where(scale == 0.0, 1.0, scale)
        xs = (x - self.mean_) / self.scale_
        w = np.zeros(x.shape[1])
        b = float(np.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))
        n = len(y)
        for _ in range(self.n_iter):
            p = _sigmoid(xs @ w + b)
            err = p - y
            grad_w = xs.T @ err / n + (self.l2 / n) * w
            grad_b = err.mean()
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.coef_, self.intercept_ = w, b
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.coef_.size == 0:
            raise ValueError("LogisticRouter is not fitted")
        xs = (np.asarray(x, dtype=float) - self.mean_) / self.scale_
        return _sigmoid(xs @ self.coef_ + self.intercept_)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "coef_standardised": [float(c) for c in self.coef_],
            "intercept": float(self.intercept_),
            "feature_mean": [float(v) for v in self.mean_],
            "feature_scale": [float(v) for v in self.scale_],
            "l2": self.l2,
        }


@dataclass
class RidgeGainRegressor:
    """Ridge regression predicting the signed nDCG@10 gain of escalation."""

    l2: float = 1.0
    mean_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale_: np.ndarray = field(default_factory=lambda: np.ones(0))
    coef_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept_: float = 0.0

    def fit(self, x: np.ndarray, gain: np.ndarray) -> RidgeGainRegressor:
        x = np.asarray(x, dtype=float)
        gain = np.asarray(gain, dtype=float)
        if x.ndim != 2 or len(x) != len(gain) or len(x) == 0:
            raise ValueError("x must be (n, d) and gain length n, n >= 1")
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale_ = np.where(scale == 0.0, 1.0, scale)
        xs = (x - self.mean_) / self.scale_
        self.intercept_ = float(gain.mean())
        centred = gain - self.intercept_
        gram = xs.T @ xs + self.l2 * np.eye(x.shape[1])
        self.coef_ = np.linalg.solve(gram, xs.T @ centred)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_.size == 0:
            raise ValueError("RidgeGainRegressor is not fitted")
        xs = (np.asarray(x, dtype=float) - self.mean_) / self.scale_
        return xs @ self.coef_ + self.intercept_

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "coef_standardised": [float(c) for c in self.coef_],
            "intercept_mean_gain": float(self.intercept_),
            "l2": self.l2,
        }


# ---------------------------------------------------------------- calibrators
@dataclass
class PlattCalibrator:
    """Platt scaling: ``p_cal = sigmoid(a * logit(p) + b)``, fit by Newton steps."""

    a: float = 1.0
    b: float = 0.0

    def fit(self, proba: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        proba = np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9)
        y = np.asarray(y, dtype=float)
        z = np.log(proba / (1.0 - proba))
        a, b = 1.0, 0.0
        for _ in range(100):
            p = _sigmoid(a * z + b)
            w = np.clip(p * (1.0 - p), 1e-9, None)
            grad = np.array([np.sum((p - y) * z), np.sum(p - y)])
            hess = np.array([[np.sum(w * z * z), np.sum(w * z)],
                             [np.sum(w * z), np.sum(w)]]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(hess, grad)
            a -= float(step[0])
            b -= float(step[1])
            if np.max(np.abs(step)) < 1e-10:
                break
        self.a, self.b = a, b
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        proba = np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9)
        z = np.log(proba / (1.0 - proba))
        return _sigmoid(self.a * z + self.b)

    def to_dict(self) -> dict[str, float]:
        return {"a": float(self.a), "b": float(self.b)}


@dataclass
class IsotonicCalibrator:
    """Isotonic regression via pool-adjacent-violators; step interpolation."""

    x_thresholds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y_values: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, proba: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        proba = np.asarray(proba, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(proba) == 0 or len(proba) != len(y):
            raise ValueError("proba and y must be non-empty and equal length")
        order = np.argsort(proba, kind="stable")
        xs, ys = proba[order], y[order]
        # PAVA with unit weights, tracking block boundaries.
        blocks: list[list[float]] = []  # [sum_y, count, max_x]
        for xi, yi in zip(xs, ys, strict=True):
            blocks.append([float(yi), 1.0, float(xi)])
            while len(blocks) >= 2 and (
                    blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]):
                top = blocks.pop()
                blocks[-1][0] += top[0]
                blocks[-1][1] += top[1]
                blocks[-1][2] = top[2]
        self.x_thresholds = np.array([blk[2] for blk in blocks])
        self.y_values = np.array([blk[0] / blk[1] for blk in blocks])
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if self.x_thresholds.size == 0:
            raise ValueError("IsotonicCalibrator is not fitted")
        proba = np.asarray(proba, dtype=float)
        idx = np.searchsorted(self.x_thresholds, proba, side="left")
        idx = np.clip(idx, 0, len(self.y_values) - 1)
        return np.clip(self.y_values[idx], 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {"n_blocks": int(len(self.y_values)),
                "x_thresholds": [float(v) for v in self.x_thresholds],
                "y_values": [float(v) for v in self.y_values]}


# ------------------------------------------------------------------- metrics
def reliability_bins(proba: np.ndarray, y: np.ndarray,
                     n_bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability bins over [0, 1] (empty bins reported as such)."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=float)
    bins = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (proba >= lo) & (proba < hi if i < n_bins - 1 else proba <= hi)
        count = int(mask.sum())
        bins.append({
            "bin_low": lo, "bin_high": hi, "count": count,
            "mean_predicted": float(proba[mask].mean()) if count else None,
            "observed_rate": float(y[mask].mean()) if count else None,
        })
    return bins


def expected_calibration_error(proba: np.ndarray, y: np.ndarray,
                               n_bins: int = 10) -> float:
    """ECE: count-weighted mean |observed rate - mean predicted| per bin."""
    bins = reliability_bins(proba, y, n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        raise ValueError("no observations")
    return float(sum(
        b["count"] / total * abs(b["observed_rate"] - b["mean_predicted"])
        for b in bins if b["count"]))


def maximum_calibration_error(proba: np.ndarray, y: np.ndarray,
                              n_bins: int = 10) -> float:
    bins = [b for b in reliability_bins(proba, y, n_bins) if b["count"]]
    if not bins:
        raise ValueError("no observations")
    return float(max(abs(b["observed_rate"] - b["mean_predicted"]) for b in bins))


def brier_score(proba: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(proba, float) - np.asarray(y, float)) ** 2))


def log_loss(proba: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(proba, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auroc(proba: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (rank statistic, ties count 1/2)."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=float)
    pos, neg = proba[y == 1], proba[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(proba, kind="stable")
    ranks = np.empty(len(proba), dtype=float)
    ranks[order] = np.arange(1, len(proba) + 1)
    # Average ranks within ties.
    sorted_p = proba[order]
    i = 0
    sorted_ranks = ranks[order]
    while i < len(sorted_p):
        j = i
        while j + 1 < len(sorted_p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        if j > i:
            sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
        i = j + 1
    ranks[order] = sorted_ranks
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def average_precision(proba: np.ndarray, y: np.ndarray) -> float:
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-proba, kind="stable")
    y_sorted = y[order]
    precision_at_k = np.cumsum(y_sorted) / np.arange(1, len(y) + 1)
    return float(np.sum(precision_at_k * y_sorted) / y.sum())


def calibration_report(proba: np.ndarray, y: np.ndarray,
                       n_bins: int = 10) -> dict[str, Any]:
    """All calibration/discrimination metrics for one probability vector."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=float)
    base_rate = float(y.mean()) if len(y) else 0.0
    return {
        "n": int(len(y)),
        "base_rate_helps": base_rate,
        "mean_predicted": float(proba.mean()) if len(proba) else 0.0,
        "ece_10bin": expected_calibration_error(proba, y, n_bins),
        "mce_10bin": maximum_calibration_error(proba, y, n_bins),
        "brier": brier_score(proba, y),
        "brier_base_rate_only": brier_score(np.full_like(proba, base_rate), y),
        "log_loss": log_loss(proba, y),
        "auroc": auroc(proba, y),
        "average_precision": average_precision(proba, y),
        "reliability_bins": reliability_bins(proba, y, n_bins),
    }


# ------------------------------------------------------------------ conformal
def conformal_quantile(residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal quantile of |residual| at miscoverage ``alpha``.

    Uses the finite-sample correction ``ceil((n + 1) * (1 - alpha)) / n``.
    """
    residuals = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    if len(residuals) == 0:
        raise ValueError("no residuals")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rank = math.ceil((len(residuals) + 1) * (1.0 - alpha))
    rank = min(max(rank, 1), len(residuals))
    return float(residuals[rank - 1])


def conformal_coverage(predicted: np.ndarray, actual: np.ndarray,
                       half_width: float) -> dict[str, float]:
    """Empirical coverage and mean interval width on an evaluation split."""
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    inside = np.abs(actual - predicted) <= half_width
    return {"coverage": float(inside.mean()) if len(inside) else 0.0,
            "mean_interval_width": float(2.0 * half_width),
            "half_width": float(half_width), "n": int(len(actual))}
