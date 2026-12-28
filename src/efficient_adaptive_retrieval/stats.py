"""Statistics helpers: cross-validation folds, effect sizes, multiplicity.

The paired-bootstrap machinery used for the headline comparisons lives in
``beir_real`` (``paired_bootstrap`` / ``bootstrap_mean_ci``); this module adds
the pieces needed for cross-validation and for reporting several comparisons
at once without inflating the false-positive rate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def kfold_indices(
    n: int, n_splits: int = 5, seed: int = 0, shuffle: bool = True
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic K-fold (train_idx, test_idx) pairs covering ``range(n)``.

    Fold sizes differ by at most one. With ``shuffle=True`` the order is a
    seeded permutation, so folds are reproducible across runs and machines.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n < n_splits:
        raise ValueError(f"n={n} is smaller than n_splits={n_splits}")
    order = np.arange(n)
    if shuffle:
        order = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(order, n_splits)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i, test_idx in enumerate(folds):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        out.append((np.sort(train_idx), np.sort(test_idx)))
    return out


def cohens_d_paired(a: Sequence[float] | np.ndarray,
                    b: Sequence[float] | np.ndarray) -> float:
    """Standardised paired effect size: mean(a-b) / sd(a-b).

    Returns 0.0 when the differences have zero variance and zero mean, and
    +/-inf when they have zero variance but a non-zero mean (a perfectly
    consistent difference), rather than dividing by zero silently.
    """
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diffs.size < 2:
        raise ValueError("need at least 2 paired observations")
    sd = float(diffs.std(ddof=1))
    mean = float(diffs.mean())
    if sd == 0.0:
        return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    return mean / sd


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, keyed like the input.

    Controls the family-wise error rate across the reported comparisons and
    is uniformly more powerful than plain Bonferroni.
    """
    if not p_values:
        return {}
    for name, p in p_values.items():
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} outside [0, 1]: {p}")
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        running_max = max(running_max, (m - rank) * p)
        adjusted[name] = min(running_max, 1.0)
    return adjusted


def mean_sd(values: Sequence[float]) -> dict[str, float]:
    """Mean / sample sd / standard error summary used for CV fold scores."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("mean_sd needs at least one value")
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "sd": sd,
        "sem": sd / math.sqrt(arr.size),
        "n": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
