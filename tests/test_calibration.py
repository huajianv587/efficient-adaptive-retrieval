"""Calibration/uncertainty primitives (deterministic, no network)."""

import numpy as np
import pytest

from beir_real import QueryRun
from efficient_adaptive_retrieval.calibration import (
    FEATURE_NAMES,
    IsotonicCalibrator,
    LogisticRouter,
    PlattCalibrator,
    RidgeGainRegressor,
    auroc,
    average_precision,
    brier_score,
    calibration_report,
    conformal_coverage,
    conformal_quantile,
    expected_calibration_error,
    feature_matrix,
    log_loss,
    maximum_calibration_error,
    reliability_bins,
    routing_features,
)


def _separable(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, len(FEATURE_NAMES)))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(float)
    return x, y


def test_routing_features_shape_and_values():
    run = QueryRun(qid="q", bm25=[("a", 9.0), ("b", 3.0)], dense=[],
                   margin=0.667, evidence=0.4, seen_fraction=0.75,
                   postings=99, bm25_ms=1.0, dense_ms=1.0, query_len=3)
    feats = routing_features(run)
    assert feats.shape == (len(FEATURE_NAMES),)
    assert feats[0] == pytest.approx(0.667)
    assert feats[3] == pytest.approx(np.log1p(3))
    assert feats[4] == pytest.approx(np.log1p(9.0))
    empty = QueryRun(qid="q2", bm25=[], dense=[], margin=0.0, evidence=0.0,
                     seen_fraction=0.0, postings=0, bm25_ms=0.0, dense_ms=0.0)
    assert routing_features(empty)[4] == 0.0
    matrix = feature_matrix({"q": run}, ["q", "q"])
    assert matrix.shape == (2, len(FEATURE_NAMES))
    assert feature_matrix({}, []).shape == (0, len(FEATURE_NAMES))


def test_logistic_router_learns_and_is_deterministic():
    x, y = _separable()
    r1 = LogisticRouter().fit(x, y)
    r2 = LogisticRouter().fit(x, y)
    p1, p2 = r1.predict_proba(x), r2.predict_proba(x)
    assert np.allclose(p1, p2)
    assert auroc(p1, y) > 0.9
    assert r1.coef_[0] > 0  # positive weight on the true signal feature
    assert np.all((p1 > 0) & (p1 < 1))
    assert r1.to_dict()["feature_names"] == list(FEATURE_NAMES)


def test_logistic_router_validation():
    with pytest.raises(ValueError):
        LogisticRouter().fit(np.zeros((3, 2)), np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        LogisticRouter().fit(np.zeros((0, 2)), np.zeros(0))
    with pytest.raises(ValueError):
        LogisticRouter().predict_proba(np.zeros((1, 2)))


def test_ridge_gain_regressor_recovers_signal():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((300, len(FEATURE_NAMES)))
    gain = 0.1 * x[:, 0] - 0.05 * x[:, 2] + 0.01
    reg = RidgeGainRegressor(l2=0.1).fit(x, gain)
    pred = reg.predict(x)
    assert np.corrcoef(pred, gain)[0, 1] > 0.99
    assert reg.intercept_ == pytest.approx(gain.mean(), abs=1e-9)
    with pytest.raises(ValueError):
        RidgeGainRegressor().predict(x)


def test_platt_calibrator_improves_miscalibrated_probs():
    rng = np.random.default_rng(2)
    y = (rng.random(2000) < 0.3).astype(float)
    overconfident = np.where(y == 1, 0.95, 0.85) + rng.normal(0, 0.01, 2000)
    overconfident = np.clip(overconfident, 0.01, 0.99)
    cal = PlattCalibrator().fit(overconfident, y)
    fixed = cal.transform(overconfident)
    assert brier_score(fixed, y) < brier_score(overconfident, y)
    assert log_loss(fixed, y) < log_loss(overconfident, y)
    assert cal.to_dict()["a"] != 1.0 or cal.to_dict()["b"] != 0.0


def test_isotonic_calibrator_is_monotone_step():
    rng = np.random.default_rng(3)
    proba = rng.random(500)
    y = (rng.random(500) < proba).astype(float)
    iso = IsotonicCalibrator().fit(proba, y)
    grid = np.linspace(0, 1, 101)
    out = iso.transform(grid)
    assert np.all(np.diff(out) >= -1e-12)
    assert np.all((out >= 0) & (out <= 1))
    assert iso.to_dict()["n_blocks"] >= 1
    with pytest.raises(ValueError):
        IsotonicCalibrator().transform(grid)
    with pytest.raises(ValueError):
        IsotonicCalibrator().fit(np.array([]), np.array([]))


def test_calibration_metrics_known_values():
    proba = np.array([0.9, 0.9, 0.1, 0.1])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(proba, y) == pytest.approx(0.1)
    assert maximum_calibration_error(proba, y) == pytest.approx(0.1)
    assert brier_score(proba, y) == pytest.approx(0.01)
    assert auroc(proba, y) == pytest.approx(1.0)
    assert average_precision(proba, y) == pytest.approx(1.0)
    bins = reliability_bins(proba, y, n_bins=10)
    assert sum(b["count"] for b in bins) == 4
    assert bins[9]["observed_rate"] == 1.0
    assert bins[5]["count"] == 0 and bins[5]["mean_predicted"] is None


def test_auroc_ties_and_single_class():
    assert auroc(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == pytest.approx(0.5)
    assert np.isnan(auroc(np.array([0.5, 0.6]), np.array([1.0, 1.0])))
    assert np.isnan(average_precision(np.array([0.5]), np.array([0.0])))


def test_calibration_report_structure():
    x, y = _separable()
    proba = LogisticRouter().fit(x, y).predict_proba(x)
    report = calibration_report(proba, y)
    for key in ("ece_10bin", "mce_10bin", "brier", "log_loss", "auroc",
                "average_precision", "reliability_bins", "base_rate_helps"):
        assert key in report
    assert 0.0 <= report["ece_10bin"] <= 1.0
    assert report["n"] == len(y)


def test_conformal_quantile_and_coverage():
    residuals = np.arange(1, 101, dtype=float)  # |residual| = 1..100
    q90 = conformal_quantile(residuals, alpha=0.1)
    assert q90 == pytest.approx(91.0)  # ceil(101*0.9)=91st smallest
    cov = conformal_coverage(np.zeros(4), np.array([0.0, 5.0, 50.0, 200.0]), q90)
    assert cov["coverage"] == pytest.approx(0.75)
    assert cov["mean_interval_width"] == pytest.approx(182.0)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]))
    with pytest.raises(ValueError):
        conformal_quantile(residuals, alpha=1.5)
