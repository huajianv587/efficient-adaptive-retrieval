"""Neural-eval mechanics on synthetic QueryRuns (no model, no network)."""

import numpy as np
import pytest

from beir_real import QueryRun
from efficient_adaptive_retrieval.config import ExperimentConfig
from efficient_adaptive_retrieval.neural_eval import (
    cross_validate,
    error_analysis,
    evaluate,
    per_query_ndcg,
    policy_ranking,
    tune_alpha,
    tune_tau,
)


def make_runs(n=40):
    """BM25 always misses the relevant doc; dense always finds it first."""
    runs, qrels = {}, {}
    for i in range(n):
        qid = f"q{i}"
        rel = f"rel{i}"
        runs[qid] = QueryRun(
            qid=qid,
            bm25=[(f"noise{i}", 10.0), (rel, 1.0)],
            dense=[(rel, 0.9), (f"noise{i}", 0.1)],
            margin=(i % 10) / 10.0, evidence=0.5, seen_fraction=1.0,
            postings=100, bm25_ms=1.0, dense_ms=1.0, query_len=4)
        qrels[qid] = {rel: 1}
    return runs, qrels


def test_dense_and_union_beat_bm25_when_dense_is_right():
    runs, qrels = make_runs()
    bm = evaluate(runs, qrels, "bm25", corpus_size=1000)
    dn = evaluate(runs, qrels, "dense", corpus_size=1000)
    un = evaluate(runs, qrels, "union", corpus_size=1000, alpha=0.2)
    assert dn["ndcg@10"] == pytest.approx(1.0)
    assert un["ndcg@10"] == pytest.approx(1.0)
    assert bm["ndcg@10"] < dn["ndcg@10"]
    assert dn["mean_cost_units"] == 1000  # dense-only pays the full scan
    assert un["mean_cost_units"] == 1100  # postings + scan
    assert bm["escalation_rate"] == 0.0 and un["escalation_rate"] == 1.0


def test_adaptive_routing_threshold_semantics():
    runs, qrels = make_runs()
    never = evaluate(runs, qrels, "adaptive", 1000, alpha=0.2, tau=-1.0)
    always = evaluate(runs, qrels, "adaptive", 1000, alpha=0.2, tau=2.0)
    assert never["escalation_rate"] == 0.0
    assert always["escalation_rate"] == 1.0
    assert always["ndcg@10"] > never["ndcg@10"]


def test_oracle_is_upper_bound():
    runs, qrels = make_runs()
    oracle = evaluate(runs, qrels, "oracle", 1000, alpha=0.2)
    for policy in ("bm25", "union", "adaptive"):
        other = evaluate(runs, qrels, policy, 1000, alpha=0.2, tau=0.5)
        assert oracle["ndcg@10"] >= other["ndcg@10"] - 1e-9


def test_unknown_policy_rejected():
    runs, _ = make_runs(2)
    with pytest.raises(ValueError):
        policy_ranking(runs["q0"], "magic", alpha=0.5, tau=0.0)


def test_tune_alpha_prefers_dense_when_dense_is_right():
    runs, qrels = make_runs()
    alpha, grid = tune_alpha(runs, qrels, 1000, "union")
    assert alpha <= 0.2
    assert len(grid) == 21 and grid[0]["alpha"] == 0.0 and grid[-1]["alpha"] == 1.0


def test_tune_tau_lambda_tradeoff():
    runs, qrels = make_runs()
    tau_free, _ = tune_tau(runs, qrels, 1000, alpha=0.2, lam=0.0)
    tau_costly, _ = tune_tau(runs, qrels, 1000, alpha=0.2, lam=10.0)
    esc_free = evaluate(runs, qrels, "adaptive", 1000, alpha=0.2,
                        tau=tau_free)["escalation_rate"]
    esc_costly = evaluate(runs, qrels, "adaptive", 1000, alpha=0.2,
                          tau=tau_costly)["escalation_rate"]
    assert esc_free >= esc_costly
    assert esc_costly == 0.0  # huge penalty: never escalate


def test_cross_validation_structure_and_determinism():
    runs, qrels = make_runs(50)
    cfg = ExperimentConfig(cv_folds=5)
    cv1 = cross_validate(runs, qrels, 1000, cfg)
    cv2 = cross_validate(runs, qrels, 1000, cfg)
    assert cv1["n_folds"] == 5 and len(cv1["folds"]) == 5
    assert sum(f["n_held"] for f in cv1["folds"]) == 50
    for policy in ("bm25", "dense", "union", "adaptive", "oracle"):
        s = cv1["summary_ndcg@10"][policy]
        assert 0.0 <= s["mean"] <= 1.0 and s["n"] == 5
    assert (cv1["summary_ndcg@10"]["union"]["mean"]
            == cv2["summary_ndcg@10"]["union"]["mean"])


def test_error_analysis_categories_sum_to_n():
    runs, qrels = make_runs(30)
    ea = error_analysis(runs, qrels, alpha=0.2)
    assert sum(ea["bm25_failure_categories"].values()) == 30
    assert sum(ea["dense_failure_categories"].values()) == 30
    assert ea["dense_failure_categories"]["success@1"] == 30
    assert ea["union_vs_bm25_per_query"]["helps"] == 30
    assert ea["union_vs_bm25_per_query"]["hurts"] == 0


def test_per_query_ndcg_matches_mean():
    runs, qrels = make_runs()
    values = per_query_ndcg(runs, qrels, "union", alpha=0.2, tau=0.0)
    assert isinstance(values, np.ndarray) and len(values) == len(qrels)
    mean = evaluate(runs, qrels, "union", 1000, alpha=0.2)["ndcg@10"]
    assert float(values.mean()) == pytest.approx(mean)
