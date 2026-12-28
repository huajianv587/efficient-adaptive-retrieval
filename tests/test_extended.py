"""Study 5 mechanics: reranking, Pareto, ArguAna split, demo, score cache.

All offline: a fake pair scorer stands in for the cross-encoder.
"""

from __future__ import annotations

import numpy as np
import pytest

from beir_real import QueryRun
from efficient_adaptive_retrieval.calibration import (
    IsotonicCalibrator,
    LogisticRouter,
    PlattCalibrator,
    RidgeGainRegressor,
)
from efficient_adaptive_retrieval.config import ExperimentConfig, RerankerConfig
from efficient_adaptive_retrieval.cross_dataset import (
    CalibratedRouterArtefacts,
    ComboArtefacts,
    split_qrels,
)
from efficient_adaptive_retrieval.demo import format_demo, run_demo
from efficient_adaptive_retrieval.extended import (
    ensure_rerank_scores,
    pareto_frontier,
    rerank_study,
)
from efficient_adaptive_retrieval.reranker import rerank_ranking


def test_rerank_ranking_reorders_head_only():
    candidates = [("a", 3.0), ("b", 2.0), ("c", 1.0), ("d", 0.5)]
    out = rerank_ranking(candidates, {"a": -1.0, "b": 5.0, "c": 0.0}, depth=3)
    assert [d for d, _ in out] == ["b", "c", "a", "d"]
    assert out[-1] == ("d", 0.5)  # tail untouched


def test_rerank_ranking_depth_zero_and_errors():
    candidates = [("a", 1.0), ("b", 0.5)]
    assert rerank_ranking(candidates, {}, depth=0) == candidates
    with pytest.raises(ValueError):
        rerank_ranking(candidates, {"a": 1.0}, depth=2)
    with pytest.raises(ValueError):
        rerank_ranking(candidates, {}, depth=-1)


def test_pareto_frontier_dominance():
    points = [
        {"policy": "cheap-weak", "cost": 100.0, "ndcg@10": 0.50},
        {"policy": "dominated", "cost": 200.0, "ndcg@10": 0.50},
        {"policy": "mid", "cost": 200.0, "ndcg@10": 0.60},
        {"policy": "also-dominated", "cost": 300.0, "ndcg@10": 0.55},
        {"policy": "best", "cost": 400.0, "ndcg@10": 0.70},
    ]
    frontier = pareto_frontier(points)
    assert [p["policy"] for p in frontier] == ["cheap-weak", "mid", "best"]


def test_pareto_frontier_keeps_exact_duplicates():
    points = [{"policy": "x", "cost": 1.0, "ndcg@10": 0.5},
              {"policy": "y", "cost": 1.0, "ndcg@10": 0.5}]
    assert len(pareto_frontier(points)) == 2


class _FakeData:
    def __init__(self, n=10):
        self.qrels = {"test": {f"q{i}": {"d0": 1} for i in range(n)}}


def test_arguana_split_disjoint_deterministic_complete():
    data = _FakeData(1406)
    tune, held = split_qrels("arguana", data, seed=0)
    assert len(tune) == 703 and len(held) == 703
    assert not set(tune) & set(held)
    assert set(tune) | set(held) == set(data.qrels["test"])
    tune2, held2 = split_qrels("arguana", data, seed=0)
    assert set(tune) == set(tune2) and set(held) == set(held2)


def test_official_splits_unchanged():
    class Data:
        qrels = {"train": {"a": {}}, "test": {"b": {}}, "dev": {"c": {}}}
    assert split_qrels("scifact", Data()) == ({"a": {}}, {"b": {}})
    assert split_qrels("nfcorpus", Data()) == ({"c": {}}, {"b": {}})


class FakeScorer:
    """Scores pairs by shared-word count; counts calls for cache tests."""

    def __init__(self):
        self.calls = 0
        self.pairs_scored = 0

    def score_pairs(self, pairs):
        self.calls += 1
        self.pairs_scored += len(pairs)
        return np.array([
            len(set(q.lower().split()) & set(d.lower().split()))
            for q, d in pairs], dtype=float)

    def score_query_candidates(self, query, doc_texts):
        return self.score_pairs([(query, t) for t in doc_texts]), 0.001


def test_score_cache_reuses_and_merges(tmp_path):
    scorer = FakeScorer()
    queries = {"q1": "alpha beta"}
    docs = {"d1": "alpha", "d2": "beta gamma", "d3": "delta"}
    scores, meta = ensure_rerank_scores(
        tmp_path, "toy", "test", {"q1": ["d1", "d2"]}, queries, docs, scorer)
    assert scores["q1"] == {"d1": 1.0, "d2": 1.0}
    assert meta["pairs_scored_this_run"] == 2
    scores, meta = ensure_rerank_scores(
        tmp_path, "toy", "test", {"q1": ["d1", "d2", "d3"]},
        queries, docs, scorer)
    assert meta["pairs_scored_this_run"] == 1  # only the missing pair
    assert meta["pairs_from_cache"] == 2
    assert scores["q1"]["d3"] == 0.0


def _toy_artefact(n_tune=30, n_test=20, n_docs=60):
    rng = np.random.default_rng(0)
    doc_ids = [f"d{i}" for i in range(n_docs)]
    doc_texts = {d: f"topic{i % 5} shared words document {i}"
                 for i, d in enumerate(doc_ids)}

    def make(split, n):
        runs, qrels, queries = {}, {}, {}
        for j in range(n):
            qid = f"{split}{j}"
            rel_doc = doc_ids[j % n_docs]
            order = list(rng.permutation(doc_ids))
            bm25 = [(d, float(n_docs - i)) for i, d in enumerate(order[:50])]
            dense = [(d, float(1.0 - i / 100)) for i, d in
                     enumerate(reversed(order[:50]))]
            margin = float(rng.uniform(0, 0.4))
            runs[qid] = QueryRun(qid, bm25, dense, margin, 0.5, 1.0,
                                 100, 1.0, 1.0, query_len=3)
            qrels[qid] = {rel_doc: 1}
            queries[qid] = f"topic{j % 5} shared"
        return runs, qrels, queries

    tune_runs, tune_qrels, tune_q = make("tune", n_tune)
    test_runs, test_qrels, test_q = make("test", n_test)
    calibrated = CalibratedRouterArtefacts(
        router=LogisticRouter(), platt=PlattCalibrator(),
        isotonic=IsotonicCalibrator(), prob_threshold=0.5,
        gain_regressor=RidgeGainRegressor(), alpha=0.5)
    return ComboArtefacts(
        dataset="toy", model_key="bge-small-en-v1.5", alpha=0.5, tau=0.1,
        calibrated=calibrated, test_runs=test_runs, test_qrels=test_qrels,
        corpus_size=n_docs, tune_runs=tune_runs, tune_qrels=tune_qrels,
        queries={**tune_q, **test_q}, doc_text_by_id=doc_texts)


def test_rerank_study_with_fake_scorer(tmp_path):
    artefact = _toy_artefact()
    config = ExperimentConfig(n_bootstrap=200)
    study = rerank_study(artefact, config, FakeScorer(), tmp_path,
                         latency_queries=3)
    assert study["tuned_depth"] in (5, 10, 20)
    policies = study["test_heldout"]
    assert set(policies) == {"union_no_rerank", "rerank_always",
                             "rerank_adaptive_margin", "rerank_oracle"}
    assert policies["rerank_oracle"]["ndcg@10"] >= \
        policies["union_no_rerank"]["ndcg@10"] - 1e-9
    assert policies["rerank_always"]["mean_pairs_per_query"] == \
        study["tuned_depth"]
    err = study["error_analysis_test"]
    assert err["wins"] + err["losses"] + err["ties"] == 20
    assert len(study["depth_ablation_test"]) == 4
    assert len(study["candidate_source_ablation_test"]) == 3
    # Second run hits the score cache for every requested pair.
    study2 = rerank_study(artefact, config, FakeScorer(), tmp_path,
                          latency_queries=3)
    assert study2["score_cache"]["test"]["pairs_scored_this_run"] == 0
    assert study2["test_heldout"]["rerank_always"]["ndcg@10"] == \
        policies["rerank_always"]["ndcg@10"]


def test_reranker_config_validation():
    with pytest.raises(ValueError):
        RerankerConfig(batch_size=0)
    with pytest.raises(ValueError):
        RerankerConfig(max_seq_len=8)


def test_demo_routing_and_cost():
    confident = run_demo("how does hybrid search fuse lexical and dense "
                         "rankings", tau=0.15)
    assert not confident.escalated
    assert confident.cost_units == confident.postings_visited
    assert confident.final_ranking[0][0] == "d03"
    forced = run_demo("vitamin d dosage deficiency", tau=0.99)
    assert forced.escalated
    assert forced.dense_docs_scored == 16
    assert forced.cost_units == forced.always_fuse_cost_units
    assert forced.final_ranking[0][0] == "d06"
    text = format_demo(forced)
    assert "ESCALATE" in text and "Cost:" in text
