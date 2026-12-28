import json
import math

import numpy as np
import pytest

from beir_real import (
    ROUTING_FEATURES,
    BM25Index,
    LsaIndex,
    QueryRun,
    blend_fuse,
    bootstrap_mean_ci,
    download_dataset,
    error_analysis,
    evaluate_policy,
    load_beir,
    paired_bootstrap,
    per_query_ndcg,
    policy_ranking,
    query_metrics,
    rrf_fuse,
    tokenize,
    tune_abstain_threshold,
    tune_tau,
)

DOCS = ["d1", "d2", "d3", "d4"]
TEXTS = [
    "heart cardiac artery blood pressure study",
    "heart failure cardiac treatment patients",
    "cancer tumour oncology chemotherapy trial",
    "diabetes insulin glucose blood sugar",
]


@pytest.fixture(scope="module")
def bm25():
    return BM25Index(DOCS, TEXTS)


@pytest.fixture(scope="module")
def lsa():
    return LsaIndex(DOCS, TEXTS, dim=2, min_df=1)


def test_load_beir_roundtrip(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        json.dumps({"_id": "a", "title": "T", "text": "body"}) + "\n")
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "body?"}) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\ta\t1\n")
    data = load_beir(tmp_path)
    assert data.doc_ids == ["a"] and data.doc_texts == ["T body"]
    assert data.queries == {"q1": "body?"}
    assert data.qrels == {"test": {"q1": {"a": 1}}}


def test_bm25_ranks_relevant_first_and_counts_postings(bm25):
    ranked, visited, evidence, seen = bm25.search("cardiac heart")
    assert ranked[0][0] in ("d1", "d2")
    assert visited == 4  # cardiac in 2 docs + heart in 2 docs
    assert evidence > 0.0 and seen == 1.0


def test_bm25_unseen_query_is_empty_with_zero_evidence(bm25):
    ranked, visited, evidence, seen = bm25.search("zzzqqq unseen")
    assert ranked == [] and visited == 0 and evidence == 0.0 and seen == 0.0


def test_lsa_embeddings_normalised_and_searchable(lsa):
    assert lsa.doc_emb.shape == (4, 2)
    norms = np.linalg.norm(lsa.doc_emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    ranked = lsa.search("cancer chemotherapy")
    assert ranked and ranked[0][0] == "d3"
    assert lsa.search("zzzqqq") == []


def test_rrf_fuse_rewards_agreement():
    fused = rrf_fuse([[("a", 9.0), ("b", 8.0)], [("b", 0.9), ("c", 0.8)]])
    assert fused[0][0] == "b"  # present in both rankings


def test_query_metrics_known_values():
    m = query_metrics(["x", "a", "b"], {"a": 1, "b": 1})
    assert m["success@1"] == 0.0
    assert m["recall@10"] == 1.0
    assert m["mrr@10"] == pytest.approx(0.5)
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(4)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx(expected_dcg / expected_idcg)
    perfect = query_metrics(["a", "b"], {"a": 1, "b": 1})
    assert perfect["ndcg@10"] == pytest.approx(1.0)
    assert perfect["success@1"] == 1.0


def _run(qid, margin, bm25_top, fusion_top):
    return QueryRun(qid=qid, bm25=[(bm25_top, 10.0), (fusion_top, 9.0)],
                    dense=[(fusion_top, 0.9), (bm25_top, 0.0)],
                    margin=margin, evidence=0.8, seen_fraction=1.0,
                    postings=10, bm25_ms=1.0, dense_ms=2.0)


def test_adaptive_routing_and_cost_accounting():
    runs = {"q1": _run("q1", margin=0.9, bm25_top="a", fusion_top="b"),
            "q2": _run("q2", margin=0.01, bm25_top="x", fusion_top="b")}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    m = evaluate_policy(runs, qrels, "adaptive", tau=0.1, corpus_size=100)
    assert m["success@1"] == 1.0          # q1 kept BM25, q2 escalated to fusion
    assert m["escalation_rate"] == 0.5
    assert m["mean_cost_units"] == pytest.approx((10 + 110) / 2)
    never = evaluate_policy(runs, qrels, "adaptive", tau=0.0, corpus_size=100)
    assert never["escalation_rate"] == 0.0
    with pytest.raises(ValueError):
        evaluate_policy(runs, qrels, "bogus", corpus_size=100)


def test_tune_tau_prefers_escalation_only_when_it_helps():
    # Fusion fixes the low-margin query, so a positive tau must win at lam=0.
    runs = {"q1": _run("q1", margin=0.9, bm25_top="a", fusion_top="b"),
            "q2": _run("q2", margin=0.01, bm25_top="x", fusion_top="b")}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    tau, grid = tune_tau(runs, qrels, corpus_size=100, lam=0.0)
    assert 0.01 < tau <= 0.9
    assert len(grid) == 11


def test_tune_abstain_threshold_separates():
    t, bal = tune_abstain_threshold([0.8, 0.9, 0.7], [0.1, 0.2, 0.3])
    assert 0.3 < t <= 0.7 and bal == pytest.approx(1.0)


def test_blend_fuse_alpha_extremes():
    bm = [("a", 10.0), ("b", 9.0)]
    dn = [("b", 0.9), ("a", 0.0)]
    assert blend_fuse(bm, dn, alpha=1.0)[0][0] == "a"   # pure BM25 order
    assert blend_fuse(bm, dn, alpha=0.0)[0][0] == "b"   # pure dense order
    assert blend_fuse([], dn, alpha=0.85)[0][0] == "b"  # fallback to dense


def test_stopwords_removed():
    assert tokenize("The heart and the artery") == ["heart", "artery"]


def test_download_dataset_rejects_unknown():
    with pytest.raises(ValueError):
        download_dataset("bogus", __import__("pathlib").Path("/tmp"))


def test_rrf_and_oracle_policies():
    runs = {"q1": _run("q1", margin=0.9, bm25_top="a", fusion_top="b"),
            "q2": _run("q2", margin=0.01, bm25_top="x", fusion_top="b")}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    oracle = evaluate_policy(runs, qrels, "oracle", corpus_size=100)
    assert oracle["ndcg@10"] == pytest.approx(1.0)  # upper bound picks winner
    assert oracle["escalation_rate"] == 0.5
    rrf = evaluate_policy(runs, qrels, "rrf", corpus_size=100)
    assert rrf["mean_cost_units"] == pytest.approx(110.0)
    assert rrf["p95_latency_ms"] >= rrf["p50_latency_ms"] >= 0


def test_routing_feature_ablation_mechanics():
    assert set(ROUTING_FEATURES) == {"margin", "evidence", "seen_fraction",
                                     "neg_query_len", "margin_x_evidence"}
    runs = {"q1": _run("q1", margin=0.9, bm25_top="a", fusion_top="b"),
            "q2": _run("q2", margin=0.01, bm25_top="x", fusion_top="b")}
    runs["q1"].query_len, runs["q2"].query_len = 2, 9
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    # neg_query_len: escalate long queries (feature -9 < tau <= -2)
    m = evaluate_policy(runs, qrels, "adaptive", tau=-5.0, corpus_size=100,
                        route_feature="neg_query_len")
    assert m["success@1"] == 1.0 and m["escalation_rate"] == 0.5
    tau, grid = tune_tau(runs, qrels, corpus_size=100, lam=0.0,
                         route_feature="evidence")
    assert len(grid) == 11


def test_paired_bootstrap_deterministic_and_signed():
    a = np.array([1.0, 0.5, 0.0, 1.0, 0.5])
    b = np.array([0.0, 0.5, 0.0, 0.5, 0.5])
    r1 = paired_bootstrap(a, b, n_boot=2000, seed=0)
    r2 = paired_bootstrap(a, b, n_boot=2000, seed=0)
    assert r1 == r2  # fixed seed reproducibility
    assert r1["mean_diff"] == pytest.approx(0.3)
    assert r1["ci95_low"] <= 0.3 <= r1["ci95_high"]
    same = paired_bootstrap(a, a, n_boot=500, seed=0)
    assert same["mean_diff"] == 0.0 and same["p_value"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        paired_bootstrap(np.array([]), np.array([]))
    ci = bootstrap_mean_ci(a, n_boot=2000, seed=0)
    assert ci["mean"] == pytest.approx(0.6)
    assert ci["ci95_low"] < 0.6 < ci["ci95_high"]


def test_per_query_ndcg_and_error_analysis():
    runs = {"q1": _run("q1", margin=0.9, bm25_top="a", fusion_top="b"),
            "q2": _run("q2", margin=0.01, bm25_top="x", fusion_top="b")}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    assert per_query_ndcg(runs, qrels, "bm25").tolist() == pytest.approx(
        [1.0, 1 / __import__("math").log2(3)])
    assert per_query_ndcg(runs, qrels, "oracle").tolist() == [1.0, 1.0]
    ea = error_analysis(runs, qrels)
    assert ea["bm25_failure_categories"]["success@1"] == 1
    assert ea["bm25_failure_categories"]["relevant_top10_not_top1"] == 1
    assert sum(ea["bm25_failure_categories"].values()) == 2
    assert ea["fusion_vs_bm25_per_query"]["helps"] == 1


def test_policy_ranking_dispatch():
    run = _run("q1", margin=0.5, bm25_top="a", fusion_top="b")
    assert policy_ranking(run, "bm25")[0][0] == "a"
    assert policy_ranking(run, "dense")[0][0] == "b"
    with pytest.raises(ValueError):
        policy_ranking(run, "bogus")
