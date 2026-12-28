"""Latency profiling, cross-dataset mechanics, config presets, CLS pooling.

All offline: synthetic QueryRuns and a fake encoder; no model download.
"""

import json

import numpy as np
import pytest

from beir_real import BM25Index, QueryRun
from efficient_adaptive_retrieval.config import (
    BGE_QUERY_PREFIX,
    NeuralConfig,
    bge_small_config,
    minilm_config,
)
from efficient_adaptive_retrieval.cross_dataset import (
    DATASET_SPECS,
    MODEL_SPECS,
    ComboArtefacts,
    calibration_study,
    evaluate_escalation_mask,
    load_cached_embeddings,
    transfer_evaluation,
)
from efficient_adaptive_retrieval.dense import ExactDenseIndex, cls_pool
from efficient_adaptive_retrieval.profiling import (
    index_memory_report,
    machine_info,
    median_of_runs,
    summarise_latencies,
    time_per_item,
    time_repeated,
)


# ------------------------------------------------------------------ profiling
def test_summarise_latencies_percentiles():
    s = summarise_latencies([float(v) for v in range(1, 101)])
    assert s["n"] == 100
    assert s["mean_ms"] == pytest.approx(50.5)
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["min_ms"] == 1.0 and s["max_ms"] == 100.0
    assert s["throughput_qps_at_mean"] == pytest.approx(1000 / 50.5)
    with pytest.raises(ValueError):
        summarise_latencies([])


def test_time_per_item_discards_warmup():
    seen = []
    samples = time_per_item(seen.append, list(range(10)), warmup=3)
    assert seen == list(range(10))  # warm-up items still executed
    assert len(samples) == 7
    assert all(v >= 0 for v in samples)


def test_time_repeated_and_median():
    summary = time_repeated(lambda: sum(range(100)), repeats=3, warmup=1)
    assert summary["n"] == 3 and summary["mean_ms"] >= 0
    assert median_of_runs([1.0, 3.0, 2.0]) == 2.0


def test_machine_info_and_index_memory():
    info = machine_info()
    assert info["python"] and info["cpu_count_logical"] >= 1
    bm25 = BM25Index(["d1", "d2"], ["cats sleep", "dogs bark cats"])
    dense = ExactDenseIndex(["d1", "d2"], np.eye(2, 4, dtype=np.float32))
    report = index_memory_report(bm25, dense)
    assert report["corpus_docs"] == 2
    assert report["dense_dim"] == 4
    assert report["dense_embedding_matrix_bytes"] == 2 * 4 * 4
    assert report["bm25_posting_entries"] == 5  # cats x2, sleep, dogs, bark


# --------------------------------------------------------------------- config
def test_model_presets():
    mini = minilm_config()
    assert mini.pooling == "mean" and mini.query_prefix == ""
    bge = bge_small_config()
    assert bge.model_id == "BAAI/bge-small-en-v1.5"
    assert bge.pooling == "cls"
    assert bge.query_prefix == BGE_QUERY_PREFIX
    assert bge.max_seq_len == 256  # same truncation budget as MiniLM run
    assert bge_small_config(max_seq_len=512).max_seq_len == 512
    with pytest.raises(ValueError):
        NeuralConfig(pooling="max")


def test_cls_pool_takes_first_token():
    emb = np.arange(24, dtype=float).reshape(2, 3, 4)
    assert cls_pool(emb) == pytest.approx(emb[:, 0, :])
    with pytest.raises(ValueError):
        cls_pool(np.zeros((2, 4)))


# --------------------------------------------------------------- cross-dataset
def _make_runs(n=60, seed=0, dense_helps=True):
    """BM25 misses, dense finds the relevant doc; margin varies per query."""
    rng = np.random.default_rng(seed)
    runs, qrels = {}, {}
    for i in range(n):
        qid, rel = f"q{i}", f"rel{i}"
        runs[qid] = QueryRun(
            qid=qid,
            bm25=[(f"noise{i}", 10.0), (rel, 1.0)],
            dense=[(rel, 0.9), (f"noise{i}", 0.1)] if dense_helps
            else [(f"noise{i}", 0.9), (rel, 0.1)],
            margin=float(rng.random()), evidence=0.5, seen_fraction=1.0,
            postings=100, bm25_ms=1.0, dense_ms=1.0, query_len=4)
        qrels[qid] = {rel: 1}
    return runs, qrels


def test_dataset_and_model_specs():
    assert DATASET_SPECS["scifact"]["tuning_split"] == "train"
    assert DATASET_SPECS["nfcorpus"]["tuning_split"] == "dev"
    assert set(MODEL_SPECS) == {"lsa-256", "minilm-l6-v2", "bge-small-en-v1.5"}
    assert MODEL_SPECS["bge-small-en-v1.5"]["licence"] == "MIT"


def test_evaluate_escalation_mask_cost_and_quality():
    runs, qrels = _make_runs(20)
    never = evaluate_escalation_mask(
        runs, qrels, {q: False for q in qrels}, alpha=0.2, corpus_size=1000)
    always = evaluate_escalation_mask(
        runs, qrels, {q: True for q in qrels}, alpha=0.2, corpus_size=1000)
    assert never["escalation_rate"] == 0.0 and never["mean_cost_units"] == 100
    assert always["escalation_rate"] == 1.0 and always["mean_cost_units"] == 1100
    assert always["ndcg@10"] > never["ndcg@10"]


def test_calibration_study_end_to_end_synthetic():
    tune_runs, tune_qrels = _make_runs(80, seed=1)
    test_runs, test_qrels = _make_runs(40, seed=2)
    report, artefacts = calibration_study(
        tune_runs, tune_qrels, test_runs, test_qrels,
        alpha=0.2, corpus_size=1000, lam=0.01, seed=0)
    # Fusion always helps in this synthetic setup.
    assert report["test_base_rate_helps"] == pytest.approx(1.0)
    for key in ("test_raw", "test_platt", "test_isotonic", "oof_tuning_platt"):
        assert 0.0 <= report[key]["ece_10bin"] <= 1.0
    assert set(report["policies_test"]) >= {
        "calibrated_router_platt", "gain_router_lambda"}
    assert report["conformal_gain_intervals"]["level_90%"]["n"] == 40
    assert artefacts.alpha == 0.2
    # Serialisable once the private per-query arrays are stripped by caller.
    stripped = {k: v for k, v in report.items() if not k.startswith("_")}
    json.dumps(stripped)


def test_transfer_evaluation_applies_source_settings():
    tune_runs, tune_qrels = _make_runs(80, seed=3)
    test_runs, test_qrels = _make_runs(40, seed=4)
    _, calibrated = calibration_study(
        tune_runs, tune_qrels, test_runs, test_qrels,
        alpha=0.2, corpus_size=1000, lam=0.01, seed=0)
    source = ComboArtefacts(dataset="scifact", model_key="minilm-l6-v2",
                            alpha=0.2, tau=0.5, calibrated=calibrated,
                            test_runs=test_runs, test_qrels=test_qrels,
                            corpus_size=1000)
    target = ComboArtefacts(dataset="nfcorpus", model_key="minilm-l6-v2",
                            alpha=0.7, tau=0.1, calibrated=calibrated,
                            test_runs=test_runs, test_qrels=test_qrels,
                            corpus_size=1000)
    out = transfer_evaluation(source, target)
    assert out["transferred_alpha"] == 0.2 and out["native_alpha"] == 0.7
    assert out["source_dataset"] == "scifact"
    assert 0.0 <= out["adaptive_margin_transferred"]["ndcg@10"] <= 1.0
    json.dumps(out)


def test_embedding_cache_roundtrip(tmp_path):
    assert load_cached_embeddings(tmp_path, "m", "d", "docs") is None
    np.savez_compressed(tmp_path / "m__d__docs.npz",
                        ids=np.array(["a", "b"]), emb=np.eye(2, dtype=np.float32))
    (tmp_path / "m__d__docs.json").write_text(json.dumps({"dim": 2}))
    ids, emb, meta = load_cached_embeddings(tmp_path, "m", "d", "docs")
    assert ids == ["a", "b"] and emb.shape == (2, 2) and meta["dim"] == 2
