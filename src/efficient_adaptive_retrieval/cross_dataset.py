"""Cross-dataset generalisation, stronger dense model, calibrated routing.

Study 4 (added in 1.1.0). The earlier studies tuned and tested on BEIR
SciFact only. This module asks whether the conclusions travel:

* **Second dataset.** BEIR NFCorpus (3,633 documents; nutrition/medical),
  tuned on its *dev* qrels (324 queries, the BEIR tuning split for this
  dataset) and evaluated once on its *test* qrels (323 queries) -- the same
  tune-then-freeze protocol as SciFact (train 809 -> test 300).
* **Stronger dense model.** ``BAAI/bge-small-en-v1.5`` (MIT, 384-dim, CLS
  pooling, query instruction prefix) alongside ``all-MiniLM-L6-v2`` and the
  TF-IDF/LSA-256 stage, on both datasets, with union-candidate blend fusion
  throughout so stages are directly comparable.
* **Transfer.** Hyperparameters (blend weight ``alpha``, routing threshold
  ``tau``) and the calibrated router fitted on one dataset's tuning split
  are applied unchanged to the other dataset's test split. The gap to
  natively tuned settings is the generalisation cost, reported as measured.
* **Calibration / uncertainty.** A logistic router predicts
  ``P(fusion helps)`` from pre-dense features; Platt/isotonic calibrators
  are fitted on out-of-fold tuning predictions; ECE/Brier/AUROC and
  reliability bins are reported on the held-out split. A ridge gain
  regressor plus split-conformal intervals quantify uncertainty in the
  predicted nDCG gain. See :mod:`.calibration`.
* **Latency profiling.** Single-query (batch=1) per-stage and end-to-end
  latencies for the neural stages, with machine context. See
  :mod:`.profiling`. Batch-amortised encoding throughput is reported
  separately and never mixed into single-query numbers.

Embeddings are cached under ``data/embedding-cache/`` (git-ignored, like
all data/model weights) so reruns do not re-encode the corpora; cache
metadata records model revision, pooling, prefix and encoding time.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from beir_real import (
    BM25Index,
    LsaIndex,
    QueryRun,
    download_dataset,
    load_beir,
    paired_bootstrap,
    query_metrics,
    tokenize,
)
from efficient_adaptive_retrieval.calibration import (
    IsotonicCalibrator,
    LogisticRouter,
    PlattCalibrator,
    RidgeGainRegressor,
    calibration_report,
    conformal_coverage,
    conformal_quantile,
    feature_matrix,
)
from efficient_adaptive_retrieval.config import (
    ExperimentConfig,
    NeuralConfig,
    bge_small_config,
    minilm_config,
)
from efficient_adaptive_retrieval.dense import (
    ExactDenseIndex,
    make_encoder,
    union_blend_fuse,
)
from efficient_adaptive_retrieval.logging_utils import get_logger
from efficient_adaptive_retrieval.neural_eval import (
    error_analysis,
    evaluate,
    per_query_ndcg,
    tune_alpha,
    tune_tau,
)
from efficient_adaptive_retrieval.profiling import (
    index_memory_report,
    machine_info,
    summarise_latencies,
    time_per_item,
)
from efficient_adaptive_retrieval.stats import (
    cohens_d_paired,
    holm_bonferroni,
    kfold_indices,
)

logger = get_logger("cross_dataset")

DATASET_SPECS: dict[str, dict[str, str]] = {
    "scifact": {"label": "BEIR SciFact", "tuning_split": "train",
                "test_split": "test"},
    "nfcorpus": {"label": "BEIR NFCorpus", "tuning_split": "dev",
                 "test_split": "test"},
    # ArguAna (1.2.0) ships only a test qrels file (1,406 queries), so the
    # tuning/test split is a deterministic seeded half/half split of those
    # queries -- disclosed everywhere the numbers are reported, and NOT the
    # official BEIR test set. See split_qrels().
    "arguana": {"label": "BEIR ArguAna", "tuning_split": "test-half-tune",
                "test_split": "test-half-heldout"},
}


def split_qrels(dataset: str, data: Any, seed: int = 0,
                ) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """(tuning qrels, held-out qrels) for one dataset.

    SciFact/NFCorpus use their official BEIR tuning/test qrels. ArguAna
    has no official tuning split, so its 1,406 test queries are split
    deterministically (seeded shuffle of sorted qids) into disjoint
    tuning/held-out halves; hyperparameters never see the held-out half.
    """
    spec = DATASET_SPECS[dataset]
    if dataset != "arguana":
        return data.qrels[spec["tuning_split"]], data.qrels[spec["test_split"]]
    qids = sorted(data.qrels["test"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(qids))
    half = len(qids) // 2
    tune = {qids[i]: data.qrels["test"][qids[i]] for i in order[:half]}
    held = {qids[i]: data.qrels["test"][qids[i]] for i in order[half:]}
    return tune, held

# model key -> (label, licence, config factory or None for the LSA stage)
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "lsa-256": {"label": "TF-IDF/LSA-256", "licence": "n/a (implemented here)",
                "neural_config": None},
    "minilm-l6-v2": {"label": "all-MiniLM-L6-v2", "licence": "Apache-2.0",
                     "neural_config": minilm_config},
    "bge-small-en-v1.5": {"label": "bge-small-en-v1.5", "licence": "MIT",
                          "neural_config": bge_small_config},
}


# ------------------------------------------------------------ embedding cache
def _cache_paths(cache_dir: Path, model_key: str, dataset: str,
                 kind: str) -> tuple[Path, Path]:
    stem = f"{model_key}__{dataset}__{kind}"
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def load_cached_embeddings(cache_dir: Path, model_key: str, dataset: str,
                           kind: str) -> tuple[list[str], np.ndarray, dict] | None:
    """Return (ids, embeddings, metadata) from the cache, or None if absent."""
    npz_path, meta_path = _cache_paths(cache_dir, model_key, dataset, kind)
    if not npz_path.exists() or not meta_path.exists():
        return None
    with np.load(npz_path) as payload:
        ids = [str(v) for v in payload["ids"]]
        emb = np.asarray(payload["emb"], dtype=np.float32)
    return ids, emb, json.loads(meta_path.read_text(encoding="utf-8"))


def ensure_embeddings(cache_dir: Path, model_key: str, dataset: str, kind: str,
                      ids: list[str], texts: list[str],
                      neural_config: NeuralConfig,
                      is_query: bool) -> tuple[list[str], np.ndarray, dict]:
    """Load embeddings from cache, encoding and caching them if absent.

    The cache is keyed by model/dataset/kind and validated against the
    requested id list; a mismatch re-encodes rather than silently reusing
    embeddings for different texts.
    """
    cached = load_cached_embeddings(cache_dir, model_key, dataset, kind)
    if cached is not None and cached[0] == ids:
        logger.info("embedding cache hit: %s/%s/%s (%d rows)",
                    model_key, dataset, kind, len(ids))
        return cached
    encoder = make_encoder(neural_config)
    t0 = time.perf_counter()
    emb = (encoder.encode_queries(texts) if is_query
           else encoder.encode_documents(texts))
    elapsed = time.perf_counter() - t0
    meta = {
        "model_id": neural_config.model_id,
        "revision": neural_config.revision,
        "pooling": neural_config.pooling,
        "query_prefix": neural_config.query_prefix,
        "max_seq_len": neural_config.max_seq_len,
        "backend": neural_config.backend,
        "batch_size": neural_config.batch_size,
        "model_file_sha256": getattr(encoder, "model_sha256", ""),
        "n": len(ids), "dim": int(emb.shape[1]),
        "encode_seconds": elapsed,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = _cache_paths(cache_dir, model_key, dataset, kind)
    np.savez_compressed(npz_path, ids=np.array(ids), emb=emb)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("encoded+cached %s/%s/%s: %d rows in %.1f s",
                model_key, dataset, kind, len(ids), elapsed)
    return ids, emb, meta


# ------------------------------------------------------------------- run sets
def build_runs_from_embeddings(
        bm25: BM25Index, dense_index: ExactDenseIndex,
        query_embeddings: dict[str, np.ndarray], queries: dict[str, str],
        top_k: int = 100) -> dict[str, QueryRun]:
    """QueryRuns with dense rankings from precomputed query embeddings."""
    qids = list(queries)
    emb = np.vstack([query_embeddings[q] for q in qids])
    t0 = time.perf_counter()
    dense_rankings = dense_index.search_batch(emb, top_k=top_k)
    scan_ms_per_query = 1000 * (time.perf_counter() - t0) / max(len(qids), 1)
    runs: dict[str, QueryRun] = {}
    for qid, dense_ranked in zip(qids, dense_rankings, strict=True):
        t0 = time.perf_counter()
        bm, visited, evidence, seen = bm25.search(queries[qid], top_k=top_k)
        bm25_ms = (time.perf_counter() - t0) * 1000
        margin = ((bm[0][1] - bm[1][1]) / bm[0][1]
                  if len(bm) >= 2 and bm[0][1] > 0 else 0.0)
        runs[qid] = QueryRun(qid, bm, dense_ranked, margin, evidence, seen,
                             visited, bm25_ms, scan_ms_per_query,
                             query_len=len(set(tokenize(queries[qid]))))
    return runs


def evaluate_escalation_mask(runs: dict[str, QueryRun],
                             qrels: dict[str, dict[str, int]],
                             escalate: dict[str, bool], alpha: float,
                             corpus_size: int) -> dict[str, Any]:
    """Policy metrics for an arbitrary per-query escalate/don't decision."""
    per_query, costs = [], []
    n_esc = 0
    for qid, rels in qrels.items():
        run = runs[qid]
        if escalate[qid]:
            n_esc += 1
            ranked = union_blend_fuse(run.bm25, run.dense, alpha=alpha)
            costs.append(run.postings + corpus_size)
        else:
            ranked = run.bm25
            costs.append(run.postings)
        per_query.append(query_metrics([d for d, _ in ranked], rels))
    out = {k: float(np.mean([m[k] for m in per_query])) for k in per_query[0]}
    out.update({"n_queries": len(per_query),
                "mean_cost_units": float(np.mean(costs)),
                "escalation_rate": n_esc / len(per_query) if per_query else 0.0})
    return out


def _per_query_ndcg_mask(runs: dict[str, QueryRun],
                         qrels: dict[str, dict[str, int]],
                         escalate: dict[str, bool], alpha: float) -> np.ndarray:
    values = []
    for qid, rels in qrels.items():
        run = runs[qid]
        ranked = (union_blend_fuse(run.bm25, run.dense, alpha=alpha)
                  if escalate[qid] else run.bm25)
        values.append(query_metrics([d for d, _ in ranked], rels)["ndcg@10"])
    return np.array(values)


def _gains(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
           alpha: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(qids, bm25 nDCG@10, union-fusion nDCG@10) in qrels order."""
    qids = list(qrels)
    bm = per_query_ndcg(runs, qrels, "bm25", alpha, 0.0)
    fu = per_query_ndcg(runs, qrels, "union", alpha, 0.0)
    return qids, bm, fu


# ------------------------------------------------------------- calibration
@dataclass
class CalibratedRouterArtefacts:
    """Fitted objects kept for transfer evaluation (not serialised)."""

    router: LogisticRouter
    platt: PlattCalibrator
    isotonic: IsotonicCalibrator
    prob_threshold: float
    gain_regressor: RidgeGainRegressor
    alpha: float


def calibration_study(tune_runs: dict[str, QueryRun],
                      tune_qrels: dict[str, dict[str, int]],
                      test_runs: dict[str, QueryRun],
                      test_qrels: dict[str, dict[str, int]],
                      alpha: float, corpus_size: int, lam: float,
                      seed: int = 0, cv_folds: int = 5,
                      ) -> tuple[dict[str, Any], CalibratedRouterArtefacts]:
    """Fit calibrated routers on the tuning split; evaluate on held-out.

    Protocol: 5-fold out-of-fold (OOF) predictions inside the tuning split
    fit the Platt/isotonic calibrators, the probability threshold (by the
    same utility as ``tau`` tuning) and the conformal residual quantile.
    Final router/regressor are then refit on the full tuning split and the
    frozen pipeline is evaluated once on the held-out split.
    """
    tune_qids, tune_bm, tune_fu = _gains(tune_runs, tune_qrels, alpha)
    tune_gain = tune_fu - tune_bm
    tune_helps = (tune_gain > 1e-9).astype(float)
    x_tune = feature_matrix(tune_runs, tune_qids)

    oof_proba = np.zeros(len(tune_qids))
    oof_gain = np.zeros(len(tune_qids))
    for train_idx, held_idx in kfold_indices(len(tune_qids), cv_folds, seed=seed):
        router = LogisticRouter().fit(x_tune[train_idx], tune_helps[train_idx])
        oof_proba[held_idx] = router.predict_proba(x_tune[held_idx])
        regressor = RidgeGainRegressor().fit(x_tune[train_idx], tune_gain[train_idx])
        oof_gain[held_idx] = regressor.predict(x_tune[held_idx])

    platt = PlattCalibrator().fit(oof_proba, tune_helps)
    isotonic = IsotonicCalibrator().fit(oof_proba, tune_helps)
    oof_cal = platt.transform(oof_proba)

    # Probability threshold by tuning-split utility, on OOF calibrated probs.
    best_threshold, best_utility = 1.1, -np.inf  # 1.1 = never escalate
    for threshold in np.concatenate([[1.1], np.quantile(oof_cal, np.linspace(0, 0.95, 40))]):
        escalate = {q: bool(p >= threshold)
                    for q, p in zip(tune_qids, oof_cal, strict=True)}
        m = evaluate_escalation_mask(tune_runs, tune_qrels, escalate, alpha, corpus_size)
        utility = m["ndcg@10"] - lam * m["escalation_rate"]
        if utility > best_utility:
            best_utility, best_threshold = utility, float(threshold)

    router = LogisticRouter().fit(x_tune, tune_helps)
    regressor = RidgeGainRegressor().fit(x_tune, tune_gain)

    test_qids, test_bm, test_fu = _gains(test_runs, test_qrels, alpha)
    test_gain = test_fu - test_bm
    test_helps = (test_gain > 1e-9).astype(float)
    x_test = feature_matrix(test_runs, test_qids)
    raw_proba = router.predict_proba(x_test)
    cal_proba = platt.transform(raw_proba)
    iso_proba = isotonic.transform(raw_proba)
    pred_gain = regressor.predict(x_test)

    def mask_from(values: np.ndarray, threshold: float) -> dict[str, bool]:
        return {q: bool(v >= threshold)
                for q, v in zip(test_qids, values, strict=True)}

    policies = {
        "calibrated_router_platt": evaluate_escalation_mask(
            test_runs, test_qrels, mask_from(cal_proba, best_threshold),
            alpha, corpus_size),
        "calibrated_router_isotonic": evaluate_escalation_mask(
            test_runs, test_qrels, mask_from(iso_proba, best_threshold),
            alpha, corpus_size),
        # Expected-utility routing: escalate iff predicted gain > lambda.
        "gain_router_lambda": evaluate_escalation_mask(
            test_runs, test_qrels, mask_from(pred_gain, lam), alpha, corpus_size),
        "gain_router_positive": evaluate_escalation_mask(
            test_runs, test_qrels, mask_from(pred_gain, 0.0), alpha, corpus_size),
    }
    conformal = {}
    for miscoverage in (0.1, 0.2):
        half = conformal_quantile(tune_gain - oof_gain, alpha=miscoverage)
        conformal[f"level_{1 - miscoverage:.0%}"] = conformal_coverage(
            pred_gain, test_gain, half)
    report: dict[str, Any] = {
        "target": "P(union-fusion nDCG@10 > BM25 nDCG@10) from pre-dense features",
        "tuning_base_rate_helps": float(tune_helps.mean()),
        "tuning_mean_gain": float(tune_gain.mean()),
        "test_base_rate_helps": float(test_helps.mean()),
        "test_mean_gain": float(test_gain.mean()),
        "oof_tuning_raw": calibration_report(oof_proba, tune_helps),
        "oof_tuning_platt": calibration_report(oof_cal, tune_helps),
        "oof_tuning_isotonic": calibration_report(
            isotonic.transform(oof_proba), tune_helps),
        "test_raw": calibration_report(raw_proba, test_helps),
        "test_platt": calibration_report(cal_proba, test_helps),
        "test_isotonic": calibration_report(iso_proba, test_helps),
        "prob_threshold_tuned_on_oof": best_threshold,
        "lambda": lam,
        "router": router.to_dict(),
        "platt": platt.to_dict(),
        "isotonic_n_blocks": isotonic.to_dict()["n_blocks"],
        "gain_regressor": regressor.to_dict(),
        "gain_prediction_test": {
            "mae": float(np.mean(np.abs(pred_gain - test_gain))),
            "rmse": float(np.sqrt(np.mean((pred_gain - test_gain) ** 2))),
            "correlation": float(np.corrcoef(pred_gain, test_gain)[0, 1])
            if np.std(pred_gain) > 0 and np.std(test_gain) > 0 else None,
            "mean_predicted_gain": float(pred_gain.mean()),
        },
        "conformal_gain_intervals": conformal,
        "policies_test": policies,
        "_per_query": {  # stripped before serialisation; used for bootstrap
            "calibrated_router_platt": _per_query_ndcg_mask(
                test_runs, test_qrels, mask_from(cal_proba, best_threshold), alpha),
            "gain_router_lambda": _per_query_ndcg_mask(
                test_runs, test_qrels, mask_from(pred_gain, lam), alpha),
        },
    }
    artefacts = CalibratedRouterArtefacts(
        router=router, platt=platt, isotonic=isotonic,
        prob_threshold=best_threshold, gain_regressor=regressor, alpha=alpha)
    return report, artefacts


# --------------------------------------------------------------- latency
def profile_neural_combo(bm25: BM25Index, dense_index: ExactDenseIndex,
                         neural_config: NeuralConfig,
                         queries: dict[str, str], alpha: float, tau: float,
                         top_k: int = 100) -> dict[str, Any]:
    """Single-query (batch=1) latency profile on the given query set.

    Each stage is timed per query after warm-up; end-to-end policies run
    the real sequential path (BM25 -> margin check -> optional encode +
    scan + fusion), so adaptive latency reflects its escalation rate.
    """
    encoder = make_encoder(neural_config)
    qids = list(queries)
    texts = [queries[q] for q in qids]
    warmup = min(3, max(len(qids) - 1, 0))

    bm25_samples = time_per_item(lambda t: bm25.search(t, top_k=top_k), texts, warmup)
    encode_samples = time_per_item(
        lambda t: encoder.encode_queries([t]), texts, warmup)
    query_emb = encoder.encode_queries(texts)
    scan_samples = time_per_item(
        lambda v: dense_index.search_vector(v, top_k=top_k),
        list(query_emb), warmup)

    def fusion_once(pair: tuple[list, list]) -> list:
        return union_blend_fuse(pair[0], pair[1], alpha=alpha)

    pairs = []
    for qid, vec in zip(qids, query_emb, strict=True):
        bm, *_ = bm25.search(queries[qid], top_k=top_k)
        pairs.append((bm, dense_index.search_vector(vec, top_k=top_k)))
    fusion_samples = time_per_item(fusion_once, pairs, warmup)

    def end_to_end(text: str, adaptive: bool) -> list:
        bm, *_ = bm25.search(text, top_k=top_k)
        margin = ((bm[0][1] - bm[1][1]) / bm[0][1]
                  if len(bm) >= 2 and bm[0][1] > 0 else 0.0)
        if adaptive and margin >= tau:
            return bm
        vec = encoder.encode_queries([text])[0]
        dense = dense_index.search_vector(vec, top_k=top_k)
        return union_blend_fuse(bm, dense, alpha=alpha)

    always_samples = time_per_item(lambda t: end_to_end(t, False), texts, warmup)
    adaptive_samples = time_per_item(lambda t: end_to_end(t, True), texts, warmup)

    t0 = time.perf_counter()
    encoder.encode_queries(texts)
    batch_s = time.perf_counter() - t0
    return {
        "n_queries_profiled": len(qids) - warmup,
        "warmup_queries_discarded": warmup,
        "batch_size_single_query": 1,
        "bm25_search": summarise_latencies(bm25_samples),
        "query_encode_single": summarise_latencies(encode_samples),
        "dense_scan_exact": summarise_latencies(scan_samples),
        "fusion_union_blend": summarise_latencies(fusion_samples),
        "end_to_end_always_fuse": summarise_latencies(always_samples),
        "end_to_end_adaptive": summarise_latencies(adaptive_samples),
        "query_encode_batch_amortised_ms_per_query": 1000 * batch_s / len(texts),
        "query_encode_batch_size": neural_config.batch_size,
        "alpha": alpha, "tau": tau,
    }


# ------------------------------------------------------------------- combos
@dataclass
class ComboArtefacts:
    dataset: str
    model_key: str
    alpha: float
    tau: float
    calibrated: CalibratedRouterArtefacts
    test_runs: dict[str, QueryRun] = field(default_factory=dict)
    test_qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    corpus_size: int = 0
    # Kept for Study 5 (reranking/ablations reuse the frozen runs).
    tune_runs: dict[str, QueryRun] = field(default_factory=dict)
    tune_qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    queries: dict[str, str] = field(default_factory=dict)
    doc_text_by_id: dict[str, str] = field(default_factory=dict)


def run_combo(dataset: str, model_key: str, config: ExperimentConfig,
              profile: bool = True) -> tuple[dict[str, Any], ComboArtefacts]:
    """One dataset x dense-stage combination, full protocol."""
    spec = DATASET_SPECS[dataset]
    model = MODEL_SPECS[model_key]
    data_dir = Path(config.data_dir)
    data = load_beir(download_dataset(dataset, data_dir))
    n_docs = len(data.doc_ids)
    tune_qrels, test_qrels = split_qrels(dataset, data, seed=config.seed)
    tune_queries = {q: data.queries[q] for q in tune_qrels}
    test_queries = {q: data.queries[q] for q in test_qrels}
    logger.info("%s x %s: %d docs, tuning %d, test %d", dataset, model_key,
                n_docs, len(tune_qrels), len(test_qrels))

    t0 = time.perf_counter()
    bm25 = BM25Index(data.doc_ids, data.doc_texts)
    bm25_build_s = time.perf_counter() - t0

    dense_meta: dict[str, Any] = {"model_key": model_key, "label": model["label"],
                                  "licence": model["licence"]}
    dense_index: ExactDenseIndex | None = None
    neural_config: NeuralConfig | None = None
    if model["neural_config"] is None:  # LSA stage
        t0 = time.perf_counter()
        lsa = LsaIndex(data.doc_ids, data.doc_texts, dim=config.lsa_dim, seed=config.seed)
        dense_meta.update({"dim": config.lsa_dim,
                           "index_build_seconds": time.perf_counter() - t0,
                           "vocabulary_terms": len(lsa.vocab)})
        from beir_real import run_queries

        tune_runs = run_queries(bm25, lsa, tune_queries)
        test_runs = run_queries(bm25, lsa, test_queries)
        dense_index = ExactDenseIndex(data.doc_ids, lsa.doc_emb)
    else:
        neural_config = model["neural_config"](batch_size=128)
        cache_dir = data_dir / "embedding-cache"
        _, doc_emb, doc_meta = ensure_embeddings(
            cache_dir, model_key, dataset, "docs",
            data.doc_ids, data.doc_texts, neural_config, is_query=False)
        all_qids = list(dict.fromkeys(list(tune_qrels) + list(test_qrels)))
        _, query_emb, query_meta = ensure_embeddings(
            cache_dir, model_key, dataset, "queries", all_qids,
            [data.queries[q] for q in all_qids], neural_config, is_query=True)
        dense_index = ExactDenseIndex(data.doc_ids, doc_emb)
        emb_by_qid = {q: query_emb[i] for i, q in enumerate(all_qids)}
        tune_runs = build_runs_from_embeddings(
            bm25, dense_index, emb_by_qid, tune_queries, config.top_k)
        test_runs = build_runs_from_embeddings(
            bm25, dense_index, emb_by_qid, test_queries, config.top_k)
        dense_meta.update({
            "model_id": neural_config.model_id,
            "revision": neural_config.revision,
            "pooling": neural_config.pooling,
            "query_prefix": neural_config.query_prefix,
            "max_seq_len": neural_config.max_seq_len,
            "backend": neural_config.backend,
            "dim": dense_index.dim,
            "model_file_sha256": doc_meta.get("model_file_sha256", ""),
            "doc_encoding_seconds_batch_amortised": doc_meta.get("encode_seconds"),
            "query_encoding_seconds_batch_amortised": query_meta.get("encode_seconds"),
        })

    alpha, alpha_grid = tune_alpha(tune_runs, tune_qrels, n_docs, "union")
    tau, tau_grid = tune_tau(tune_runs, tune_qrels, n_docs, alpha, config.lam)
    logger.info("%s x %s tuned alpha=%.2f tau=%.4f", dataset, model_key, alpha, tau)

    policies = ("bm25", "dense", "rrf", "union", "adaptive", "oracle")
    result: dict[str, Any] = {
        "dataset": {"key": dataset, "label": spec["label"], "corpus_docs": n_docs,
                    "tuning_split": f"{spec['tuning_split']} qrels, {len(tune_qrels)} queries",
                    "test_split": f"{spec['test_split']} qrels, {len(test_qrels)} queries",
                    "source": f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"},
        "dense_stage": dense_meta,
        "tuned": {"alpha_union": alpha, "tau_margin": tau, "lambda": config.lam},
        "alpha_grid_tuning": alpha_grid,
        "tau_grid_tuning": tau_grid,
        "tuning": {p: evaluate(tune_runs, tune_qrels, p, n_docs, alpha=alpha, tau=tau)
                   for p in policies},
        "test_heldout": {p: evaluate(test_runs, test_qrels, p, n_docs,
                                     alpha=alpha, tau=tau) for p in policies},
        "bm25_index_build_seconds": bm25_build_s,
        "index_memory": index_memory_report(bm25, dense_index),
    }

    calibration, calibrated = calibration_study(
        tune_runs, tune_qrels, test_runs, test_qrels, alpha, n_docs,
        config.lam, seed=config.seed, cv_folds=config.cv_folds)
    per_query_extra = calibration.pop("_per_query")
    result["calibration"] = calibration
    result["test_heldout"].update(calibration["policies_test"])

    pq = {p: per_query_ndcg(test_runs, test_qrels, p, alpha, tau) for p in policies}
    pq.update(per_query_extra)
    comparisons = [("dense", "bm25"), ("union", "bm25"), ("adaptive", "bm25"),
                   ("adaptive", "union"), ("oracle", "bm25"),
                   ("calibrated_router_platt", "bm25"),
                   ("calibrated_router_platt", "union"),
                   ("calibrated_router_platt", "adaptive"),
                   ("gain_router_lambda", "bm25")]
    paired = {f"{a}_minus_{b}": paired_bootstrap(
        pq[a], pq[b], n_boot=config.n_bootstrap, seed=config.seed)
        for a, b in comparisons}
    adjusted = holm_bonferroni({k: v["p_value"] for k, v in paired.items()})
    for name, stats in paired.items():
        a, b = name.split("_minus_")
        stats["p_value_holm"] = adjusted[name]
        stats["cohens_d_paired"] = cohens_d_paired(pq[a], pq[b])
    result["bootstrap_test_ndcg10"] = paired
    result["error_analysis_test"] = error_analysis(test_runs, test_qrels, alpha)

    if profile and neural_config is not None and dense_index is not None:
        # Cap profiling queries (ArguAna has 703 long queries and slow
        # BM25 searches; SciFact/NFCorpus test splits are below their
        # cap and unaffected). The profiled count is recorded either way.
        cap = 200 if dataset == "arguana" else 350
        profile_queries = dict(list(test_queries.items())[:cap])
        result["latency_profile_test_queries"] = profile_neural_combo(
            bm25, dense_index, neural_config, profile_queries, alpha, tau,
            config.top_k)
    elif profile:
        result["latency_profile_test_queries"] = {
            "note": "LSA stage: dense fold-in + scan timed inside run_queries",
            "bm25_search": summarise_latencies(
                [r.bm25_ms for r in test_runs.values()]),
            "dense_lsa_search": summarise_latencies(
                [r.dense_ms for r in test_runs.values()]),
        }

    artefacts = ComboArtefacts(
        dataset=dataset, model_key=model_key, alpha=alpha, tau=tau,
        calibrated=calibrated, test_runs=test_runs, test_qrels=test_qrels,
        corpus_size=n_docs, tune_runs=tune_runs, tune_qrels=tune_qrels,
        queries={**tune_queries, **test_queries},
        doc_text_by_id=dict(zip(data.doc_ids, data.doc_texts, strict=True)))
    return result, artefacts


def transfer_evaluation(source: ComboArtefacts,
                        target: ComboArtefacts) -> dict[str, Any]:
    """Apply source-tuned alpha/tau and calibrated router to target test."""
    runs, qrels, n_docs = target.test_runs, target.test_qrels, target.corpus_size
    margin_adaptive = evaluate(runs, qrels, "adaptive", n_docs,
                               alpha=source.alpha, tau=source.tau)
    union = evaluate(runs, qrels, "union", n_docs, alpha=source.alpha)
    qids = list(qrels)
    x = feature_matrix(runs, qids)
    cal = source.calibrated
    proba = cal.platt.transform(cal.router.predict_proba(x))
    mask = {q: bool(p >= cal.prob_threshold)
            for q, p in zip(qids, proba, strict=True)}
    calibrated_router = evaluate_escalation_mask(
        runs, qrels, mask, source.alpha, n_docs)
    _, bm, fu = _gains(runs, qrels, source.alpha)
    helps = (fu - bm > 1e-9).astype(float)
    return {
        "source_dataset": source.dataset, "target_dataset": target.dataset,
        "model_key": source.model_key,
        "transferred_alpha": source.alpha, "transferred_tau": source.tau,
        "native_alpha": target.alpha, "native_tau": target.tau,
        "union_with_source_alpha": union,
        "adaptive_margin_transferred": margin_adaptive,
        "calibrated_router_transferred": calibrated_router,
        "calibrated_router_transfer_calibration": calibration_report(proba, helps),
    }


def run_cross_dataset_evaluation(
        config: ExperimentConfig,
        datasets: tuple[str, ...] = ("scifact", "nfcorpus"),
        models: tuple[str, ...] = ("lsa-256", "minilm-l6-v2", "bge-small-en-v1.5"),
        profile: bool = True) -> dict[str, Any]:
    """Full Study 4 run; writes results/beir_cross_dataset.{json,md}."""
    t_start = time.perf_counter()
    combos: dict[str, Any] = {}
    artefacts: dict[tuple[str, str], ComboArtefacts] = {}
    for dataset in datasets:
        for model_key in models:
            result, artefact = run_combo(dataset, model_key, config, profile=profile)
            combos[f"{dataset}__{model_key}"] = result
            artefacts[(dataset, model_key)] = artefact

    transfers = []
    for model_key in models:
        for source_ds in datasets:
            for target_ds in datasets:
                if source_ds == target_ds:
                    continue
                transfers.append(transfer_evaluation(
                    artefacts[(source_ds, model_key)],
                    artefacts[(target_ds, model_key)]))

    macro: dict[str, Any] = {}
    for model_key in models:
        per_policy: dict[str, Any] = {}
        policy_names = combos[f"{datasets[0]}__{model_key}"]["test_heldout"]
        for policy in policy_names:
            values = [combos[f"{ds}__{model_key}"]["test_heldout"][policy]["ndcg@10"]
                      for ds in datasets]
            per_policy[policy] = {"macro_mean_ndcg@10": float(np.mean(values)),
                                  "per_dataset": dict(zip(datasets, values, strict=True))}
        macro[model_key] = per_policy

    results: dict[str, Any] = {
        "study": "Cross-dataset generalisation (SciFact + NFCorpus), stronger "
                 "dense model (bge-small-en-v1.5), calibrated routing, "
                 "latency profiling",
        "protocol": "Tune alpha/tau/router on each dataset's tuning split "
                    "(SciFact train 809, NFCorpus dev 324); evaluate held-out "
                    "test once (SciFact 300, NFCorpus 323). Transfer applies "
                    "source-tuned settings unchanged to the other test split.",
        "config": config.to_dict(),
        "machine": machine_info(),
        "combos": combos,
        "transfer": transfers,
        "macro_average_across_datasets": macro,
        "wall_clock_s": time.perf_counter() - t_start,
    }
    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "beir_cross_dataset.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "beir_cross_dataset.md").write_text(
        render_markdown(results), encoding="utf-8")
    logger.info("wrote %s (wall clock %.1f s)",
                out_dir / "beir_cross_dataset.json", results["wall_clock_s"])
    return results


def _row(name: str, m: dict[str, Any]) -> str:
    return (f"| {name} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['recall@100']:.4f} | {m['mrr@10']:.4f} | "
            f"{m['escalation_rate']:.1%} | {m['mean_cost_units']:.1f} |")


_HEADER = ("| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | "
           "Escalated | Mean cost units |\n|---|---|---|---|---|---|---|")


def render_markdown(results: dict[str, Any]) -> str:
    """Markdown tables for the cross-dataset run (generated, not hand-edited)."""
    lines = ["# Cross-Dataset Generalisation — BEIR SciFact + NFCorpus (actual run)",
             "", results["protocol"], ""]
    for combo in results["combos"].values():
        ds, tuned, test = combo["dataset"], combo["tuned"], combo["test_heldout"]
        lines += [f"## {ds['label']} x {combo['dense_stage']['label']} "
                  f"({ds['corpus_docs']} docs; tuning {ds['tuning_split']}; "
                  f"test {ds['test_split']})", "",
                  f"Tuned alpha_union={tuned['alpha_union']:.2f}, "
                  f"tau={tuned['tau_margin']:.4f} (lambda={tuned['lambda']}).",
                  "", _HEADER]
        for policy in ("bm25", "dense", "rrf", "union", "adaptive",
                       "calibrated_router_platt", "gain_router_lambda", "oracle"):
            lines.append(_row(policy, test[policy]))
        cal = combo["calibration"]
        lines += ["",
                  f"Calibration (held-out): base rate helps "
                  f"{cal['test_base_rate_helps']:.3f}; raw ECE "
                  f"{cal['test_raw']['ece_10bin']:.4f} / Brier "
                  f"{cal['test_raw']['brier']:.4f} / AUROC "
                  f"{cal['test_raw']['auroc']:.4f}; Platt ECE "
                  f"{cal['test_platt']['ece_10bin']:.4f} / Brier "
                  f"{cal['test_platt']['brier']:.4f}; isotonic ECE "
                  f"{cal['test_isotonic']['ece_10bin']:.4f}. "
                  f"Prob. threshold {cal['prob_threshold_tuned_on_oof']:.3f} "
                  f"(tuned on OOF tuning predictions). Conformal gain "
                  f"intervals: " + "; ".join(
                      f"{lvl} coverage {v['coverage']:.3f}, width "
                      f"{v['mean_interval_width']:.3f}"
                      for lvl, v in cal["conformal_gain_intervals"].items()) + ".",
                  ""]
        boot = combo["bootstrap_test_ndcg10"]
        lines += ["Paired bootstrap vs BM25 (nDCG@10): " + "; ".join(
            f"{name} {d['mean_diff']:+.4f} "
            f"[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}], "
            f"p_Holm={d['p_value_holm']:.4f}"
            for name, d in boot.items() if name.endswith("_minus_bm25")) + ".", ""]
        prof = combo.get("latency_profile_test_queries", {})
        if "end_to_end_always_fuse" in prof:
            lines += [
                f"Latency (single-query, {prof['n_queries_profiled']} test "
                f"queries): BM25 mean {prof['bm25_search']['mean_ms']:.2f} ms "
                f"(p95 {prof['bm25_search']['p95_ms']:.2f}); query encode "
                f"{prof['query_encode_single']['mean_ms']:.2f} ms "
                f"(p95 {prof['query_encode_single']['p95_ms']:.2f}); dense scan "
                f"{prof['dense_scan_exact']['mean_ms']:.2f} ms; fusion "
                f"{prof['fusion_union_blend']['mean_ms']:.2f} ms; end-to-end "
                f"always-fuse {prof['end_to_end_always_fuse']['mean_ms']:.2f} ms "
                f"(p95 {prof['end_to_end_always_fuse']['p95_ms']:.2f}); adaptive "
                f"{prof['end_to_end_adaptive']['mean_ms']:.2f} ms "
                f"(p95 {prof['end_to_end_adaptive']['p95_ms']:.2f}). "
                f"Batch-amortised query encoding "
                f"{prof['query_encode_batch_amortised_ms_per_query']:.2f} ms/query "
                f"(batch {prof['query_encode_batch_size']}), reported separately.",
                ""]
    lines += ["## Transfer (source-tuned settings applied unchanged)", "",
              "| Model | Source -> target | alpha (src/native) | tau (src/native) | "
              "Union nDCG@10 | Adaptive nDCG@10 (esc.) | Calibrated router "
              "nDCG@10 (esc.) |", "|---|---|---|---|---|---|---|"]
    for t in results["transfer"]:
        lines.append(
            f"| {t['model_key']} | {t['source_dataset']} -> {t['target_dataset']} | "
            f"{t['transferred_alpha']:.2f}/{t['native_alpha']:.2f} | "
            f"{t['transferred_tau']:.3f}/{t['native_tau']:.3f} | "
            f"{t['union_with_source_alpha']['ndcg@10']:.4f} | "
            f"{t['adaptive_margin_transferred']['ndcg@10']:.4f} "
            f"({t['adaptive_margin_transferred']['escalation_rate']:.1%}) | "
            f"{t['calibrated_router_transferred']['ndcg@10']:.4f} "
            f"({t['calibrated_router_transferred']['escalation_rate']:.1%}) |")
    lines += ["", f"Machine: {results['machine']['platform']}, "
              f"{results['machine']['cpu_count_logical']} logical CPUs, "
              f"Python {results['machine']['python']}, numpy "
              f"{results['machine']['numpy']}, onnxruntime "
              f"{results['machine']['onnxruntime']}. Latencies are "
              "machine-specific; cost units are not. "
              f"Full run wall clock {results['wall_clock_s']:.1f} s "
              "(embedding cache hits excluded from re-encoding)."]
    return "\n".join(lines) + "\n"
