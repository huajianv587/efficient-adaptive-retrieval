"""Study 5 (1.2.0): third dataset, cross-encoder reranking, ablations, Pareto.

What this adds over Study 4 (``cross_dataset``):

* **Third BEIR dataset: ArguAna** (8,674 argument documents, 1,406
  queries). ArguAna ships only test qrels, so tuning/held-out are a
  deterministic seeded half/half split of those queries (see
  ``cross_dataset.split_qrels``) -- disclosed, and not comparable to
  published ArguAna test numbers. The same three dense stages and the
  same tune-then-freeze protocol as SciFact/NFCorpus, plus transfer
  between all three datasets.
* **Cross-encoder reranking stage** (``ms-marco-MiniLM-L6-v2``, ONNX):
  rerank the union-fusion top-``depth`` candidates. Policies: always
  rerank, adaptive rerank (BM25-margin threshold tuned on the tuning
  split), and an oracle bound. Reranker hyperparameters (depth, margin
  threshold) are tuned on a deterministic subsample of at most 250
  tuning queries per dataset (compute budget; disclosed), with the
  fusion weight ``alpha`` frozen from the full tuning split. Pair
  scores are cached under ``data/rerank-cache/`` (git-ignored).
* **Ablations**: union candidate depth, fusion-weight sensitivity,
  escalation-penalty (lambda) sweep, BM25 (k1, b) grid, rerank depth,
  and rerank candidate source (BM25 vs dense vs union).
* **Latency/cost Pareto analysis**: non-dominated policies per dataset
  in (deterministic cost units, nDCG@10), with reranker pairs converted
  at stated weights and a sensitivity check over that conversion.
* **Reranker error analysis**: per-query win/loss/tie vs union fusion,
  top-10/top-1 change categories, largest-gain/loss examples.

Cost accounting: base cost units are as before (BM25 postings + dense
documents scored). A reranked pair is *not* one cost unit in any
meaningful sense, so rerank policies report pairs/query and measured
single-query latency separately, and Pareto conversions state the
assumed units-per-pair explicitly.
"""

from __future__ import annotations

import gc
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from beir_real import BM25Index, QueryRun, paired_bootstrap, query_metrics
from efficient_adaptive_retrieval.config import ExperimentConfig, RerankerConfig
from efficient_adaptive_retrieval.cross_dataset import (
    DATASET_SPECS,
    MODEL_SPECS,
    ComboArtefacts,
    run_combo,
    transfer_evaluation,
)
from efficient_adaptive_retrieval.dense import union_blend_fuse
from efficient_adaptive_retrieval.logging_utils import get_logger
from efficient_adaptive_retrieval.neural_eval import LAMBDA_GRID, evaluate, tune_tau
from efficient_adaptive_retrieval.profiling import machine_info, summarise_latencies
from efficient_adaptive_retrieval.reranker import OnnxCrossEncoder, rerank_ranking
from efficient_adaptive_retrieval.stats import cohens_d_paired, holm_bonferroni

logger = get_logger("extended")

DATASETS_5 = ("scifact", "nfcorpus", "arguana")
RERANK_DEPTH_GRID = (5, 10, 20)
RERANK_TUNE_CAP = 250  # max tuning queries for reranker hyperparameter tuning
PAIR_WEIGHTS = (1, 10, 50, 100)  # cost-units-per-reranked-pair assumptions


# ------------------------------------------------------------------- Pareto
def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Non-dominated points minimising cost, maximising nDCG@10.

    Each point needs ``cost`` and ``ndcg@10`` keys. A point is dominated
    if another is no worse on both and strictly better on one. Exact
    duplicates (same cost and quality) are all kept, labelled as such by
    the caller if needed. Returned sorted by ascending cost.
    """
    frontier = []
    for point in points:
        dominated = any(
            other is not point
            and other["cost"] <= point["cost"]
            and other["ndcg@10"] >= point["ndcg@10"]
            and (other["cost"] < point["cost"]
                 or other["ndcg@10"] > point["ndcg@10"])
            for other in points)
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda p: (p["cost"], -p["ndcg@10"]))


# ------------------------------------------------------------- score caching
def _load_score_cache(cache_dir: Path, dataset: str, split: str,
                      ) -> dict[str, dict[str, float]]:
    npz_path = cache_dir / f"{dataset}__{split}.npz"
    if not npz_path.exists():
        return {}
    with np.load(npz_path, allow_pickle=False) as payload:
        qids = [str(v) for v in payload["qids"]]
        doc_ids = [str(v) for v in payload["doc_ids"]]
        scores = np.asarray(payload["scores"], dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for qid, doc_id, score in zip(qids, doc_ids, scores, strict=True):
        out.setdefault(qid, {})[doc_id] = float(score)
    return out


def _save_score_cache(cache_dir: Path, dataset: str, split: str,
                      scores: dict[str, dict[str, float]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    qids, doc_ids, values = [], [], []
    for qid in sorted(scores):
        for doc_id in sorted(scores[qid]):
            qids.append(qid)
            doc_ids.append(doc_id)
            values.append(scores[qid][doc_id])
    np.savez_compressed(cache_dir / f"{dataset}__{split}.npz",
                        qids=np.array(qids), doc_ids=np.array(doc_ids),
                        scores=np.array(values, dtype=np.float64))


def ensure_rerank_scores(
    cache_dir: Path, dataset: str, split: str,
    requested: dict[str, list[str]], queries: dict[str, str],
    doc_text_by_id: dict[str, str], scorer: Any,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Cross-encoder scores for requested (qid -> candidate doc ids).

    Cached pairs are reused; only missing pairs are scored, then merged
    back into the cache, so an interrupted run resumes where it stopped.
    """
    cached = _load_score_cache(cache_dir, dataset, split)
    missing: list[tuple[str, str]] = []
    for qid, doc_ids in requested.items():
        have = cached.get(qid, {})
        missing.extend((qid, d) for d in doc_ids if d not in have)
    meta: dict[str, Any] = {
        "pairs_requested": sum(len(v) for v in requested.values()),
        "pairs_scored_this_run": len(missing),
        "pairs_from_cache": sum(len(v) for v in requested.values()) - len(missing),
    }
    if missing:
        t0 = time.perf_counter()
        # Score in chunks and persist after each, so an interrupted run
        # (e.g. VM restart) resumes from the last completed chunk.
        for start in range(0, len(missing), 5000):
            chunk = missing[start:start + 5000]
            pairs = [(queries[qid], doc_text_by_id[doc_id])
                     for qid, doc_id in chunk]
            values = scorer.score_pairs(pairs)
            for (qid, doc_id), value in zip(chunk, values, strict=True):
                cached.setdefault(qid, {})[doc_id] = float(value)
            _save_score_cache(cache_dir, dataset, split, cached)
            logger.info("%s/%s rerank scores: %d/%d pairs scored",
                        dataset, split, start + len(chunk), len(missing))
        elapsed = time.perf_counter() - t0
        meta.update({"scoring_seconds_this_run": elapsed,
                     "pairs_per_second_this_run": len(missing) / elapsed
                     if elapsed else None})
        logger.info("%s/%s rerank scores: scored %d pairs in %.1f s",
                    dataset, split, len(missing), elapsed)
    return ({qid: {d: cached[qid][d] for d in doc_ids}
             for qid, doc_ids in requested.items()}, meta)


# --------------------------------------------------------- rerank evaluation
def union_candidates(run: QueryRun, alpha: float,
                     depth: int = 100) -> list[tuple[str, float]]:
    return union_blend_fuse(run.bm25, run.dense, alpha=alpha, top_k=depth)


def _metrics_for_rankings(rankings: dict[str, list[tuple[str, float]]],
                          qrels: dict[str, dict[str, int]],
                          ) -> tuple[dict[str, Any], np.ndarray]:
    per_query = [query_metrics([d for d, _ in rankings[qid]], rels)
                 for qid, rels in qrels.items()]
    out = {k: float(np.mean([m[k] for m in per_query])) for k in per_query[0]}
    out["n_queries"] = len(per_query)
    return out, np.array([m["ndcg@10"] for m in per_query])


def rerank_study(artefact: ComboArtefacts, config: ExperimentConfig,
                 scorer: Any, cache_dir: Path,
                 latency_queries: int = 40) -> dict[str, Any]:
    """Reranking policies for one dataset (bge union candidates)."""
    alpha, n_docs = artefact.alpha, artefact.corpus_size
    # Tuning subsample (deterministic, disclosed): cap for compute budget.
    tune_qids_all = sorted(artefact.tune_qrels)
    rng = np.random.default_rng(config.seed)
    if len(tune_qids_all) > RERANK_TUNE_CAP:
        chosen = rng.choice(len(tune_qids_all), size=RERANK_TUNE_CAP,
                            replace=False)
        tune_qids = sorted(tune_qids_all[i] for i in chosen)
    else:
        tune_qids = tune_qids_all
    tune_qrels = {q: artefact.tune_qrels[q] for q in tune_qids}
    max_depth = max(RERANK_DEPTH_GRID)

    def candidates(runs: dict[str, QueryRun], qids: list[str],
                   sources: tuple[str, ...]) -> dict[str, list[str]]:
        requested: dict[str, list[str]] = {}
        for qid in qids:
            run = runs[qid]
            doc_ids: list[str] = []
            for source in sources:
                if source == "union":
                    ranking = union_candidates(run, alpha, depth=max_depth)
                elif source == "bm25":
                    ranking = run.bm25[:max_depth]
                else:
                    ranking = run.dense[:max_depth]
                doc_ids.extend(d for d, _ in ranking)
            requested[qid] = list(dict.fromkeys(doc_ids))
        return requested

    tune_scores, tune_meta = ensure_rerank_scores(
        cache_dir, artefact.dataset, "tune",
        candidates(artefact.tune_runs, tune_qids, ("union",)),
        artefact.queries, artefact.doc_text_by_id, scorer)
    test_qids = list(artefact.test_qrels)
    test_scores, test_meta = ensure_rerank_scores(
        cache_dir, artefact.dataset, "test",
        candidates(artefact.test_runs, test_qids, ("union", "bm25", "dense")),
        artefact.queries, artefact.doc_text_by_id, scorer)

    def rankings(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                 scores: dict[str, dict[str, float]], depth: int,
                 source: str = "union",
                 escalate: dict[str, bool] | None = None,
                 ) -> dict[str, list[tuple[str, float]]]:
        out = {}
        for qid in qrels:
            run = runs[qid]
            if source == "union":
                base = union_candidates(run, alpha, depth=100)
            elif source == "bm25":
                base = list(run.bm25)
            else:
                base = list(run.dense)
            if escalate is not None and not escalate[qid]:
                out[qid] = union_candidates(run, alpha, depth=100)
            else:
                out[qid] = rerank_ranking(base, scores[qid], depth)
        return out

    # Tune depth + margin threshold on the tuning subsample only.
    depth_rows = []
    for depth in RERANK_DEPTH_GRID:
        m, _ = _metrics_for_rankings(
            rankings(artefact.tune_runs, tune_qrels, tune_scores, depth),
            tune_qrels)
        depth_rows.append({"depth": depth, "tuning_ndcg@10": m["ndcg@10"],
                           "utility": m["ndcg@10"] - config.lam * depth / max_depth})
    best_depth = max(depth_rows, key=lambda r: r["utility"])["depth"]

    margins = np.array([artefact.tune_runs[q].margin for q in tune_qids])
    tau_grid = [float(margins.min() - 1e-9)] + [
        float(np.quantile(margins, q)) + 1e-9
        for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    tau_rows = []
    for tau_r in tau_grid:
        escalate = {q: artefact.tune_runs[q].margin < tau_r for q in tune_qids}
        m, _ = _metrics_for_rankings(
            rankings(artefact.tune_runs, tune_qrels, tune_scores,
                     best_depth, escalate=escalate), tune_qrels)
        rate = float(np.mean(list(escalate.values())))
        tau_rows.append({"tau_rerank": tau_r, "tuning_ndcg@10": m["ndcg@10"],
                         "rerank_rate": rate,
                         "utility": m["ndcg@10"] - config.lam * rate})
    best_tau = max(tau_rows, key=lambda r: (r["utility"], -r["rerank_rate"]))["tau_rerank"]

    # Held-out policies with frozen depth/threshold.
    union_rank = rankings(artefact.test_runs, artefact.test_qrels,
                          test_scores, 0)
    always_rank = rankings(artefact.test_runs, artefact.test_qrels,
                           test_scores, best_depth)
    escalate_test = {q: artefact.test_runs[q].margin < best_tau
                     for q in test_qids}
    adaptive_rank = rankings(artefact.test_runs, artefact.test_qrels,
                             test_scores, best_depth, escalate=escalate_test)
    policies: dict[str, Any] = {}
    per_query: dict[str, np.ndarray] = {}
    base_cost = float(np.mean([artefact.test_runs[q].postings + n_docs
                               for q in test_qids]))
    for name, rank, rate in (
            ("union_no_rerank", union_rank, 0.0),
            ("rerank_always", always_rank, 1.0),
            ("rerank_adaptive_margin", adaptive_rank,
             float(np.mean(list(escalate_test.values()))))):
        m, pq = _metrics_for_rankings(rank, artefact.test_qrels)
        pairs = best_depth * rate
        m.update({"rerank_rate": rate, "mean_pairs_per_query": pairs,
                  "mean_base_cost_units": base_cost,
                  "mean_cost_units_by_pair_weight": {
                      str(w): base_cost + w * pairs for w in PAIR_WEIGHTS}})
        policies[name] = m
        per_query[name] = pq
    # Oracle: per query, whichever of union / reranked is better (labels).
    oracle_pq = np.maximum(per_query["union_no_rerank"],
                           per_query["rerank_always"])
    oracle_rate = float(np.mean(per_query["rerank_always"]
                                > per_query["union_no_rerank"] + 1e-12))
    policies["rerank_oracle"] = {
        "ndcg@10": float(np.mean(oracle_pq)), "n_queries": len(test_qids),
        "rerank_rate": oracle_rate,
        "mean_pairs_per_query": best_depth * oracle_rate,
        "mean_base_cost_units": base_cost,
        "mean_cost_units_by_pair_weight": {
            str(w): base_cost + w * best_depth * oracle_rate
            for w in PAIR_WEIGHTS},
        "note": "upper bound on rerank routing; other metrics omitted "
                "because the per-query choice is label-dependent",
    }
    per_query["rerank_oracle"] = oracle_pq

    comparisons = [("rerank_always", "union_no_rerank"),
                   ("rerank_adaptive_margin", "union_no_rerank"),
                   ("rerank_adaptive_margin", "rerank_always"),
                   ("rerank_oracle", "union_no_rerank")]
    paired = {f"{a}_minus_{b}": paired_bootstrap(
        per_query[a], per_query[b], n_boot=config.n_bootstrap, seed=config.seed)
        for a, b in comparisons}
    adjusted = holm_bonferroni({k: v["p_value"] for k, v in paired.items()})
    for name, stats in paired.items():
        a, b = name.split("_minus_")
        stats["p_value_holm"] = adjusted[name]
        stats["cohens_d_paired"] = cohens_d_paired(per_query[a], per_query[b])

    # Ablations on held-out (descriptive; depth/source not selected here).
    depth_ablation = []
    for depth in (0, *RERANK_DEPTH_GRID):
        m, _ = _metrics_for_rankings(
            rankings(artefact.test_runs, artefact.test_qrels,
                     test_scores, depth), artefact.test_qrels)
        depth_ablation.append({"depth": depth, "ndcg@10": m["ndcg@10"],
                               "recall@10": m["recall@10"],
                               "pairs_per_query": depth})
    source_ablation = []
    for source in ("bm25", "dense", "union"):
        m, _ = _metrics_for_rankings(
            rankings(artefact.test_runs, artefact.test_qrels, test_scores,
                     best_depth, source=source), artefact.test_qrels)
        source_ablation.append({"candidate_source": source,
                                "depth": best_depth, "ndcg@10": m["ndcg@10"],
                                "recall@10": m["recall@10"],
                                "recall@100": m["recall@100"]})

    # Single-query latency: score one query's candidate pairs per call.
    lat_qids = test_qids[:latency_queries]
    lat_ms = []
    for qid in lat_qids:
        cand = union_candidates(artefact.test_runs[qid], alpha,
                                depth=best_depth)
        texts = [artefact.doc_text_by_id[d] for d, _ in cand]
        _, seconds = scorer.score_query_candidates(
            artefact.queries[qid], texts)
        lat_ms.append(seconds * 1000)
    latency = {"n_queries_timed": len(lat_qids), "depth": best_depth,
               "rerank_single_query_ms": summarise_latencies(lat_ms),
               "note": "all candidate pairs for one query scored in "
                       "batched ONNX calls (batch_size from config); "
                       "excludes BM25/dense/fusion time"}

    return {
        "dataset": artefact.dataset,
        "candidate_stage": "union blend fusion (bge-small-en-v1.5), "
                           f"alpha={alpha:.2f} frozen from full tuning split",
        "tuning_subsample_queries": len(tune_qids),
        "tuning_queries_available": len(tune_qids_all),
        "tuned_depth": best_depth, "tuned_tau_rerank": best_tau,
        "lambda": config.lam,
        "depth_grid_tuning": depth_rows, "tau_grid_tuning": tau_rows,
        "test_heldout": policies,
        "bootstrap_test_ndcg10": paired,
        "depth_ablation_test": depth_ablation,
        "candidate_source_ablation_test": source_ablation,
        "latency": latency,
        "score_cache": {"tune": tune_meta, "test": test_meta},
        "error_analysis_test": rerank_error_analysis(
            artefact, union_rank, always_rank,
            per_query["union_no_rerank"], per_query["rerank_always"]),
    }


def rerank_error_analysis(artefact: ComboArtefacts,
                          union_rank: dict[str, list[tuple[str, float]]],
                          rerank_rank: dict[str, list[tuple[str, float]]],
                          union_pq: np.ndarray,
                          rerank_pq: np.ndarray) -> dict[str, Any]:
    """Per-query win/loss structure of always-rerank vs union fusion."""
    delta = rerank_pq - union_pq
    qids = list(artefact.test_qrels)
    wins = int(np.sum(delta > 1e-9))
    losses = int(np.sum(delta < -1e-9))
    categories = {"relevant_gained_in_top10": 0, "relevant_lost_from_top10": 0,
                  "top1_fixed": 0, "top1_broken": 0}
    for qid in qids:
        rels = artefact.test_qrels[qid]
        u_top = [d for d, _ in union_rank[qid][:10]]
        r_top = [d for d, _ in rerank_rank[qid][:10]]
        u_rel = sum(1 for d in u_top if rels.get(d, 0) > 0)
        r_rel = sum(1 for d in r_top if rels.get(d, 0) > 0)
        categories["relevant_gained_in_top10"] += int(r_rel > u_rel)
        categories["relevant_lost_from_top10"] += int(r_rel < u_rel)
        u1 = bool(u_top) and rels.get(u_top[0], 0) > 0
        r1 = bool(r_top) and rels.get(r_top[0], 0) > 0
        categories["top1_fixed"] += int(r1 and not u1)
        categories["top1_broken"] += int(u1 and not r1)

    def example(idx: int) -> dict[str, Any]:
        qid = qids[idx]
        rels = artefact.test_qrels[qid]
        return {
            "qid": qid, "query": artefact.queries[qid][:160],
            "ndcg_union": float(union_pq[idx]),
            "ndcg_rerank": float(rerank_pq[idx]),
            "delta": float(delta[idx]),
            "union_top10_relevance": [rels.get(d, 0)
                                      for d, _ in union_rank[qid][:10]],
            "rerank_top10_relevance": [rels.get(d, 0)
                                       for d, _ in rerank_rank[qid][:10]],
        }

    order = np.argsort(delta)
    return {
        "n_queries": len(qids), "wins": wins, "losses": losses,
        "ties": len(qids) - wins - losses,
        "mean_gain_when_win": float(np.mean(delta[delta > 1e-9])) if wins else 0.0,
        "mean_loss_when_loss": float(np.mean(delta[delta < -1e-9])) if losses else 0.0,
        "categories": categories,
        "largest_gains": [example(int(i)) for i in order[::-1][:3]],
        "largest_losses": [example(int(i)) for i in order[:3]],
    }


# ----------------------------------------------------------------- ablations
def fusion_ablations(artefact: ComboArtefacts,
                     config: ExperimentConfig) -> dict[str, Any]:
    """Candidate-depth, alpha-sensitivity and lambda-sweep ablations (bge)."""
    alpha, n_docs = artefact.alpha, artefact.corpus_size
    depth_rows = []
    for depth in (10, 20, 50, 100):
        rankings = {}
        for qid in artefact.test_qrels:
            run = artefact.test_runs[qid]
            rankings[qid] = union_blend_fuse(
                run.bm25[:depth], run.dense[:depth], alpha=alpha, top_k=100)
        m, _ = _metrics_for_rankings(rankings, artefact.test_qrels)
        depth_rows.append({"candidate_depth_per_stage": depth,
                           "ndcg@10": m["ndcg@10"],
                           "recall@10": m["recall@10"],
                           "recall@100": m["recall@100"]})
    alpha_rows = []
    for a in [round(0.05 * i, 2) for i in range(21)]:
        m = evaluate(artefact.test_runs, artefact.test_qrels, "union",
                     n_docs, alpha=a)
        alpha_rows.append({"alpha": a, "test_ndcg@10": m["ndcg@10"]})
    lambda_rows = []
    for lam in LAMBDA_GRID:
        tau, _ = tune_tau(artefact.tune_runs, artefact.tune_qrels,
                          n_docs, alpha, lam)
        m = evaluate(artefact.test_runs, artefact.test_qrels, "adaptive",
                     n_docs, alpha=alpha, tau=tau)
        lambda_rows.append({"lambda": lam, "tuned_tau": tau,
                            "test_ndcg@10": m["ndcg@10"],
                            "test_escalation_rate": m["escalation_rate"],
                            "test_mean_cost_units": m["mean_cost_units"]})
    return {
        "dataset": artefact.dataset, "alpha_frozen": alpha,
        "union_candidate_depth_test": depth_rows,
        "alpha_sensitivity_test_descriptive": alpha_rows,
        "lambda_sweep_tau_tuned_on_tuning": lambda_rows,
        "note": "candidate-depth and alpha rows are descriptive held-out "
                "ablations at the frozen alpha; lambda rows tune tau on "
                "the tuning split per lambda, then evaluate held-out once",
    }


def bm25_parameter_ablation(dataset: str, config: ExperimentConfig,
                            ) -> dict[str, Any]:
    """BM25 (k1, b) grid: tuning-split selection, held-out reported."""
    from beir_real import download_dataset, load_beir
    from efficient_adaptive_retrieval.cross_dataset import split_qrels

    data = load_beir(download_dataset(dataset, Path(config.data_dir)))
    tune_qrels, test_qrels = split_qrels(dataset, data, seed=config.seed)
    rows = []
    for k1 in (0.9, 1.2, 1.5, 2.0):
        for b in (0.4, 0.75, 1.0):
            index = BM25Index(data.doc_ids, data.doc_texts, k1=k1, b=b)

            def mean_ndcg(qrels: dict[str, dict[str, int]],
                          index: BM25Index = index) -> float:
                values = []
                for qid, rels in qrels.items():
                    ranked, _, _, _ = index.search(data.queries[qid], top_k=100)
                    values.append(query_metrics(
                        [d for d, _ in ranked], rels)["ndcg@10"])
                return float(np.mean(values))

            rows.append({"k1": k1, "b": b,
                         "tuning_ndcg@10": mean_ndcg(tune_qrels),
                         "test_ndcg@10": mean_ndcg(test_qrels),
                         "is_default": k1 == 1.2 and b == 0.75})
            logger.info("%s BM25 k1=%.1f b=%.2f tuning=%.4f test=%.4f",
                        dataset, k1, b, rows[-1]["tuning_ndcg@10"],
                        rows[-1]["test_ndcg@10"])
    best = max(rows, key=lambda r: r["tuning_ndcg@10"])
    return {"dataset": dataset, "grid": rows,
            "tuning_best": {"k1": best["k1"], "b": best["b"],
                            "tuning_ndcg@10": best["tuning_ndcg@10"],
                            "test_ndcg@10": best["test_ndcg@10"]},
            "note": "default (1.2, 0.75) is what every other study uses; "
                    "the grid is reported, not adopted post hoc"}


# -------------------------------------------------------------------- Pareto
def pareto_analysis(combos: dict[str, Any],
                    rerank: dict[str, Any]) -> dict[str, Any]:
    """Non-dominated policies per dataset in (cost units, nDCG@10)."""
    out: dict[str, Any] = {}
    for dataset in DATASETS_5:
        points: list[dict[str, Any]] = []
        for model_key in MODEL_SPECS:
            combo = combos.get(f"{dataset}__{model_key}")
            if combo is None:
                continue
            for policy, m in combo["test_heldout"].items():
                if "oracle" in policy:
                    continue  # label-dependent bound, not a deployable policy
                points.append({
                    "policy": f"{model_key}:{policy}",
                    "cost": m["mean_cost_units"], "ndcg@10": m["ndcg@10"],
                    "escalation_rate": m["escalation_rate"]})
        sensitivity: dict[str, Any] = {}
        for weight in PAIR_WEIGHTS:
            weighted = list(points)
            study = rerank.get(dataset)
            if study is not None:
                for policy, m in study["test_heldout"].items():
                    if policy in ("union_no_rerank", "rerank_oracle"):
                        continue
                    weighted.append({
                        "policy": f"bge-small-en-v1.5:{policy}",
                        "cost": m["mean_cost_units_by_pair_weight"][str(weight)],
                        "ndcg@10": m["ndcg@10"],
                        "escalation_rate": m["rerank_rate"],
                        "pairs_per_query": m["mean_pairs_per_query"]})
            sensitivity[str(weight)] = pareto_frontier(weighted)
        out[dataset] = {
            "frontier_by_pair_weight": sensitivity,
            "n_policies_considered": len(points) + 2,
            "note": "oracle policies excluded (label-dependent); reranker "
                    "pair cost converted at the stated units/pair; base "
                    "cost units are BM25 postings + dense docs scored",
        }
    return out


# -------------------------------------------------------------------- runner
def run_extended_evaluation(config: ExperimentConfig,
                            datasets: tuple[str, ...] = DATASETS_5,
                            models: tuple[str, ...] = tuple(MODEL_SPECS),
                            rerank: bool = True,
                            profile_arguana: bool = True,
                            ) -> dict[str, Any]:
    """Full Study 5 run; writes results/beir_extended.{json,md}."""
    t_start = time.perf_counter()
    combos: dict[str, Any] = {}
    artefacts: dict[tuple[str, str], ComboArtefacts] = {}
    # Combo checkpoint cache (git-ignored data/): a combo is expensive
    # (LSA SVD, calibration, bootstrap, profiling) and the run must
    # survive interruption. Cached results/artefacts are keyed by the
    # config values that affect them; delete data/combo-cache to redo.
    cache_dir = Path(config.data_dir) / "combo-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_key = hashlib.sha256(json.dumps({
        "lam": config.lam, "seed": config.seed, "top_k": config.top_k,
        "lsa_dim": config.lsa_dim, "n_bootstrap": config.n_bootstrap,
        "cv_folds": config.cv_folds,
        "profile_arguana": profile_arguana}, sort_keys=True).encode()
    ).hexdigest()[:16]
    for dataset in datasets:
        for model_key in models:
            stem = f"{dataset}__{model_key}__{config_key}"
            result_path = cache_dir / f"{stem}.json"
            artefact_path = cache_dir / f"{stem}.pkl"
            if result_path.exists() and artefact_path.exists():
                logger.info("combo cache hit: %s x %s", dataset, model_key)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                with artefact_path.open("rb") as fh:
                    artefact = pickle.load(fh)  # noqa: S301 - own cache
            else:
                result, artefact = run_combo(
                    dataset, model_key, config,
                    profile=profile_arguana and dataset == "arguana")
                result_path.write_text(json.dumps(result), encoding="utf-8")
                with artefact_path.open("wb") as fh:
                    pickle.dump(artefact, fh)
            combos[f"{dataset}__{model_key}"] = result
            artefacts[(dataset, model_key)] = artefact
            gc.collect()

    transfers = []
    for model_key in models:
        for source_ds in datasets:
            for target_ds in datasets:
                if source_ds != target_ds:
                    transfers.append(transfer_evaluation(
                        artefacts[(source_ds, model_key)],
                        artefacts[(target_ds, model_key)]))

    rerank_results: dict[str, Any] = {}
    reranker_meta: dict[str, Any] = {}
    if rerank:
        reranker_config = RerankerConfig(
            cache_dir=str(Path(config.data_dir) / "model-cache"))
        scorer = OnnxCrossEncoder(reranker_config)
        reranker_meta = {
            "model_id": reranker_config.model_id,
            "revision": reranker_config.revision,
            "licence": "Apache-2.0",
            "backend": "onnx",
            "max_seq_len": reranker_config.max_seq_len,
            "batch_size": reranker_config.batch_size,
            "model_file_sha256": scorer.model_sha256,
            "score": "raw relevance logit (identity activation)",
        }
        cache_dir = Path(config.data_dir) / "rerank-cache"
        for dataset in datasets:
            rerank_results[dataset] = rerank_study(
                artefacts[(dataset, "bge-small-en-v1.5")], config, scorer,
                cache_dir)

    ablations = {ds: fusion_ablations(artefacts[(ds, "bge-small-en-v1.5")],
                                      config) for ds in datasets}
    bm25_ablation = {}
    for ds in datasets:
        ablation_path = cache_dir / f"bm25-ablation__{ds}__{config.seed}.json"
        if ablation_path.exists():
            logger.info("BM25 ablation cache hit: %s", ds)
            bm25_ablation[ds] = json.loads(
                ablation_path.read_text(encoding="utf-8"))
        else:
            bm25_ablation[ds] = bm25_parameter_ablation(ds, config)
            ablation_path.write_text(json.dumps(bm25_ablation[ds]),
                                     encoding="utf-8")
    pareto = pareto_analysis(combos, rerank_results)

    macro: dict[str, Any] = {}
    for model_key in models:
        per_policy: dict[str, Any] = {}
        for policy in combos[f"{datasets[0]}__{model_key}"]["test_heldout"]:
            values = [combos[f"{ds}__{model_key}"]["test_heldout"][policy]
                      ["ndcg@10"] for ds in datasets]
            per_policy[policy] = {
                "macro_mean_ndcg@10": float(np.mean(values)),
                "per_dataset": dict(zip(datasets, values, strict=True))}
        macro[model_key] = per_policy

    results: dict[str, Any] = {
        "study": "Study 5: third dataset (ArguAna), cross-encoder "
                 "reranking with adaptive rerank routing, ablations, "
                 "latency/cost Pareto analysis",
        "protocol": "SciFact train 809 -> test 300; NFCorpus dev 324 -> "
                    "test 323; ArguAna seeded half/half split of its 1,406 "
                    "test queries (703 tuning / 703 held-out; NOT the "
                    "official BEIR test set). Alpha/tau/router tuned on "
                    "tuning splits and frozen. Reranker depth/threshold "
                    f"tuned on <= {RERANK_TUNE_CAP} tuning queries per "
                    "dataset (deterministic subsample, compute budget).",
        "config": config.to_dict(),
        "machine": machine_info(),
        "combos": combos,
        "transfer": transfers,
        "macro_average_across_datasets": macro,
        "reranker": reranker_meta,
        "rerank_study": rerank_results,
        "fusion_ablations": ablations,
        "bm25_parameter_ablation": bm25_ablation,
        "pareto": pareto,
        "wall_clock_s": time.perf_counter() - t_start,
    }
    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "beir_extended.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "beir_extended.md").write_text(
        render_markdown(results), encoding="utf-8")
    logger.info("wrote %s (wall clock %.1f s)",
                out_dir / "beir_extended.json", results["wall_clock_s"])
    return results


def render_markdown(results: dict[str, Any]) -> str:
    """Markdown tables for Study 5 (generated, not hand-edited)."""
    lines = ["# Study 5 — ArguAna, Cross-Encoder Reranking, Ablations, "
             "Pareto (actual run)", "", results["protocol"], ""]
    for combo in results["combos"].values():
        ds, tuned, test = combo["dataset"], combo["tuned"], combo["test_heldout"]
        lines += [f"## {ds['label']} x {combo['dense_stage']['label']} "
                  f"({ds['corpus_docs']} docs; tuning {ds['tuning_split']}; "
                  f"held-out {ds['test_split']})", "",
                  f"Tuned alpha_union={tuned['alpha_union']:.2f}, "
                  f"tau={tuned['tau_margin']:.4f} (lambda={tuned['lambda']}).",
                  "",
                  "| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | "
                  "Escalated | Mean cost units |",
                  "|---|---|---|---|---|---|---|"]
        for policy in ("bm25", "dense", "rrf", "union", "adaptive",
                       "calibrated_router_platt", "gain_router_lambda",
                       "oracle"):
            m = test[policy]
            lines.append(
                f"| {policy} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
                f"{m['recall@100']:.4f} | {m['mrr@10']:.4f} | "
                f"{m['escalation_rate']:.1%} | {m['mean_cost_units']:.1f} |")
        lines.append("")
    for dataset, study in results["rerank_study"].items():
        lines += [f"## Reranking: {DATASET_SPECS[dataset]['label']} "
                  f"(depth {study['tuned_depth']}, tau_rerank "
                  f"{study['tuned_tau_rerank']:.4f}, tuned on "
                  f"{study['tuning_subsample_queries']} tuning queries)", "",
                  "| Policy | nDCG@10 | Rerank rate | Pairs/query |",
                  "|---|---|---|---|"]
        for policy, m in study["test_heldout"].items():
            lines.append(f"| {policy} | {m['ndcg@10']:.4f} | "
                         f"{m['rerank_rate']:.1%} | "
                         f"{m['mean_pairs_per_query']:.1f} |")
        boot = study["bootstrap_test_ndcg10"]
        lines += ["", "Paired bootstrap (nDCG@10): " + "; ".join(
            f"{name} {d['mean_diff']:+.4f} [{d['ci95_low']:+.4f}, "
            f"{d['ci95_high']:+.4f}], p_Holm={d['p_value_holm']:.4f}"
            for name, d in boot.items()) + ".",
                  f"Rerank latency (single query, depth "
                  f"{study['latency']['depth']}, "
                  f"{study['latency']['n_queries_timed']} queries): mean "
                  f"{study['latency']['rerank_single_query_ms']['mean_ms']:.1f} ms, "
                  f"p95 {study['latency']['rerank_single_query_ms']['p95_ms']:.1f} ms.",
                  ""]
    for dataset, pareto in results["pareto"].items():
        lines += [f"## Pareto frontier: {DATASET_SPECS[dataset]['label']} "
                  "(pair weight 50 units/pair)", "",
                  "| Policy | Mean cost units | nDCG@10 |",
                  "|---|---|---|"]
        for point in pareto["frontier_by_pair_weight"]["50"]:
            lines.append(f"| {point['policy']} | {point['cost']:.1f} | "
                         f"{point['ndcg@10']:.4f} |")
        lines.append("")
    lines += [f"Machine: {results['machine']['platform']}, "
              f"{results['machine']['cpu_count_logical']} logical CPUs, "
              f"Python {results['machine']['python']}. "
              f"Wall clock {results['wall_clock_s']:.1f} s "
              "(embedding/rerank-score cache hits excluded)."]
    return "\n".join(lines) + "\n"
