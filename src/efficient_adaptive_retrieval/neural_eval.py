"""Neural dense baseline on BEIR SciFact: BM25 vs all-MiniLM-L6-v2.

Same protocol as the LSA study (``evaluate_real.py``): hyperparameters are
tuned on the SciFact *train* qrels (809 queries) and the held-out *test*
qrels (300 queries) are evaluated once with frozen settings. Additions over
the LSA study:

* a stronger dense stage (all-MiniLM-L6-v2, exact cosine search);
* union-candidate blend fusion (dense-only documents can enter), tuned
  alongside the BM25-candidate blend and equal-weight RRF;
* 5-fold cross-validation *within the tuning split* for the stability of
  the tuned blend weight and routing threshold;
* Holm-adjusted p-values and paired effect sizes across the comparisons;
* per-query error analysis for the union fusion.

Cost units are the same deterministic counts as the LSA study (BM25
postings visited + dense documents scored). Query-encoding latency is
batch-amortised and reported separately; it is not hidden inside the
dense-scan latency.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from beir_real import (
    ROUTING_FEATURES,
    BM25Index,
    QueryRun,
    bootstrap_mean_ci,
    download_dataset,
    load_beir,
    paired_bootstrap,
    query_metrics,
    rrf_fuse,
    tokenize,
)
from efficient_adaptive_retrieval.config import ExperimentConfig
from efficient_adaptive_retrieval.dense import ExactDenseIndex, make_encoder, union_blend_fuse
from efficient_adaptive_retrieval.logging_utils import get_logger
from efficient_adaptive_retrieval.stats import (
    cohens_d_paired,
    holm_bonferroni,
    kfold_indices,
    mean_sd,
)

logger = get_logger("neural_eval")

Ranking = list[tuple[str, float]]
ALPHA_GRID = tuple(round(0.05 * i, 2) for i in range(21))  # 0.00 .. 1.00
LAMBDA_GRID = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)


def _blend_bm25_candidates(run: QueryRun, alpha: float) -> Ranking:
    from beir_real import blend_fuse

    return blend_fuse(run.bm25, run.dense, alpha=alpha)


def policy_ranking(run: QueryRun, policy: str, alpha: float, tau: float,
                   route_feature: str = "margin") -> Ranking:
    """Ranking for one query under a named policy (oracle handled by caller)."""
    if policy == "bm25":
        return run.bm25
    if policy == "dense":
        return run.dense
    if policy == "rrf":
        return rrf_fuse([run.bm25, run.dense])
    if policy == "blend":
        return _blend_bm25_candidates(run, alpha)
    if policy == "union":
        return union_blend_fuse(run.bm25, run.dense, alpha=alpha)
    if policy == "adaptive":
        if ROUTING_FEATURES[route_feature](run) >= tau:
            return run.bm25
        return union_blend_fuse(run.bm25, run.dense, alpha=alpha)
    raise ValueError(f"unknown policy {policy!r}")


def _escalates(run: QueryRun, policy: str, tau: float, route_feature: str) -> bool:
    if policy in ("dense", "rrf", "blend", "union"):
        return True
    if policy == "adaptive":
        return ROUTING_FEATURES[route_feature](run) < tau
    return False


def evaluate(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
             policy: str, corpus_size: int, alpha: float = 0.5, tau: float = 0.0,
             route_feature: str = "margin") -> dict[str, Any]:
    """Mean metrics + deterministic cost for one policy on one split."""
    per_query: list[dict[str, float]] = []
    costs: list[float] = []
    escalated = 0
    for qid, rels in qrels.items():
        run = runs[qid]
        if policy == "oracle":
            bm = query_metrics([d for d, _ in run.bm25], rels)
            fu_ranked = union_blend_fuse(run.bm25, run.dense, alpha=alpha)
            fu = query_metrics([d for d, _ in fu_ranked], rels)
            if fu["ndcg@10"] > bm["ndcg@10"]:
                escalated += 1
                per_query.append(fu)
                costs.append(run.postings + corpus_size)
            else:
                per_query.append(bm)
                costs.append(run.postings)
            continue
        ranked = policy_ranking(run, policy, alpha, tau, route_feature)
        per_query.append(query_metrics([d for d, _ in ranked], rels))
        esc = _escalates(run, policy, tau, route_feature)
        escalated += int(esc)
        costs.append(run.postings + corpus_size if esc else
                     (corpus_size if policy == "dense" else run.postings))
        if policy == "dense":
            costs[-1] = corpus_size
    out: dict[str, Any] = {
        k: float(np.mean([m[k] for m in per_query])) for k in per_query[0]
    }
    out.update({
        "n_queries": len(per_query),
        "mean_cost_units": float(np.mean(costs)),
        "escalation_rate": escalated / len(per_query) if per_query else 0.0,
    })
    return out


def per_query_ndcg(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                   policy: str, alpha: float, tau: float,
                   route_feature: str = "margin") -> np.ndarray:
    values = []
    for qid, rels in qrels.items():
        run = runs[qid]
        if policy == "oracle":
            bm = query_metrics([d for d, _ in run.bm25], rels)["ndcg@10"]
            fu = query_metrics(
                [d for d, _ in union_blend_fuse(run.bm25, run.dense, alpha=alpha)],
                rels)["ndcg@10"]
            values.append(max(bm, fu))
        else:
            ranked = policy_ranking(run, policy, alpha, tau, route_feature)
            values.append(query_metrics([d for d, _ in ranked], rels)["ndcg@10"])
    return np.array(values)


def tune_alpha(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
               corpus_size: int, policy: str) -> tuple[float, list[dict[str, float]]]:
    """Grid-search the blend weight for ``blend`` or ``union`` on tuning data."""
    rows = [{"alpha": a,
             "ndcg@10": evaluate(runs, qrels, policy, corpus_size, alpha=a)["ndcg@10"]}
            for a in ALPHA_GRID]
    best = max(rows, key=lambda r: r["ndcg@10"])
    return float(best["alpha"]), rows


def tune_tau(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
             corpus_size: int, alpha: float, lam: float,
             route_feature: str = "margin") -> tuple[float, list[dict[str, float]]]:
    """Grid-search the routing threshold by utility = nDCG - lam * escalation."""
    feat = ROUTING_FEATURES[route_feature]
    values = np.array(sorted(feat(r) for r in runs.values()))
    grid = [float(values[0] - 1e-9)] + [
        float(np.quantile(values, q)) + 1e-9
        for q in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    rows = []
    for tau in grid:
        m = evaluate(runs, qrels, "adaptive", corpus_size, alpha=alpha, tau=tau,
                     route_feature=route_feature)
        rows.append({"tau": tau, "ndcg@10": m["ndcg@10"],
                     "escalation_rate": m["escalation_rate"],
                     "utility": m["ndcg@10"] - lam * m["escalation_rate"]})
    best = max(rows, key=lambda r: (r["utility"], -r["escalation_rate"]))
    return float(best["tau"]), rows


def cross_validate(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                   corpus_size: int, config: ExperimentConfig) -> dict[str, Any]:
    """K-fold CV inside the tuning split.

    Each fold tunes (alpha_union, tau) on the other folds and evaluates the
    frozen settings on the held fold, so the spread of chosen hyperparameters
    and of held-fold scores is visible instead of a single point estimate.
    """
    qids = list(qrels)
    folds = []
    for fold_no, (train_idx, test_idx) in enumerate(
            kfold_indices(len(qids), config.cv_folds, seed=config.seed)):
        train_q = {qids[i]: qrels[qids[i]] for i in train_idx}
        test_q = {qids[i]: qrels[qids[i]] for i in test_idx}
        train_runs = {q: runs[q] for q in train_q}
        alpha, _ = tune_alpha(train_runs, train_q, corpus_size, "union")
        tau, _ = tune_tau(train_runs, train_q, corpus_size, alpha, config.lam)
        fold: dict[str, Any] = {"fold": fold_no, "n_held": len(test_q),
                                "tuned_alpha_union": alpha, "tuned_tau": tau}
        for policy in ("bm25", "dense", "union", "adaptive", "oracle"):
            fold[policy] = evaluate(runs, test_q, policy, corpus_size,
                                    alpha=alpha, tau=tau)
        folds.append(fold)
        logger.info("CV fold %d: alpha=%.2f tau=%.4f held nDCG bm25=%.4f "
                    "union=%.4f adaptive=%.4f", fold_no, alpha, tau,
                    fold["bm25"]["ndcg@10"], fold["union"]["ndcg@10"],
                    fold["adaptive"]["ndcg@10"])
    summary = {
        policy: mean_sd([f[policy]["ndcg@10"] for f in folds])
        for policy in ("bm25", "dense", "union", "adaptive", "oracle")
    }
    summary["tuned_alpha_union"] = mean_sd([f["tuned_alpha_union"] for f in folds])
    summary["tuned_tau"] = mean_sd([f["tuned_tau"] for f in folds])
    summary["adaptive_escalation_rate"] = mean_sd(
        [f["adaptive"]["escalation_rate"] for f in folds])
    return {"n_folds": config.cv_folds, "seed": config.seed,
            "folds": folds, "summary_ndcg@10": summary}


def error_analysis(runs: dict[str, QueryRun], qrels: dict[str, dict[str, int]],
                   alpha: float) -> dict[str, Any]:
    """BM25/dense failure categories and union-fusion help/hurt per query."""
    cats = {"success@1": 0, "relevant_top10_not_top1": 0,
            "relevant_top100_not_top10": 0, "no_relevant_top100": 0}
    dense_cats = dict(cats)
    delta = {"helps": 0, "hurts": 0, "neutral": 0}
    rescuable = 0
    examples: dict[str, list[str]] = {k: [] for k in cats}
    worst_hurts: list[dict[str, Any]] = []

    def categorise(ranked: Ranking, rels: dict[str, int]) -> str:
        pos = [i for i, (d, _) in enumerate(ranked) if rels.get(d, 0) > 0]
        if pos and pos[0] == 0:
            return "success@1"
        if pos and pos[0] < 10:
            return "relevant_top10_not_top1"
        if pos:
            return "relevant_top100_not_top10"
        return "no_relevant_top100"

    for qid, rels in qrels.items():
        run = runs[qid]
        cat = categorise(run.bm25, rels)
        cats[cat] += 1
        dense_cats[categorise(run.dense, rels)] += 1
        if len(examples[cat]) < 5:
            examples[cat].append(qid)
        if cat == "no_relevant_top100" and any(
                rels.get(d, 0) > 0 for d, _ in run.dense[:10]):
            rescuable += 1
        bm = query_metrics([d for d, _ in run.bm25], rels)["ndcg@10"]
        fu = query_metrics(
            [d for d, _ in union_blend_fuse(run.bm25, run.dense, alpha=alpha)],
            rels)["ndcg@10"]
        key = "helps" if fu > bm + 1e-9 else ("hurts" if fu < bm - 1e-9 else "neutral")
        delta[key] += 1
        if fu - bm < -0.3:
            worst_hurts.append({"qid": qid, "bm25_ndcg@10": bm,
                                "union_ndcg@10": fu, "delta": fu - bm})
    n = len(qrels)
    return {
        "n_queries": n,
        "bm25_failure_categories": cats,
        "bm25_failure_category_rates": {k: v / n for k, v in cats.items()},
        "dense_failure_categories": dense_cats,
        "dense_failure_category_rates": {k: v / n for k, v in dense_cats.items()},
        "union_vs_bm25_per_query": delta,
        "bm25_candidate_failures_with_relevant_in_dense_top10": rescuable,
        "example_qids_per_bm25_category": examples,
        "worst_union_hurts_delta_lt_-0.3": sorted(
            worst_hurts, key=lambda r: r["delta"])[:10],
    }


def build_runs(bm25: BM25Index, dense_index: ExactDenseIndex, encoder: Any,
               queries: dict[str, str], top_k: int = 100
               ) -> tuple[dict[str, QueryRun], dict[str, float]]:
    """Run BM25 + neural dense for a query set, timing each stage."""
    qids = list(queries)
    t0 = time.perf_counter()
    query_emb = encoder.encode([queries[q] for q in qids])
    encode_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    dense_rankings = dense_index.search_batch(query_emb, top_k=top_k)
    scan_s = time.perf_counter() - t0
    runs: dict[str, QueryRun] = {}
    bm25_ms: list[float] = []
    for qid, dense_ranked in zip(qids, dense_rankings, strict=True):
        t0 = time.perf_counter()
        bm, visited, evidence, seen = bm25.search(queries[qid], top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        bm25_ms.append(elapsed_ms)
        margin = ((bm[0][1] - bm[1][1]) / bm[0][1]) if len(bm) >= 2 and bm[0][1] > 0 else 0.0
        runs[qid] = QueryRun(
            qid, bm, dense_ranked, margin, evidence, seen, visited,
            elapsed_ms, 1000 * scan_s / max(len(qids), 1),
            query_len=len(set(tokenize(queries[qid]))))
    timing = {
        "query_encode_ms_per_query_batch_amortised": 1000 * encode_s / max(len(qids), 1),
        "dense_scan_ms_per_query_batch_amortised": 1000 * scan_s / max(len(qids), 1),
        "bm25_mean_ms": float(np.mean(bm25_ms)),
        "bm25_p95_ms": float(np.percentile(bm25_ms, 95)),
    }
    return runs, timing


def run_neural_evaluation(config: ExperimentConfig) -> dict[str, Any]:
    """Full neural-baseline run; writes results/beir_scifact_neural.{json,md}."""
    t_start = time.perf_counter()
    data_dir = Path(config.data_dir)
    scifact = load_beir(download_dataset("scifact", data_dir))
    n_docs = len(scifact.doc_ids)
    logger.info("SciFact: %d docs, train %d queries, test %d queries",
                n_docs, len(scifact.qrels["train"]), len(scifact.qrels["test"]))

    bm25 = BM25Index(scifact.doc_ids, scifact.doc_texts)
    encoder = make_encoder(config.neural)
    dense_index, doc_encode_s = ExactDenseIndex.build(
        scifact.doc_ids, scifact.doc_texts, encoder)

    def subset(split: str) -> dict[str, str]:
        return {qid: scifact.queries[qid] for qid in scifact.qrels[split]}

    train_runs, train_timing = build_runs(
        bm25, dense_index, encoder, subset("train"), config.top_k)
    test_runs, test_timing = build_runs(
        bm25, dense_index, encoder, subset("test"), config.top_k)

    alpha_blend, alpha_blend_grid = tune_alpha(
        train_runs, scifact.qrels["train"], n_docs, "blend")
    alpha_union, alpha_union_grid = tune_alpha(
        train_runs, scifact.qrels["train"], n_docs, "union")
    tau, tau_grid = tune_tau(
        train_runs, scifact.qrels["train"], n_docs, alpha_union, config.lam)
    logger.info("tuned on train: alpha_blend=%.2f alpha_union=%.2f tau=%.4f",
                alpha_blend, alpha_union, tau)

    alphas = {"blend": alpha_blend, "union": alpha_union,
              "adaptive": alpha_union, "oracle": alpha_union}
    results: dict[str, Any] = {
        "dataset": {
            "name": "BEIR SciFact",
            "source": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
            "corpus_docs": n_docs,
            "tuning_split": f"scifact train qrels, {len(scifact.qrels['train'])} queries",
            "test_split": f"scifact test qrels, {len(scifact.qrels['test'])} queries",
        },
        "dense_model": {
            "model_id": config.neural.model_id,
            "revision": config.neural.revision,
            "backend": config.neural.backend,
            "model_file_sha256": getattr(encoder, "model_sha256", ""),
            "embedding_dim": dense_index.dim,
            "max_seq_len": config.neural.max_seq_len,
            "pooling": "attention-masked mean pooling + L2 normalisation",
            "search": "exact brute-force cosine over the full corpus",
            "doc_encoding_wall_clock_s": doc_encode_s,
            "doc_encoding_ms_per_doc_batch_amortised": 1000 * doc_encode_s / n_docs,
        },
        "config": config.to_dict(),
        "tuned": {"alpha_blend_bm25_candidates": alpha_blend,
                  "alpha_union_candidates": alpha_union,
                  "tau_margin": tau, "lambda": config.lam},
        "alpha_grid_train_blend": alpha_blend_grid,
        "alpha_grid_train_union": alpha_union_grid,
        "tau_grid_train": tau_grid,
        "timing_train": train_timing,
        "timing_test": test_timing,
    }
    for split, runs in (("train_tuning", train_runs), ("test_heldout", test_runs)):
        qrels = scifact.qrels["train" if split == "train_tuning" else "test"]
        results[split] = {
            policy: evaluate(runs, qrels, policy, n_docs,
                             alpha=alphas.get(policy, 0.5), tau=tau)
            for policy in ("bm25", "dense", "rrf", "blend", "union",
                           "adaptive", "oracle")
        }

    test = results["test_heldout"]
    results["cost_saving_test"] = {
        "adaptive_vs_always_union_pct": 100 * (
            1 - test["adaptive"]["mean_cost_units"] / test["union"]["mean_cost_units"]),
        "adaptive_vs_always_dense_pct": 100 * (
            1 - test["adaptive"]["mean_cost_units"] / test["dense"]["mean_cost_units"]),
    }
    results["lambda_sensitivity_train"] = []
    for lam in LAMBDA_GRID:
        best = max(tau_grid, key=lambda r: r["ndcg@10"] - lam * r["escalation_rate"])
        results["lambda_sensitivity_train"].append(
            {"lambda": lam, "best_tau": best["tau"],
             "train_ndcg@10": best["ndcg@10"],
             "train_escalation_rate": best["escalation_rate"]})
    results["cross_validation_train"] = cross_validate(
        train_runs, scifact.qrels["train"], n_docs, config)

    pq = {pol: per_query_ndcg(test_runs, scifact.qrels["test"], pol,
                              alphas.get(pol, 0.5), tau)
          for pol in ("bm25", "dense", "rrf", "blend", "union", "adaptive", "oracle")}
    comparisons = [("dense", "bm25"), ("union", "bm25"), ("blend", "bm25"),
                   ("rrf", "bm25"), ("adaptive", "bm25"), ("adaptive", "union"),
                   ("oracle", "bm25"), ("union", "dense")]
    paired = {f"{a}_minus_{b}": paired_bootstrap(
        pq[a], pq[b], n_boot=config.n_bootstrap, seed=config.seed)
        for a, b in comparisons}
    adjusted = holm_bonferroni({k: v["p_value"] for k, v in paired.items()})
    for name, stats in paired.items():
        a, b = name.split("_minus_")
        stats["p_value_holm"] = adjusted[name]
        stats["cohens_d_paired"] = cohens_d_paired(pq[a], pq[b])
    results["bootstrap_test_ndcg10"] = {
        "mean_ci95": {pol: bootstrap_mean_ci(v, n_boot=config.n_bootstrap,
                                             seed=config.seed)
                      for pol, v in pq.items()},
        "paired_diffs": paired,
    }

    results["routing_feature_ablation"] = {}
    for feat in ROUTING_FEATURES:
        f_tau, _ = tune_tau(train_runs, scifact.qrels["train"], n_docs,
                            alpha_union, config.lam, route_feature=feat)
        results["routing_feature_ablation"][feat] = {
            "tuned_tau_train": f_tau,
            "train": evaluate(train_runs, scifact.qrels["train"], "adaptive",
                              n_docs, alpha=alpha_union, tau=f_tau, route_feature=feat),
            "test": evaluate(test_runs, scifact.qrels["test"], "adaptive",
                             n_docs, alpha=alpha_union, tau=f_tau, route_feature=feat),
        }
    results["error_analysis_test"] = error_analysis(
        test_runs, scifact.qrels["test"], alpha_union)
    results["error_analysis_train"] = error_analysis(
        train_runs, scifact.qrels["train"], alpha_union)
    results["wall_clock_s"] = time.perf_counter() - t_start

    out_dir = Path(config.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "beir_scifact_neural.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path = out_dir / "beir_scifact_neural.md"
    md_path.write_text(render_markdown(results), encoding="utf-8")
    logger.info("wrote %s and %s (wall clock %.1f s)",
                json_path, md_path, results["wall_clock_s"])
    return results


def _row(name: str, m: dict[str, Any]) -> str:
    return (f"| {name} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['recall@100']:.4f} | {m['success@1']:.4f} | {m['mrr@10']:.4f} | "
            f"{m['escalation_rate']:.1%} | {m['mean_cost_units']:.1f} |")


_HEADER = ("| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | "
           "Escalated | Mean cost units |\n|---|---|---|---|---|---|---|---|")


def render_markdown(results: dict[str, Any]) -> str:
    """Markdown tables for the neural run (generated, not hand-edited)."""
    dm, tuned, test = results["dense_model"], results["tuned"], results["test_heldout"]
    lines = [
        "# Neural Dense Baseline — BEIR SciFact (actual run)",
        "",
        f"Dense = {dm['model_id']} @ {dm['revision'][:12]} via the "
        f"{dm['backend']} backend, {dm['embedding_dim']} dims, exact cosine. "
        f"Tuned on SciFact train (809 queries): alpha_blend="
        f"{tuned['alpha_blend_bm25_candidates']:.2f}, alpha_union="
        f"{tuned['alpha_union_candidates']:.2f}, tau={tuned['tau_margin']:.4f} "
        f"(lambda={tuned['lambda']}). Held-out test: 300 queries, frozen settings.",
        "",
        "## Held-out test split (frozen thresholds)", "", _HEADER,
        _row("bm25_only", test["bm25"]),
        _row("dense_minilm_only", test["dense"]),
        _row("hybrid_rrf", test["rrf"]),
        _row(f"blend_bm25_candidates_a={tuned['alpha_blend_bm25_candidates']:.2f}",
             test["blend"]),
        _row(f"union_blend_a={tuned['alpha_union_candidates']:.2f}", test["union"]),
        _row(f"adaptive_margin_tau={tuned['tau_margin']:.4f}", test["adaptive"]),
        _row("oracle_routing_upper_bound", test["oracle"]),
        "",
        "## Tuning split (thresholds selected here)", "", _HEADER,
    ]
    for policy in ("bm25", "dense", "rrf", "blend", "union", "adaptive", "oracle"):
        lines.append(_row(policy, results["train_tuning"][policy]))
    cv = results["cross_validation_train"]["summary_ndcg@10"]
    lines += ["", "## Cross-validation within the tuning split "
              f"({results['cross_validation_train']['n_folds']} folds, "
              "hyperparameters re-tuned per fold)", "",
              "| Policy | Held-fold nDCG@10 mean ± sd |", "|---|---|"]
    for policy in ("bm25", "dense", "union", "adaptive", "oracle"):
        lines.append(f"| {policy} | {cv[policy]['mean']:.4f} ± {cv[policy]['sd']:.4f} |")
    lines.append(f"| tuned alpha_union | {cv['tuned_alpha_union']['mean']:.2f} "
                 f"± {cv['tuned_alpha_union']['sd']:.2f} |")
    lines.append(f"| tuned tau | {cv['tuned_tau']['mean']:.4f} "
                 f"± {cv['tuned_tau']['sd']:.4f} |")
    lines.append(f"| adaptive escalation rate | "
                 f"{cv['adaptive_escalation_rate']['mean']:.1%} "
                 f"± {cv['adaptive_escalation_rate']['sd']:.1%} |")
    boot = results["bootstrap_test_ndcg10"]
    lines += ["", "## Statistical significance (paired bootstrap over test queries, "
              f"{results['config']['n_bootstrap']:,} resamples, seed "
              f"{results['config']['seed']})", "",
              "| Comparison (nDCG@10) | Mean diff | 95% CI | p | p (Holm) | Cohen's d |",
              "|---|---|---|---|---|---|"]
    for name, d in boot["paired_diffs"].items():
        lines.append(f"| {name} | {d['mean_diff']:+.4f} | "
                     f"[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | "
                     f"{d['p_value']:.4f} | {d['p_value_holm']:.4f} | "
                     f"{d['cohens_d_paired']:+.3f} |")
    lines += ["", "Policy nDCG@10 mean [95% CI]: " + "; ".join(
        f"{pol} {c['mean']:.4f} [{c['ci95_low']:.4f}, {c['ci95_high']:.4f}]"
        for pol, c in boot["mean_ci95"].items()) + "."]
    ea = results["error_analysis_test"]
    lines += ["", "## Error analysis (held-out test)", "",
              "| Category | BM25 | Dense (MiniLM) |", "|---|---|---|"]
    for cat in ea["bm25_failure_categories"]:
        lines.append(f"| {cat} | {ea['bm25_failure_categories'][cat]} "
                     f"({ea['bm25_failure_category_rates'][cat]:.1%}) | "
                     f"{ea['dense_failure_categories'][cat]} "
                     f"({ea['dense_failure_category_rates'][cat]:.1%}) |")
    fd = ea["union_vs_bm25_per_query"]
    lines += ["",
              f"Union fusion vs BM25 per query: helps {fd['helps']}, hurts "
              f"{fd['hurts']}, neutral {fd['neutral']} (of {ea['n_queries']}). "
              f"BM25 candidate failures with a relevant doc in dense top-10: "
              f"{ea['bm25_candidate_failures_with_relevant_in_dense_top10']}."]
    lines += ["", "## Routing-feature ablation (tuned on train, frozen for test)", "",
              "| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |",
              "|---|---|---|---|---|---|"]
    for feat, r in results["routing_feature_ablation"].items():
        lines.append(f"| {feat} | {r['tuned_tau_train']:.4f} | "
                     f"{r['train']['escalation_rate']:.1%} | {r['test']['ndcg@10']:.4f} | "
                     f"{r['test']['escalation_rate']:.1%} | "
                     f"{r['test']['mean_cost_units']:.1f} |")
    lines += ["", "Sensitivity to lambda (tuning split): " + "; ".join(
        f"lambda={r['lambda']}: tau={r['best_tau']:.3f}, "
        f"esc={r['train_escalation_rate']:.0%}, train nDCG@10={r['train_ndcg@10']:.4f}"
        for r in results["lambda_sensitivity_train"]) + "."]
    tt = results["timing_test"]
    lines += ["",
              f"Timing (test split, this machine): BM25 mean {tt['bm25_mean_ms']:.2f} ms "
              f"(p95 {tt['bm25_p95_ms']:.2f} ms); query encoding "
              f"{tt['query_encode_ms_per_query_batch_amortised']:.2f} ms/query and dense "
              f"scan {tt['dense_scan_ms_per_query_batch_amortised']:.2f} ms/query, both "
              f"batch-amortised; corpus encoding {dm['doc_encoding_wall_clock_s']:.1f} s "
              f"total. Full run wall clock {results['wall_clock_s']:.1f} s. "
              "Cost units are deterministic; latencies vary by machine."]
    return "\n".join(lines) + "\n"
