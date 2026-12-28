"""Reproducible real-data run: BEIR SciFact adaptive BM25 -> dense(LSA) routing.

Usage:
    pip install -r requirements.txt
    python3 evaluate_real.py                 # downloads data/ if needed, runs, writes results/
    python3 evaluate_real.py --data-dir data # explicit data location

Protocol (no test-set tuning):
  * Tuning split  = SciFact BEIR *train* qrels (809 queries; SciFact has no
    BEIR dev split). Routing threshold tau and the abstention threshold are
    selected here (abstention also uses NFCorpus *dev* queries as OOS).
  * Held-out test = SciFact BEIR *test* qrels (300 queries), evaluated once
    with frozen thresholds. OOS abstention is evaluated on NFCorpus *test*
    queries (323) against the SciFact corpus: real queries, different domain.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from beir_real import (
    ROUTING_FEATURES, BM25Index, LsaIndex, bootstrap_mean_ci, download_dataset,
    error_analysis, evaluate_policy, load_beir, paired_bootstrap,
    per_query_ndcg, run_queries, tune_abstain_threshold, tune_alpha, tune_tau,
)

ROOT = Path(__file__).parent


def fmt_row(name: str, m: dict) -> str:
    return (f"| {name} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['recall@100']:.4f} | {m['success@1']:.4f} | {m['mrr@10']:.4f} | "
            f"{m['escalation_rate']:.1%} | {m['mean_cost_units']:.1f} | "
            f"{m['mean_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |")


HEADER = ("| Policy | nDCG@10 | Recall@10 | Recall@100 | Success@1 | MRR@10 | "
          "Escalated | Mean cost units | Mean latency (ms) | p95 latency (ms) |\n"
          "|---|---|---|---|---|---|---|---|---|---|")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--lsa-dim", type=int, default=256)
    ap.add_argument("--lam", type=float, default=0.01,
                    help="escalation penalty in tuning utility")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    scifact = load_beir(download_dataset("scifact", args.data_dir))
    nfcorpus = load_beir(download_dataset("nfcorpus", args.data_dir))
    n_docs = len(scifact.doc_ids)
    print(f"SciFact corpus: {n_docs} docs, {len(scifact.queries)} queries; "
          f"train qrels {len(scifact.qrels['train'])} queries, "
          f"test qrels {len(scifact.qrels['test'])} queries")
    print(f"NFCorpus queries (OOS source): dev {len(nfcorpus.qrels['dev'])}, "
          f"test {len(nfcorpus.qrels['test'])}")

    bm25 = BM25Index(scifact.doc_ids, scifact.doc_texts)
    lsa = LsaIndex(scifact.doc_ids, scifact.doc_texts, dim=args.lsa_dim)
    print(f"BM25 vocab {len(bm25.postings)} terms; LSA vocab {len(lsa.vocab)} "
          f"(min_df=2), dim {args.lsa_dim}")

    def subset(qrels):
        return {qid: scifact.queries[qid] for qid in qrels}

    train_runs = run_queries(bm25, lsa, subset(scifact.qrels["train"]))
    test_runs = run_queries(bm25, lsa, subset(scifact.qrels["test"]))
    # OOS: NFCorpus queries searched against the SciFact corpus (evidence only
    # needs BM25, but run_queries keeps one code path; dense is unused here).
    oos_dev = run_queries(bm25, lsa, {qid: nfcorpus.queries[qid]
                                      for qid in nfcorpus.qrels["dev"]})
    oos_test = run_queries(bm25, lsa, {qid: nfcorpus.queries[qid]
                                       for qid in nfcorpus.qrels["test"]})

    alpha, alpha_grid = tune_alpha(train_runs, scifact.qrels["train"], n_docs)
    tau, tau_grid = tune_tau(train_runs, scifact.qrels["train"], n_docs,
                             lam=args.lam, alpha=alpha)
    abstain_t, abstain_bal = tune_abstain_threshold(
        [r.seen_fraction for r in train_runs.values()],
        [r.seen_fraction for r in oos_dev.values()])
    print(f"Tuned on train split: alpha (blend) = {alpha:.2f}, "
          f"tau (margin) = {tau:.2f}; abstain seen-fraction threshold = "
          f"{abstain_t:.4f} (tuning balanced accuracy {abstain_bal:.4f})")

    results = {"dataset": {
        "name": "BEIR SciFact (+ NFCorpus queries as cross-domain OOS)",
        "source": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "corpus_docs": n_docs,
        "tuning_split": f"scifact train qrels, {len(scifact.qrels['train'])} queries",
        "test_split": f"scifact test qrels, {len(scifact.qrels['test'])} queries",
        "oos_tuning": f"nfcorpus dev queries, {len(oos_dev)}",
        "oos_test": f"nfcorpus test queries, {len(oos_test)}",
        "lsa_dim": args.lsa_dim, "lsa_vocab_min_df2": len(lsa.vocab),
        "bm25_vocab": len(bm25.postings), "tuning_lambda": args.lam,
        "tuned_alpha": alpha, "tuned_tau_margin": tau,
        "tuned_abstain_seen_fraction": abstain_t,
    }, "alpha_grid_train": alpha_grid, "tau_grid_train": tau_grid}

    for split, runs, qrels in [("train_tuning", train_runs, scifact.qrels["train"]),
                               ("test_heldout", test_runs, scifact.qrels["test"])]:
        results[split] = {
            policy: evaluate_policy(runs, qrels, policy, tau=tau,
                                    corpus_size=n_docs, alpha=alpha)
            for policy in ("bm25", "dense", "rrf", "fusion", "adaptive", "oracle")
        }

    results["adaptive_tau_sweep_test_descriptive_only"] = [
        {"tau": t, **evaluate_policy(test_runs, scifact.qrels["test"], "adaptive",
                                     tau=t, corpus_size=n_docs, alpha=alpha)}
        for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)]
    test = results["test_heldout"]
    results["cost_saving_test"] = {
        "adaptive_vs_always_fusion_pct": 100 * (1 - test["adaptive"]["mean_cost_units"]
                                                / test["fusion"]["mean_cost_units"]),
        "adaptive_vs_always_dense_pct": 100 * (1 - test["adaptive"]["mean_cost_units"]
                                               / test["dense"]["mean_cost_units"]),
        "bm25_vs_always_fusion_pct": 100 * (1 - test["bm25"]["mean_cost_units"]
                                            / test["fusion"]["mean_cost_units"]),
    }
    results["abstention"] = {
        "threshold": abstain_t,
        "tuning_balanced_accuracy": abstain_bal,
        "test_in_scope_coverage": float(np.mean(
            [r.seen_fraction >= abstain_t for r in test_runs.values()])),
        "test_oos_abstention_rate": float(np.mean(
            [r.seen_fraction < abstain_t for r in oos_test.values()])),
        "train_in_scope_coverage": float(np.mean(
            [r.seen_fraction >= abstain_t for r in train_runs.values()])),
        "dev_oos_abstention_rate": float(np.mean(
            [r.seen_fraction < abstain_t for r in oos_dev.values()])),
        "seen_fraction_median_test_in_scope": float(np.median(
            [r.seen_fraction for r in test_runs.values()])),
        "seen_fraction_median_test_oos": float(np.median(
            [r.seen_fraction for r in oos_test.values()])),
    }
    # Paired bootstrap over held-out queries (seed fixed; 10k resamples).
    pq = {pol: per_query_ndcg(test_runs, scifact.qrels["test"], pol,
                              alpha=alpha, tau=tau)
          for pol in ("bm25", "dense", "rrf", "fusion", "adaptive", "oracle")}
    results["bootstrap_test_ndcg10"] = {
        "mean_ci95": {pol: bootstrap_mean_ci(v) for pol, v in pq.items()},
        "paired_diffs": {
            f"{a}_minus_{b}": paired_bootstrap(pq[a], pq[b])
            for a, b in [("fusion", "bm25"), ("adaptive", "bm25"),
                         ("adaptive", "fusion"), ("dense", "bm25"),
                         ("rrf", "bm25"), ("oracle", "bm25")]},
    }
    # Routing-feature ablation: threshold per feature tuned on train only,
    # frozen, then evaluated on test.
    results["routing_feature_ablation"] = {}
    for feat in ROUTING_FEATURES:
        f_tau, _ = tune_tau(train_runs, scifact.qrels["train"], n_docs,
                            lam=args.lam, alpha=alpha, route_feature=feat)
        results["routing_feature_ablation"][feat] = {
            "tuned_tau_train": f_tau,
            "train": evaluate_policy(train_runs, scifact.qrels["train"],
                                     "adaptive", tau=f_tau, corpus_size=n_docs,
                                     alpha=alpha, route_feature=feat),
            "test": evaluate_policy(test_runs, scifact.qrels["test"],
                                    "adaptive", tau=f_tau, corpus_size=n_docs,
                                    alpha=alpha, route_feature=feat),
        }
    # Sensitivity of the routing decision to the escalation penalty lambda,
    # computed from the tuning-split tau grid (no test data involved).
    results["lambda_sensitivity_train"] = []
    for lam in (0.0, 0.001, 0.002, 0.005, 0.01, 0.02):
        best = max(tau_grid, key=lambda r: r["ndcg@10"] - lam * r["escalation_rate"])
        results["lambda_sensitivity_train"].append(
            {"lambda": lam, "best_tau": best["tau"],
             "train_ndcg@10": best["ndcg@10"],
             "train_escalation_rate": best["escalation_rate"]})
    results["error_analysis_test"] = error_analysis(
        test_runs, scifact.qrels["test"], alpha=alpha)
    results["error_analysis_train"] = error_analysis(
        train_runs, scifact.qrels["train"], alpha=alpha)
    results["wall_clock_s"] = time.perf_counter() - t_start

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "beir_scifact.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Real-Data Results — BEIR SciFact (actual run of `evaluate_real.py`)",
        "",
        f"Corpus {n_docs} docs. Tuning: SciFact train qrels "
        f"({len(scifact.qrels['train'])} queries). Held-out: SciFact test qrels "
        f"({len(scifact.qrels['test'])} queries). Dense = TF-IDF + LSA "
        f"({args.lsa_dim} dims), not a neural embedding model. "
        f"Tuned alpha (blend) = {alpha:.2f}, tau (BM25 margin) = {tau:.2f} "
        f"(utility = nDCG@10 - {args.lam} * escalation rate, tuning split only).",
        "",
        "## Held-out test split (frozen thresholds)",
        "", HEADER,
        fmt_row("bm25_only", test["bm25"]),
        fmt_row("dense_lsa_only", test["dense"]),
        fmt_row("hybrid_rrf", test["rrf"]),
        fmt_row(f"always_fusion_blend_a={alpha:.2f}", test["fusion"]),
        fmt_row(f"adaptive_margin_tau={tau:.4f}", test["adaptive"]),
        fmt_row("oracle_routing_upper_bound", test["oracle"]),
        "",
        f"Cost saving (deterministic units = BM25 postings visited + dense docs "
        f"scored): adaptive vs always-fusion "
        f"{results['cost_saving_test']['adaptive_vs_always_fusion_pct']:.1f}%, "
        f"adaptive vs always-dense "
        f"{results['cost_saving_test']['adaptive_vs_always_dense_pct']:.1f}%.",
        "",
        "## Tuning split (for reference; thresholds selected here)",
        "", HEADER,
    ]
    for policy in ("bm25", "dense", "rrf", "fusion", "adaptive", "oracle"):
        lines.append(fmt_row(policy, results["train_tuning"][policy]))
    a = results["abstention"]
    boot = results["bootstrap_test_ndcg10"]
    lines += ["", "## Statistical significance (paired bootstrap, 10,000 resamples, seed 0)",
              "", "| Comparison (nDCG@10) | Mean diff | 95% CI | p |",
              "|---|---|---|---|"]
    for name, d in boot["paired_diffs"].items():
        lines.append(f"| {name} | {d['mean_diff']:+.4f} | "
                     f"[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | "
                     f"{d['p_value']:.4f} |")
    lines += ["", "Policy nDCG@10 mean [95% CI]: " + "; ".join(
        f"{pol} {c['mean']:.4f} [{c['ci95_low']:.4f}, {c['ci95_high']:.4f}]"
        for pol, c in boot["mean_ci95"].items()) + ".",
        "", "## Routing-feature ablation (threshold tuned on train, frozen for test)",
        "", "| Feature | Tuned tau | Train esc. | Test nDCG@10 | Test esc. | Test cost |",
        "|---|---|---|---|---|---|"]
    for feat, r in results["routing_feature_ablation"].items():
        lines.append(f"| {feat} | {r['tuned_tau_train']:.4f} | "
                     f"{r['train']['escalation_rate']:.1%} | {r['test']['ndcg@10']:.4f} | "
                     f"{r['test']['escalation_rate']:.1%} | "
                     f"{r['test']['mean_cost_units']:.1f} |")
    lines += ["", "Sensitivity to escalation penalty lambda (tuning split): "
              + "; ".join(f"lambda={r['lambda']}: tau={r['best_tau']:.3f}, "
                          f"esc={r['train_escalation_rate']:.0%}, "
                          f"train nDCG@10={r['train_ndcg@10']:.4f}"
                          for r in results["lambda_sensitivity_train"]) + "."]
    ea = results["error_analysis_test"]
    lines += ["", "## Error analysis (held-out test, BM25 failure categories)", "",
              "| Category | Queries | Rate |", "|---|---|---|"]
    for cat, cnt in ea["bm25_failure_categories"].items():
        lines.append(f"| {cat} | {cnt} | {ea['bm25_failure_category_rates'][cat]:.1%} |")
    fd = ea["fusion_vs_bm25_per_query"]
    lines += ["",
              f"Blend fusion vs BM25 per query: helps {fd['helps']}, hurts "
              f"{fd['hurts']}, neutral {fd['neutral']} (of {ea['n_queries']}). "
              f"Candidate-generation failures (no relevant doc in BM25 top-100) "
              f"with a relevant doc in dense top-10: "
              f"{ea['candidate_failures_rescuable_by_dense_top10']}."]
    lines += [
        "",
        "## Abstention (cross-domain OOS: NFCorpus queries vs SciFact corpus)",
        "",
        f"Seen-term-fraction threshold {a['threshold']:.4f} tuned on SciFact train + "
        f"NFCorpus dev (balanced accuracy {a['tuning_balanced_accuracy']:.4f}). "
        f"Held-out: in-scope coverage {a['test_in_scope_coverage']:.4f} "
        f"(SciFact test), OOS abstention {a['test_oos_abstention_rate']:.4f} "
        f"(NFCorpus test). Median seen-term fraction: in-scope "
        f"{a['seen_fraction_median_test_in_scope']:.4f}, OOS "
        f"{a['seen_fraction_median_test_oos']:.4f}.",
        "",
        f"Wall clock for full run (incl. indexing): {results['wall_clock_s']:.1f} s. "
        "Latency is wall-clock on the run machine and will vary; cost units are "
        "deterministic.",
    ]
    md = "\n".join(lines) + "\n"
    (out_dir / "beir_scifact.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Wrote {out_dir/'beir_scifact.json'} and {out_dir/'beir_scifact.md'}")


if __name__ == "__main__":
    main()
