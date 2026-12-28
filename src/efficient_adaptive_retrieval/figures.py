"""Figures generated from the recorded result JSONs (never hand-drawn).

Requires the ``figures`` extra (matplotlib). Each figure states its data
source in the caption text saved alongside it in the README.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from efficient_adaptive_retrieval.logging_utils import get_logger

logger = get_logger("figures")


def _load(results_dir: Path, name: str) -> dict[str, Any] | None:
    path = results_dir / name
    if not path.exists():
        logger.warning("skipping figure input %s (not found)", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def make_figures(results_dir: str | Path = "results") -> list[Path]:
    """Render all figures whose input JSON exists; return written paths."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError('figures need the figures extra: pip install -e ".[figures]"') from exc

    results_dir = Path(results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    lsa = _load(results_dir, "beir_scifact.json")
    neural = _load(results_dir, "beir_scifact_neural.json")

    # 1) Cost vs quality (Pareto view) for both dense stages.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if lsa:
        labels = {"bm25": "BM25", "dense": "Dense LSA", "rrf": "RRF (LSA)",
                  "fusion": "Blend (LSA)", "adaptive": "Adaptive (LSA)",
                  "oracle": "Oracle (LSA)"}
        offsets = {"bm25": (3, 6), "adaptive": (3, -11), "oracle": (3, 3),
                   "dense": (3, 3), "rrf": (5, 3), "fusion": (5, -11)}
        for key, label in labels.items():
            m = lsa["test_heldout"][key]
            ax.scatter(m["mean_cost_units"], m["ndcg@10"], marker="o")
            ax.annotate(label, (m["mean_cost_units"], m["ndcg@10"]),
                        fontsize=7, xytext=offsets.get(key, (3, 3)),
                        textcoords="offset points")
    if neural:
        labels = {"dense": "Dense MiniLM", "rrf": "RRF (MiniLM)",
                  "blend": "Blend (MiniLM)", "union": "Union blend (MiniLM)",
                  "adaptive": "Adaptive (MiniLM)", "oracle": "Oracle (MiniLM)"}
        offsets = {"dense": (3, -9), "rrf": (-72, -11), "blend": (5, -13),
                   "union": (5, 5), "adaptive": (-68, 5), "oracle": (3, -9)}
        for key, label in labels.items():
            m = neural["test_heldout"][key]
            ax.scatter(m["mean_cost_units"], m["ndcg@10"], marker="s")
            ax.annotate(label, (m["mean_cost_units"], m["ndcg@10"]),
                        fontsize=7, xytext=offsets.get(key, (3, -9)),
                        textcoords="offset points")
    ax.set_xlim(2600, 9050)
    ax.set_xlabel("Mean cost units per query (postings visited + dense docs scored)")
    ax.set_ylabel("nDCG@10 (SciFact test, 300 queries)")
    ax.set_title("Cost vs quality by policy and dense stage")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out_dir / "cost_vs_ndcg.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)

    # 2) Paired-bootstrap differences vs BM25 (forest plot), neural run.
    if neural:
        diffs = neural["bootstrap_test_ndcg10"]["paired_diffs"]
        names = [n for n in diffs if n.endswith("_minus_bm25")]
        fig, ax = plt.subplots(figsize=(7, 0.55 * len(names) + 1.5))
        for i, name in enumerate(names):
            d = diffs[name]
            ax.errorbar(d["mean_diff"], i,
                        xerr=[[d["mean_diff"] - d["ci95_low"]],
                              [d["ci95_high"] - d["mean_diff"]]],
                        fmt="o", capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(names)), [n.replace("_minus_bm25", "") for n in names])
        ax.set_xlabel("Mean nDCG@10 difference vs BM25 (95% paired-bootstrap CI)")
        ax.set_title("MiniLM-stage policies vs BM25 (SciFact test)")
        ax.grid(alpha=0.3, axis="x")
        fig.tight_layout()
        path = out_dir / "bootstrap_diffs_neural.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    # 3) Lambda sensitivity on the tuning split, both stages.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for data, label, marker in ((lsa, "LSA stage", "o"), (neural, "MiniLM stage", "s")):
        if not data:
            continue
        rows = data["lambda_sensitivity_train"]
        ax.plot([r["lambda"] for r in rows],
                [r["train_escalation_rate"] for r in rows],
                marker=marker, label=label)
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_xlabel("Escalation penalty lambda (utility = nDCG@10 - lambda * escalation)")
    ax.set_ylabel("Tuned escalation rate (train split)")
    ax.set_title("How the tuned routing policy responds to the cost penalty")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "lambda_sensitivity.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)

    # 4) Failure categories, BM25 vs each dense stage.
    if neural:
        ea = neural["error_analysis_test"]
        cats = list(ea["bm25_failure_categories"])
        x = range(len(cats))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar([i - width / 2 for i in x],
               [ea["bm25_failure_category_rates"][c] for c in cats],
               width=width, label="BM25")
        ax.bar([i + width / 2 for i in x],
               [ea["dense_failure_category_rates"][c] for c in cats],
               width=width, label="Dense MiniLM")
        ax.set_xticks(list(x), [c.replace("_", "\n") for c in cats], fontsize=7)
        ax.set_ylabel("Fraction of test queries")
        ax.set_title("Best-relevant-document position by ranker (SciFact test)")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        path = out_dir / "error_categories.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)


    # 5) Cross-dataset study (1.1.0): test nDCG@10 by dataset x dense stage.
    cross = _load(results_dir, "beir_cross_dataset.json")
    if cross:
        combos = cross["combos"]
        datasets = ["scifact", "nfcorpus"]
        models = ["lsa-256", "minilm-l6-v2", "bge-small-en-v1.5"]
        policies = [("bm25", "BM25"), ("dense", "Dense only"),
                    ("union", "Union fusion"), ("adaptive", "Adaptive (margin)"),
                    ("calibrated_router_platt", "Calibrated router"),
                    ("oracle", "Oracle")]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
        for ax, dataset in zip(axes, datasets, strict=True):
            x = range(len(models))
            width = 0.8 / len(policies)
            for j, (policy, label) in enumerate(policies):
                values = [combos[f"{dataset}__{m}"]["test_heldout"][policy]["ndcg@10"]
                          for m in models]
                ax.bar([i + (j - len(policies) / 2 + 0.5) * width for i in x],
                       values, width=width, label=label)
            ax.set_xticks(list(x), [combos[f"{dataset}__{m}"]["dense_stage"]["label"]
                                    for m in models], fontsize=8)
            ax.set_title(combos[f"{dataset}__{models[0]}"]["dataset"]["label"]
                         + " test")
            ax.grid(alpha=0.3, axis="y")
        axes[0].set_ylabel("nDCG@10 (held-out test)")
        axes[0].legend(fontsize=7)
        fig.suptitle("Cross-dataset generalisation by dense stage and policy")
        fig.tight_layout()
        path = out_dir / "cross_dataset_ndcg.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

        # 6) Reliability diagram for the calibrated router (Platt), neural stages.
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
        for ax, dataset in zip(axes, datasets, strict=True):
            ax.plot([0, 1], [0, 1], color="black", linewidth=0.8,
                    linestyle="--", label="perfect calibration")
            for model_key, marker in (("minilm-l6-v2", "o"),
                                      ("bge-small-en-v1.5", "s")):
                cal = combos[f"{dataset}__{model_key}"]["calibration"]
                for kind, style in (("test_raw", ":"), ("test_platt", "-")):
                    bins = [b for b in cal[kind]["reliability_bins"] if b["count"]]
                    ax.plot([b["mean_predicted"] for b in bins],
                            [b["observed_rate"] for b in bins],
                            marker=marker, linestyle=style,
                            label=f"{model_key} {'raw' if kind == 'test_raw' else 'Platt'}")
            ax.set_xlabel("Mean predicted P(fusion helps)")
            ax.set_title(combos[f"{dataset}__minilm-l6-v2"]["dataset"]["label"]
                         + " test")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("Observed fraction where fusion helps")
        fig.suptitle("Routing-probability calibration (reliability diagram)")
        fig.tight_layout()
        path = out_dir / "calibration_reliability.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

        # 7) Single-query latency profile (mean, log scale) per neural combo.
        stages = [("bm25_search", "BM25"), ("query_encode_single", "Encode"),
                  ("dense_scan_exact", "Dense scan"),
                  ("fusion_union_blend", "Fusion"),
                  ("end_to_end_always_fuse", "E2E always"),
                  ("end_to_end_adaptive", "E2E adaptive")]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels, x = [], range(len(stages))
        width = 0.8 / 4
        combo_keys = [f"{ds}__{m}" for ds in datasets
                      for m in ("minilm-l6-v2", "bge-small-en-v1.5")]
        for j, key in enumerate(combo_keys):
            prof = combos[key]["latency_profile_test_queries"]
            values = [prof[stage]["mean_ms"] for stage, _ in stages]
            ax.bar([i + (j - 1.5) * width for i in x], values, width=width,
                   label=key.replace("__", " / "))
            labels.append(key)
        ax.set_xticks(list(x), [label for _, label in stages], fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("Mean single-query latency (ms, log scale)")
        ax.set_title("Latency profile by stage (batch=1, test queries)")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = out_dir / "latency_profile.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)


    # 8) Study 5 (1.2.0): three-dataset nDCG, rerank depth, Pareto frontier.
    extended = _load(results_dir, "beir_extended.json")
    if extended:
        combos = extended["combos"]
        datasets = ["scifact", "nfcorpus", "arguana"]
        models = ["lsa-256", "minilm-l6-v2", "bge-small-en-v1.5"]
        policies = [("bm25", "BM25"), ("dense", "Dense only"),
                    ("union", "Union fusion"), ("adaptive", "Adaptive (margin)"),
                    ("calibrated_router_platt", "Calibrated router"),
                    ("oracle", "Oracle")]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
        for ax, dataset in zip(axes, datasets, strict=True):
            x = range(len(models))
            width = 0.8 / len(policies)
            for j, (policy, label) in enumerate(policies):
                values = [combos[f"{dataset}__{m}"]["test_heldout"][policy]["ndcg@10"]
                          for m in models]
                ax.bar([i + (j - len(policies) / 2 + 0.5) * width for i in x],
                       values, width=width, label=label)
            ax.set_xticks(list(x),
                          [combos[f"{dataset}__{m}"]["dense_stage"]["label"]
                           for m in models], fontsize=7, rotation=18)
            ax.set_title(combos[f"{dataset}__{models[0]}"]["dataset"]["label"]
                         + " held-out")
            ax.grid(alpha=0.3, axis="y")
        axes[0].set_ylabel("nDCG@10 (held-out)")
        axes[0].legend(fontsize=7)
        fig.suptitle("Three-dataset generalisation by dense stage and policy")
        fig.tight_layout()
        path = out_dir / "three_dataset_ndcg.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

        # 9) Rerank depth ablation + adaptive/always/oracle points.
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for dataset, marker in zip(datasets, ("o", "s", "^"), strict=True):
            study = extended["rerank_study"][dataset]
            rows = study["depth_ablation_test"]
            ax.plot([r["pairs_per_query"] for r in rows],
                    [r["ndcg@10"] for r in rows], marker=marker,
                    label=f"{dataset} always-rerank depth")
            for policy, sym in (("rerank_adaptive_margin", "*"),
                                ("rerank_oracle", "x")):
                m = study["test_heldout"][policy]
                ax.scatter(m["mean_pairs_per_query"], m["ndcg@10"],
                           marker=sym, s=110,
                           label=f"{dataset} {policy.replace('rerank_', '')}")
        ax.set_xlabel("Mean reranked pairs per query")
        ax.set_ylabel("nDCG@10 (held-out)")
        ax.set_title("Cross-encoder reranking: quality vs pairs scored")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = out_dir / "rerank_depth.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

        # 10) Pareto frontier per dataset (pair weight 50 units/pair).
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=False)
        for ax, dataset in zip(axes, datasets, strict=True):
            frontier = extended["pareto"][dataset]["frontier_by_pair_weight"]["50"]
            ax.plot([pt["cost"] for pt in frontier],
                    [pt["ndcg@10"] for pt in frontier], marker="o")
            for pt in frontier:
                ax.annotate(pt["policy"].split(":")[-1],
                            (pt["cost"], pt["ndcg@10"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
            ax.set_xlabel("Mean cost units/query (pair = 50 units)")
            ax.set_title(dataset)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("nDCG@10 (held-out)")
        fig.suptitle("Latency/cost Pareto frontier by dataset "
                     "(oracle policies excluded)")
        fig.tight_layout()
        path = out_dir / "pareto_frontier.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    logger.info("wrote %d figures to %s", len(written), out_dir)
    return written
