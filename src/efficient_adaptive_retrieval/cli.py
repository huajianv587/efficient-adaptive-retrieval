"""Command-line interface: ``adaptive-retrieval <command>``.

Commands: ``info``, ``demo`` (offline built-in corpus), ``synthetic``,
``beir`` (LSA stage), ``neural`` (MiniLM stage), ``cross`` (SciFact +
NFCorpus, LSA/MiniLM/bge stages, calibrated routing, latency
profiling), ``extended`` (Study 5: + ArguAna, cross-encoder reranking,
ablations, Pareto), ``figures``. The flat scripts (``evaluate.py``,
``evaluate_real.py``, ``evaluate_neural.py``,
``evaluate_cross_dataset.py``, ``evaluate_extended.py``) remain as
equivalent entry points.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from efficient_adaptive_retrieval import __version__
from efficient_adaptive_retrieval.config import ExperimentConfig, load_config
from efficient_adaptive_retrieval.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive-retrieval",
        description="Budget-aware hybrid retrieval experiments "
                    "(BM25 / LSA / MiniLM / bge with adaptive and "
                    "calibrated routing).")
    parser.add_argument("--version", action="version",
                        version=f"efficient-adaptive-retrieval {__version__}")
    parser.add_argument("--config", type=Path, default=None,
                        help="TOML/JSON experiment config (see config.example.toml)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="print version and the resolved configuration")

    p_syn = sub.add_parser("synthetic", help="run the synthetic prototype evaluation")
    p_syn.add_argument("--results-dir", default=None)

    p_beir = sub.add_parser("beir", help="BEIR SciFact with the LSA dense stage")
    p_beir.add_argument("--data-dir", default=None)
    p_beir.add_argument("--lsa-dim", type=int, default=None)
    p_beir.add_argument("--lam", type=float, default=None)

    p_neural = sub.add_parser("neural", help="BEIR SciFact with the MiniLM dense stage")
    p_neural.add_argument("--data-dir", default=None)
    p_neural.add_argument("--backend", choices=["onnx", "sentence-transformers"],
                          default=None)
    p_neural.add_argument("--lam", type=float, default=None)
    p_neural.add_argument("--cv-folds", type=int, default=None)

    p_cross = sub.add_parser(
        "cross", help="cross-dataset study: SciFact + NFCorpus, "
                      "LSA/MiniLM/bge stages, calibrated routing, profiling")
    p_cross.add_argument("--data-dir", default=None)
    p_cross.add_argument("--results-dir", default=None)
    p_cross.add_argument("--datasets", nargs="+",
                         choices=["scifact", "nfcorpus", "arguana"], default=None)
    p_cross.add_argument("--models", nargs="+",
                         choices=["lsa-256", "minilm-l6-v2", "bge-small-en-v1.5"],
                         default=None)
    p_cross.add_argument("--lam", type=float, default=None)
    p_cross.add_argument("--no-profile", action="store_true",
                         help="skip single-query latency profiling")

    p_demo = sub.add_parser(
        "demo", help="offline demo on a built-in corpus (no downloads)")
    p_demo.add_argument("--query", default=None,
                        help="query text (default: three built-in queries)")
    p_demo.add_argument("--tau", type=float, default=0.15,
                        help="routing threshold on the BM25 margin")
    p_demo.add_argument("--alpha", type=float, default=0.5,
                        help="fusion weight on BM25 when escalating")

    p_ext = sub.add_parser(
        "extended", help="Study 5: SciFact+NFCorpus+ArguAna, cross-encoder "
                         "reranking, ablations, Pareto analysis")
    p_ext.add_argument("--data-dir", default=None)
    p_ext.add_argument("--results-dir", default=None)
    p_ext.add_argument("--lam", type=float, default=None)
    p_ext.add_argument("--no-rerank", action="store_true",
                       help="skip the cross-encoder reranking stage")

    p_fig = sub.add_parser("figures", help="render figures from results/*.json")
    p_fig.add_argument("--results-dir", default=None)
    return parser


def _override(config: ExperimentConfig, **changes: object) -> ExperimentConfig:
    """Return a copy of ``config`` with non-None overrides applied."""
    from dataclasses import replace

    applied = {k: v for k, v in changes.items() if v is not None}
    return replace(config, **applied) if applied else config


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(args.log_level)
    config = load_config(args.config)

    if args.command == "info":
        print(f"efficient-adaptive-retrieval {__version__}")
        for key, value in config.to_dict().items():
            print(f"{key}: {value}")
        return 0

    if args.command == "synthetic":
        import evaluate as synthetic_evaluate

        synthetic_evaluate.main()
        return 0

    if args.command == "beir":
        config = _override(config, data_dir=args.data_dir,
                           lsa_dim=args.lsa_dim, lam=args.lam)
        import evaluate_real

        evaluate_real.main(["--data-dir", config.data_dir,
                            "--lsa-dim", str(config.lsa_dim),
                            "--lam", str(config.lam)])
        return 0

    if args.command == "neural":
        from dataclasses import replace

        config = _override(config, data_dir=args.data_dir, lam=args.lam,
                           cv_folds=args.cv_folds)
        if args.backend is not None:
            config = replace(config, neural=replace(config.neural, backend=args.backend))
        from efficient_adaptive_retrieval.neural_eval import run_neural_evaluation

        results = run_neural_evaluation(config)
        test = results["test_heldout"]
        logger.info("test nDCG@10: bm25=%.4f dense=%.4f union=%.4f adaptive=%.4f",
                    test["bm25"]["ndcg@10"], test["dense"]["ndcg@10"],
                    test["union"]["ndcg@10"], test["adaptive"]["ndcg@10"])
        return 0

    if args.command == "cross":
        config = _override(config, data_dir=args.data_dir,
                           results_dir=args.results_dir, lam=args.lam)
        from efficient_adaptive_retrieval.cross_dataset import (
            DATASET_SPECS,
            MODEL_SPECS,
            run_cross_dataset_evaluation,
        )

        results = run_cross_dataset_evaluation(
            config,
            datasets=tuple(args.datasets or DATASET_SPECS),
            models=tuple(args.models or MODEL_SPECS),
            profile=not args.no_profile)
        for key, combo in results["combos"].items():
            test = combo["test_heldout"]
            logger.info("%s test nDCG@10: bm25=%.4f union=%.4f adaptive=%.4f "
                        "calibrated=%.4f oracle=%.4f", key,
                        test["bm25"]["ndcg@10"], test["union"]["ndcg@10"],
                        test["adaptive"]["ndcg@10"],
                        test["calibrated_router_platt"]["ndcg@10"],
                        test["oracle"]["ndcg@10"])
        return 0

    if args.command == "demo":
        from efficient_adaptive_retrieval.demo import (
            DEMO_QUERIES,
            format_demo,
            run_demo,
        )

        queries = [args.query] if args.query else list(DEMO_QUERIES)
        for i, query in enumerate(queries):
            if i:
                print()
            print(format_demo(run_demo(query, tau=args.tau,
                                       alpha=args.alpha)))
        return 0

    if args.command == "extended":
        config = _override(config, data_dir=args.data_dir,
                           results_dir=args.results_dir, lam=args.lam)
        from efficient_adaptive_retrieval.extended import (
            run_extended_evaluation,
        )

        results = run_extended_evaluation(config, rerank=not args.no_rerank)
        for dataset, study in results["rerank_study"].items():
            test = study["test_heldout"]
            logger.info("%s rerank test nDCG@10: union=%.4f always=%.4f "
                        "adaptive=%.4f oracle=%.4f", dataset,
                        test["union_no_rerank"]["ndcg@10"],
                        test["rerank_always"]["ndcg@10"],
                        test["rerank_adaptive_margin"]["ndcg@10"],
                        test["rerank_oracle"]["ndcg@10"])
        return 0

    if args.command == "figures":
        from efficient_adaptive_retrieval.figures import make_figures

        for path in make_figures(args.results_dir or config.results_dir):
            print(path)
        return 0

    return 2  # pragma: no cover - argparse enforces the command set


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
