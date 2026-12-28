"""Reproducible neural-baseline run: BEIR SciFact, BM25 -> MiniLM routing.

Usage:
    pip install -e ".[neural-onnx]"     # or ".[neural]" for sentence-transformers
    python3 evaluate_neural.py          # downloads BEIR data + model if absent
    python3 evaluate_neural.py --backend sentence-transformers

Protocol matches evaluate_real.py: tune on SciFact train qrels (809
queries), evaluate the held-out test qrels (300 queries) once with frozen
settings; 5-fold cross-validation inside the tuning split. Writes
results/beir_scifact_neural.{json,md}. Equivalent CLI:
``adaptive-retrieval neural``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from efficient_adaptive_retrieval.config import load_config
from efficient_adaptive_retrieval.logging_utils import setup_logging
from efficient_adaptive_retrieval.neural_eval import run_neural_evaluation


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--backend", choices=["onnx", "sentence-transformers"], default=None)
    ap.add_argument("--lam", type=float, default=None,
                    help="escalation penalty in tuning utility")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)
    config = load_config(args.config)
    if args.data_dir is not None:
        config = replace(config, data_dir=args.data_dir)
    if args.lam is not None:
        config = replace(config, lam=args.lam)
    if args.backend is not None:
        config = replace(config, neural=replace(config.neural, backend=args.backend))
    results = run_neural_evaluation(config)
    test = results["test_heldout"]
    print("\nHeld-out test nDCG@10: " + ", ".join(
        f"{name}={test[name]['ndcg@10']:.4f}"
        for name in ("bm25", "dense", "rrf", "blend", "union", "adaptive", "oracle")))
    print("Wrote results/beir_scifact_neural.json and results/beir_scifact_neural.md")


if __name__ == "__main__":
    main()
