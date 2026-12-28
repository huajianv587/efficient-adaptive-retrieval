"""Cross-dataset generalisation run: SciFact + NFCorpus, three dense stages.

Usage:
    pip install -e ".[neural-onnx]"
    python3 evaluate_cross_dataset.py            # full Study 4 + latency profile
    python3 evaluate_cross_dataset.py --no-profile
    python3 evaluate_cross_dataset.py --models minilm-l6-v2 bge-small-en-v1.5

Tunes alpha/tau and the calibrated router on each dataset's tuning split
(SciFact train 809 queries, NFCorpus dev 324), evaluates the held-out test
split once (300 / 323 queries), then applies each dataset's tuned settings
unchanged to the other dataset (transfer). Writes
results/beir_cross_dataset.{json,md}. Equivalent CLI:
``adaptive-retrieval cross``. Embeddings are cached under
data/embedding-cache/ (git-ignored) so reruns do not re-encode.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from efficient_adaptive_retrieval.config import load_config
from efficient_adaptive_retrieval.cross_dataset import (
    DATASET_SPECS,
    MODEL_SPECS,
    run_cross_dataset_evaluation,
)
from efficient_adaptive_retrieval.logging_utils import setup_logging


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--datasets", nargs="+", choices=list(DATASET_SPECS),
                    default=["scifact", "nfcorpus"])
    ap.add_argument("--models", nargs="+", choices=list(MODEL_SPECS),
                    default=list(MODEL_SPECS))
    ap.add_argument("--lam", type=float, default=None,
                    help="escalation penalty in tuning utility")
    ap.add_argument("--no-profile", action="store_true",
                    help="skip single-query latency profiling")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log_level)
    config = load_config(args.config)
    overrides = {k: v for k, v in (("data_dir", args.data_dir),
                                   ("results_dir", args.results_dir),
                                   ("lam", args.lam)) if v is not None}
    if overrides:
        config = replace(config, **overrides)
    results = run_cross_dataset_evaluation(
        config, datasets=tuple(args.datasets), models=tuple(args.models),
        profile=not args.no_profile)
    for key, combo in results["combos"].items():
        test = combo["test_heldout"]
        print(f"{key}: bm25={test['bm25']['ndcg@10']:.4f} "
              f"dense={test['dense']['ndcg@10']:.4f} "
              f"union={test['union']['ndcg@10']:.4f} "
              f"adaptive={test['adaptive']['ndcg@10']:.4f} "
              f"calibrated={test['calibrated_router_platt']['ndcg@10']:.4f} "
              f"oracle={test['oracle']['ndcg@10']:.4f}")
    print("Wrote results/beir_cross_dataset.json and results/beir_cross_dataset.md")


if __name__ == "__main__":
    main()
