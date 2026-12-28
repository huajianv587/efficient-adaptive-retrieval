"""Study 5 runner: ArguAna + cross-encoder reranking + ablations + Pareto.

Equivalent to ``adaptive-retrieval extended``. Downloads BEIR data and
model weights into the git-ignored ``data/`` directory on first run;
embeddings and reranker pair scores are cached there for reruns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from efficient_adaptive_retrieval.config import load_config  # noqa: E402
from efficient_adaptive_retrieval.extended import (  # noqa: E402
    run_extended_evaluation,
)
from efficient_adaptive_retrieval.logging_utils import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--no-rerank", action="store_true",
                        help="skip the cross-encoder reranking stage")
    args = parser.parse_args(argv)
    setup_logging("INFO")
    results = run_extended_evaluation(load_config(args.config),
                                      rerank=not args.no_rerank)
    for dataset, study in results["rerank_study"].items():
        test = study["test_heldout"]
        print(f"{dataset}: union={test['union_no_rerank']['ndcg@10']:.4f} "
              f"rerank_always={test['rerank_always']['ndcg@10']:.4f} "
              f"rerank_adaptive="
              f"{test['rerank_adaptive_margin']['ndcg@10']:.4f} "
              f"oracle={test['rerank_oracle']['ndcg@10']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
