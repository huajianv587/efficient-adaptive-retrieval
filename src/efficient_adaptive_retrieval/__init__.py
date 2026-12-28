"""Efficient adaptive retrieval: budget-aware hybrid search.

Public surface: configuration (:mod:`.config`), statistics (:mod:`.stats`),
dense encoders (:mod:`.dense`), calibration/uncertainty
(:mod:`.calibration`), latency profiling (:mod:`.profiling`),
cross-dataset evaluation (:mod:`.cross_dataset`), figures
(:mod:`.figures`) and the command line interface (:mod:`.cli`). The
original flat modules (``adaptive_retrieval``, ``beir_real``, ``evaluate``,
``evaluate_real``) remain importable for backwards compatibility.
"""

from efficient_adaptive_retrieval.config import ExperimentConfig, load_config
from efficient_adaptive_retrieval.stats import (
    cohens_d_paired,
    holm_bonferroni,
    kfold_indices,
)

__version__ = "1.2.0"

__all__ = [
    "ExperimentConfig",
    "__version__",
    "cohens_d_paired",
    "holm_bonferroni",
    "kfold_indices",
    "load_config",
]
