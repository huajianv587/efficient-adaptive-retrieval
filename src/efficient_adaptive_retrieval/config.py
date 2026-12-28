"""Typed experiment configuration with TOML/JSON loading and validation.

Example (``config.example.toml`` at the repository root)::

    [experiment]
    lam = 0.01
    lsa_dim = 256
    seed = 0

    [neural]
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    backend = "onnx"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on 3.10
    tomllib = None  # type: ignore[assignment]

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned revision of the model repository used for the recorded neural run.
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Stronger dense stage added in 1.1.0: BAAI/bge-small-en-v1.5 (MIT licence,
# 384-dim, CLS pooling per its 1_Pooling/config.json, query instruction
# prefix per its model card). Revision pinned like MiniLM above.
BGE_SMALL_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_SMALL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Cross-encoder reranker added in 1.2.0 (Study 5): MS MARCO MiniLM-L6,
# Apache-2.0, ONNX export in the model repository, single relevance logit.
RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


@dataclass(frozen=True)
class NeuralConfig:
    """Settings for the neural dense stage."""

    model_id: str = MINILM_MODEL_ID
    revision: str = MINILM_REVISION
    backend: str = "onnx"  # "onnx" | "sentence-transformers"
    batch_size: int = 64
    max_seq_len: int = 256  # model card limit for all-MiniLM-L6-v2
    cache_dir: str = "data/model-cache"
    pooling: str = "mean"  # "mean" (MiniLM) | "cls" (bge); ONNX backend only
    query_prefix: str = ""  # instruction prefix prepended to queries (bge)
    doc_prefix: str = ""  # instruction prefix prepended to documents, if any

    def __post_init__(self) -> None:
        if self.backend not in ("onnx", "sentence-transformers"):
            raise ValueError(
                f"backend must be 'onnx' or 'sentence-transformers', got {self.backend!r}"
            )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 8 <= self.max_seq_len <= 512:
            raise ValueError("max_seq_len must be in [8, 512]")
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {self.pooling!r}")


def minilm_config(**overrides: object) -> NeuralConfig:
    """all-MiniLM-L6-v2 preset (mean pooling, no instruction prefix)."""
    return NeuralConfig(**overrides)  # type: ignore[arg-type]


def bge_small_config(**overrides: object) -> NeuralConfig:
    """bge-small-en-v1.5 preset (CLS pooling, query instruction prefix).

    ``max_seq_len`` defaults to 256 here -- the same truncation budget as the
    recorded MiniLM run, for comparability -- although the model itself
    accepts 512; pass ``max_seq_len=512`` to use the full window.
    """
    values: dict[str, object] = {
        "model_id": BGE_SMALL_MODEL_ID,
        "revision": BGE_SMALL_REVISION,
        "pooling": "cls",
        "query_prefix": BGE_QUERY_PREFIX,
        "max_seq_len": 256,
    }
    values.update(overrides)
    return NeuralConfig(**values)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment settings shared by the evaluation entry points."""

    data_dir: str = "data"
    results_dir: str = "results"
    lsa_dim: int = 256
    lam: float = 0.01  # escalation penalty: utility = nDCG@10 - lam * escalation_rate
    seed: int = 0
    n_bootstrap: int = 10_000
    cv_folds: int = 5
    top_k: int = 100
    neural: NeuralConfig = field(default_factory=NeuralConfig)

    def __post_init__(self) -> None:
        if self.lam < 0:
            raise ValueError("lam must be >= 0")
        if self.lsa_dim < 1:
            raise ValueError("lsa_dim must be >= 1")
        if self.n_bootstrap < 100:
            raise ValueError("n_bootstrap must be >= 100 for a usable CI")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if self.top_k < 10:
            raise ValueError("top_k must be >= 10 (nDCG@10 needs 10 results)")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            out[f.name] = (
                {nf.name: getattr(value, nf.name) for nf in fields(value)}
                if f.name == "neural"
                else value
            )
        return out


def _coerce(cls: type, values: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a TOML or JSON file.

    ``None`` returns the defaults that reproduce the recorded runs.
    Unknown keys are rejected so typos cannot silently change a run.
    """
    if path is None:
        return ExperimentConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".toml":
        if tomllib is None:  # pragma: no cover
            raise RuntimeError("TOML config needs Python 3.11+; use JSON instead")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported config format {path.suffix!r}; use .toml or .json")
    if not isinstance(raw, dict):
        raise ValueError("config root must be a table/object")
    experiment = dict(raw.get("experiment", {}))
    # Flat keys at the root are also accepted for convenience.
    for key, value in raw.items():
        if key not in ("experiment", "neural"):
            experiment.setdefault(key, value)
    neural = _coerce(NeuralConfig, dict(raw.get("neural", {})))
    return _coerce(ExperimentConfig, {**experiment, "neural": neural})


@dataclass(frozen=True)
class RerankerConfig:
    """Settings for the cross-encoder reranking stage (Study 5)."""

    model_id: str = RERANKER_MODEL_ID
    revision: str = RERANKER_REVISION
    batch_size: int = 128
    max_seq_len: int = 192  # query+document pair truncation budget
    cache_dir: str = "data/model-cache"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 32 <= self.max_seq_len <= 512:
            raise ValueError("max_seq_len must be in [32, 512]")
