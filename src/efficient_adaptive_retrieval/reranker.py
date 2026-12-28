"""Cross-encoder reranking stage (Study 5, added in 1.2.0).

A cross-encoder scores each (query, document) pair jointly, which is far
more expensive per candidate than a dense dot product but typically more
accurate. That cost/accuracy shape makes it the natural *third* stage for
the adaptive-routing question: BM25 first, dense fusion second, and pay
for reranking only when a cheap confidence signal says the fused ranking
is uncertain.

Model: ``cross-encoder/ms-marco-MiniLM-L6-v2`` (Apache-2.0, 6-layer BERT,
single relevance logit), run through the ONNX export shipped in the model
repository with the ``tokenizers`` library encoding query/document pairs
-- the same no-PyTorch route as the dense stages. Revision is pinned in
:mod:`.config`. Scores are raw logits (identity activation, per the model
config); ranking by logit and by sigmoid(logit) is identical.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from efficient_adaptive_retrieval.config import RerankerConfig
from efficient_adaptive_retrieval.logging_utils import get_logger

logger = get_logger("reranker")


@runtime_checkable
class PairScorer(Protocol):
    """Anything that scores (query, document) text pairs."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Return one relevance score per pair, higher is more relevant."""
        ...


def rerank_ranking(
    candidates: list[tuple[str, float]],
    scores: dict[str, float],
    depth: int,
) -> list[tuple[str, float]]:
    """Reorder the top-``depth`` candidates by reranker score.

    Candidates below ``depth`` keep their original order and scores after
    the reranked head, so Recall@100 is unchanged by construction and any
    nDCG@10 change comes only from reordering. Ties break by doc id for
    determinism. ``scores`` must cover every candidate in the head.
    """
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    head, tail = candidates[:depth], candidates[depth:]
    missing = [doc_id for doc_id, _ in head if doc_id not in scores]
    if missing:
        raise ValueError(f"reranker scores missing for {len(missing)} candidates")
    reranked = sorted(
        ((doc_id, float(scores[doc_id])) for doc_id, _ in head),
        key=lambda kv: (-kv[1], kv[0]),
    )
    return reranked + tail


class OnnxCrossEncoder:
    """MS MARCO MiniLM cross-encoder via its ONNX export (no PyTorch)."""

    def __init__(self, config: RerankerConfig | None = None) -> None:
        self.config = config or RerankerConfig()
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "ONNX reranker needs the neural-onnx extra: "
                'pip install -e ".[neural-onnx]"'
            ) from exc
        cache = Path(self.config.cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        logger.info("downloading %s@%s (onnx export) to %s",
                    self.config.model_id, self.config.revision, cache)
        model_path = hf_hub_download(
            self.config.model_id, "onnx/model.onnx",
            revision=self.config.revision, cache_dir=str(cache))
        tokenizer_path = hf_hub_download(
            self.config.model_id, "tokenizer.json",
            revision=self.config.revision, cache_dir=str(cache))
        self.model_path = Path(model_path)
        self.model_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        # Pair truncation: longest_first is the tokenizers default strategy
        # for pairs; the budget covers query + document jointly.
        self._tokenizer.enable_truncation(max_length=self.config.max_seq_len)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 0  # let ORT pick
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=options,
            providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        logger.info("ONNX cross-encoder ready: %s (sha256 %s...)",
                    self.model_path.name, self.model_sha256[:12])

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Score (query, document) pairs; returns raw relevance logits."""
        if not pairs:
            return np.empty(0, dtype=np.float64)
        # Length-sorted batching minimises padding; order is restored after.
        order = sorted(range(len(pairs)),
                       key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        sorted_pairs = [pairs[i] for i in order]
        chunks: list[np.ndarray] = []
        bs = self.config.batch_size
        for start in range(0, len(sorted_pairs), bs):
            batch = sorted_pairs[start:start + bs]
            if len(sorted_pairs) > 5000 and (start // bs) % 20 == 0:
                logger.info("scoring pairs %d/%d", start, len(sorted_pairs))
            encodings = self._tokenizer.encode_batch(batch)
            feeds: dict[str, np.ndarray] = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array(
                    [e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encodings], dtype=np.int64)
            logits = self._session.run(None, feeds)[0]
            chunks.append(np.asarray(logits, dtype=np.float64).reshape(len(batch), -1)[:, 0])
        stacked = np.concatenate(chunks)
        restored = np.empty_like(stacked)
        restored[order] = stacked
        return restored

    def score_query_candidates(
        self, query: str, doc_texts: list[str]
    ) -> tuple[np.ndarray, float]:
        """Score one query against candidate texts; (scores, wall seconds).

        This is the deployed single-query shape: all candidate pairs for
        one query in batched ONNX calls, timed end to end.
        """
        t0 = time.perf_counter()
        scores = self.score_pairs([(query, text) for text in doc_texts])
        return scores, time.perf_counter() - t0
