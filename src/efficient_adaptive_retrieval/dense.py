"""Neural dense stage: transformer encoders and exact cosine search.

Two models are used: ``sentence-transformers/all-MiniLM-L6-v2``
(Apache-2.0, mean pooling) and, since 1.1.0, the stronger
``BAAI/bge-small-en-v1.5`` (MIT, CLS pooling, query instruction prefix;
see ``config.bge_small_config``). Two interchangeable backends produce
embeddings from the *same* published weights of whichever model is
configured:

* ``sentence-transformers`` — the reference library (pulls in PyTorch);
  install with ``pip install -e ".[neural]"``.
* ``onnx`` — the ``onnx/model.onnx`` export shipped in the same model
  repository, run with ONNX Runtime and the ``tokenizers`` library, with
  attention-masked mean pooling and L2 normalisation implemented here
  (that is the pooling configuration published in ``1_Pooling/config.json``
  for this model). Install with ``pip install -e ".[neural-onnx]"``.
  This avoids a multi-gigabyte PyTorch install; the recorded run states
  which backend produced its numbers.

Search is exact (brute-force cosine over the full corpus), matching the
LSA stage's protocol so the two dense stages are directly comparable.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from efficient_adaptive_retrieval.config import NeuralConfig
from efficient_adaptive_retrieval.logging_utils import get_logger

logger = get_logger("dense")


@runtime_checkable
class TextEncoder(Protocol):
    """Anything that maps texts to L2-normalised embedding rows."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array of unit vectors."""
        ...


def mean_pool(token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Attention-masked mean pooling over the sequence axis.

    ``token_embeddings``: ``(batch, seq, dim)``; ``attention_mask``:
    ``(batch, seq)`` with 1 for real tokens, 0 for padding.
    """
    if token_embeddings.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("expected (batch, seq, dim) embeddings and (batch, seq) mask")
    if token_embeddings.shape[:2] != attention_mask.shape:
        raise ValueError("embedding/mask batch or sequence dimensions disagree")
    mask = attention_mask.astype(np.float64)[..., None]
    summed = (token_embeddings.astype(np.float64) * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), 1e-9, None)
    return summed / counts


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero (never NaN)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
        squeeze = True
    else:
        squeeze = False
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    out = matrix / np.where(norms == 0.0, 1.0, norms)
    return (out[0] if squeeze else out).astype(np.float32)


def cls_pool(token_embeddings: np.ndarray) -> np.ndarray:
    """CLS-token pooling: the first token embedding of each sequence.

    This is the pooling configuration published in ``1_Pooling/config.json``
    for bge-small-en-v1.5 (``pooling_mode_cls_token: true``).
    """
    if token_embeddings.ndim != 3:
        raise ValueError("expected (batch, seq, dim) embeddings")
    return token_embeddings[:, 0, :].astype(np.float64)


class OnnxEncoder:
    """A BERT-family embedding model via its ONNX export (no PyTorch).

    Pooling follows ``config.pooling`` ("mean" for MiniLM, "cls" for bge),
    matching each model repository's published pooling configuration.
    """

    def __init__(self, config: NeuralConfig | None = None) -> None:
        self.config = config or NeuralConfig()
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "ONNX backend needs the neural-onnx extra: "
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
        self._tokenizer.enable_truncation(max_length=self.config.max_seq_len)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 0  # let ORT pick
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=options,
            providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self._session.get_inputs()}
        logger.info("ONNX model ready: %s (sha256 %s…)",
                    self.model_path.name, self.model_sha256[:12])

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        # Length-sorted batching minimises padding; order is restored after.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        rows: list[np.ndarray] = []
        bs = self.config.batch_size
        for start in range(0, len(sorted_texts), bs):
            batch = sorted_texts[start:start + bs]
            if len(sorted_texts) > 1000 and (start // bs) % 10 == 0:
                logger.info("encoding %d/%d texts", start, len(sorted_texts))
            encodings = self._tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids, "attention_mask": attention}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encodings], dtype=np.int64)
            token_embeddings = self._session.run(None, feeds)[0]
            pooled = (cls_pool(token_embeddings) if self.config.pooling == "cls"
                      else mean_pool(token_embeddings, attention))
            rows.append(l2_normalize(pooled))
        stacked = np.vstack(rows)
        restored = np.empty_like(stacked)
        restored[order] = stacked
        return restored


    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Encode queries, applying the configured instruction prefix."""
        prefix = self.config.query_prefix
        return self.encode([prefix + t for t in texts] if prefix else texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Encode documents, applying the configured document prefix."""
        prefix = self.config.doc_prefix
        return self.encode([prefix + t for t in texts] if prefix else texts)


# Backwards-compatible name from the MiniLM-only releases.
OnnxMiniLMEncoder = OnnxEncoder


class SentenceTransformersEncoder:
    """Embedding model via the sentence-transformers library (reference).

    Pooling is handled inside the library from the model repository's own
    configuration; instruction prefixes from ``NeuralConfig`` are applied
    here so both backends see identical input text.
    """

    def __init__(self, config: NeuralConfig | None = None) -> None:
        self.config = config or NeuralConfig()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "sentence-transformers backend needs the neural extra: "
                'pip install -e ".[neural]"'
            ) from exc
        self._model = SentenceTransformer(
            self.config.model_id, revision=self.config.revision,
            cache_folder=self.config.cache_dir)
        self._model.max_seq_length = self.config.max_seq_len
        self.model_sha256 = ""  # weights are managed by the library cache

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        emb = self._model.encode(
            texts, batch_size=self.config.batch_size,
            normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        prefix = self.config.query_prefix
        return self.encode([prefix + t for t in texts] if prefix else texts)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        prefix = self.config.doc_prefix
        return self.encode([prefix + t for t in texts] if prefix else texts)


def make_encoder(config: NeuralConfig) -> TextEncoder:
    """Build the encoder named by ``config.backend``."""
    if config.backend == "onnx":
        return OnnxEncoder(config)
    if config.backend == "sentence-transformers":
        return SentenceTransformersEncoder(config)
    raise ValueError(f"unknown backend {config.backend!r}")  # config validates first


class ExactDenseIndex:
    """Brute-force cosine search over precomputed document embeddings."""

    def __init__(self, doc_ids: list[str], doc_embeddings: np.ndarray) -> None:
        if len(doc_ids) != doc_embeddings.shape[0]:
            raise ValueError("doc_ids and doc_embeddings disagree in length")
        self.doc_ids = list(doc_ids)
        self.doc_emb = l2_normalize(doc_embeddings)
        self.dim = int(self.doc_emb.shape[1]) if self.doc_emb.size else 0

    @classmethod
    def build(cls, doc_ids: list[str], doc_texts: list[str],
              encoder: TextEncoder) -> tuple[ExactDenseIndex, float]:
        """Encode the corpus; returns (index, encoding wall-clock seconds)."""
        t0 = time.perf_counter()
        encode_docs = getattr(encoder, "encode_documents", encoder.encode)
        emb = encode_docs(doc_texts)
        elapsed = time.perf_counter() - t0
        logger.info("encoded %d documents in %.1f s (%.2f ms/doc, batch-amortised)",
                    len(doc_texts), elapsed, 1000 * elapsed / max(len(doc_texts), 1))
        return cls(doc_ids, emb), elapsed

    def search_vector(self, query_embedding: np.ndarray,
                      top_k: int = 100) -> list[tuple[str, float]]:
        sims = self.doc_emb @ l2_normalize(query_embedding)
        top = np.argsort(-sims, kind="stable")[:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in top]

    def search_batch(self, query_embeddings: np.ndarray,
                     top_k: int = 100) -> list[list[tuple[str, float]]]:
        sims = l2_normalize(query_embeddings) @ self.doc_emb.T
        out: list[list[tuple[str, float]]] = []
        for row in sims:
            top = np.argsort(-row, kind="stable")[:top_k]
            out.append([(self.doc_ids[i], float(row[i])) for i in top])
        return out


def union_blend_fuse(bm25_ranked: list[tuple[str, float]],
                     dense_ranked: list[tuple[str, float]],
                     alpha: float = 0.5, top_k: int = 100) -> list[tuple[str, float]]:
    """Score blend over the *union* of BM25 and dense candidates.

    ``alpha * (bm25 / top_bm25) + (1 - alpha) * max(dense_cosine, 0)`` where a
    document missing from one ranking contributes 0 from that term. Unlike
    ``beir_real.blend_fuse`` (BM25 candidates only), dense-only documents can
    enter the fused ranking — which matters once the dense stage is strong
    enough to find relevant documents BM25 missed.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    bm25_scores = dict(bm25_ranked)
    dense_scores = dict(dense_ranked)
    top = bm25_ranked[0][1] if bm25_ranked and bm25_ranked[0][1] else 1.0
    fused: dict[str, float] = defaultdict(float)
    for doc_id in set(bm25_scores) | set(dense_scores):
        fused[doc_id] = (alpha * bm25_scores.get(doc_id, 0.0) / top
                         + (1 - alpha) * max(dense_scores.get(doc_id, 0.0), 0.0))
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
