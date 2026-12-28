"""Dense-stage primitives with a fake encoder (no model download)."""

import numpy as np
import pytest

from efficient_adaptive_retrieval.dense import (
    ExactDenseIndex,
    TextEncoder,
    l2_normalize,
    mean_pool,
    union_blend_fuse,
)


def test_mean_pool_ignores_padding():
    emb = np.array([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]]])
    mask = np.array([[1, 1, 0]])
    assert mean_pool(emb, mask) == pytest.approx(np.array([[0.5, 0.5]]))


def test_mean_pool_shape_validation():
    with pytest.raises(ValueError):
        mean_pool(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        mean_pool(np.zeros((2, 3, 4)), np.zeros((2, 5)))


def test_l2_normalize_rows_and_zero_row():
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out[0] == pytest.approx([0.6, 0.8])
    assert out[1] == pytest.approx([0.0, 0.0])  # zero stays zero, not NaN
    assert l2_normalize(np.array([3.0, 4.0])).shape == (2,)


class FakeEncoder:
    """Deterministic bag-of-words hash encoder for tests."""

    def encode(self, texts):
        rows = []
        for text in texts:
            vec = np.zeros(16)
            for token in text.lower().split():
                vec[hash(token) % 16] += 1.0
            rows.append(vec)
        return l2_normalize(np.array(rows)) if rows else np.empty((0, 16), np.float32)


def test_fake_encoder_satisfies_protocol():
    assert isinstance(FakeEncoder(), TextEncoder)


def test_exact_dense_index_search():
    docs = ["cats sleep all day", "dogs bark loudly", "cats and dogs"]
    index, elapsed = ExactDenseIndex.build(["d1", "d2", "d3"], docs, FakeEncoder())
    assert elapsed >= 0 and index.dim == 16
    query = FakeEncoder().encode(["cats sleep"])[0]
    ranked = index.search_vector(query, top_k=2)
    assert len(ranked) == 2 and ranked[0][0] == "d1"
    batch = index.search_batch(FakeEncoder().encode(["dogs", "cats"]), top_k=1)
    assert batch[0][0][0] in ("d2", "d3")


def test_exact_dense_index_length_mismatch():
    with pytest.raises(ValueError):
        ExactDenseIndex(["a"], np.zeros((2, 4)))


def test_union_blend_lets_dense_only_docs_enter():
    bm25 = [("a", 10.0), ("b", 5.0)]
    dense = [("c", 0.9), ("a", 0.1)]
    fused = union_blend_fuse(bm25, dense, alpha=0.0)  # pure dense weight
    assert fused[0][0] == "c"
    fused = union_blend_fuse(bm25, dense, alpha=1.0)  # pure BM25 weight
    assert fused[0][0] == "a" and dict(fused)["c"] == 0.0
    assert {d for d, _ in union_blend_fuse(bm25, dense, alpha=0.5)} == {"a", "b", "c"}


def test_union_blend_alpha_validation_and_empty():
    with pytest.raises(ValueError):
        union_blend_fuse([], [], alpha=1.5)
    assert union_blend_fuse([], [("x", 0.5)], alpha=0.5) == [("x", 0.25)]
    assert union_blend_fuse([], [], alpha=0.5) == []
