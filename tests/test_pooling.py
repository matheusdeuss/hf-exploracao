"""Testes unitários para pooling e normalização L2 (sem download de modelos)."""

from __future__ import annotations

import numpy as np
import pytest

from hf_exploracao.pooling import cls_pooling, l2_normalize, mean_pooling


def test_cls_pooling_2d_and_3d() -> None:
    single = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    assert np.allclose(cls_pooling(single), [1.0, 2.0])

    batch = np.array(
        [
            [[1.0, 2.0], [9.0, 9.0]],
            [[3.0, 4.0], [8.0, 8.0]],
        ],
        dtype=np.float32,
    )
    expected = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert np.allclose(cls_pooling(batch), expected)


def test_cls_pooling_rejects_empty_or_invalid_ndim() -> None:
    with pytest.raises(ValueError):
        cls_pooling(np.empty((0, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        cls_pooling(np.array([1.0, 2.0], dtype=np.float32))


def test_mean_pooling_ignores_padding_tokens() -> None:
    # Tokens de padding possuem valores absurdos (9999.0), mas mask=0 deve zerá-los.
    embeddings = np.array(
        [
            [[2.0, 4.0], [6.0, 8.0], [9999.0, -9999.0]],
            [[1.0, 3.0], [9999.0, 9999.0], [-9999.0, -9999.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int64)

    pooled = mean_pooling(embeddings, mask)
    expected = np.array([[4.0, 6.0], [1.0, 3.0]], dtype=np.float32)
    assert pooled.shape == (2, 2)
    assert np.allclose(pooled, expected)


def test_mean_pooling_2d_single_sequence() -> None:
    embeddings = np.array([[1.0, 2.0], [3.0, 6.0], [500.0, 500.0]], dtype=np.float32)
    mask = np.array([1, 1, 0], dtype=np.int64)

    pooled = mean_pooling(embeddings, mask)
    assert np.allclose(pooled, [2.0, 4.0])


def test_mean_pooling_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        mean_pooling(np.zeros((2, 3, 4)), np.ones((2, 2)))


def test_l2_normalize_unit_norm_and_zero_vector_safety() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(vec)
    assert np.allclose(normed, [0.6, 0.8])
    assert np.isclose(np.linalg.norm(normed), 1.0)

    batch = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed_batch = l2_normalize(batch)
    assert np.allclose(normed_batch[0], [0.6, 0.8])
    assert np.allclose(normed_batch[1], [0.0, 0.0])
    assert not np.isnan(normed_batch).any()
