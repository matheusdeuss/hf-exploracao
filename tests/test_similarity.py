"""Testes unitários para métricas de similaridade e busca semântica top-k."""

from __future__ import annotations

import numpy as np
import pytest

from hf_exploracao.pooling import l2_normalize
from hf_exploracao.similarity import (
    cosine_similarity,
    dot_product,
    similarity_matrix,
    top_k_search,
)


def test_cosine_similarity_properties() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    c = np.array([-2.0, 0.0, 0.0], dtype=np.float32)
    zero = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    assert np.isclose(cosine_similarity(a, a), 1.0)
    assert np.isclose(cosine_similarity(a, 10.0 * a), 1.0)  # invariante à escala
    assert np.isclose(cosine_similarity(a, b), 0.0)
    assert np.isclose(cosine_similarity(a, c), -1.0)
    assert cosine_similarity(a, zero) == 0.0


def test_dot_product_equals_cosine_after_l2_normalization() -> None:
    a = np.array([2.0, 5.0, -1.0], dtype=np.float32)
    b = np.array([1.0, 3.0, 4.0], dtype=np.float32)

    cos = cosine_similarity(a, b)
    dot_norm = dot_product(l2_normalize(a), l2_normalize(b))
    assert np.isclose(cos, dot_norm, atol=1e-6)
    assert not np.isclose(dot_product(a, b), cos)


def test_similarity_matrix_symmetry_and_diagonal() -> None:
    vectors = np.array(
        [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 2.0],
        ],
        dtype=np.float32,
    )
    mat = similarity_matrix(vectors, metric="cosine")
    assert mat.shape == (3, 3)
    assert np.allclose(mat, mat.T)
    assert np.allclose(np.diag(mat), [1.0, 1.0, 1.0])
    assert np.isclose(mat[0, 2], 0.0)


def test_top_k_search_ranking_and_edge_cases() -> None:
    docs = ["doc A", "doc B", "doc C"]
    doc_vecs = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    query = np.array([1.0, 0.1], dtype=np.float32)

    results = top_k_search(query, doc_vecs, docs, k=2, metric="cosine")
    assert [r.text for r in results] == ["doc A", "doc B"]
    assert results[0].score > results[1].score

    # k maior que o número de documentos retorna todos sem erro
    all_results = top_k_search(query, doc_vecs, docs, k=10, metric="cosine")
    assert len(all_results) == 3


def test_top_k_search_validations() -> None:
    with pytest.raises(ValueError):
        top_k_search(np.array([1.0, 0.0]), np.ones((2, 2)), ["apenas um"], k=1)
    with pytest.raises(ValueError):
        top_k_search(np.array([1.0, 0.0]), np.ones((2, 2)), ["a", "b"], k=0)
