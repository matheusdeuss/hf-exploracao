"""Métricas de similaridade vetorial e busca semântica top-k."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hf_exploracao.pooling import l2_normalize

Metric = Literal["cosine", "dot"]


@dataclass(frozen=True)
class SearchResult:
    """Item retornado por uma busca semântica top-k."""

    index: int
    text: str
    score: float


def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """Produto escalar (dot product) entre dois vetores 1D."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.ndim != 1 or vb.ndim != 1:
        raise ValueError(f"dot_product espera vetores 1D, recebido {va.shape} e {vb.shape}.")
    if va.shape != vb.shape:
        raise ValueError(f"Dimensões incompatíveis: {va.shape} vs {vb.shape}.")
    return float(np.dot(va, vb))


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Similaridade de cosseno entre dois vetores 1D no intervalo [-1, 1]."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.ndim != 1 or vb.ndim != 1:
        raise ValueError(
            f"cosine_similarity espera vetores 1D, recebido {va.shape} e {vb.shape}."
        )
    if va.shape != vb.shape:
        raise ValueError(f"Dimensões incompatíveis: {va.shape} vs {vb.shape}.")

    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a <= eps or norm_b <= eps:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def similarity_matrix(vectors: np.ndarray, metric: Metric = "cosine") -> np.ndarray:
    """Calcula a matriz (N, N) de similaridade par a par para um lote de vetores."""
    mat = np.asarray(vectors, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Esperada matriz 2D (N, D), recebido shape {mat.shape}.")
    if metric == "cosine":
        normed = l2_normalize(mat)
        return (normed @ normed.T).astype(np.float32)
    if metric == "dot":
        return (mat @ mat.T).astype(np.float32)
    raise ValueError(f"Métrica desconhecida: {metric!r}. Use 'cosine' ou 'dot'.")


def top_k_search(
    query_vector: np.ndarray,
    doc_vectors: np.ndarray,
    documents: Sequence[str],
    k: int = 3,
    metric: Metric = "cosine",
) -> list[SearchResult]:
    """Ranqueia os ``k`` documentos mais similares ao vetor de consulta."""
    q = np.asarray(query_vector, dtype=np.float32)
    docs = np.asarray(doc_vectors, dtype=np.float32)

    if q.ndim != 1:
        raise ValueError(f"query_vector deve ser 1D, recebido shape {q.shape}.")
    if docs.ndim != 2:
        raise ValueError(f"doc_vectors deve ser 2D (N, D), recebido shape {docs.shape}.")
    if docs.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimensão da query ({q.shape[0]}) difere da base ({docs.shape[1]})."
        )
    if len(documents) != docs.shape[0]:
        raise ValueError(
            f"Quantidade de textos ({len(documents)}) difere de doc_vectors ({docs.shape[0]})."
        )
    if k < 1:
        raise ValueError("k deve ser >= 1.")
    if docs.shape[0] == 0:
        return []

    if metric == "cosine":
        q_use = l2_normalize(q)
        docs_use = l2_normalize(docs)
    elif metric == "dot":
        q_use = q
        docs_use = docs
    else:
        raise ValueError(f"Métrica desconhecida: {metric!r}. Use 'cosine' ou 'dot'.")

    scores = docs_use @ q_use
    limit = min(k, len(documents))
    top_indices = np.argsort(-scores, kind="stable")[:limit]
    return [
        SearchResult(index=int(idx), text=documents[int(idx)], score=float(scores[int(idx)]))
        for idx in top_indices
    ]
