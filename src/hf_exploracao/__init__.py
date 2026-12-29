"""Utilitários de pooling, similaridade, chunking e encoding para experimentos de NLP."""

from hf_exploracao.chunking import TextChunk, chunk_text_by_words, chunk_tokens
from hf_exploracao.pooling import cls_pooling, l2_normalize, mean_pooling
from hf_exploracao.similarity import (
    SearchResult,
    cosine_similarity,
    dot_product,
    similarity_matrix,
    top_k_search,
)

__all__ = [
    "SearchResult",
    "TextChunk",
    "chunk_text_by_words",
    "chunk_tokens",
    "cls_pooling",
    "cosine_similarity",
    "dot_product",
    "l2_normalize",
    "mean_pooling",
    "similarity_matrix",
    "top_k_search",
]
