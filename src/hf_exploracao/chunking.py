"""Chunking com janela deslizante e sobreposição (overlap) para textos longos."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """Fatia de uma sequência de tokens com metadados de posição."""

    index: int
    text: str
    start_token: int
    end_token: int
    token_count: int


def chunk_tokens(
    tokens: Sequence[str],
    chunk_size: int,
    overlap: int = 0,
    joiner: str = " ",
) -> list[TextChunk]:
    """Divide uma sequência de tokens em janelas fixas com overlap opcional.

    Args:
        tokens: Sequência de palavras ou subwords.
        chunk_size: Número máximo de tokens por chunk (> 0).
        overlap: Quantidade de tokens repetidos entre chunks consecutivos
            (0 <= overlap < chunk_size).
        joiner: Separador usado ao reconstruir o texto de cada chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve satisfazer 0 <= overlap < chunk_size.")
    if not tokens:
        return []

    step = chunk_size - overlap
    chunks: list[TextChunk] = []
    start = 0
    total = len(tokens)

    while start < total:
        end = min(start + chunk_size, total)
        slice_tokens = tokens[start:end]
        chunks.append(
            TextChunk(
                index=len(chunks),
                text=joiner.join(slice_tokens),
                start_token=start,
                end_token=end,
                token_count=len(slice_tokens),
            )
        )
        if end == total:
            break
        start += step

    return chunks


def chunk_text_by_words(text: str, chunk_size: int, overlap: int = 0) -> list[TextChunk]:
    """Divide um texto em chunks baseados em palavras separadas por espaço."""
    words = text.split()
    return chunk_tokens(words, chunk_size=chunk_size, overlap=overlap, joiner=" ")
