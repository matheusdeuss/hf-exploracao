"""Testes unitários para chunking com janela deslizante e overlap."""

from __future__ import annotations

import pytest

from hf_exploracao.chunking import chunk_text_by_words, chunk_tokens


def test_chunk_tokens_without_overlap() -> None:
    tokens = ["t0", "t1", "t2", "t3", "t4"]
    chunks = chunk_tokens(tokens, chunk_size=2, overlap=0)

    assert len(chunks) == 3
    assert [c.text for c in chunks] == ["t0 t1", "t2 t3", "t4"]
    assert [(c.start_token, c.end_token) for c in chunks] == [(0, 2), (2, 4), (4, 5)]


def test_chunk_tokens_with_overlap_preserves_boundary() -> None:
    tokens = ["a", "b", "c", "d", "e", "f"]
    chunks = chunk_tokens(tokens, chunk_size=4, overlap=2)

    assert [c.text for c in chunks] == ["a b c d", "c d e f"]
    assert chunks[0].token_count == 4
    assert chunks[1].start_token == 2
    assert chunks[1].end_token == 6


def test_chunk_text_by_words_short_and_empty() -> None:
    assert chunk_text_by_words("", chunk_size=5, overlap=1) == []

    single = chunk_text_by_words("texto curto", chunk_size=10, overlap=2)
    assert len(single) == 1
    assert single[0].text == "texto curto"
    assert single[0].token_count == 2


def test_chunk_tokens_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        chunk_tokens(["a", "b"], chunk_size=0)
    with pytest.raises(ValueError):
        chunk_tokens(["a", "b"], chunk_size=3, overlap=3)
    with pytest.raises(ValueError):
        chunk_tokens(["a", "b"], chunk_size=3, overlap=-1)
