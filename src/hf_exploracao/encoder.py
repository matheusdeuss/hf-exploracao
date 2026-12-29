"""Wrapper leve sobre Hugging Face Transformers para gerar embeddings e inspecionar tokens."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hf_exploracao.pooling import cls_pooling, l2_normalize, mean_pooling

DEFAULT_BERTIMBAU_MODEL = "neuralmind/bert-base-portuguese-cased"
DEFAULT_SENTENCE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

PoolingStrategy = Literal["mean", "cls"]


@dataclass(frozen=True)
class TokenizationReport:
    """Resumo estruturado da tokenização de um texto."""

    text: str
    tokens: list[str]
    token_ids: list[int]
    special_tokens_mask: list[int]
    attention_mask: list[int]
    decoded: str
    truncated: bool


class TextEncoder:
    """Carrega tokenizer e modelo encoder do Hugging Face em modo de inferência."""

    def __init__(
        self,
        model_name: str = DEFAULT_BERTIMBAU_MODEL,
        *,
        do_lower_case: bool | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_name = model_name

        tokenizer_kwargs: dict[str, object] = {}
        if do_lower_case is not None:
            tokenizer_kwargs["do_lower_case"] = do_lower_case
        elif "cased" in model_name.lower() and "uncased" not in model_name.lower():
            tokenizer_kwargs["do_lower_case"] = False

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def inspect_tokenization(
        self,
        text: str,
        *,
        max_length: int | None = None,
    ) -> TokenizationReport:
        """Inspeciona subwords, IDs, tokens especiais e truncamento."""
        full_ids = self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        encoded = self.tokenizer(
            text,
            truncation=max_length is not None,
            max_length=max_length,
            return_special_tokens_mask=True,
        )
        input_ids: list[int] = list(encoded["input_ids"])
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        return TokenizationReport(
            text=text,
            tokens=tokens,
            token_ids=input_ids,
            special_tokens_mask=list(encoded["special_tokens_mask"]),
            attention_mask=list(encoded["attention_mask"]),
            decoded=self.tokenizer.decode(input_ids, skip_special_tokens=False),
            truncated=len(input_ids) < len(full_ids),
        )

    def encode(
        self,
        texts: Sequence[str],
        *,
        pooling: PoolingStrategy = "mean",
        normalize: bool = True,
        max_length: int = 512,
    ) -> np.ndarray:
        """Codifica uma lista de textos em matriz ``(N, hidden_size)``."""
        if not texts:
            hidden_size = int(getattr(self.model.config, "hidden_size", 0))
            return np.empty((0, hidden_size), dtype=np.float32)

        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            outputs = self.model(**encoded)

        hidden_states = outputs.last_hidden_state.detach().cpu().numpy()
        attention_mask = encoded["attention_mask"].detach().cpu().numpy()

        if pooling == "mean":
            vectors = mean_pooling(hidden_states, attention_mask)
        elif pooling == "cls":
            vectors = cls_pooling(hidden_states)
        else:
            raise ValueError(f"Pooling desconhecido: {pooling!r}. Use 'mean' ou 'cls'.")

        return l2_normalize(vectors) if normalize else vectors
