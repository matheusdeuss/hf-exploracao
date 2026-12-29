"""Estratégias de pooling e normalização de embeddings vetoriais."""

from __future__ import annotations

import numpy as np


def cls_pooling(token_embeddings: np.ndarray) -> np.ndarray:
    """Extrai o vetor do token ``[CLS]`` (posição 0) de cada sequência.

    Aceita arrays de shape ``(seq_len, hidden)`` ou ``(batch, seq_len, hidden)``.
    """
    arr = np.asarray(token_embeddings, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            raise ValueError("token_embeddings não pode ter sequência vazia.")
        return arr[0].copy()
    if arr.ndim == 3:
        if arr.shape[1] == 0:
            raise ValueError("token_embeddings não pode ter sequência vazia.")
        return arr[:, 0, :].copy()
    raise ValueError(f"Esperado array 2D ou 3D, recebido shape {arr.shape}.")


def mean_pooling(
    token_embeddings: np.ndarray,
    attention_mask: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """Calcula a média dos embeddings apenas sobre tokens reais (attention_mask == 1).

    Ignora tokens de padding (``attention_mask == 0``), evitando que zeros distorçam
    o vetor final da sentença quando frases de tamanhos diferentes vão no mesmo lote.
    """
    emb = np.asarray(token_embeddings, dtype=np.float32)
    mask = np.asarray(attention_mask, dtype=np.float32)

    if emb.ndim == 2 and mask.ndim == 1:
        if emb.shape[0] != mask.shape[0]:
            raise ValueError(
                f"Comprimento incompatível: embeddings={emb.shape[0]} vs mask={mask.shape[0]}."
            )
        expanded_mask = mask[:, np.newaxis]
        summed = np.sum(emb * expanded_mask, axis=0)
        counts = np.maximum(np.sum(expanded_mask, axis=0), eps)
        return (summed / counts).astype(np.float32)

    if emb.ndim == 3 and mask.ndim == 2:
        if emb.shape[:2] != mask.shape:
            raise ValueError(
                f"Shape incompatível: embeddings={emb.shape[:2]} vs mask={mask.shape}."
            )
        expanded_mask = mask[:, :, np.newaxis]
        summed = np.sum(emb * expanded_mask, axis=1)
        counts = np.maximum(np.sum(expanded_mask, axis=1), eps)
        return (summed / counts).astype(np.float32)

    raise ValueError(
        f"Combinação de dimensões inválida: embeddings={emb.shape}, mask={mask.shape}."
    )


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normaliza vetores para norma L2 unitária ao longo do último eixo.

    Vetores nulos permanecem zerados em vez de gerar ``NaN``.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Esperado array 1D ou 2D, recebido shape {arr.shape}.")

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    normalized = np.where(norms > eps, arr / safe_norms, 0.0)
    return normalized.astype(np.float32)
