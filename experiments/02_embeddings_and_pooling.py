"""Experimento 02: Embeddings, [CLS] vs. Mean Pooling com attention mask e normalização L2.

Explora:
- Diferença entre usar apenas o token [CLS] e fazer mean pooling mascarado.
- Por que ignorar [PAD] via attention_mask evita distorção em lotes de tamanhos variados.
- Efeito da normalização L2: norma unitária e equivalência entre dot product e cosseno.
"""

from __future__ import annotations

import numpy as np

from hf_exploracao.encoder import DEFAULT_BERTIMBAU_MODEL, TextEncoder
from hf_exploracao.pooling import l2_normalize, mean_pooling
from hf_exploracao.similarity import cosine_similarity, dot_product


def main() -> None:
    print(f"Carregando modelo: {DEFAULT_BERTIMBAU_MODEL}\n")
    encoder = TextEncoder(DEFAULT_BERTIMBAU_MODEL)

    frases = [
        "O cachorro correu pelo parque.",
        "Um cão disparou correndo pela praça.",
        "A taxa de juros foi mantida pelo comitê.",
    ]

    cls_vecs = encoder.encode(frases, pooling="cls", normalize=False)
    mean_vecs = encoder.encode(frases, pooling="mean", normalize=False)

    print("=== 1. [CLS] vs. Mean Pooling (mesmos pares de frases) ===")
    pares = [(0, 1, "mesmo sentido"), (0, 2, "assuntos distintos")]
    for i, j, rotulo in pares:
        sim_cls = cosine_similarity(cls_vecs[i], cls_vecs[j])
        sim_mean = cosine_similarity(mean_vecs[i], mean_vecs[j])
        print(f"  Par ({i}, {j}) [{rotulo}]:")
        print(f"    [CLS] pooling: {sim_cls:.4f}")
        print(f"    Mean pooling:  {sim_mean:.4f}")

    print("\n=== 2. Impacto do padding quando não aplicamos attention_mask ===")
    lote_desigual = [
        "Olá.",
        "Quando processamos frases curtas e longas juntas no mesmo batch, "
        "a frase curta recebe vários tokens [PAD] até igualar o comprimento da maior.",
    ]
    encoded = encoder.tokenizer(lote_desigual, padding=True, truncation=True, return_tensors="pt")
    import torch

    with torch.no_grad():
        hidden = encoder.model(**encoded).last_hidden_state.detach().cpu().numpy()
    mask = encoded["attention_mask"].detach().cpu().numpy()

    mean_com_mascara = mean_pooling(hidden, mask)[0]
    mean_sem_mascara = hidden[0].mean(axis=0)
    sim_com_vs_sem = cosine_similarity(mean_com_mascara, mean_sem_mascara)
    print(f"  Tokens reais na frase 1: {int(mask[0].sum())} de {mask.shape[1]} posições")
    print(f"  Cosseno entre mean mascarado e mean ingênuo (com [PAD]): {sim_com_vs_sem:.4f}")

    print("\n=== 3. Normalização L2: dot product == cosine similarity ===")
    bruto_a, bruto_b = mean_vecs[0], mean_vecs[1]
    norm_a, norm_b = l2_normalize(bruto_a), l2_normalize(bruto_b)
    print(
        f"  Norma antes da L2:  ||a||={np.linalg.norm(bruto_a):.4f}, "
        f"||b||={np.linalg.norm(bruto_b):.4f}"
    )
    print(
        f"  Norma depois da L2: ||a||={np.linalg.norm(norm_a):.4f}, "
        f"||b||={np.linalg.norm(norm_b):.4f}"
    )
    print(f"  Dot product (bruto):       {dot_product(bruto_a, bruto_b):.4f}")
    print(f"  Dot product (normalizado): {dot_product(norm_a, norm_b):.4f}")
    print(f"  Cosine similarity:         {cosine_similarity(bruto_a, bruto_b):.4f}")


if __name__ == "__main__":
    main()
