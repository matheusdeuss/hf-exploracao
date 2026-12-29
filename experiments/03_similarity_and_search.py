"""Experimento 03: Similaridade de cosseno, dot product e mini busca semântica top-k em PT-BR.

Explora:
- Matriz de similaridade com pares semanticamente próximos sem sobreposição lexical
  vs. pares com palavras repetidas mas sentidos diferentes/opostos.
- Comparação entre dot product (sensível à magnitude) e cosine similarity.
- Mini motor de busca semântica top-k sobre uma base de trechos técnicos em português.
"""

from __future__ import annotations

from hf_exploracao.encoder import DEFAULT_BERTIMBAU_MODEL, TextEncoder
from hf_exploracao.similarity import cosine_similarity, dot_product, similarity_matrix, top_k_search


def print_matrix(labels: list[str], matrix: list[list[float]]) -> None:
    header = "       " + " ".join(f"{label:>6}" for label in labels)
    print(header)
    for label, row in zip(labels, matrix, strict=True):
        values = " ".join(f"{val:6.3f}" for val in row)
        print(f"  {label:>4} {values}")


def main() -> None:
    print(f"Carregando modelo: {DEFAULT_BERTIMBAU_MODEL}\n")
    encoder = TextEncoder(DEFAULT_BERTIMBAU_MODEL)

    print("=== 1. Matriz de similaridade (semântica vs. sobreposição lexical) ===")
    frases = [
        "O gato está dormindo no sofá.",
        "O felino tira uma soneca no estofado.",
        "O sistema não apresentou nenhuma falha hoje.",
        "O sistema apresentou várias falhas hoje.",
        "O banco aprovou o financiamento do imóvel.",
        "O banco de madeira quebrou na praça.",
    ]
    labels = [f"F{i + 1}" for i in range(len(frases))]
    for label, frase in zip(labels, frases, strict=True):
        print(f"  {label}: {frase}")

    raw_vecs = encoder.encode(frases, pooling="mean", normalize=False)
    cos_mat = similarity_matrix(raw_vecs, metric="cosine")
    print("\nMatriz de similaridade de cosseno (Mean Pooling):")
    print_matrix(labels, cos_mat.tolist())

    print("\n=== 2. Dot product (bruto) vs. Cosine similarity ===")
    for i, j, desc in [
        (0, 1, "sinônimos sem sobreposição lexical"),
        (2, 3, "palavras parecidas, sentidos opostos (negação)"),
        (4, 5, "homônimo 'banco' em contextos distintos"),
    ]:
        cos = cosine_similarity(raw_vecs[i], raw_vecs[j])
        dot = dot_product(raw_vecs[i], raw_vecs[j])
        print(f"  F{i + 1} vs F{j + 1} ({desc}): cosine={cos:.4f} | dot_bruto={dot:.2f}")

    print("\n=== 3. Mini motor de busca semântica top-k em português ===")
    corpus = [
        "Cache em memória com Redis reduz a latência de consultas frequentes em APIs REST.",
        "Índices vetoriais HNSW permitem busca aproximada rápida em milhões de embeddings.",
        "Avaliações automatizadas com golden datasets detectam regressões em pipelines de RAG.",
        "Observabilidade em produção combina logs estruturados, métricas e traces distribuídos.",
        "Chunking com sobreposição evita perder contexto importante na fronteira entre trechos.",
        "Receita tradicional de pão de queijo mineiro leva polvilho, queijo curado e ovos.",
    ]
    doc_vecs = encoder.encode(corpus, pooling="mean", normalize=True)

    queries = [
        "Como deixar as respostas do servidor mais rápidas?",
        "Como testar se uma mudança piorou a qualidade da busca?",
        "Qual ingrediente vai no quitute típico de Minas Gerais?",
    ]
    for query in queries:
        q_vec = encoder.encode([query], pooling="mean", normalize=True)[0]
        results = top_k_search(q_vec, doc_vecs, corpus, k=3, metric="cosine")
        print(f"\n  Consulta: {query!r}")
        for rank, item in enumerate(results, start=1):
            print(f"    #{rank} [{item.score:.4f}] {item.text}")


if __name__ == "__main__":
    main()
