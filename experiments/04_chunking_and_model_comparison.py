"""Experimento 04: Efeito de chunking/overlap e comparação BERTimbau vs. Sentence Encoder.

Explora:
- Como dividir um documento longo em chunks com e sem overlap altera o score de recuperação
  quando a informação-chave fica exatamente na fronteira entre dois blocos.
- Diferença prática entre um encoder base (BERTimbau, treinado em Masked LM) e um modelo
  treinado especificamente para sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2).

Uso:
    python experiments/04_chunking_and_model_comparison.py
    python experiments/04_chunking_and_model_comparison.py --skip-sentence-model
"""

from __future__ import annotations

import argparse

from hf_exploracao.chunking import chunk_text_by_words
from hf_exploracao.encoder import (
    DEFAULT_BERTIMBAU_MODEL,
    DEFAULT_SENTENCE_MODEL,
    TextEncoder,
)
from hf_exploracao.similarity import cosine_similarity, top_k_search


def run_chunking_experiment(encoder: TextEncoder) -> None:
    print("=== 1. Efeito de chunking com e sem overlap ===")
    documento = (
        "Um pipeline de RAG em produção começa pela ingestão limpa dos documentos, "
        "removendo ruído de formatação e preservando títulos e seções. "
        "Na etapa seguinte, cada texto longo é dividido em blocos menores para caber "
        "na janela do modelo de embeddings. O limite recomendado de latência p95 "
        "para consultas síncronas do serviço de busca é de 250 milissegundos "
        "com fallback automático para busca léxica caso o índice vetorial fique indisponível. "
        "Por fim, todos os prompts e datasets de avaliação são versionados no repositório "
        "para garantir reprodutibilidade entre ambientes."
    )
    consulta = "Qual é o limite de latência p95 e o fallback do serviço de busca?"
    q_vec = encoder.encode([consulta], pooling="mean", normalize=True)[0]

    for overlap in (0, 10):
        chunks = chunk_text_by_words(documento, chunk_size=28, overlap=overlap)
        chunk_texts = [c.text for c in chunks]
        chunk_vecs = encoder.encode(chunk_texts, pooling="mean", normalize=True)
        top = top_k_search(q_vec, chunk_vecs, chunk_texts, k=1, metric="cosine")[0]
        print(f"\n  chunk_size=28, overlap={overlap} -> {len(chunks)} chunks gerados")
        print(f"  Melhor chunk (#{top.index}, score={top.score:.4f}):")
        print(f"    {top.text}")


def run_model_comparison(bertimbau: TextEncoder, sentence_model_name: str) -> None:
    print("\n=== 2. Encoder base (BERTimbau) vs. Sentence Encoder multilíngue ===")
    print(f"Carregando sentence encoder: {sentence_model_name}\n")
    sentence_encoder = TextEncoder(sentence_model_name)

    pares = [
        (
            "Positivo (sinônimos)",
            "O gato está dormindo no sofá.",
            "O felino tira uma soneca no estofado.",
        ),
        (
            "Positivo (técnico)",
            "Como reduzir o tempo de resposta da API?",
            "Estratégias para diminuir a latência de serviços web.",
        ),
        (
            "Negativo (temas distintos)",
            "O gato está dormindo no sofá.",
            "A cotação do dólar subiu após o fechamento do mercado.",
        ),
        (
            "Negativo (homônimo)",
            "O banco aprovou o empréstimo imobiliário.",
            "O banco de madeira da praça precisa de pintura.",
        ),
    ]

    print(f"  {'Tipo':28} | {'BERTimbau (mean)':>16} | {'Sentence MiniLM':>15}")
    print("  " + "-" * 66)
    for tipo, a, b in pares:
        v_bert = bertimbau.encode([a, b], pooling="mean", normalize=True)
        v_sent = sentence_encoder.encode([a, b], pooling="mean", normalize=True)
        s_bert = cosine_similarity(v_bert[0], v_bert[1])
        s_sent = cosine_similarity(v_sent[0], v_sent[1])
        print(f"  {tipo:28} | {s_bert:16.4f} | {s_sent:15.4f}")

    print(
        "\n  Observação: encoders Masked-LM puros (como BERTimbau) tendem a comprimir "
        "scores em uma faixa alta (anisotropia). Modelos treinados com perda contrastiva "
        "para sentenças separam melhor pares positivos de negativos."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-sentence-model",
        action="store_true",
        help="Executa apenas o experimento de chunking com BERTimbau sem baixar o segundo modelo.",
    )
    args = parser.parse_args()

    print(f"Carregando modelo base: {DEFAULT_BERTIMBAU_MODEL}\n")
    bertimbau = TextEncoder(DEFAULT_BERTIMBAU_MODEL)

    run_chunking_experiment(bertimbau)
    if not args.skip_sentence_model:
        run_model_comparison(bertimbau, DEFAULT_SENTENCE_MODEL)


if __name__ == "__main__":
    main()
