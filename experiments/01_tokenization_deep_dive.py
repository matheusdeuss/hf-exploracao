"""Experimento 01: Tokenização WordPiece em português com BERTimbau.

Explora:
- Subwords (##) e fragmentação de palavras comuns, raras, compostas e termos técnicos.
- Tokens especiais ([CLS], [SEP], [PAD]) e attention_mask em lote.
- Efeito de truncamento quando o texto excede a janela de contexto (max_length).
"""

from __future__ import annotations

from hf_exploracao.encoder import DEFAULT_BERTIMBAU_MODEL, TextEncoder


def main() -> None:
    print(f"Carregando tokenizer: {DEFAULT_BERTIMBAU_MODEL}\n")
    encoder = TextEncoder(DEFAULT_BERTIMBAU_MODEL)
    tokenizer = encoder.tokenizer

    print("=== 1. Fragmentação WordPiece (comuns vs. raras/compostas/técnicas) ===")
    palavras = [
        "casa",
        "estudar",
        "guarda-chuva",
        "inconstitucionalissimamente",
        "eletroencefalograma",
        "observabilidade",
        "embeddings",
        "fine-tuning",
        "Belo Horizonte",
    ]
    for termo in palavras:
        subwords = tokenizer.tokenize(termo)
        print(f"  {termo:28} -> {len(subwords):2d} tokens: {subwords}")

    print("\n=== 2. Tokens especiais ([CLS], [SEP], [PAD]) e attention_mask em lote ===")
    lote = [
        "Busca semântica em português.",
        "Modelos encoder transformam texto em vetores densos para busca e classificação.",
    ]
    batch = tokenizer(lote, padding=True, truncation=True, return_tensors="pt")
    for idx, frase in enumerate(lote):
        ids = batch["input_ids"][idx].tolist()
        mask = batch["attention_mask"][idx].tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)
        n_pad = sum(1 for m in mask if m == 0)
        print(f"\n  Frase {idx + 1}: {frase}")
        print(f"  Tokens ({len(tokens)}, sendo {n_pad} [PAD]): {tokens}")
        print(f"  Attention mask: {mask}")

    print("\n=== 3. Truncamento e perda de informação no final do texto ===")
    texto_longo = (
        "Durante o monitoramento do pipeline de ingestão de documentos em produção, "
        "a equipe revisou métricas de latência, taxa de erro e consumo de tokens, "
        "descobrindo apenas no último parágrafo que o prazo final de entrega foi adiado para sexta."
    )
    completo = encoder.inspect_tokenization(texto_longo)
    truncado = encoder.inspect_tokenization(texto_longo, max_length=16)
    print(
        f"  Total sem truncamento: {len(completo.tokens)} tokens "
        f"(truncated={completo.truncated})"
    )
    print(
        f"  Com max_length=16:     {len(truncado.tokens)} tokens "
        f"(truncated={truncado.truncated})"
    )
    print(f"  Texto mantido:         {truncado.decoded}")
    print("  Nota: a informação sobre o prazo final desapareceu silenciosamente no truncamento.")


if __name__ == "__main__":
    main()
