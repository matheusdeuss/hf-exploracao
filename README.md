# hf-exploracao

Experimentos práticos e reproduzíveis com **tokenização**, **embeddings**, **pooling**, **similaridade de cosseno**, **busca semântica** e **chunking** em português usando Hugging Face `transformers` e [`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased) (BERTimbau).

O repositório preserva os scripts iniciais passo a passo (`basics/`) e organiza uma base modular (`src/hf_exploracao/`) com experimentos comparativos (`experiments/`) e testes unitários rápidos (`tests/`).

## Conceitos cobertos

- **Tokenização WordPiece em PT-BR:** fragmentação de palavras comuns, raras, compostas e termos técnicos (`##`), tokens especiais (`[CLS]`, `[SEP]`, `[PAD]`), `attention_mask` em lotes e truncamento de janela de contexto.
- **Embeddings e Pooling:** comparação entre `[CLS]` pooling e **Mean Pooling com attention mask**, impacto de `[PAD]` quando a máscara é ignorada e normalização L2.
- **Similaridade vetorial e busca semântica:** matriz de similaridade (pares semanticamente próximos sem sobreposição lexical vs. frases com palavras repetidas e sentidos opostos), **dot product vs. cosine similarity** e mini motor de busca **top-k** em português.
- **Chunking e escolha de modelo:** efeito de `overlap` na fronteira de chunks e comparação prática entre um encoder base Masked-LM (**BERTimbau**) e um modelo treinado para sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`).

## Estrutura do repositório

```text
hf-exploracao/
├── basics/                              # Scripts iniciais preservados (passo a passo)
│   ├── 01_fill_mask.py
│   ├── 02_tokenizer_manual.py
│   ├── 03_tokenizacao.py
│   ├── 04_embeddings.py
│   └── 05_similaridade.py
├── src/hf_exploracao/                   # Funções reutilizáveis e testáveis
│   ├── pooling.py                       # cls_pooling, mean_pooling (com mask), l2_normalize
│   ├── similarity.py                    # dot_product, cosine_similarity, similarity_matrix, top_k_search
│   ├── chunking.py                      # chunk_tokens, chunk_text_by_words (com overlap)
│   └── encoder.py                       # TextEncoder sobre AutoTokenizer + AutoModel
├── experiments/                         # Experimentos práticos reproduzíveis
│   ├── 01_tokenization_deep_dive.py
│   ├── 02_embeddings_and_pooling.py
│   ├── 03_similarity_and_search.py
│   └── 04_chunking_and_model_comparison.py
├── tests/                               # Testes unitários (NumPy puro, sem download de modelos)
│   ├── test_pooling.py
│   ├── test_similarity.py
│   └── test_chunking.py
└── pyproject.toml
```

## Como rodar

### 1. Instalar o ambiente

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

pip install -e ".[dev]"
```

### 2. Rodar os testes unitários (rápido, sem baixar modelos)

```bash
pytest
```

### 3. Executar os experimentos práticos

Na primeira execução, o BERTimbau (~400 MB) é baixado e fica em cache em `~/.cache/huggingface`.

```bash
python experiments/01_tokenization_deep_dive.py
python experiments/02_embeddings_and_pooling.py
python experiments/03_similarity_and_search.py
python experiments/04_chunking_and_model_comparison.py
# Para pular o download do segundo modelo no experimento 04:
python experiments/04_chunking_and_model_comparison.py --skip-sentence-model
```

Os scripts originais de introdução continuam executáveis em `basics/`:

```bash
python basics/01_fill_mask.py
```

## Notas práticas

- **`do_lower_case=False`** é obrigatório para modelos *cased* como o BERTimbau, pois maiúsculas e minúsculas fazem parte do vocabulário.
- **`model.eval()` + `torch.no_grad()`** desligam dropout e o grafo de gradientes durante inferência.
- **Normalização L2** garante vetores de norma 1, fazendo o produto escalar (`dot product`) coincidir numericamente com a similaridade de cosseno.
- **Encoder base vs. Sentence Encoder:** encoders pré-treinados apenas com Masked LM tendem a produzir vetores anisotrópicos (scores altos mesmo entre frases não relacionadas). Para busca semântica em produção, modelos ajustados com perda contrastiva separam melhor pares positivos e negativos.
