# hf-exploracao

Estudos práticos com Hugging Face `transformers` em português, usando o modelo
[`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased) (BERTimbau).

Cada script é um passo, do mais alto nível (pipeline pronta) até o mais baixo
(embeddings e similaridade calculados na mão).

## Os scripts

| Arquivo | O que explora |
| --- | --- |
| `01_fill_mask.py` | Pipeline `fill-mask`: o modelo prevê a palavra escondida por `[MASK]` e mostra os scores. |
| `02_tokenizer_manual.py` | Carrega tokenizer e modelo separadamente; tokeniza uma frase e converte os tokens em IDs. |
| `03_tokenizacao.py` | Tokenização em detalhe: subwords, IDs, `[CLS]`/`[SEP]` e o decode de volta para texto. |
| `04_embeddings.py` | Gera o embedding de uma frase pegando o vetor do token `[CLS]` (768 dimensões). |
| `05_similaridade.py` | Compara frases par a par por similaridade de cosseno entre os embeddings. |

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install transformers torch

python 01_fill_mask.py
```

Na primeira execução o modelo (~400 MB) é baixado e fica em cache em `~/.cache/huggingface`.

## Notas de aprendizado

- `do_lower_case=False` é obrigatório com o BERTimbau *cased* — ele distingue maiúsculas de minúsculas.
- `model.eval()` + `torch.no_grad()` para inferência: desliga dropout e não guarda gradientes.
- O vetor do `[CLS]` é o resumo mais simples de uma frase; para similaridade de qualidade,
  o passo seguinte é usar *mean pooling* ou um modelo treinado para sentenças (ex.: `sentence-transformers`).
