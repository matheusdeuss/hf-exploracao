from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained(
    'neuralmind/bert-base-portuguese-cased',
    do_lower_case=False
)
model = AutoModel.from_pretrained('neuralmind/bert-base-portuguese-cased')

# aqui sim você usa o tokenizer manualmente
tokens = tokenizer.tokenize('Belo Horizonte fica em Minas Gerais.')
print(tokens)

# você também pode converter os tokens em IDs
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)