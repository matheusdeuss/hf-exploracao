from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    'neuralmind/bert-base-portuguese-cased',
    do_lower_case=False
)

frase = "Estou estudando embeddings na Hugging Face"

# 1. Tokens (subwords) — como o modelo "enxerga" a frase
tokens = tokenizer.tokenize(frase)
print("Tokens:", tokens)

# 2. IDs numéricos — o que de fato entra no modelo
ids = tokenizer.convert_tokens_to_ids(tokens)
print("IDs:", ids)

# 3. Encode completo — com tokens especiais [CLS] e [SEP]
encoded = tokenizer(frase, return_tensors='pt')
print("Input IDs completos:", encoded['input_ids'])
print("Decodificado de volta:", tokenizer.decode(encoded['input_ids'][0]))