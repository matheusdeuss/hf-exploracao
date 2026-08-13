import torch
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained(
    'neuralmind/bert-base-portuguese-cased',
    do_lower_case=False
)
model = AutoModel.from_pretrained('neuralmind/bert-base-portuguese-cased')
model.eval()  # modo de inferência, desliga dropout etc.

def gerar_embedding(frase):
    inputs = tokenizer(frase, return_tensors='pt')
    with torch.no_grad():          # não precisamos calcular gradientes
        outputs = model(**inputs)
    # outputs.last_hidden_state: [1, n_tokens, 768]
    # pegamos o vetor do token [CLS] (posição 0) como resumo da frase
    embedding = outputs.last_hidden_state[0][0]
    return embedding

emb = gerar_embedding("Estou estudando embeddings.")
print("Shape do embedding:", emb.shape)   # deve ser torch.Size([768])
print("Primeiros 5 valores:", emb[:5])