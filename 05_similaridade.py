import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained(
    'neuralmind/bert-base-portuguese-cased',
    do_lower_case=False
)
model = AutoModel.from_pretrained('neuralmind/bert-base-portuguese-cased')
model.eval()

def gerar_embedding(frase):
    inputs = tokenizer(frase, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[0][0]

# Frases pra comparar — misture pares parecidos e diferentes
frases = [
    "O gato está dormindo no sofá.",
    "O felino tira uma soneca no sofá.",       # parecida com a 1
    "A cotação do dólar subiu hoje.",           # bem diferente
    "Estou treinando um modelo de linguagem.",
    "Estou fazendo fine-tuning de um LLM.",     # parecida com a 4
]

embeddings = [gerar_embedding(f) for f in frases]

print("Similaridade de cosseno entre pares:\n")
for i in range(len(frases)):
    for j in range(i + 1, len(frases)):
        sim = F.cosine_similarity(
            embeddings[i].unsqueeze(0),
            embeddings[j].unsqueeze(0)
        ).item()
        print(f"[{sim:.3f}] \"{frases[i]}\"\n        vs \"{frases[j]}\"\n")