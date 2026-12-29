from transformers import pipeline

pipe = pipeline('fill-mask', model='neuralmind/bert-base-portuguese-cased')
resultado = pipe('Belo Horizonte fica no estado de [MASK] Gerais.')

for r in resultado:
    print(f"{r['token_str']:15} → {r['score']:.4f}")