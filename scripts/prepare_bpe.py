import pickle
from src.tokenizer.bpe import BPETokenizer

VOCAB = 512

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

tok = BPETokenizer()
tok.train(text, VOCAB)
ids = tok.encode(text)

print(f"chars: {len(text):,} | bpe tokens: {len(ids):,} | compression: {len(text)/len(ids):.2f} chars/token")
assert tok.decode(ids) == text, "round trip failed"

with open("data/bpe.pkl", "wb") as f:
    pickle.dump({"merges": tok.merges, "vocab": tok.vocab, "ids": ids}, f)
