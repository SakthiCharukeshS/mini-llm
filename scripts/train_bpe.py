import sys, math, pickle, torch
from src.utils.config import load_config
from src.utils.seed import set_seed, get_device
from src.utils.logger import CSVLogger
from src.tokenizer.bpe import BPETokenizer
from src.data.dataset import TextData
from src.model.gpt import GPT
from src.train.trainer import train

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
set_seed(cfg.seed)
device = get_device(cfg.device)

with open("data/bpe.pkl", "rb") as f:
    blob = pickle.load(f)
tok = BPETokenizer()
tok.merges, tok.vocab = blob["merges"], blob["vocab"]
ids = blob["ids"]
n_chars = len(open(cfg.data_path, encoding="utf-8").read())
chars_per_token = n_chars / len(ids)

data = TextData(ids, cfg.block_size, cfg.batch_size, cfg.val_frac, device)
model = GPT(tok.vocab_size, cfg.block_size, n_layer=4, n_head=4, n_embd=128, dropout=0.2).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")

train(model, data, cfg, CSVLogger("gpt_bpe"), ckpt_path="runs/gpt_bpe.pt", resume="--resume" in sys.argv)

# fair comparison with char model: bits per character
from src.train.trainer import estimate_loss
val = estimate_loss(model, data, 100)["val"]
bpc = val / math.log(2) / chars_per_token
print(f"val loss/token {val:.3f} | bits per char {bpc:.3f}")

ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(tok.decode(model.generate(ctx, 150, temperature=0.8, top_k=40)[0].tolist()))
