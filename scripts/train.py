import sys
import torch

from src.utils.config import load_config
from src.utils.seed import set_seed, get_device
from src.utils.logger import CSVLogger
from src.tokenizer.char import CharTokenizer
from src.data.dataset import TextData
from src.model.gpt import GPT
from src.train.trainer import train

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
set_seed(cfg.seed)
device = get_device(cfg.device)

with open(cfg.data_path, encoding="utf-8") as f:
    text = f.read()
tok = CharTokenizer(text)
data = TextData(tok.encode(text), cfg.block_size, cfg.batch_size, cfg.val_frac, device)

model = GPT(tok.vocab_size, cfg.block_size, n_layer=4, n_head=4, n_embd=128, dropout=0.1).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters on {device}")

train(model, data, cfg, CSVLogger(cfg.run_name))

ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(tok.decode(model.generate(ctx, 300, temperature=0.8, top_k=40)[0].tolist()))
