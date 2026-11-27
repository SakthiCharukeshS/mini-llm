import sys
import torch

from src.utils.config import load_config
from src.utils.seed import set_seed, get_device
from src.utils.logger import CSVLogger
from src.tokenizer.char import CharTokenizer
from src.data.dataset import TextData
from src.model.mlp_lm import MLPLM
from src.train.trainer import train

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml")
set_seed(cfg.seed)
device = get_device(cfg.device)

with open(cfg.data_path, encoding="utf-8") as f:
    text = f.read()
tok = CharTokenizer(text)
data = TextData(tok.encode(text), cfg.block_size, cfg.batch_size, cfg.val_frac, device)

model = MLPLM(tok.vocab_size, cfg.block_size).to(device)
train(model, data, cfg, CSVLogger(cfg.run_name))

# generate text from the trained model
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
for _ in range(300):
    logits, _ = model(idx)
    probs = torch.softmax(logits[:, -1, :], dim=-1)
    idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
print(tok.decode(idx[0].tolist()))
