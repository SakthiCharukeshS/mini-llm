import math
import torch
from src.model.gpt import GPT


def tiny(V=16):
    return GPT(vocab_size=V, block_size=8, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_logits_shape():
    logits, _ = tiny()(torch.randint(16, (4, 8)))
    assert logits.shape == (4, 8, 16)


def test_initial_loss_near_ln_vocab():
    torch.manual_seed(0)
    x = torch.randint(16, (32, 8)); y = torch.randint(16, (32, 8))
    _, loss = tiny()(x, y)
    assert abs(loss.item() - math.log(16)) < 0.3   # untrained model should be about random guessing


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = tiny()
    x = torch.randint(16, (4, 8)); y = torch.randint(16, (4, 8))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1   # if it can't memorize ONE batch, there is a bug
