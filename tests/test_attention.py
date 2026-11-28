import torch
from src.model.attention import CausalSelfAttention


def make():
    return CausalSelfAttention(n_embd=32, n_head=4, block_size=16, dropout=0.0).eval()


def test_shape():
    assert make()(torch.randn(2, 10, 32)).shape == (2, 10, 32)


def test_no_future_leak():
    m = make()
    x = torch.randn(1, 10, 32)
    y1 = m(x)
    x2 = x.clone()
    x2[:, -1] += 5.0  # change only the LAST token
    y2 = m(x2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
