import torch
from src.model.mlp_lm import MLPLM


def test_shape():
    m = MLPLM(65, 8)
    logits, _ = m(torch.randint(65, (4, 8)))
    assert logits.shape == (4, 8, 65)
