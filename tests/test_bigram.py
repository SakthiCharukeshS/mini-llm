import torch
from src.model.bigram import BigramLM


def test_output_shape():
    m = BigramLM(65)
    logits, _ = m(torch.randint(65, (4, 8)))
    assert logits.shape == (4, 8, 65)


def test_loss_is_a_number():
    m = BigramLM(65)
    x = torch.randint(65, (4, 8))
    y = torch.randint(65, (4, 8))
    _, loss = m(x, y)
    assert loss.item() > 0