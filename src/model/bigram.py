import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    """Baseline: the next character depends ONLY on the current character."""

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)  # row i = scores for what follows char i

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss