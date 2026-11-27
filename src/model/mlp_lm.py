import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPLM(nn.Module):
    """Sees block_size previous characters, not just one."""

    def __init__(self, vocab_size, block_size, n_embd=32, n_hidden=256):
        super().__init__()
        self.block_size = block_size
        self.emb = nn.Embedding(vocab_size, n_embd)       # char id -> vector
        self.net = nn.Sequential(
            nn.Linear(block_size * n_embd, n_hidden),
            nn.Tanh(),
            nn.Linear(n_hidden, vocab_size * block_size),
        )
        self.vocab_size = vocab_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.emb(idx)                                  # (B, T, n_embd)
        x = x.reshape(B, -1)                               # (B, T*n_embd)
        logits = self.net(x).view(B, T, self.vocab_size)   # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss
