import torch.nn as nn
from src.model.attention import CausalSelfAttention
from src.model.ffn import FeedForward


class Block(nn.Module):
    """attention (tokens talk) + feed-forward (each token thinks), with LayerNorm and residuals."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual: add, don't replace
        x = x + self.ffn(self.ln2(x))
        return x
