"""A decoder-only Transformer language model, written from basic layers.

Shapes in the comments: B = batch, T = time (position in the text),
C = channels (embedding width), H = heads, S = head size = C / H.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def available_devices():
    """Usable devices, slowest first."""
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int  # longest context, in tokens
    n_embd: int
    n_head: int
    n_layer: int
    dropout: float


class LayerNorm(nn.Module):
    """Rescale each token's vector to mean 0 and variance 1, then let the model
    learn a new scale and offset. Unlike batch norm it never mixes examples."""

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, correction=0)  # divide by n, not n - 1
        return self.gain * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class Attention(nn.Module):
    """Causal multi-head self-attention: how tokens exchange information."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        if n_embd % n_head:
            raise ValueError(f"n_embd={n_embd} is not divisible by n_head={n_head}")
        self.n_head = n_head
        # One matrix holds the query, key and value projections of every head.
        self.query_key_value = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.weight_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        # True above the diagonal: the future positions each token must not see.
        future = torch.ones(block_size, block_size, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        S = C // self.n_head
        # (B, T, 3C) -> three tensors of (B, H, T, S). Heads become a batch
        # dimension, so a single matrix product handles all of them at once.
        q, k, v = (
            part.view(B, T, self.n_head, S).transpose(1, 2)
            for part in self.query_key_value(x).split(C, dim=-1)
        )
        # How well each query matches each key. A dot product of S unit-variance
        # terms has variance S; dividing by sqrt(S) keeps softmax from saturating.
        scores = q @ k.transpose(-2, -1) / S**0.5  # (B, H, T, T)
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        weights = self.weight_dropout(F.softmax(scores, dim=-1))  # each row sums to 1
        out = weights @ v  # (B, H, T, S)
        out = out.transpose(1, 2).reshape(B, T, C)  # put the heads side by side
        return self.output_dropout(self.proj(out))


class FeedForward(nn.Module):
    """A small network applied to every token separately: how tokens process
    what attention gathered."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Communicate, then compute. Each part adds to x instead of replacing it,
    which gives gradients a direct path back through deep stacks."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.norm1 = LayerNorm(n_embd)
        self.attention = Attention(n_embd, n_head, block_size, dropout)
        self.norm2 = LayerNorm(n_embd)
        self.feed_forward = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.token_embedding = nn.Embedding(c.vocab_size, c.n_embd)
        # Attention treats its input as a set, so order must be added explicitly.
        self.position_embedding = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.Sequential(
            *(Block(c.n_embd, c.n_head, c.block_size, c.dropout) for _ in range(c.n_layer))
        )
        self.final_norm = LayerNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # Small weights make the first predictions nearly uniform, so training
        # does not begin by undoing confident random guesses.
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        """Return next-token logits (B, T, vocab) and, given targets, the mean loss."""
        T = idx.shape[1]
        # Looking up rows of a table equals multiplying it by one-hot vectors.
        # The product is used because the gradient of PyTorch's lookup varies
        # slightly from run to run on Apple GPUs, so no run could be repeated exactly.
        one_hot = F.one_hot(idx, self.config.vocab_size).to(self.token_embedding.weight.dtype)
        x = one_hot @ self.token_embedding.weight + self.position_embedding.weight[:T]  # (B, T, C)
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Extend idx (B, T) by repeatedly sampling the next token."""
        device, idx = idx.device, idx.cpu()
        for _ in range(max_new_tokens):
            context = idx[:, -self.config.block_size :]  # no positions beyond this
            logits, _ = self(context.to(device))
            probs = F.softmax(logits[:, -1], dim=-1)
            # Fetching each token makes the CPU wait for the GPU. Otherwise thousands
            # of steps queue up and can take several gigabytes of memory.
            idx = torch.cat([idx, torch.multinomial(probs, 1).cpu()], dim=1)
        return idx.to(device)
