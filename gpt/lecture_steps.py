"""The lecture's route from a bigram model to a Transformer, one idea at a time.

Every stage is small (context of 8 characters, width 32) and trains on the CPU.
Running this module trains all stages with several seeds:

    python -m gpt.lecture_steps
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from gpt import data
from gpt.evaluate import mean_loss
from gpt.model import Block, LayerNorm

BLOCK_SIZE, WIDTH, HEADS, BATCH_SIZE = 8, 32, 4, 32


# --- The idea behind attention: averaging the past, written three ways -------


def average_loop(x):
    """out[b, t] is the mean of x[b, 0..t], written as plain loops."""
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            out[b, t] = x[b, : t + 1].mean(0)
    return out


def average_matrix(x):
    """The same as a matrix product: row t holds t + 1 equal weights, then zeros."""
    T = x.shape[1]
    weights = torch.ones(T, T).tril()
    return weights / weights.sum(1, keepdim=True) @ x


def average_softmax(x):
    """The same through softmax. With all scores 0 the weights are equal;
    attention replaces the zeros with scores computed from the tokens."""
    T = x.shape[1]
    scores = torch.zeros(T, T).masked_fill(torch.ones(T, T).triu(1).bool(), float("-inf"))
    return F.softmax(scores, dim=-1) @ x


# --- The stages ---------------------------------------------------------------


class Head(nn.Module):
    """One attention head on its own. gpt.model.Attention does all heads at once."""

    def __init__(self, width, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(width, head_size, bias=False)
        self.key = nn.Linear(width, head_size, bias=False)
        self.value = nn.Linear(width, head_size, bias=False)
        future = torch.ones(block_size, block_size, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        T = x.shape[1]
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(1, 2) / k.shape[-1] ** 0.5
        return F.softmax(scores.masked_fill(self.future[:T, :T], float("-inf")), dim=-1) @ v


class Heads(nn.Module):
    """Several heads side by side, without the output projection added later."""

    def __init__(self, count):
        super().__init__()
        self.heads = nn.ModuleList(Head(WIDTH, WIDTH // count, BLOCK_SIZE) for _ in range(count))

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


class Bigram(nn.Module):
    """A table of next-character scores that depends on the current character only."""

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        return with_loss(self.table(idx), targets)


class StageModel(nn.Module):
    """Token and position embeddings, then the part under study, then logits."""

    def __init__(self, vocab_size, body):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, WIDTH)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, WIDTH)
        self.body = body
        self.lm_head = nn.Linear(WIDTH, vocab_size)

    def forward(self, idx, targets=None):
        x = self.token_embedding(idx) + self.position_embedding(torch.arange(idx.shape[1]))
        return with_loss(self.lm_head(self.body(x)), targets)


def with_loss(logits, targets):
    if targets is None:
        return logits, None
    return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def feed_forward_body():
    return nn.Sequential(Heads(HEADS), nn.Linear(WIDTH, WIDTH), nn.ReLU())


def blocks_body(layer_norm):
    """Three Transformer blocks, with every layer norm removed if not wanted."""
    blocks = [Block(WIDTH, HEADS, BLOCK_SIZE, dropout=0.0) for _ in range(3)]
    if not layer_norm:
        for block in blocks:
            block.norm1, block.norm2 = nn.Identity(), nn.Identity()
    return nn.Sequential(*blocks, LayerNorm(WIDTH) if layer_norm else nn.Identity())


@dataclass
class Stage:
    build: Callable  # vocab_size -> model
    lecture_loss: float  # validation loss quoted in the lecture or its commit messages
    learning_rate: float = 1e-3
    steps: int = 5000


STAGES = {
    "bigram": Stage(Bigram, 2.5, learning_rate=1e-2, steps=3000),
    "one attention head": Stage(lambda v: StageModel(v, Heads(1)), 2.4),
    "four heads": Stage(lambda v: StageModel(v, Heads(HEADS)), 2.28),
    "+ feed-forward": Stage(lambda v: StageModel(v, feed_forward_body()), 2.24),
    "3 residual blocks": Stage(lambda v: StageModel(v, blocks_body(False)), 2.08),
    "+ layer norm": Stage(lambda v: StageModel(v, blocks_body(True)), 2.06),
}


# --- Training and comparison --------------------------------------------------


def count_bigram_loss(train, val, vocab_size):
    """Validation loss of a bigram table filled by counting the pairs in the training
    text (plus one each). The trained bigram model should end up close to it."""
    pairs = train[:-1] * vocab_size + train[1:]
    counts = torch.bincount(pairs, minlength=vocab_size**2).view(vocab_size, vocab_size) + 1.0
    log_probs = (counts / counts.sum(1, keepdim=True)).log()
    return -log_probs[val[:-1], val[1:]].mean().item()


def train_stage(name, seed):
    """Train one stage and return (train loss, validation loss) over the whole splits."""
    torch.set_num_threads(1)  # stages run in parallel, one core each
    stage = STAGES[name]
    text = data.load_text()
    vocab = data.Vocabulary.from_text(text)
    train, val = data.split(vocab.encode(text))
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed)
    model = stage.build(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage.learning_rate)
    for _ in range(stage.steps):
        _, loss = model(*data.sample_batch(train, BATCH_SIZE, BLOCK_SIZE, batches))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return tuple(mean_loss(model, tokens, BLOCK_SIZE, "cpu") for tokens in (train, val))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--out", default="runs/lecture_steps.json")
    args = parser.parse_args()

    text = data.load_text()
    vocab = data.Vocabulary.from_text(text)
    train, val = data.split(vocab.encode(text))
    results = {
        "seeds": args.seeds,
        "bigram_by_counting_val_loss": count_bigram_loss(train, val, len(vocab)),
        "stages": {},
    }
    print(f"bigram by counting: {results['bigram_by_counting_val_loss']:.4f}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {name: [pool.submit(train_stage, name, s) for s in args.seeds] for name in STAGES}
        print(f"{'stage':20} {'train':>7} {'val':>7} {'range over seeds':>17} {'lecture':>8}")
        for name, runs in jobs.items():
            train_losses, val_losses = zip(*(run.result() for run in runs))
            results["stages"][name] = {
                "train_loss": train_losses,
                "val_loss": val_losses,
                "lecture_val_loss": STAGES[name].lecture_loss,
            }
            print(
                f"{name:20} {statistics.mean(train_losses):7.4f} {statistics.mean(val_losses):7.4f}"
                f"   {min(val_losses):.4f}-{max(val_losses):.4f} {STAGES[name].lecture_loss:8}",
                flush=True,
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
