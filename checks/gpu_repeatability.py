"""Do repeated runs give identical numbers on an Apple GPU?

    python -m checks.gpu_repeatability

Compares PyTorch's embedding lookup with the one-hot matrix product used in
gpt/model.py, then trains the full-size model for a few steps twice.
"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt.model import GPT, GPTConfig


REPEATS = 100


def largest_difference(gradient):
    first = gradient()
    return max((gradient() - first).abs().max().item() for _ in range(REPEATS))


def train_briefly(config, steps=5):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=65, **config["model"])).to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batches = torch.Generator().manual_seed(0)
    for _ in range(steps):
        optimizer.zero_grad()
        for _ in range(config["micro_batches"]):
            size = config["batch_size"] // config["micro_batches"]
            x = torch.randint(65, (size, 257), generator=batches).to("mps")
            (model(x[:, :-1], x[:, 1:])[1] / config["micro_batches"]).backward()
        optimizer.step()
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters()])


if __name__ == "__main__":
    torch.manual_seed(0)
    # The size of one micro-batch of the full model.
    idx = torch.randint(65, (32, 256), device="mps")
    signal = torch.randn(32, 256, 384, device="mps")
    table = torch.randn(65, 384, device="mps", requires_grad=True)

    def lookup():
        return torch.autograd.grad((F.embedding(idx, table) * signal).sum(), table)[0]

    def product():
        return torch.autograd.grad((F.one_hot(idx, 65).float() @ table * signal).sum(), table)[0]

    print(f"largest difference between {REPEATS + 1} repeats of the same gradient on the GPU")
    print(f"  embedding lookup:       {largest_difference(lookup):.1e}")
    print(f"  one-hot matrix product: {largest_difference(product):.1e}")
    config = json.loads(Path("configs/lecture.json").read_text())
    same = torch.equal(train_briefly(config), train_briefly(config))
    print(f"full-size model, 5 training steps twice, weights bit-identical: {same}")
    assert same
