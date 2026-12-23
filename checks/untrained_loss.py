"""How far above ln 65 does the untrained full-size model start on real text?

    python -m checks.untrained_loss

The final layer norm gives 384 values of variance 1. Multiplied by weights of
standard deviation 0.02 they produce logits of variance 384 * 0.02**2 = 0.154.
For small random logits the expected loss is about ln 65 + variance / 2.
"""

import json
import math
import statistics
from pathlib import Path

import torch

from gpt import data
from gpt.evaluate import split_losses
from gpt.model import GPT, GPTConfig

if __name__ == "__main__":
    model_config = json.loads(Path("configs/lecture.json").read_text())["model"]
    text = data.load_text()
    vocab = data.Vocabulary.from_text(text)
    _, val = data.split(vocab.encode(text))
    excess = []
    for seed in range(12):
        torch.manual_seed(seed)
        model = GPT(GPTConfig(vocab_size=len(vocab), **model_config)).eval()
        full, _ = split_losses(model, val[: 12 * 256 + 1], 256, "cpu")
        excess.append(full.mean().item() - math.log(len(vocab)))
    print(f"loss above ln 65 over {len(excess)} seeds: mean {statistics.mean(excess):.3f}, "
          f"from {min(excess):.3f} to {max(excess):.3f}")
    print(f"predicted mean: {384 * 0.02**2 / 2:.3f}")
