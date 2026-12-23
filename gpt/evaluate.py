"""Measure a trained model: exact losses, use of context, and copying."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt import data

SAMPLE_LENGTH = 10_000


@torch.no_grad()
def split_losses(model, tokens, block_size, device, batch_size=64):
    """Loss of every character after the first, each predicted exactly once.

    The text is cut into back-to-back windows of block_size. Returns a tensor
    (windows, block_size), where column t holds predictions made from t + 1
    characters of context, and a second one for the shorter window at the end.
    """

    def losses(x, y):
        logits, _ = model(x.to(device))
        return F.cross_entropy(logits.transpose(1, 2), y.to(device), reduction="none").cpu()

    n = (len(tokens) - 1) // block_size
    x = tokens[: n * block_size].view(n, block_size)
    y = tokens[1 : n * block_size + 1].view(n, block_size)
    full = torch.cat([losses(a, b) for a, b in zip(x.split(batch_size), y.split(batch_size))])
    rest = tokens[n * block_size :]
    tail = losses(rest[None, :-1], rest[None, 1:]) if len(rest) > 1 else torch.empty(1, 0)
    return full, tail


def mean_loss(model, tokens, block_size, device):
    """Average loss over a whole split. Unlike the lecture's average over random
    batches, this has no sampling noise."""
    full, tail = split_losses(model, tokens, block_size, device)
    return torch.cat([full.flatten(), tail.flatten()]).double().mean().item()


@torch.no_grad()
def random_batch_loss(model, tokens, block_size, device, batches=200, batch_size=64):
    """The lecture's estimate: the mean over 200 random batches."""
    generator = torch.Generator().manual_seed(1337)
    total = 0.0
    for _ in range(batches):
        x, y = data.sample_batch(tokens, batch_size, block_size, generator)
        total += model(x.to(device), y.to(device))[1].item()
    return total / batches


def longest_shared_passage(text, reference):
    """The longest piece of `text` that appears word for word in `reference`."""
    best = ""
    for start in range(len(text)):
        while text[start : start + len(best) + 1] in reference:
            if start + len(best) + 1 > len(text):
                break
            best = text[start : start + len(best) + 1]
    return best


def main():
    from gpt.sample import generate_text, load_model
    from gpt.train import available_devices

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/lecture", help="training output folder")
    parser.add_argument("--device", default=available_devices()[-1])
    args = parser.parse_args()
    run = Path(args.run)

    model, vocab = load_model(run / "checkpoint.pt", args.device)
    block_size = model.config.block_size
    text = data.load_text()
    train, val = data.split(vocab.encode(text))
    train_text, val_text = data.split(text)

    full, _ = split_losses(model, val, block_size, args.device)
    sample = generate_text(model, vocab, "\n", SAMPLE_LENGTH, seed=1337)[1:]
    # The same measurement on real text the model never saw, for comparison.
    held_out = [
        len(longest_shared_passage(val_text[i : i + SAMPLE_LENGTH], train_text))
        for i in range(0, len(val_text) - SAMPLE_LENGTH + 1, SAMPLE_LENGTH)
    ]
    copied = longest_shared_passage(sample, train_text)
    result = {
        "train_loss": mean_loss(model, train, block_size, args.device),
        "val_loss": mean_loss(model, val, block_size, args.device),
        "val_loss_lecture_estimate": random_batch_loss(model, val, block_size, args.device),
        "val_loss_by_context_length": full.double().mean(0).tolist(),
        "longest_copied_passage": {"characters": len(copied), "text": copied},
        "longest_copied_passage_in_real_held_out_text": held_out,
    }
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    (run / "sample.txt").write_text(sample + "\n")
    by_context = result["val_loss_by_context_length"]
    print(f"train loss {result['train_loss']:.4f}, validation loss {result['val_loss']:.4f}")
    print(f"validation loss, lecture's estimate: {result['val_loss_lecture_estimate']:.4f}")
    print(f"with 1 character of context {by_context[0]:.4f}, with {block_size}: {by_context[-1]:.4f}")
    print(f"longest copied passage: {len(copied)} characters; real held-out text: {held_out}")
    print(f"wrote {run}/evaluation.json and {run}/sample.txt")


if __name__ == "__main__":
    main()
