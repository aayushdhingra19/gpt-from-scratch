"""Measure a trained model: exact losses, use of context, and copying."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt import data

SAMPLE_LENGTH = 10_000
# The 90% cut falls inside The Taming of the Shrew, so the validation split begins
# with the rest of a play the model has partly read. The Tempest, which starts
# with these words, is completely new to it.
TEMPEST_START = "Master:\nBoatswain!"


@torch.no_grad()
def window_losses(model, windows, device, batch_size=64):
    """Loss of each prediction in windows (N, T + 1). In the result (N, T),
    column t holds the predictions made from t + 1 characters of context."""
    losses = []
    for batch in windows.split(batch_size):
        logits, _ = model(batch[:, :-1].to(device))
        targets = batch[:, 1:].to(device)
        losses.append(F.cross_entropy(logits.transpose(1, 2), targets, reduction="none").cpu())
    return torch.cat(losses)


def split_losses(model, tokens, block_size, device):
    """Loss of every character after the first, each predicted exactly once.

    The text is cut into back-to-back windows of block_size. Returns their losses
    and those of the shorter window left at the end.
    """
    full = torch.empty(0, block_size)
    if len(tokens) > block_size:
        # Neighbouring windows share one character: the last target of one is the
        # first input of the next.
        full = window_losses(model, tokens.unfold(0, block_size + 1, block_size), device)
    rest = tokens[len(full) * block_size :]
    tail = window_losses(model, rest[None], device) if len(rest) > 1 else torch.empty(1, 0)
    return full, tail


def mean_loss(model, tokens, block_size, device):
    """Average loss over a whole split. Unlike the lecture's average over random
    batches, this has no sampling noise."""
    full, tail = split_losses(model, tokens, block_size, device)
    return torch.cat([full.flatten(), tail.flatten()]).double().mean().item()


def context_losses(model, tokens, block_size, device, stride):
    """Average loss for 1, 2, ..., block_size characters of context, and its
    approximate standard error. Windows start every `stride` characters and overlap,
    which gives many more predictions per context length than back-to-back windows.
    The error treats predictions as independent, so the true one is somewhat larger."""
    losses = window_losses(model, tokens.unfold(0, block_size + 1, stride), device)
    return losses.mean(0), losses.std(0) / len(losses) ** 0.5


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

    tempest = val_text.index(TEMPEST_START)
    by_context, error = context_losses(model, val, block_size, args.device, stride=16)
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
        "val_loss_play_partly_in_training": mean_loss(model, val[:tempest], block_size, args.device),
        "val_loss_play_never_seen": mean_loss(model, val[tempest:], block_size, args.device),
        "never_seen_share_of_validation": 1 - tempest / len(val),
        "val_loss_lecture_estimate": random_batch_loss(model, val, block_size, args.device),
        "val_loss_by_context_length": by_context.tolist(),
        "standard_error_by_context_length": error.tolist(),
        "longest_copied_passage": {"characters": len(copied), "text": copied},
        "longest_copied_passage_in_real_held_out_text": held_out,
    }
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    (run / "sample.txt").write_text(sample + "\n")
    print(f"train loss {result['train_loss']:.4f}, validation loss {result['val_loss']:.4f}")
    print(f"validation loss, lecture's estimate: {result['val_loss_lecture_estimate']:.4f}")
    print(f"play partly in training: {result['val_loss_play_partly_in_training']:.4f}")
    print(f"play never seen: {result['val_loss_play_never_seen']:.4f}")
    for i in (0, -1):
        length = range(1, block_size + 1)[i]
        print(f"with {length} characters of context: {by_context[i]:.3f} +- {error[i]:.3f}")
    print(f"longest copied passage: {len(copied)} characters; real held-out text: {held_out}")
    print(f"wrote {run}/evaluation.json and {run}/sample.txt")


if __name__ == "__main__":
    main()
