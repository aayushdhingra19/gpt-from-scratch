"""Measure a trained model: exact losses, use of context, and copying."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt import data
from gpt.model import available_devices
from gpt.sample import WEIGHTS, generate_text, load_model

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


def evaluate(model, vocab, text, device):
    """Return (measurements, generated sample) for one set of weights."""
    block_size = model.config.block_size
    train, val = data.split(vocab.encode(text))
    train_text, val_text = data.split(text)
    tempest = val_text.index(TEMPEST_START)
    # Loss by context on training text shows whether distant characters help at
    # all; on validation text, whether that carries over to unfamiliar text.
    by_context = {}
    for name, tokens in (("training", train[: len(val)]), ("validation", val)):
        mean, error = context_losses(model, tokens, block_size, device, stride=16)
        by_context[name] = {"loss": mean.tolist(), "standard_error": error.tolist()}
    sample = generate_text(model, vocab, "\n", SAMPLE_LENGTH, seed=1337)[1:]
    copied = longest_shared_passage(sample, train_text)
    return {
        "train_loss": mean_loss(model, train, block_size, device),
        "val_loss": mean_loss(model, val, block_size, device),
        "val_loss_lecture_estimate": random_batch_loss(model, val, block_size, device),
        "val_loss_play_partly_in_training": mean_loss(model, val[:tempest], block_size, device),
        "val_loss_play_never_seen": mean_loss(model, val[tempest:], block_size, device),
        "longest_copied_passage": {"characters": len(copied), "text": copied},
        "loss_by_context_length": by_context,
    }, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/lecture", help="training output folder")
    parser.add_argument("--device", default=available_devices()[-1])
    args = parser.parse_args()
    run = Path(args.run)

    text = data.load_text()
    train_text, val_text = data.split(text)
    # How much real Shakespeare repeats itself, as a yardstick for copying.
    pieces = [
        val_text[i : i + SAMPLE_LENGTH]
        for i in range(0, len(val_text) - SAMPLE_LENGTH + 1, SAMPLE_LENGTH)
    ]
    result = {
        "never_seen_play_share_of_validation": 1 - val_text.index(TEMPEST_START) / len(val_text),
        "longest_passage_real_validation_text_shares_with_training": [
            len(longest_shared_passage(piece, train_text)) for piece in pieces
        ],
    }
    for name, file in WEIGHTS.items():
        step = torch.load(run / file, weights_only=True, map_location="cpu")["step"]
        model, vocab = load_model(run / file, args.device)
        measured, sample = evaluate(model, vocab, text, args.device)
        result[name] = {"step": step, **measured}
        (run / f"sample_{name}.txt").write_text(sample + "\n")
        by_context = measured["loss_by_context_length"]["validation"]["loss"]
        print(f"{name} weights, step {step}")
        print(f"  training loss {measured['train_loss']:.4f}")
        print(f"  validation loss {measured['val_loss']:.4f}, lecture's estimate {measured['val_loss_lecture_estimate']:.4f}")
        print(f"  play partly in training {measured['val_loss_play_partly_in_training']:.4f}, "
              f"play never seen {measured['val_loss_play_never_seen']:.4f}")
        print(f"  with 1 character of context {by_context[0]:.3f}, with {len(by_context)}: {by_context[-1]:.3f}")
        print(f"  longest copied passage: {measured['longest_copied_passage']['characters']} characters")
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {run}/evaluation.json and the samples")


if __name__ == "__main__":
    main()
