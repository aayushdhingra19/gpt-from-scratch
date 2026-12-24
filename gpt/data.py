"""Tiny Shakespeare: download, character vocabulary, split and batches."""

import hashlib
import urllib.request
from pathlib import Path

import torch

# Pinned to a commit so the file cannot change underneath us.
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"
)
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "input.txt"


def load_text(path=DATA_PATH):
    """Return the dataset, downloading it on first use and checking its hash."""
    path = Path(path)
    if path.exists():
        raw = path.read_bytes()
    else:
        print(f"Downloading Tiny Shakespeare to {path}")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        advice = f"delete {path} and retry" if path.exists() else "the download failed, so retry"
        raise ValueError(f"the dataset does not match the expected SHA-256: {advice}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw.decode("utf-8")


class Vocabulary:
    """Maps each distinct character to an integer and back."""

    def __init__(self, chars):
        self.chars = chars
        self.index = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text):
        return cls("".join(sorted(set(text))))

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        unknown = sorted(set(text) - set(self.index))
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {unknown}")
        return torch.tensor([self.index[ch] for ch in text], dtype=torch.long)

    def decode(self, tokens):
        return "".join(self.chars[int(i)] for i in tokens)


def split(tokens, train_fraction=0.9):
    """First part for training, the rest for validation.

    The split is by position, not at random: random characters or windows would
    leave validation text overlapping text the model has already seen.
    """
    n = int(train_fraction * len(tokens))
    return tokens[:n], tokens[n:]


def sample_batch(tokens, batch_size, block_size, generator):
    """Random windows x, and the same windows moved one character ahead, y.

    y[b, t] is the character that follows x[b, :t + 1], so one window holds
    block_size training examples with contexts of 1 to block_size characters.
    """
    # The last valid start leaves room for the extra target character. randint
    # excludes its upper bound, so that start can still be drawn.
    starts = torch.randint(len(tokens) - block_size, (batch_size,), generator=generator)
    windows = tokens[starts[:, None] + torch.arange(block_size + 1)]
    return windows[:, :-1], windows[:, 1:]
