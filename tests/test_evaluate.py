import math

import pytest
import torch

from gpt.evaluate import longest_shared_passage, split_losses


class PredictsNext(torch.nn.Module):
    """Puts nearly all probability on input + 1, so its loss exposes misaligned targets."""

    def forward(self, idx, targets=None):
        return 50.0 * torch.nn.functional.one_hot((idx + 1) % 100, 100).float(), None


def test_every_character_after_the_first_is_scored_once():
    # 30 tokens in blocks of 8 leave a shorter final window, which must count too.
    full, tail = split_losses(PredictsNext(), torch.arange(30), 8, "cpu")
    assert full.numel() + tail.numel() == 29
    assert full.shape == (3, 8)


def test_targets_are_aligned_with_predictions():
    full, tail = split_losses(PredictsNext(), torch.arange(30), 8, "cpu")
    assert max(full.max(), tail.max()) < 1e-4


def test_uniform_model_scores_log_vocab():
    uniform = lambda idx: (torch.zeros(*idx.shape, 65), None)  # noqa: E731
    full, _ = split_losses(uniform, torch.zeros(100, dtype=torch.long), 8, "cpu")
    assert full.mean().item() == pytest.approx(math.log(65), abs=1e-5)


def test_longest_shared_passage():
    assert longest_shared_passage("xx the king yy", "say the king, sir") == " the king"
    assert longest_shared_passage("abc", "xyz") == ""
