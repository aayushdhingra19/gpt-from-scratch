import math

import pytest
import torch
from helpers import slow_mean_loss

from gpt import data, evaluate
from gpt.evaluate import context_losses, longest_shared_passage, mean_loss, split_losses
from gpt.model import GPT, GPTConfig


class PredictsNext(torch.nn.Module):
    """Puts nearly all probability on input + 1, so its loss exposes misaligned targets."""

    def forward(self, idx, targets=None):
        return 50.0 * torch.nn.functional.one_hot((idx + 1) % 100, 100).float(), None


def test_every_character_after_the_first_is_scored_once():
    # 30 tokens in blocks of 8 leave a shorter final window, which must count too.
    full, tail = split_losses(PredictsNext(), torch.arange(30), 8, "cpu")
    assert full.numel() + tail.numel() == 29
    assert full.shape == (3, 8)


def test_text_shorter_than_one_window_is_scored():
    full, tail = split_losses(PredictsNext(), torch.arange(5), 8, "cpu")
    assert (full.numel(), tail.numel()) == (0, 4)
    assert mean_loss(PredictsNext(), torch.arange(5), 8, "cpu") < 1e-4


def test_targets_are_aligned_with_predictions():
    full, tail = split_losses(PredictsNext(), torch.arange(30), 8, "cpu")
    assert max(full.max(), tail.max()) < 1e-4


def test_uniform_model_scores_log_vocab():
    uniform = lambda idx: (torch.zeros(*idx.shape, 65), None)  # noqa: E731
    full, _ = split_losses(uniform, torch.zeros(100, dtype=torch.long), 8, "cpu")
    assert full.mean().item() == pytest.approx(math.log(65), abs=1e-5)


def test_mean_loss_weighs_every_character_equally():
    # Scores 0 while tokens rise and high in the short final window, so averaging
    # the two window means instead of all characters gives a different answer.
    tokens = torch.cat([torch.arange(25), torch.tensor([90, 3, 50])])
    full, tail = split_losses(PredictsNext(), tokens, 8, "cpu")
    expected = (full.sum() + tail.sum()).item() / 27
    assert mean_loss(PredictsNext(), tokens, 8, "cpu") == pytest.approx(expected)
    assert abs(expected - (full.mean() + tail.mean()).item() / 2) > 1


class NeedsThreeTokens(torch.nn.Module):
    """Predicts input + 1, but only once it has seen three tokens."""

    def forward(self, idx, targets=None):
        logits, _ = PredictsNext()(idx)
        logits[:, :2] = 0
        return logits, None


def test_context_losses_are_ordered_by_context_length():
    mean, error = context_losses(NeedsThreeTokens(), torch.arange(90), 8, "cpu", stride=2)
    assert mean.shape == error.shape == (8,)
    assert mean[:2].tolist() == pytest.approx([math.log(100)] * 2, abs=1e-4)
    assert mean[2:].max() < 1e-4


def test_longest_shared_passage():
    assert longest_shared_passage("xx the king yy", "say the king, sir") == " the king"
    assert longest_shared_passage("abc", "xyz") == ""


def test_every_reported_measurement_uses_the_right_text(monkeypatch):
    # Training text, the two validation plays and the sample all differ, so
    # mixing up any two of them changes a number.
    monkeypatch.setattr(evaluate, "SAMPLE_LENGTH", 60)
    ending = "the shrew is tamed again. " * 6 + evaluate.TEMPEST_START + "What cheer? " * 8
    beginning = "we are citizens, speak on.\n" * 200
    text = beginning[: 9 * len(ending)] + ending
    train_text, val_text = data.split(text)
    assert val_text == ending

    vocab = data.Vocabulary.from_text(text)
    train, val = data.split(vocab.encode(text))
    torch.manual_seed(0)
    model = GPT(GPTConfig(len(vocab), 8, 16, 2, 1, 0.0)).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(40)  # an uneven model scores different texts differently
    result, sample = evaluate.evaluate(model, vocab, text, "cpu")

    cut = val_text.index(evaluate.TEMPEST_START)
    for key, tokens in (
        ("train_loss", train),
        ("val_loss", val),
        ("val_loss_play_partly_in_training", val[:cut]),
        ("val_loss_play_never_seen", val[cut:]),
    ):
        assert result[key] == pytest.approx(slow_mean_loss(model, tokens, 8), abs=1e-4), key
    # Random batches should approach the average over every possible window.
    every_window = [slow_mean_loss(model, val[i : i + 9], 8) for i in range(len(val) - 8)]
    expected = sum(every_window) / len(every_window)
    assert result["val_loss_lecture_estimate"] == pytest.approx(expected, abs=0.05)
    assert abs(result["train_loss"] - result["val_loss"]) > 0.2
    for name, tokens in (("training", train[: len(val)]), ("validation", val)):
        first = [
            -model(tokens[i : i + 1][None])[0][0, 0].log_softmax(-1)[tokens[i + 1]].item()
            for i in range(0, len(tokens) - 8, 16)
        ]
        reported = result["loss_by_context_length"][name]["loss"]
        assert len(reported) == 8
        assert reported[0] == pytest.approx(sum(first) / len(first), abs=1e-4)
    copied = result["longest_copied_passage"]
    assert len(sample) == 60 and copied["text"] in sample and copied["text"] in train_text
    assert copied["characters"] == len(longest_shared_passage(sample, train_text))
