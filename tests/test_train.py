import json

import pytest
import torch

from gpt.sample import generate_text, load_model
from gpt.train import available_devices, train

CONFIG = {
    "model": {"block_size": 16, "n_embd": 32, "n_head": 2, "n_layer": 2, "dropout": 0.2},
    "batch_size": 8,
    "micro_batches": 2,
    "learning_rate": 1e-3,
    "max_steps": 8,
    "eval_interval": 4,
    "seed": 1,
}
# Long enough for the split, small enough to evaluate instantly.
TEXT = "the quick brown fox jumps over the lazy dog.\n" * 40


def weights(run):
    return torch.load(run / "checkpoint.pt", weights_only=True, map_location="cpu")["model"]


def same(a, b):
    return all(torch.equal(a[name], b[name]) for name in a)


@pytest.mark.parametrize("device", available_devices())
def test_resumed_run_is_identical_to_an_uninterrupted_one(tmp_path, device):
    train(CONFIG, tmp_path / "whole", TEXT, device=device)
    train({**CONFIG, "max_steps": 4}, tmp_path / "parts", TEXT, device=device)
    halfway = weights(tmp_path / "parts")
    train({**CONFIG, "max_steps": 8}, tmp_path / "parts", TEXT, device=device, resume=True)
    assert not same(halfway, weights(tmp_path / "parts"))
    assert same(weights(tmp_path / "whole"), weights(tmp_path / "parts"))
    whole, parts = (
        json.loads((tmp_path / run / "metrics.json").read_text())["history"]
        for run in ("whole", "parts")
    )
    losses = lambda history: [(h["step"], h["train_loss"], h["val_loss"]) for h in history]  # noqa: E731
    assert losses(whole) == losses(parts)
    assert [h["step"] for h in whole] == [0, 4, 8]


def test_evaluating_more_often_does_not_change_training(tmp_path):
    train(CONFIG, tmp_path / "a", TEXT, device="cpu")
    train({**CONFIG, "eval_interval": 2}, tmp_path / "b", TEXT, device="cpu")
    assert same(weights(tmp_path / "a"), weights(tmp_path / "b"))


def test_micro_batches_add_up_to_the_full_batch(tmp_path):
    # Dropout draws different masks for different batch shapes, so switch it off.
    config = {**CONFIG, "model": {**CONFIG["model"], "dropout": 0.0}, "max_steps": 1}
    train({**config, "micro_batches": 1}, tmp_path / "one", TEXT, device="cpu")
    train({**config, "micro_batches": 4}, tmp_path / "four", TEXT, device="cpu")
    one, four = weights(tmp_path / "one"), weights(tmp_path / "four")
    assert all(torch.allclose(one[k], four[k], atol=1e-5) for k in one)


def test_training_lowers_the_loss(tmp_path):
    train({**CONFIG, "max_steps": 60, "eval_interval": 60}, tmp_path / "run", TEXT, device="cpu")
    first, last = json.loads((tmp_path / "run" / "metrics.json").read_text())["history"]
    assert last["train_loss"] < 0.8 * first["train_loss"]


def test_validation_text_never_influences_the_weights(tmp_path):
    # Same first 90%, different last 10%: the trained weights must be identical.
    for name, ending in (("a", "abcdefgh"), ("b", "hgfedcba")):
        train(CONFIG, tmp_path / name, "abcdefgh" * 90 + ending * 10, device="cpu")
    assert same(weights(tmp_path / "a"), weights(tmp_path / "b"))


def test_existing_run_is_not_overwritten(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    with pytest.raises(FileExistsError, match="--resume"):
        train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")


def test_uneven_micro_batches_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="micro_batches"):
        train({**CONFIG, "micro_batches": 3}, tmp_path / "run", TEXT, device="cpu")


def test_checkpoint_generates_repeatable_text(tmp_path):
    train(CONFIG, tmp_path / "run", TEXT, device="cpu")
    model, vocab = load_model(tmp_path / "run" / "checkpoint.pt", "cpu")
    assert not model.training  # dropout must be off when sampling
    first = generate_text(model, vocab, "the ", 30, seed=5)
    assert first.startswith("the ") and len(first) == 34
    assert first == generate_text(model, vocab, "the ", 30, seed=5)
    assert first != generate_text(model, vocab, "the ", 30, seed=6)


def test_empty_prompt_is_rejected(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    model, vocab = load_model(tmp_path / "run" / "checkpoint.pt", "cpu")
    with pytest.raises(ValueError, match="prompt"):
        generate_text(model, vocab, "", 5, seed=0)
