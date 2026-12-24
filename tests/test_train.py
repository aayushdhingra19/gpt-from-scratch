import json

import pytest
import torch
from helpers import slow_mean_loss

from gpt.sample import WEIGHTS, generate_text, load_model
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


def test_micro_batches_add_up_to_the_full_batch(tmp_path, monkeypatch):
    # Plain gradient descent exposes a wrongly scaled gradient; Adam's first step
    # hides it. Dropout masks depend on the batch shape, so dropout is off.
    sgd = lambda parameters, lr: torch.optim.SGD(parameters, lr=lr)  # noqa: E731
    monkeypatch.setattr(torch.optim, "AdamW", sgd)
    config = {**CONFIG, "model": {**CONFIG["model"], "dropout": 0.0}, "max_steps": 1, "learning_rate": 1.0}
    train({**config, "micro_batches": 1}, tmp_path / "one", TEXT, device="cpu")
    train({**config, "micro_batches": 4}, tmp_path / "four", TEXT, device="cpu")
    one, four = weights(tmp_path / "one"), weights(tmp_path / "four")
    assert all(torch.allclose(one[k], four[k], atol=1e-6) for k in one)


def test_logged_losses_match_a_separate_calculation(tmp_path):
    text = TEXT + "a different ending for the last part, so the two losses differ. " * 3
    train(CONFIG, tmp_path / "run", text, device="cpu")
    logged = json.loads((tmp_path / "run" / "metrics.json").read_text())["history"][-1]
    model, vocab = load_model(tmp_path / "run" / "checkpoint.pt", "cpu")
    tokens, cut = vocab.encode(text), int(0.9 * len(text))
    assert logged["train_loss"] == pytest.approx(slow_mean_loss(model, tokens[:cut], 16), abs=1e-4)
    assert logged["val_loss"] == pytest.approx(slow_mean_loss(model, tokens[cut:], 16), abs=1e-4)
    assert abs(logged["train_loss"] - logged["val_loss"]) > 0.01


def test_configured_learning_rate_is_used(tmp_path):
    train(CONFIG, tmp_path / "run", TEXT, device="cpu")
    saved = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=True)
    assert saved["optimizer"]["param_groups"][0]["lr"] == CONFIG["learning_rate"]


def test_training_lowers_the_loss(tmp_path):
    train({**CONFIG, "max_steps": 60, "eval_interval": 60}, tmp_path / "run", TEXT, device="cpu")
    first, last = json.loads((tmp_path / "run" / "metrics.json").read_text())["history"]
    assert last["train_loss"] < 0.8 * first["train_loss"]


def test_validation_text_never_influences_the_weights(tmp_path):
    # Same first 90%, different last 10%: the trained weights must be identical.
    for name, ending in (("a", "abcdefgh"), ("b", "hgfedcba")):
        train(CONFIG, tmp_path / name, "abcdefgh" * 90 + ending * 10, device="cpu")
    assert same(weights(tmp_path / "a"), weights(tmp_path / "b"))


# A partly similar ending: its loss first falls, then rises with overfitting.
OVERFITTING_TEXT = "abcdefgh" * 450 + "abcdeahf" * 50
OVERFITTING = {**CONFIG, "max_steps": 40, "eval_interval": 5, "learning_rate": 3e-3}


def saved_step(run, name):
    return torch.load(run / WEIGHTS[name], weights_only=True)["step"]


def lowest_step(run):
    history = json.loads((run / "metrics.json").read_text())["history"]
    return min(history, key=lambda h: h["val_loss"])["step"]


def test_best_weights_are_those_with_the_lowest_validation_loss(tmp_path):
    run = tmp_path / "run"
    train(OVERFITTING, run, OVERFITTING_TEXT, device="cpu")
    best = lowest_step(run)
    assert 0 < best < 40  # otherwise this test could not tell best from last
    assert (saved_step(run, "best"), saved_step(run, "final")) == (best, 40)
    train({**OVERFITTING, "max_steps": best}, tmp_path / "short", OVERFITTING_TEXT, device="cpu")
    saved = torch.load(run / "best.pt", weights_only=True)["model"]
    assert same(saved, weights(tmp_path / "short"))


def test_best_weights_are_still_updated_after_resuming(tmp_path):
    run = tmp_path / "run"
    train({**OVERFITTING, "max_steps": 5}, run, OVERFITTING_TEXT, device="cpu")
    train(OVERFITTING, run, OVERFITTING_TEXT, device="cpu", resume=True)
    assert saved_step(run, "best") == lowest_step(run) > 5


def test_resuming_restores_best_weights_lost_in_a_crash(tmp_path):
    train(CONFIG, tmp_path / "run", TEXT, device="cpu")
    assert saved_step(tmp_path / "run", "best") == 8
    (tmp_path / "run" / "best.pt").unlink()
    train(CONFIG, tmp_path / "run", TEXT, device="cpu", resume=True)
    assert saved_step(tmp_path / "run", "best") == 8


def test_training_time_accumulates_over_resumes(tmp_path):
    train({**CONFIG, "max_steps": 4}, tmp_path / "run", TEXT, device="cpu")
    path = tmp_path / "run" / "checkpoint.pt"
    checkpoint = torch.load(path, weights_only=True)
    torch.save({**checkpoint, "seconds": 1000.0}, path)
    train(CONFIG, tmp_path / "run", TEXT, device="cpu", resume=True)
    history = json.loads((tmp_path / "run" / "metrics.json").read_text())["history"]
    assert history[-1]["seconds"] >= 1000  # the resumed part may round to 0.0


def test_resuming_to_an_earlier_step_is_rejected(tmp_path):
    train(CONFIG, tmp_path / "run", TEXT, device="cpu")
    with pytest.raises(ValueError, match="already at step 8"):
        train({**CONFIG, "max_steps": 4}, tmp_path / "run", TEXT, device="cpu", resume=True)


def test_device_may_carry_an_index(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu:0")
    train({**CONFIG, "max_steps": 2}, tmp_path / "run", TEXT, device="cpu:0", resume=True)
    assert saved_step(tmp_path / "run", "final") == 2


def test_existing_run_is_not_overwritten(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    with pytest.raises(FileExistsError, match="--resume"):
        train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")


def test_resuming_with_different_settings_is_rejected(tmp_path):
    # Otherwise the saved settings would not describe how the model was trained.
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    with pytest.raises(ValueError, match="learning_rate"):
        train({**CONFIG, "learning_rate": 0.5}, tmp_path / "run", TEXT, device="cpu", resume=True)


def test_a_setting_unknown_to_the_checkpoint_is_rejected(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    with pytest.raises(ValueError, match="weight_decay"):
        train({**CONFIG, "weight_decay": 0.1}, tmp_path / "run", TEXT, device="cpu", resume=True)


def test_resuming_restores_metrics_lost_in_a_crash(tmp_path):
    # The checkpoint is written first, so a crash can leave metrics.json behind.
    train(CONFIG, tmp_path / "run", TEXT, device="cpu")
    metrics = tmp_path / "run" / "metrics.json"
    complete = json.loads(metrics.read_text())["history"]
    metrics.write_text("{}")
    train(CONFIG, tmp_path / "run", TEXT, device="cpu", resume=True)
    assert json.loads(metrics.read_text())["history"] == complete


def test_resuming_without_a_checkpoint_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        train(CONFIG, tmp_path / "run", TEXT, device="cpu", resume=True)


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


def test_empty_prompt_and_negative_length_are_rejected(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    model, vocab = load_model(tmp_path / "run" / "checkpoint.pt", "cpu")
    with pytest.raises(ValueError, match="prompt"):
        generate_text(model, vocab, "", 5, seed=0)
    with pytest.raises(ValueError, match="length"):
        generate_text(model, vocab, "t", -5, seed=0)
