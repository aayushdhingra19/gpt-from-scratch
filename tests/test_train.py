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
    for part, key in ((tokens[:cut], "train_loss"), (tokens[cut:], "val_loss")):
        total = 0.0
        for start in range(0, len(part) - 1, 16):
            window = part[start : start + 17]
            log_probs = model(window[None, :-1])[0][0].log_softmax(-1)
            total -= sum(log_probs[t, c].item() for t, c in enumerate(window[1:].tolist()))
        assert logged[key] == pytest.approx(total / (len(part) - 1), abs=1e-4)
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


def test_best_weights_are_those_with_the_lowest_validation_loss(tmp_path):
    # A partly similar ending: its loss first falls, then rises with overfitting.
    text = "abcdefgh" * 450 + "abcdeahf" * 50
    config = {**CONFIG, "max_steps": 40, "eval_interval": 5, "learning_rate": 3e-3}
    train(config, tmp_path / "run", text, device="cpu")
    history = json.loads((tmp_path / "run" / "metrics.json").read_text())["history"]
    lowest = min(history, key=lambda h: h["val_loss"])
    assert 0 < lowest["step"] < 40  # otherwise this test could not tell best from last

    best = torch.load(tmp_path / "run" / "best.pt", weights_only=True)
    assert best["step"] == lowest["step"]
    train({**config, "max_steps": lowest["step"]}, tmp_path / "short", text, device="cpu")
    assert same(best["model"], weights(tmp_path / "short"))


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


def test_empty_prompt_is_rejected(tmp_path):
    train({**CONFIG, "max_steps": 1}, tmp_path / "run", TEXT, device="cpu")
    model, vocab = load_model(tmp_path / "run" / "checkpoint.pt", "cpu")
    with pytest.raises(ValueError, match="prompt"):
        generate_text(model, vocab, "", 5, seed=0)
