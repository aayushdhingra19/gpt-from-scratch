import pytest
import torch

from gpt import data


def test_real_dataset_has_the_expected_size_and_split():
    # load_text() also verifies the SHA-256, so a changed file fails here.
    text = data.load_text()
    vocab = data.Vocabulary.from_text(text)
    train, val = data.split(vocab.encode(text))
    assert len(vocab) == 65
    assert (len(train), len(val)) == (1_003_854, 111_540)


def test_corrupted_dataset_is_rejected(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("not Shakespeare")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_text(path)


def test_split_keeps_order_and_loses_nothing():
    tokens = torch.arange(100)
    train, val = data.split(tokens)
    assert torch.equal(torch.cat([train, val]), tokens)
    assert len(train) == 90


def test_vocabulary_round_trip():
    vocab = data.Vocabulary.from_text("hello world")
    assert vocab.decode(vocab.encode("hold row")) == "hold row"


def test_unknown_character_gives_a_clear_error():
    vocab = data.Vocabulary.from_text("abc")
    with pytest.raises(ValueError, match="'z'"):
        vocab.encode("abz")


def test_targets_are_inputs_shifted_by_one():
    # Tokens equal their own position, so the right target is always input + 1.
    x, y = data.sample_batch(torch.arange(1000), 16, 8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (16, 8)
    assert torch.equal(y, x + 1)


def test_batches_can_reach_both_ends_of_the_data():
    # With 6 tokens and blocks of 4 there are exactly two valid windows: 0-4 and 1-5.
    x, y = data.sample_batch(torch.arange(6), 200, 4, torch.Generator().manual_seed(0))
    assert x.min() == 0
    assert y.max() == 5


def test_same_seed_gives_the_same_batches():
    tokens = torch.arange(1000)
    a = data.sample_batch(tokens, 8, 8, torch.Generator().manual_seed(3))[0]
    b = data.sample_batch(tokens, 8, 8, torch.Generator().manual_seed(3))[0]
    assert torch.equal(a, b)
