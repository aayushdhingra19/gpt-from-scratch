from dataclasses import replace

import torch

from gpt import data
from gpt.lecture_steps import STAGES, Head, average_loop, average_matrix, average_softmax, count_bigram_loss, train_stage
from gpt.model import Attention


def test_three_ways_to_average_the_past_agree():
    x = torch.randn(4, 8, 2)
    expected = average_loop(x)
    assert torch.allclose(expected[:, 2], x[:, :3].mean(1), atol=1e-6)
    assert torch.allclose(average_matrix(x), expected, atol=1e-6)
    assert torch.allclose(average_softmax(x), expected, atol=1e-6)


def test_batched_attention_equals_separate_heads():
    # The lecture's exercise 1: one tensor for all heads, same result.
    n_embd, n_head, size, T = 24, 3, 8, 6
    attention = Attention(n_embd, n_head, block_size=T, dropout=0.0)
    q, k, v = attention.query_key_value.weight.split(n_embd)
    x = torch.randn(2, T, n_embd)
    outputs = []
    for h in range(n_head):
        head, rows = Head(n_embd, size, T), slice(h * size, (h + 1) * size)
        head.query.weight.data, head.key.weight.data, head.value.weight.data = q[rows], k[rows], v[rows]
        outputs.append(head(x))
    assert torch.allclose(attention(x), attention.proj(torch.cat(outputs, -1)), atol=1e-5)


def test_no_stage_looks_ahead():
    idx = torch.randint(65, (2, 8))
    changed = idx.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 65
    for stage in STAGES.values():
        model = stage.build(65)
        assert torch.equal(model(idx)[0][:, :5], model(changed)[0][:, :5])


def test_bigram_stage_sees_only_the_current_character():
    model = STAGES["bigram"].build(65)
    a, b = torch.tensor([[1, 2, 3]]), torch.tensor([[9, 9, 3]])
    assert torch.equal(model(a)[0][:, -1], model(b)[0][:, -1])


def test_count_bigram_loss_on_a_known_sequence():
    # After 0 always comes 1 and after 1 always comes 0: with many examples the
    # loss approaches 0, and an untouched table of two characters gives ln 2.
    tokens = torch.tensor([0, 1] * 5000)
    assert count_bigram_loss(tokens, tokens, 2) < 1e-3
    assert abs(count_bigram_loss(tokens[:1], tokens, 2) - 0.6931) < 1e-3


def test_stage_results_depend_on_the_seed_and_nothing_else(monkeypatch):
    monkeypatch.setattr(data, "load_text", lambda: "to be, or not to be: that is the question.\n" * 20)
    name = "four heads"
    monkeypatch.setitem(STAGES, name, replace(STAGES[name], steps=3))
    first = train_stage(name, seed=1)
    assert first == train_stage(name, seed=1)
    assert first != train_stage(name, seed=2)
