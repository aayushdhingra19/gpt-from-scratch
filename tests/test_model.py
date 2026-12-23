"""Tests aimed at mistakes that could still train and produce plausible text."""

import math

import pytest
import torch
from torch.nn import functional as F

from gpt.model import GPT, Attention, Block, FeedForward, GPTConfig, LayerNorm

SMALL = GPTConfig(vocab_size=11, block_size=8, n_embd=24, n_head=3, n_layer=2, dropout=0.0)
LECTURE = GPTConfig(vocab_size=65, block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2)


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)


def tokens(batch=2, length=8):
    return torch.randint(SMALL.vocab_size, (batch, length))


def test_later_tokens_never_change_earlier_predictions():
    model = GPT(SMALL).eval()
    idx = tokens()
    before, _ = model(idx)
    for t in range(1, 8):
        changed = idx.clone()
        changed[:, t:] = (changed[:, t:] + 1) % SMALL.vocab_size
        after, _ = model(changed)
        assert torch.equal(before[:, :t], after[:, :t])
        # and the changed token itself does matter, so the check is not vacuous
        assert not torch.allclose(before[:, t], after[:, t])


def test_every_earlier_token_can_influence_the_last_prediction():
    model = GPT(SMALL).eval()
    idx = tokens(batch=1)
    before, _ = model(idx)
    for t in range(8):
        changed = idx.clone()
        changed[0, t] = (changed[0, t] + 1) % SMALL.vocab_size
        assert not torch.allclose(before[0, -1], model(changed)[0][0, -1])


def test_batch_rows_do_not_influence_each_other():
    model = GPT(SMALL).eval()
    idx = tokens(batch=2)
    together, _ = model(idx)
    alone, _ = model(idx[:1])
    assert torch.allclose(together[:1], alone, atol=1e-6)


def test_token_order_matters():
    # Without position embeddings, swapping two earlier tokens changes nothing
    # for the last position in a one-layer model.
    model = GPT(GPTConfig(11, 8, 24, 3, 1, 0.0)).eval()
    a, b = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 1, 3]])
    assert not torch.allclose(model(a)[0][0, -1], model(b)[0][0, -1])


def test_attention_matches_pytorch():
    attention = Attention(n_embd=24, n_head=3, block_size=8, dropout=0.0)
    x = torch.randn(2, 8, 24)
    q, k, v = (
        part.view(2, 8, 3, 8).transpose(1, 2)
        for part in attention.query_key_value(x).split(24, dim=-1)
    )
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = attention.proj(expected.transpose(1, 2).reshape(2, 8, 24))
    assert torch.allclose(attention(x), expected, atol=1e-5)


def test_layer_norm_matches_pytorch():
    x = torch.randn(4, 5, 24) * 3 + 2
    assert torch.allclose(LayerNorm(24)(x), torch.nn.LayerNorm(24)(x), atol=1e-6)


def test_parameter_count_matches_the_companion_model():
    assert sum(p.numel() for p in GPT(LECTURE).parameters()) == 10_788_929


def test_untrained_model_starts_near_a_uniform_guess():
    # About 0.08 above ln 65 is expected; see checks/untrained_loss.py.
    idx = torch.randint(65, (4, 257))
    _, loss = GPT(LECTURE).eval()(idx[:, :-1], idx[:, 1:])
    assert abs(loss.item() - math.log(65)) < 0.25


def test_initial_weights_are_small_and_biases_zero():
    model = GPT(LECTURE)
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            assert module.weight.std().item() == pytest.approx(0.02, rel=0.05)
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            assert not module.bias.any()


def test_both_parts_of_a_block_add_to_their_input():
    # With both output layers silenced, only the residual paths are left.
    block, x = Block(24, 3, 8, dropout=0.0), torch.randn(2, 8, 24)
    for layer in (block.attention.proj, block.feed_forward.net[2]):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    assert torch.equal(block(x), x)


def test_feed_forward_matches_the_formula():
    layer, x = FeedForward(24, dropout=0.0), torch.randn(2, 8, 24)
    first, second = layer.net[0], layer.net[2]
    hidden = (x @ first.weight.T + first.bias).clamp(min=0)
    assert hidden.shape[-1] == 4 * 24
    assert torch.allclose(layer(x), hidden @ second.weight.T + second.bias, atol=1e-5)


def test_feed_forward_uses_dropout():
    layer, x = FeedForward(24, dropout=0.5), torch.randn(2, 8, 24)
    assert not torch.equal(layer(x), layer(x))


@pytest.mark.parametrize("silenced", ["weight_dropout", "output_dropout"])
def test_attention_drops_both_weights_and_outputs(silenced):
    attention = Attention(24, 3, 8, dropout=0.5)
    setattr(attention, silenced, torch.nn.Identity())  # leaves only the other one
    x = torch.randn(2, 8, 24)
    assert not torch.equal(attention(x), attention(x))


def test_loss_is_the_mean_negative_log_probability_of_the_targets():
    model, idx, targets = GPT(SMALL).eval(), tokens(), tokens()
    logits, loss = model(idx, targets)
    probs = logits.exp() / logits.exp().sum(-1, keepdim=True)
    by_hand = [-math.log(probs[b, t, targets[b, t]].item()) for b in range(2) for t in range(8)]
    assert loss.item() == pytest.approx(sum(by_hand) / len(by_hand), abs=1e-5)


def test_can_memorise_one_batch():
    model = GPT(SMALL)
    idx, targets = tokens(4), tokens(4)
    # Repeated contexts with different targets would make memorising impossible.
    idx[:, 0] = torch.arange(4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(idx, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_dropout_is_active_only_in_training_mode():
    model = GPT(GPTConfig(11, 8, 24, 3, 2, dropout=0.5))
    idx = tokens()
    assert not torch.equal(model(idx)[0], model(idx)[0])
    model.eval()
    assert torch.equal(model(idx)[0], model(idx)[0])


def test_generation_extends_the_prompt_past_the_context_length():
    model = GPT(SMALL).eval()
    prompt = tokens(batch=2, length=3)
    out = model.generate(prompt, 20)
    assert out.shape == (2, 23)
    assert torch.equal(out[:, :3], prompt)


def test_generation_samples_from_the_predicted_distribution():
    # Always taking the most likely character, reading the wrong position, or
    # keeping the wrong end of a long prompt would still look like text.
    model = GPT(SMALL).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(40)  # make the distribution clearly uneven
    prompt = tokens(batch=1, length=12)  # longer than the context of 8
    expected = model(prompt[:, -8:])[0][0, -1].softmax(-1)
    draws = model.generate(prompt.expand(20_000, -1), 1)[:, -1]
    observed = torch.bincount(draws, minlength=11) / 20_000
    assert expected.max() - expected.min() > 0.05
    assert torch.allclose(observed, expected, atol=0.015)


def test_width_must_divide_evenly_between_heads():
    with pytest.raises(ValueError, match="divisible"):
        GPT(GPTConfig(11, 8, 25, 3, 1, 0.0))


def test_embeddings_equal_table_lookups():
    model, idx = GPT(SMALL).eval(), tokens()
    x = model.token_embedding(idx) + model.position_embedding(torch.arange(8))
    expected = model.lm_head(model.final_norm(model.blocks(x)))
    assert torch.allclose(model(idx)[0], expected, atol=1e-6)
