"""Compare this project with the lecture's companion code, using the same weights.

    git clone https://github.com/karpathy/ng-video-lecture data/ng-video-lecture
    python -m checks.compare_with_companion data/ng-video-lecture --run runs/lecture

It checks three things: one forward and backward pass, ten training steps, and
(with --run) the validation loss of the trained weights when the companion model
computes it. This runs the part of gpt.py in that clone that defines the model.
"""

import argparse
import math
from pathlib import Path

import torch

from gpt.evaluate import mean_loss
from gpt.model import GPT, GPTConfig
from gpt.sample import WEIGHTS, load_model


def load_companion(folder):
    """The names defined by the companion script before it starts training."""
    source = (folder / "gpt.py").read_text().split("model = GPTLanguageModel()")[0]
    source = source.replace("open('input.txt'", f"open({str(folder / 'input.txt')!r}")
    source = source.replace("'cuda' if torch.cuda.is_available() else 'cpu'", "'cpu'")
    names = {}
    exec(source, names)
    return names


def matching_parameters(ours, theirs):
    """Pairs of (our parameter, [their parameters]); their heads are separate matrices."""
    pairs = [
        (ours.token_embedding.weight, [theirs.token_embedding_table.weight]),
        (ours.position_embedding.weight, [theirs.position_embedding_table.weight]),
        (ours.final_norm.gain, [theirs.ln_f.weight]),
        (ours.final_norm.bias, [theirs.ln_f.bias]),
        (ours.lm_head.weight, [theirs.lm_head.weight]),
        (ours.lm_head.bias, [theirs.lm_head.bias]),
    ]
    for a, b in zip(ours.blocks, theirs.blocks):
        heads = [getattr(h, part).weight for part in ("query", "key", "value") for h in b.sa.heads]
        pairs += [
            (a.attention.query_key_value.weight, heads),
            (a.attention.proj.weight, [b.sa.proj.weight]),
            (a.attention.proj.bias, [b.sa.proj.bias]),
            (a.norm1.gain, [b.ln1.weight]),
            (a.norm1.bias, [b.ln1.bias]),
            (a.norm2.gain, [b.ln2.weight]),
            (a.norm2.bias, [b.ln2.bias]),
        ]
        for i in (0, 2):
            pairs.append((a.feed_forward.net[i].weight, [b.ffwd.net[i].weight]))
            pairs.append((a.feed_forward.net[i].bias, [b.ffwd.net[i].bias]))
    assert len(pairs) == len(list(ours.parameters()))
    return pairs


def largest_gap(pairs):
    return max((m - torch.cat(ps)).abs().max().item() for m, ps in pairs)


def compare_steps(companion):
    # Double precision separates real differences from rounding error.
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    # Evaluation mode: the two models would draw different random dropout masks.
    theirs = companion["GPTLanguageModel"]().eval()
    ours = GPT(GPTConfig(65, 256, 384, 6, 6, 0.2)).eval()
    counts = [sum(p.numel() for p in m.parameters()) for m in (ours, theirs)]
    print(f"parameters: ours {counts[0]:,}, theirs {counts[1]:,}")
    assert counts[0] == counts[1]
    pairs = matching_parameters(ours, theirs)
    for mine, parts in pairs:
        mine.data.copy_(torch.cat([p.data for p in parts]))

    optimizers = [torch.optim.AdamW(m.parameters(), lr=3e-4) for m in (ours, theirs)]
    train_tokens = companion["train_data"]
    for step in range(1, 11):
        starts = torch.randint(len(train_tokens) - 256, (4,))
        x = torch.stack([train_tokens[i : i + 256] for i in starts])
        y = torch.stack([train_tokens[i + 1 : i + 257] for i in starts])
        (our_logits, our_loss), (their_logits, their_loss) = ours(x, y), theirs(x, y)
        for optimizer, loss in zip(optimizers, (our_loss, their_loss)):
            optimizer.zero_grad()
            loss.backward()
        if step == 1:
            logit_gap = (our_logits.flatten() - their_logits.flatten()).abs().max().item()
            grad_gap = largest_gap([(m.grad, [p.grad for p in ps]) for m, ps in pairs])
            print(f"same weights, largest logit difference {logit_gap:.1e}, gradient {grad_gap:.1e}")
            assert max(logit_gap, grad_gap) < 1e-12
        for optimizer in optimizers:
            optimizer.step()
    weight_gap = largest_gap([(m.data, [p.data for p in ps]) for m, ps in pairs])
    print(f"loss at training step 10: ours {our_loss:.12f}, theirs {their_loss:.12f}")
    print(f"largest weight difference after 10 AdamW steps: {weight_gap:.1e}")
    assert abs(our_loss - their_loss) < 1e-9 and weight_gap < 1e-9
    torch.set_default_dtype(torch.float32)


@torch.no_grad()
def compare_trained_model(companion, path):
    """Let the companion's model and split judge our trained weights."""
    ours, _ = load_model(path, "cpu")
    theirs = companion["GPTLanguageModel"]().eval()
    for mine, parts in matching_parameters(ours, theirs):
        for source, target in zip(mine.split([len(p) for p in parts]), parts):
            target.data.copy_(source)
    val = companion["val_data"]
    total = 0.0
    for start in range(0, len(val) - 1, 256):
        x, y = val[start : start + 256][None], val[start + 1 : start + 257][None]
        x = x[:, : y.shape[1]]  # the last character has no successor to predict
        total += theirs(x, y)[1].item() * y.shape[1]
    judged = total / (len(val) - 1)
    measured = mean_loss(ours, val, 256, "cpu")
    print(f"validation loss of {path}: companion model {judged:.6f}, this project {measured:.6f}")
    assert math.isclose(judged, measured, abs_tol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="clone of ng-video-lecture")
    parser.add_argument("--run", type=Path, help="also check the trained model in this folder")
    args = parser.parse_args()
    companion = load_companion(args.folder)
    compare_steps(companion)
    if args.run:
        for file in WEIGHTS.values():
            compare_trained_model(companion, args.run / file)
