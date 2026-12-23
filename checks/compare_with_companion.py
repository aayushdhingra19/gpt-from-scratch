"""Copy one set of weights into this model and the lecture's, and compare them.

    git clone https://github.com/karpathy/ng-video-lecture data/ng-video-lecture
    python -m checks.compare_with_companion data/ng-video-lecture

This runs gpt.py from that clone (only the part that defines the model).
"""

import sys
from pathlib import Path

import torch

from gpt.model import GPT, GPTConfig

# Double precision separates real differences from rounding error.
torch.set_default_dtype(torch.float64)
folder = Path(sys.argv[1])
source = (folder / "gpt.py").read_text().split("model = GPTLanguageModel()")[0]
source = source.replace("open('input.txt'", f"open({str(folder / 'input.txt')!r}")
source = source.replace("'cuda' if torch.cuda.is_available() else 'cpu'", "'cpu'")
lecture = {}
exec(source, lecture)

torch.manual_seed(0)
theirs = lecture["GPTLanguageModel"]().eval()
ours = GPT(GPTConfig(65, 256, 384, 6, 6, 0.2)).eval()

# Their name for each of our parameters. Their heads are separate matrices.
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
for mine, parts in pairs:
    mine.data.copy_(torch.cat([p.data for p in parts]))

idx = torch.randint(65, (4, 257))
x, y = idx[:, :-1], idx[:, 1:].contiguous()  # their loss code needs contiguous targets
our_logits, our_loss = ours(x, y)
their_logits, their_loss = theirs(x, y)
our_loss.backward()
their_loss.backward()
grad_error = max((m.grad - torch.cat([p.grad for p in ps])).abs().max() for m, ps in pairs)
largest_grad = max(m.grad.abs().max() for m, _ in pairs)
logit_error = (our_logits.flatten() - their_logits.flatten()).abs().max()

counts = [sum(p.numel() for p in m.parameters()) for m in (ours, theirs)]
print(f"parameters: ours {counts[0]:,}, theirs {counts[1]:,}")
print(f"loss: ours {our_loss:.12f}, theirs {their_loss:.12f}")
print(f"largest logit difference: {logit_error:.1e} (largest logit {their_logits.abs().max():.2f})")
print(f"largest gradient difference: {grad_error:.1e} (largest gradient {largest_grad:.2f})")
assert counts[0] == counts[1] and logit_error < 1e-12 and grad_error < 1e-12
