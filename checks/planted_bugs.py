"""Plant one bug at a time in a copy of the code and check that a test fails.

    python -m checks.planted_bugs

Each bug is one that would still run, and in most cases still train and print
Shakespeare-like text.
"""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gpt import data

ROOT = Path(__file__).resolve().parent.parent
BUGS = [
    # description, file, correct code, buggy code
    ("mask lets each token see the next one", "model.py", ".triu(1)", ".triu(2)"),
    ("mask hides the token itself", "model.py", ".triu(1)", ".triu(1) | (torch.eye(block_size).bool() & (torch.arange(block_size) > 0))"),
    ("scores scaled by width, not head size", "model.py", "/ S**0.5", "/ C**0.5"),
    ("scores not scaled", "model.py", " / S**0.5", ""),
    ("softmax over the wrong axis", "model.py", "F.softmax(scores, dim=-1)", "F.softmax(scores, dim=-2)"),
    ("heads scrambled when joined", "model.py", "out.transpose(1, 2).reshape(B, T, C)", "out.reshape(B, T, C)"),
    ("layer norm uses n - 1", "model.py", "correction=0", "correction=1"),
    ("no dropout after feed-forward", "model.py", "            nn.Dropout(dropout),\n        )", "        )"),
    ("position embedding missing", "model.py", " + self.position_embedding.weight[:T]", ""),
    ("attention residual missing", "model.py", "x = x + self.attention", "x = self.attention"),
    ("feed-forward residual missing", "model.py", "x = x + self.feed_forward", "x = self.feed_forward"),
    ("no nonlinearity", "model.py", "nn.ReLU()", "nn.Identity()"),
    ("no dropout on attention weights", "model.py", "self.weight_dropout(F.softmax(scores, dim=-1))", "F.softmax(scores, dim=-1)"),
    ("default initialisation", "model.py", "self.apply(self._init_weights)", "pass"),
    ("generation keeps the oldest context", "model.py", "idx[:, -self.config.block_size :]", "idx[:, : self.config.block_size]"),
    ("generation always takes the likeliest", "model.py", "torch.multinomial(probs, 1)", "probs.argmax(-1, keepdim=True)"),
    ("generation reads the first position", "model.py", "logits[:, -1]", "logits[:, 0]"),
    ("targets not shifted", "data.py", "windows[:, 1:]", "windows[:, :-1]"),
    ("last window can never be drawn", "data.py", "len(tokens) - block_size,", "len(tokens) - block_size - 1,"),
    ("training on all data", "train.py", "sample_batch(train_tokens", "sample_batch(torch.cat([train_tokens, val_tokens])"),
    ("dropout on while evaluating", "train.py", "model.eval()  # dropout off", "pass"),
    ("dropout off after the first evaluation", "train.py", "        model.train()\n        seconds", "        seconds"),
    ("micro-batch gradients not averaged", "train.py", "(loss / micro_batches)", "loss"),
    ("gradients never cleared", "train.py", "optimizer.zero_grad(set_to_none=True)", "pass"),
    ("optimizer state lost on resume", "train.py", 'optimizer.load_state_dict(saved["optimizer"])', "pass"),
    ("random state lost on resume", "train.py", 'set_rng_state(saved["rng"], device, batches)', "pass"),
    ("validation loss computed on training text", "train.py", "mean_loss(model, val_tokens", "mean_loss(model, train_tokens"),
    ("latest weights saved as the best", "train.py", 'if weights["step"] == min(history, key=lambda h: h["val_loss"])["step"]:', "if True:"),
    ("best weights not updated after a resume", "train.py", 'min(history, key=lambda h: h["val_loss"])["step"]:', 'min(history, key=lambda h: h["val_loss"])["step"] and not resume:'),
    ("training time before a resume lost", "train.py", "seconds = earlier_seconds + time", "seconds = time"),
    ("configured learning rate ignored", "train.py", 'lr=config["learning_rate"]', "lr=1e-2"),
    ("best and final weights swapped", "sample.py", '"best": "best.pt", "final": "checkpoint.pt"', '"best": "checkpoint.pt", "final": "best.pt"'),
    ("dropout on while sampling", "sample.py", ".eval(), vocab", ", vocab"),
    ("windows averaged instead of characters", "evaluate.py", "torch.cat([full.flatten(), tail.flatten()]).double().mean()", "((full.mean() + tail.mean()) / 2)"),
    ("context curves swapped", "evaluate.py", '("training", train[: len(val)]), ("validation", val)', '("validation", train[: len(val)]), ("training", val)'),
    ("wrong part scored as the new play", "evaluate.py", "mean_loss(model, val[tempest:]", "mean_loss(model, val[:tempest]"),
    ("copying checked against validation text", "evaluate.py", "longest_shared_passage(sample, train_text)", "longest_shared_passage(sample, val_text)"),
    ("lecture's estimate made on training text", "evaluate.py", "random_batch_loss(model, val,", "random_batch_loss(model, train,"),
    ("stride ignored", "evaluate.py", "tokens.unfold(0, block_size + 1, stride)", "tokens.unfold(0, block_size + 1, 1)"),
    ("highest loss marked as the best", "plot.py", 'min(history, key=lambda h: h["val_loss"])', 'max(history, key=lambda h: h["val_loss"])'),
    ("plotted curves swapped", "plot.py", '("train_loss", "training", BLUE), ("val_loss", "validation", ORANGE)', '("val_loss", "training", BLUE), ("train_loss", "validation", ORANGE)'),
    ("stage models not seeded", "lecture_steps.py", "    torch.manual_seed(seed)\n", ""),
    ("evaluation drops the final window", "evaluate.py", "if len(rest) > 1", "if False"),
]


def tests_pass(file, correct, buggy):
    """Run the tests on a copy of the project in which `correct` became `buggy`."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for name in ("gpt", "tests", "data"):
            ignore = shutil.ignore_patterns("__pycache__", "ng-video-lecture")
            shutil.copytree(ROOT / name, copy / name, ignore=ignore)
        shutil.copy(ROOT / "pytest.ini", copy)
        path = copy / "gpt" / file
        code = path.read_text()
        assert code.count(correct) == 1, f"{file}: {correct!r} must appear exactly once"
        path.write_text(code.replace(correct, buggy))
        # The GPU case repeats the CPU one, so it is skipped to save time.
        command = [sys.executable, "-m", "pytest", "-qx", "-k", "not mps", "-p", "no:cacheprovider"]
        result = subprocess.run(command, cwd=copy, capture_output=True, text=True)
        assert result.returncode in (0, 1), result.stdout + result.stderr
        return result.returncode == 0


if __name__ == "__main__":
    data.load_text()  # the copies share one download
    # Without this, a broken copy would make every bug look caught.
    assert tests_pass("model.py", ".triu(1)", ".triu(1)"), "tests fail on the correct code"
    print("passes  correct code")
    with ThreadPoolExecutor(4) as pool:
        outcomes = list(pool.map(lambda bug: tests_pass(*bug[1:]), BUGS))
    for (description, file, *_), survived in zip(BUGS, outcomes):
        print(f"{'MISSED' if survived else 'caught'}  {file:12} {description}")
    print(f"{outcomes.count(False)} of {len(BUGS)} planted bugs caught")
    sys.exit(any(outcomes))
