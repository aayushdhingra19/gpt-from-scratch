"""Train the lecture's own gpt.py, unchanged apart from two settings, as a control.

    git clone https://github.com/karpathy/ng-video-lecture data/ng-video-lecture
    python -m checks.run_companion data/ng-video-lecture 3fdc1ea   # as in the video
    python -m checks.run_companion data/ng-video-lecture 5220142   # current version

Nothing from this project is used, so the result cannot share its mistakes. The
two changes: run on the available GPU, and estimate the loss from 50 random
batches instead of 200 to save time. The full output goes to
results/companion_<commit>.txt. Each run takes about 1.5 hours on an Apple M3.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from gpt.train import available_devices

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="clone of ng-video-lecture")
    parser.add_argument("commit", help="version of gpt.py to run")
    args = parser.parse_args()

    show = ["git", "-C", str(args.folder), "show", f"{args.commit}:gpt.py"]
    script = subprocess.run(show, capture_output=True, text=True, check=True).stdout
    for old, new in (
        ("'cuda' if torch.cuda.is_available() else 'cpu'", repr(available_devices()[-1])),
        ("eval_iters = 200", "eval_iters = 50"),
    ):
        assert script.count(old) == 1, f"{old!r} not found exactly once"
        script = script.replace(old, new)

    log = Path("results") / f"companion_{args.commit}.txt"
    print(f"running gpt.py at {args.commit}; output goes to runs/ first, then to {log}")
    unfinished = Path("runs") / log.name  # an earlier result is replaced only on success
    unfinished.parent.mkdir(exist_ok=True)
    with unfinished.open("w") as output:
        command = [sys.executable, "-u", "-c", script]
        subprocess.run(command, cwd=args.folder, stdout=output, stderr=subprocess.STDOUT, check=True)
    unfinished.replace(log)
