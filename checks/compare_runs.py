"""Did two training runs with the same config end up bit for bit identical?

    python -m checks.compare_runs runs/first runs/second
"""

import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    a, b = (
        torch.load(Path(run) / "checkpoint.pt", weights_only=True, map_location="cpu")
        for run in sys.argv[1:3]
    )
    assert a["config"] == b["config"], "the runs used different settings"
    losses = [
        [(h["step"], h["train_loss"], h["val_loss"]) for h in run["history"]] for run in (a, b)
    ]
    moments = [
        {(i, k): v for i, state in run["optimizer"]["state"].items() for k, v in state.items()}
        for run in (a, b)
    ]
    same = {
        "steps": a["step"] == b["step"],
        "every logged loss": losses[0] == losses[1],
        "all weights": all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]),
        "optimizer state": all(torch.equal(moments[0][k], moments[1][k]) for k in moments[0]),
        "random state": all(torch.equal(a["rng"][k], b["rng"][k]) for k in a["rng"]),
    }
    minutes = " and ".join(f"{run['seconds'] / 60:.0f}" for run in (a, b))
    print(f"two separate runs of {a['step']:,} steps, {len(losses[0])} evaluations each")
    print(f"they took {minutes} minutes")
    for name, identical in same.items():
        print(f"  {name}: {'identical' if identical else 'DIFFERENT'}")
    sys.exit(not all(same.values()))
