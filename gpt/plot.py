"""Draw the figures from saved results. Only the lecture's own 1.48 is typed in."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
LECTURE_FINAL_LOSS = 1.48  # validation loss quoted in the lecture


def new_figure(title, height=4.0):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
    figure, axes = plt.subplots(figsize=(7.5, height), dpi=160)
    axes.set_title(title, loc="left", fontsize=11, pad=12)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#cccccc")
    axes.tick_params(colors=MUTED, length=0)
    axes.grid(axis="y", color="#eeeeee")
    axes.set_axisbelow(True)
    return figure, axes


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path}")


def plot_loss(run):
    history = json.loads((run / "metrics.json").read_text())["history"]
    figure, axes = new_figure("Loss over each whole split during training")
    steps = [h["step"] for h in history]
    for key, name, color in (("train_loss", "training", BLUE), ("val_loss", "validation", ORANGE)):
        losses = [h[key] for h in history]
        axes.plot(steps, losses, color=color, lw=2, marker="o", ms=4, label=name)
        axes.annotate(f"{losses[-1]:.2f}", (steps[-1], losses[-1]), (8, -3), textcoords="offset points")
    best = min(history, key=lambda h: h["val_loss"])
    axes.annotate(
        f"best: {best['val_loss']:.3f} at step {best['step']}",
        (best["step"], best["val_loss"]),
        (0, 28),
        textcoords="offset points",
        ha="center",
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    axes.axhline(LECTURE_FINAL_LOSS, color=MUTED, lw=1, ls=(0, (4, 4)), label="lecture, validation (1.48)")
    axes.set(xlabel="training step", ylabel="cross-entropy loss (nats per character)")
    axes.legend(frameon=False)
    save(figure, run / "loss.png")


def plot_context(run):
    evaluation = json.loads((run / "evaluation.json").read_text())
    history = json.loads((run / "metrics.json").read_text())["history"]
    if evaluation["final"]["step"] != history[-1]["step"]:
        raise ValueError("evaluation.json is older than the last checkpoint: run gpt.evaluate again")
    by_context = evaluation["best"]["loss_by_context_length"]
    figure, axes = new_figure("Loss by how much earlier text the model can see (best weights)")
    for name, color in (("training", BLUE), ("validation", ORANGE)):
        losses = by_context[name]["loss"]
        # Average within 1, 2, 3-4, 5-8, ... characters: single lengths are noisy.
        edges = [0] + [2**i for i in range(len(losses).bit_length())]
        if edges[-1] < len(losses):
            edges.append(len(losses))
        means = [statistics.mean(losses[a:b]) for a, b in zip(edges, edges[1:])]
        axes.plot(range(len(means)), means, color=color, lw=2, marker="o", ms=5, label=f"{name} text")
        axes.annotate(f"{means[-1]:.2f}", (len(means) - 1, means[-1]), (8, -3), textcoords="offset points")
    labels = [str(b) if b - a == 1 else f"{a + 1}-{b}" for a, b in zip(edges, edges[1:])]
    axes.set_xticks(range(len(labels)), labels)
    axes.set(xlabel="characters of context", ylabel="loss (nats per character)")
    axes.legend(frameon=False)
    save(figure, run / "context.png")


def plot_stages(path):
    stages = json.loads(path.read_text())["stages"]
    figure, axes = new_figure("Validation loss as the lecture's model is built up")
    # JSON keeps the order of the lecture, so the loss should fall left to right.
    x = range(len(stages))
    means = [statistics.mean(s["val_loss"]) for s in stages.values()]
    axes.plot(x, [s["lecture_val_loss"] for s in stages.values()], "_", color=ORANGE, ms=26, mew=2.5, label="quoted in the lecture")
    axes.plot(x, means, "o", color=BLUE, ms=8, label="this project, mean over seeds")
    for i, mean in enumerate(means):
        axes.annotate(f"{mean:.2f}", (i, mean), (18, -4), textcoords="offset points")
    axes.set_xticks(x, [name.replace(" ", "\n", 1) for name in stages])
    axes.set_xlim(-0.5, len(stages) - 0.3)
    axes.set_ylabel("cross-entropy loss (nats per character)")
    axes.legend(frameon=False)
    save(figure, path.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="folder with metrics.json and evaluation.json")
    parser.add_argument("--stages", type=Path, help="output of gpt.lecture_steps")
    args = parser.parse_args()
    if not (args.run or args.stages):
        parser.error("nothing to draw: give --run or --stages")
    if args.run:
        plot_loss(args.run)
        if (args.run / "evaluation.json").exists():
            plot_context(args.run)
        else:
            print("no evaluation.json yet: run gpt.evaluate to get the context figure")
    if args.stages:
        plot_stages(args.stages)


if __name__ == "__main__":
    main()
