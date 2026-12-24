"""Train a GPT. Every evaluation saves a checkpoint, so a run can resume, and the
weights with the lowest validation loss so far are kept separately in best.pt."""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

from gpt import data
from gpt.evaluate import mean_loss
from gpt.model import GPT, GPTConfig, available_devices


# Settings that may change on resume without changing what is learned, apart
# from how long training lasts and which dropout masks are drawn.
FREE_TO_CHANGE = {"max_steps", "eval_interval", "micro_batches"}


def get_rng_state(device, batches):
    """Everything random: batch choice, and dropout on the CPU or the GPU."""
    state = {"batches": batches.get_state(), "cpu": torch.get_rng_state()}
    kind = torch.device(device).type
    if kind != "cpu":
        state["gpu"] = getattr(torch, kind).get_rng_state()
    return state


def set_rng_state(state, device, batches):
    batches.set_state(state["batches"])
    torch.set_rng_state(state["cpu"])
    kind = torch.device(device).type
    if kind != "cpu" and "gpu" in state:
        getattr(torch, kind).set_rng_state(state["gpu"])


def environment(device):
    chip = platform.processor()
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        chip = subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return {
        "device": device,
        "chip": chip,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def write_atomically(path, write):
    """Write to a temporary file, then swap it in: a crash cannot leave half a file."""
    temporary = path.with_suffix(".tmp")
    write(temporary)
    os.replace(temporary, path)


def train(config, out_dir, text, device, resume=False):
    batch_size, micro_batches = config["batch_size"], config["micro_batches"]
    if batch_size % micro_batches:
        raise ValueError(f"batch_size={batch_size} is not divisible by micro_batches={micro_batches}")
    out_dir = Path(out_dir)
    checkpoint_path = out_dir / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"{checkpoint_path} exists; use --resume or another --out")
    if resume and not checkpoint_path.exists():
        raise FileNotFoundError(f"nothing to resume: {checkpoint_path} does not exist yet")

    torch.manual_seed(config["seed"])
    # Batches have their own generator, so nothing else can change their order.
    batches = torch.Generator().manual_seed(config["seed"])
    vocab = data.Vocabulary.from_text(text)
    train_tokens, val_tokens = data.split(vocab.encode(text))
    model_config = GPTConfig(vocab_size=len(vocab), **config["model"])
    block_size = model_config.block_size
    model = GPT(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    step, history, earlier_seconds = 0, [], 0.0

    if resume:
        # Only tensors and plain values are loaded, never arbitrary code.
        saved = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        changed = [k for k in config if k not in FREE_TO_CHANGE and config[k] != saved["config"].get(k)]
        if changed:
            raise ValueError(f"cannot resume with different settings: {', '.join(changed)}")
        if config["max_steps"] < saved["step"]:
            raise ValueError(f"this run is already at step {saved['step']}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, history, earlier_seconds = saved["step"], saved["history"], saved["seconds"]
        set_rng_state(saved["rng"], device, batches)
        print(f"resuming at step {step}")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    started = time.perf_counter()

    def write_metrics():
        metrics = {"config": config, "environment": environment(device), "history": history}
        content = json.dumps(metrics, indent=2) + "\n"
        write_atomically(out_dir / "metrics.json", lambda path: path.write_text(content))

    def save_if_best(weights):
        if weights["step"] == min(history, key=lambda h: h["val_loss"])["step"]:
            write_atomically(out_dir / "best.pt", lambda path: torch.save(weights, path))

    def evaluate_and_save():
        model.eval()  # dropout off
        history.append(
            {
                "step": step,
                "train_loss": mean_loss(model, train_tokens, block_size, device),
                "val_loss": mean_loss(model, val_tokens, block_size, device),
            }
        )
        model.train()
        seconds = earlier_seconds + time.perf_counter() - started
        history[-1]["seconds"] = round(seconds, 1)
        weights = {
            "config": config,
            "chars": vocab.chars,
            "step": step,
            "model": model.state_dict(),
        }
        checkpoint = {
            **weights,
            "optimizer": optimizer.state_dict(),
            "history": history,
            "seconds": seconds,
            "rng": get_rng_state(device, batches),
        }
        write_atomically(checkpoint_path, lambda path: torch.save(checkpoint, path))
        save_if_best(weights)
        write_metrics()
        print(
            f"step {step:5d}  train {history[-1]['train_loss']:.4f}  "
            f"val {history[-1]['val_loss']:.4f}  {seconds / 60:.1f} min",
            flush=True,
        )

    model.train()
    if resume:
        # A crash right after the checkpoint may have prevented these two writes.
        save_if_best({key: saved[key] for key in ("config", "chars", "step", "model")})
        write_metrics()
    else:
        evaluate_and_save()
    while step < config["max_steps"]:
        x, y = data.sample_batch(train_tokens, batch_size, block_size, batches)
        # Gradients of the micro-batches add up to the full batch's gradient
        # while only one micro-batch at a time occupies GPU memory.
        optimizer.zero_grad(set_to_none=True)
        for part_x, part_y in zip(x.chunk(micro_batches), y.chunk(micro_batches)):
            _, loss = model(part_x.to(device), part_y.to(device))
            (loss / micro_batches).backward()
        optimizer.step()
        step += 1
        if step % config["eval_interval"] == 0 or step == config["max_steps"]:
            evaluate_and_save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lecture.json")
    parser.add_argument("--out", help="output folder (default: runs/<config name>)")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    parser.add_argument("--max-steps", type=int, help="override the configured number of steps")
    parser.add_argument("--device", default=available_devices()[-1])
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    out_dir = args.out or f"runs/{Path(args.config).stem}"
    train(config, out_dir, data.load_text(), args.device, args.resume)


if __name__ == "__main__":
    main()
