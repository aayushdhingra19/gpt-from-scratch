"""Generate text from a trained checkpoint."""

import argparse

import torch

from gpt.data import Vocabulary
from gpt.model import GPT, GPTConfig, available_devices


# The two sets of weights every training run leaves behind.
WEIGHTS = {"best": "best.pt", "final": "checkpoint.pt"}


def load_model(path, device):
    """Return (model ready for inference, vocabulary) from a training checkpoint."""
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    vocab = Vocabulary(checkpoint["chars"])
    model = GPT(GPTConfig(vocab_size=len(vocab), **checkpoint["config"]["model"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), vocab


def generate_text(model, vocab, prompt, length, seed):
    """Return the prompt followed by `length` sampled characters."""
    if not prompt:
        raise ValueError("the prompt needs at least one character")
    if length < 0:
        raise ValueError("the length cannot be negative")
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    out = model.generate(vocab.encode(prompt)[None].to(device), length)
    return vocab.decode(out[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/lecture", help="training output folder")
    parser.add_argument(
        "--weights", choices=WEIGHTS, default="best", help="lowest validation loss, or last step"
    )
    parser.add_argument("--prompt", default="\n", help="text to continue (default: a newline)")
    parser.add_argument("--length", type=int, default=500, help="characters to generate")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=available_devices()[-1])
    args = parser.parse_args()
    model, vocab = load_model(f"{args.run}/{WEIGHTS[args.weights]}", args.device)
    print(generate_text(model, vocab, args.prompt, args.length, args.seed))


if __name__ == "__main__":
    main()
