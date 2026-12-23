# GPT from scratch

A small GPT, written from basic PyTorch layers and trained on a laptop. It learns
to write Shakespeare-like text one character at a time. The project follows Andrej
Karpathy's lecture [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY)
with an independent implementation, tests, and saved evidence for every result.

## Result

The full-size model from the lecture (10.8 million parameters, 5,000 steps) was
trained on a base MacBook with an Apple M3 chip and 8 GB of memory in **@@TIME@@**.

| | Validation loss |
|---|---|
| Untrained | @@V0@@ |
| Bigram table, counted from the training text | 2.48 |
| **This model, whole validation split** | **@@VAL@@** |
| This model, measured the lecture's way | @@VALR@@ |
| Quoted in the lecture | 1.48 |

Loss is the average negative log-probability of the correct next character, so
lower is better. @@VAL@@ means the model gives the correct character a
probability of about @@PROB@@ (geometric mean), against 1/65 for a blind guess.

The lecture's 1.48 is a close reference, not an identical setup. The model in the video
used PyTorch's default initialisation and scaled attention by the full width. This one uses the
corrections the companion code received afterwards. All other settings are the same.

![Loss during training](results/lecture/loss.png)

The beginning of its [10,000-character sample](results/lecture/sample.txt), unedited:

```text
@@SAMPLE@@
```

@@COMMENT@@

## Run it

Tested with Python 3.12 on macOS. An Apple or NVIDIA GPU is used if present,
otherwise the CPU (NVIDIA was not tested).

```bash
git clone https://github.com/aayushdhingra19/gpt-from-scratch.git
cd gpt-from-scratch
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

The dataset (1.1 MB) downloads itself on first use and is checked against a fixed hash.

**Quick version**, about half a minute on an M3. It trains a smaller model that reaches a
validation loss of about 1.78 ([saved run](results/quick/metrics.json)):

```bash
python -m gpt.train --config configs/quick.json
python -m gpt.sample --run runs/quick --prompt "ROMEO:"
```

**Full version**, the result above:

```bash
python -m gpt.train
python -m gpt.evaluate
python -m gpt.plot --run runs/lecture
python -m gpt.sample --prompt "ROMEO:" --length 500
```

A checkpoint is saved every 250 steps. If training is interrupted, continue with
`python -m gpt.train --resume`. If memory runs out, raise `micro_batches` in
the config: it uses less memory without changing the batch size.

**The lecture's step-by-step models**, on the CPU:

```bash
python -m gpt.lecture_steps
python -m gpt.plot --stages runs/lecture_steps.json
```

Output goes to `runs/`, which Git ignores. The files in `results/` are copies from the
runs reported here. Trained weights are not included because of their size.

## How it works

The text is a sequence of characters, each mapped to one of 65 integers. The model
reads up to 256 of them and predicts the next one at every position. To generate,
it samples a character from its prediction, appends it, and repeats.

Inside [`gpt/model.py`](gpt/model.py):

1. **Embeddings** turn each character and each position into a vector and add them.
   Attention alone has no sense of order.
2. **Attention** lets each character gather information from earlier ones. Each
   position produces a *query* (what am I looking for?), a *key* (what do I contain?)
   and a *value* (what do I pass on?). Matching queries with keys gives weights for
   averaging the values. A mask removes later characters, because seeing them would
   give away the answer. Six heads do this in parallel.
3. **Feed-forward** layers then process each position by itself.
4. **Residual connections and layer norm** keep six stacked blocks trainable.

[`gpt/lecture_steps.py`](gpt/lecture_steps.py) builds up to this one idea at a time, as the
lecture does. Averaged over three seeds, each step lands within 0.02 of the loss the lecture
quotes. (As in the full model, attention is scaled by the head size, which the lecture corrected later.)

![Loss at each stage](results/lecture_steps.png)

| File | Purpose |
|---|---|
| `gpt/data.py` | Download, vocabulary, split, batches |
| `gpt/model.py` | The Transformer |
| `gpt/train.py` | Training loop and checkpoints |
| `gpt/sample.py` | Text generation |
| `gpt/evaluate.py` | Exact losses, use of context, copying check |
| `gpt/lecture_steps.py` | The lecture's intermediate models |
| `gpt/plot.py` | Figures from saved results |
| `tests/`, `checks/` | Correctness evidence, described below |

## Why trust it

A language model with a bug often still trains and prints convincing text, so the
checks target that kind of mistake.

- **Trains like the lecture's code.** Starting from identical weights with dropout off, this model and the
  current companion model agree to about 1e-13 after ten optimizer steps in double precision.
  With this project's trained weights loaded, the companion model also gives the same
  validation loss ([output](results/companion_comparison.txt)).
- **The tests catch real bugs.** 31 bugs were planted one at a time, such as a mask that
  leaks the next character or a softmax over the wrong axis. The tests catch all 31
  ([list](results/planted_bugs.txt)). An early version of the tests missed some of
  them and was improved, so this shows what is covered, not that no other bug could slip through.
- **Exact resume.** A run that is stopped and resumed ends with weights identical to an
  uninterrupted one, on the CPU and on the Mac GPU.
- **It uses context.** Validation loss falls from @@C1@@ with one character of context to
  @@C256@@ with 256 ([figure](results/lecture/context.png)).
- **It mostly does not copy.** @@COPY@@

The checks can be repeated with `python -m checks.planted_bugs`, `checks.untrained_loss`,
`checks.gpu_repeatability` (Apple GPU) and `checks.compare_with_companion` (needs a clone of the companion code,
see the file).

[REQUIREMENTS.md](REQUIREMENTS.md) lists the acceptance criteria, set before the code was
written, and how each one turned out. It also covers where the sources disagree or contain mistakes.

## Decisions worth knowing

- **Full size, not scaled down.** The lecture advises against training this on a MacBook.
  A timing test first showed that this Mac's GPU could finish it in a few hours.
- **Loss over the whole split.** The lecture averages 200 random batches, which adds noise.
  Here every validation character after the first counts exactly once. The lecture's estimate is
  reported as well, for a like-for-like comparison.
- **Final step, not best step.** Choosing the checkpoint with the lowest validation loss
  would make the result look slightly better than it is.
- **Embedding as a matrix product.** PyTorch's embedding lookup has a gradient that varies
  slightly between runs on Apple GPUs. Multiplying by one-hot vectors gives the
  same result and makes runs repeatable ([measurement](results/gpu_repeatability.txt)).
- **Two half-batches per step.** Adding up their gradients gives the full batch's
  gradient with less GPU memory.

## Limits

- The output imitates the form of a play. It has no consistent meaning.
- Most of the validation text is not completely new. The lecture's 90% cut falls inside *The Taming
  of the Shrew*, so 69% of the validation split is the rest of a play the model has partly read. Its
  loss there is @@VSEEN@@. On *The Tempest*, which it never saw, the loss is @@VNEW@@. The lecture uses the same split.
- The full model was trained once, with one seed, so its run-to-run variation is unknown.
- Repeated short runs were bit-identical on this machine. Other hardware or PyTorch
  versions will give slightly different numbers.
- There is no separate test set, as in the lecture. The validation split was not used to
  tune anything here, but the lecture's settings may have been chosen on it.

## Credits

The model design, training settings and teaching sequence come from Andrej Karpathy's
lecture and its [companion code](https://github.com/karpathy/ng-video-lecture) (MIT). The code
here was written independently and checked against it. The dataset is Tiny Shakespeare from
[char-rnn](https://github.com/karpathy/char-rnn). The architecture is from
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) with the pre-norm layout of
[GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
