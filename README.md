# GPT from scratch

A small GPT, written from basic PyTorch layers and trained on a laptop. It learns
to write Shakespeare-like text one character at a time. The project follows Andrej
Karpathy's lecture [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY)
with an independent implementation, tests, and saved evidence for every result.

## Result

The full-size model from the lecture (10.8 million parameters, 5,000 steps) was trained on a
base MacBook with an Apple M3 chip and 8 GB of memory in 1 hour 42 minutes.

| | Validation loss |
|---|---|
| Untrained | 4.30 |
| Bigram table, counted from the training text | 2.48 |
| **This model, best weights (step 3,250)** | **1.485** |
| This model, last step (5,000) | 1.569 |
| Quoted in the lecture | 1.48 |

Loss is the average negative log-probability of the correct next character, so lower is
better. At 1.485 the model gives the correct character a probability of about 0.23 (geometric
mean), against 1/65 for a blind guess. The best weights were picked by validation loss, which
makes that number slightly optimistic.

![Loss during training](results/lecture/loss.png)

The beginning of a [10,000-character sample](results/lecture/sample_best.txt) from the best
weights, unedited:

```text
That nature is coffended for this?

PRINCE:
This maid not I go to know;
But doubt not dry no impatience accusation
Upon the kingdom of the contraryment:
His name comes the happy is fond escaped:
And made him he hath drew'd omit for the rich
For intents accept his conquest.

CAMILLO:
O, my lord!

LEONTES:
Good my lord, good sir!

PAULINA:
Why, then is this he will be re't.

LEONTES:
Perceive the sister bloody Paul's foul is coming.
```

It has learned spelling, speaker names, line breaks and the rhythm of a play, but not meaning.

### Why it ends above the lecture's 1.48

After step 3,250 the validation loss rises while the training loss keeps falling: the model
starts to memorise. That missed the target set in advance for the last step (1.53), so the cause was
investigated instead of moving the target.

The lecture's companion code was corrected after the video, in two places: the initial weights
and the scaling of attention. This project includes both corrections. To see their effect without
relying on any code from this project, the lecture's own script was trained on the same laptop
in both versions:

| Model | Last step: training | Last step: validation | Lowest validation |
|---|---|---|---|
| Companion script as in the video ([log](results/companion_3fdc1ea.txt)) | 1.07 | 1.48 | 1.47 (step 4,500) |
| Companion script, corrected ([log](results/companion_5220142.txt)) | 0.86 | 1.56 | 1.49 (step 2,000) |
| This project | 0.87 | 1.57 | 1.48 (step 3,250) |

The video's version gives the lecture's number, and the corrected version behaves like this
project. With the corrections the model learns faster, so it also starts to overfit earlier. Each
model was trained with one seed, and the two corrections were not tested separately. The companion
losses are estimates from 50 random batches every 500 steps, so their last digit is uncertain.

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

**Full version**, the result above (on the M3, 1 hour 42 minutes for training and about 8 minutes for
`gpt.evaluate`):

```bash
python -m gpt.train
python -m gpt.evaluate
python -m gpt.plot --run runs/lecture
python -m gpt.sample --prompt "ROMEO:" --length 500
```

Training leaves two sets of weights: the ones with the lowest validation loss, which `gpt.sample`
uses, and the final ones (`--weights final`).

A checkpoint is saved every 250 steps. If training is interrupted, continue with
`python -m gpt.train --resume`. If memory runs out, raise `micro_batches` in
the config: it uses less memory without changing the batch size.

**The lecture's step-by-step models**, less than a minute on the M3's CPU:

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
| `gpt/evaluate.py` | Exact losses, use of context, copying check, for best and final weights |
| `gpt/lecture_steps.py` | The lecture's intermediate models |
| `gpt/plot.py` | Figures from saved results |
| `tests/`, `checks/` | Correctness evidence, described below |

## Why trust it

A language model with a bug often still trains and prints convincing text, so the
checks target that kind of mistake.

- **Trains like the lecture's code.** Starting from identical weights with dropout off, this model and the
  current companion model agree to within 1e-13 after ten optimizer steps in double precision.
  With this project's trained weights loaded, the companion model also gives the same
  validation loss ([output](results/companion_comparison.txt)).
- **The tests catch real bugs.** 43 bugs were planted one at a time, such as a mask that
  leaks the next character or a softmax over the wrong axis. The tests catch all 43
  ([list](results/planted_bugs.txt)). An early version of the tests missed some of
  them and was improved, so this shows what is covered, not that no other bug could slip through.
- **Exact resume.** A run that is stopped and resumed ends with weights identical to an
  uninterrupted one, on the CPU and on the Mac GPU.
- **A fresh clone reproduces the saved numbers.** The commands above were run in a new clone on the same laptop,
  with the full training shortened to 6 steps. The
  quick run and the lecture stages matched `results/` exactly ([log](results/fresh_clone.txt)).
- **A full run repeats exactly.** The 5,000-step training was run twice. It took 2 hours 3 minutes and
  1 hour 42 minutes, depending on what else the laptop was doing. All losses, weights and optimizer states are bit for bit identical ([output](results/repeated_run.txt)).
- **Context helps, mostly nearby context.** On validation text the loss falls from 2.55 with one character
  of context to 1.54 with 5 to 8, and only to 1.47 with more than 128. On training text it falls much
  further, to 1.02 ([figure](results/lecture/context.png)). Distant characters do reach the model, but most of what it
  learned from them does not carry over to unfamiliar text.
- **It does not copy long passages.** The longest passage a 10,000-character sample shares with the
  training text is 29 characters, about half of it a speaker's name. Real, held-out Shakespeare of the same length shares
  19 to 31 ([data](results/lecture/evaluation.json)).

The checks can be repeated with `python -m checks.planted_bugs`, `checks.untrained_loss`,
`checks.gpu_repeatability` (Apple GPU), `checks.compare_runs` and `checks.compare_with_companion` (needs a clone of the companion code,
see the file). `checks.run_companion` repeats the comparison under "Result".

[REQUIREMENTS.md](REQUIREMENTS.md) lists the acceptance criteria, set before the code was
written, and how each one turned out. It also covers where the sources disagree or contain mistakes.

## Decisions worth knowing

- **Full size, not scaled down.** The lecture advises against training this on a MacBook.
  A timing test first showed that this Mac's GPU could finish it in a few hours.
- **Loss over the whole split.** The lecture averages 200 random batches, which adds noise.
  Here every validation character after the first counts exactly once. Measured the lecture's way, the
  losses are 1.482 for the best weights and 1.565 for the last step.
- **Best and last weights are both reported.** The last step is where the lecture's script stops, so it is the
  fair comparison. The best weights are the ones worth using.
- **Embedding as a matrix product.** PyTorch's embedding lookup has a gradient that varies
  slightly between runs on Apple GPUs. Multiplying by one-hot vectors gives the
  same result and makes runs repeatable ([measurement](results/gpu_repeatability.txt)).
- **Two half-batches per step.** Adding up their gradients gives the full batch's
  gradient with less GPU memory.

## Limits

- The output imitates the form of a play. It has no consistent meaning.
- Most of the validation text is not completely new. The lecture's 90% cut falls inside *The Taming
  of the Shrew*, so 69% of the validation split is the rest of a play the model has partly read. Its
  loss there (best weights) is 1.37. On *The Tempest*, which it never saw, the loss is 1.75. The lecture uses the same split.
- The full model was trained with one seed, so how much the result depends on the seed is unknown.
- Other hardware or PyTorch versions will give slightly different numbers.
- There is no separate test set, as in the lecture. The validation split was used
  here only to pick the best weights, but the lecture's settings may have been chosen on it.

## Credits

The model design, training settings and teaching sequence come from Andrej Karpathy's
lecture and its [companion code](https://github.com/karpathy/ng-video-lecture) (MIT). The code
here was not copied from it, only checked against it. Handling all attention heads in one tensor follows an exercise from the
lecture, whose suggested solution is in [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT). The dataset is Tiny Shakespeare from
[char-rnn](https://github.com/karpathy/char-rnn). The architecture is from
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) with the pre-norm layout of
[GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
