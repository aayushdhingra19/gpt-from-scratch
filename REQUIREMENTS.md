# Requirements and acceptance criteria

Written before the implementation. If a criterion changes later, the change and
the reason are recorded under "Changes" at the bottom.

## Goal

Build and train the model from Andrej Karpathy's lecture *Let's build GPT: from
scratch, in code, spelled out*: a character-level, decoder-only Transformer,
trained on Tiny Shakespeare, that generates Shakespeare-like text.

## Sources used

| Source | How it was used |
|---|---|
| [Lecture video](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Read the complete English caption transcript and the video description (chapters, exercises, corrections). The video images themselves were not viewed. |
| [Course page](https://karpathy.ai/zero-to-hero.html) | Lecture summary. |
| [Companion code](https://github.com/karpathy/ng-video-lecture) at `5220142` (MIT) | Read `gpt.py`, `bigram.py` and the step-by-step commit history. Used to check behaviour and settings, not copied. |
| [Lecture notebook](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-) | Read the code and text cells. |
| [nanoGPT](https://github.com/karpathy/nanoGPT) at `3adf61e` (MIT) | `model.py`, the character-level Shakespeare config and the README, for comparison. |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Scaling, masking, feed-forward and dropout definitions. |
| [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [GPT-3](https://arxiv.org/abs/2005.14165) | Pre-norm layout, final layer norm, initialisation. |
| [Layer Normalization](https://arxiv.org/abs/1607.06450), [Pre-LN analysis](https://arxiv.org/abs/2002.04745), [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) | Checked specific passages only, not read in full. |
| [char-rnn](https://github.com/karpathy/char-rnn) | Origin of the dataset. |

## Where the sources disagree or are wrong

| Issue | Evidence | What this project does |
|---|---|---|
| At 57:00 the lecture says tokens from the *past* cannot communicate. | The video description corrects this to *future*. | Position *t* sees positions 0..*t* only. |
| At 1:20:05 attention scores are scaled by the embedding width `C`. | The video description and companion commit `988848a` correct it to the head size. The Transformer paper divides by √d_k, the size of one key vector. | Divides by √(head size). |
| The notebook's hand-written layer norm uses the sample variance (divides by *n*−1). | The Layer Normalization paper and PyTorch's `nn.LayerNorm` divide by *n*. | Divides by *n*, and tests against `nn.LayerNorm`. |
| The lecture calls the dataset "all of Shakespeare". | The char-rnn README calls it "a subset of works of Shakespeare". | Described as a subset. |
| The lecture dates GPT-2 to 2017, hedged with "if I recall correctly". | The GPT-2 paper is from 2019. | Uses 2019. |
| The lecture says residual blocks start out contributing very little. | True of GPT-2, which scales residual weights by 1/√N at the start. Neither the lecture code nor the companion code does this. | Uses the companion code's current initialisation (normal, std 0.02, zero biases) and does not claim the GPT-2 scaling. |
| The original paper normalises after each sub-layer; the lecture normalises before. | The lecture says so itself. GPT-2 also normalises before. | Normalises before, plus one final layer norm. |
| Two reference losses exist: 1.48 (lecture) and 1.4697 (nanoGPT README). | nanoGPT uses another learning-rate schedule, GELU and weight tying, and reports its *best* checkpoint. | Compares with 1.48, the closer setup, and reports the *final* step. |
| The model behind the lecture's 1.48 is not the companion repo's current model. | The first committed `gpt.py` (`3fdc1ea`) uses PyTorch's default initialisation and scales attention by √384. The repo corrected the scaling (`988848a`) and the initialisation (`d38c865`) after the video. | Uses both corrections. All other settings match, so 1.48 is a close reference, not an identical setup. Their combined effect was measured by training both versions of the companion script (see the README). |

## Scope

In scope:

1. Tiny Shakespeare, character vocabulary, first 90% for training, last 10% for validation.
2. The lecture's sequence of models: bigram, one attention head, several heads,
   feed-forward, residual blocks, layer norm.
3. The full GPT: 6 layers, 6 heads, width 384, context 256, dropout 0.2.
   Batch 64, AdamW at 3e-4, 5,000 steps.
4. All heads computed in one batched operation (the lecture's exercise 1).
5. Loss estimation, resumable checkpoints, text generation, evaluation.

Written here rather than imported: attention, multi-head attention, feed-forward,
layer norm, blocks, the GPT, generation. Taken from PyTorch: tensors, autograd,
`nn.Linear`, `nn.Embedding`, `nn.Dropout`, softmax, cross-entropy, AdamW. The
lecture draws the line in the same place, except that it uses `nn.LayerNorm`.

Out of scope: subword tokenisers, pretraining on other data, fine-tuning, RLHF,
and the lecture's exercises 2 to 4. The lecture describes these but does not build them.

## Acceptance criteria

### Correctness

- **C1** The dataset matches a fixed SHA-256, has 65 distinct characters, and splits into 1,003,854 training and 111,540 validation characters.
- **C2** Changing a later token never changes any earlier prediction (difference exactly 0).
- **C3** Batched attention agrees within 1e-5 with a separate one-head-at-a-time version and with PyTorch's built-in attention.
- **C4** The full model has exactly 10,788,929 parameters, the companion model's count.
- **C5** The untrained loss is within 0.1 of ln 65 ≈ 4.174, the loss of a uniform guess.
- **C6** The model can drive the loss on one small fixed batch below 0.1.
- **C7** A run that is stopped and resumed ends with weights identical to an uninterrupted run, with dropout on. Checked on CPU and on the Mac GPU.

### Training

- **T1** The full configuration above finishes 5,000 steps on this Mac within 8 hours.
- **T2** Its final loss over the *whole* validation split is at most 1.53 (the lecture's 1.48 plus 0.05).
- **T3** Each lecture stage, averaged over 3 seeds, lands within 0.05 of the lecture's validation loss: 2.5, 2.4, 2.28, 2.24, 2.08, 2.06.
- **T4** The trained model really uses context: its validation loss with 256 characters of context is at least 0.5 lower than with one.
- **T5** Generated text is checked for copying: the longest passage shared with the training text is reported next to the same figure for real, held-out Shakespeare.

### Reproducibility

- **R1** From a fresh clone, the README commands install, test, train a shortened run, resume it, and generate text.
- **R2** Every number, plot and sample in the README traces to a file in `results/`.
- **R3** The repository contains no dataset, checkpoint, environment or secret.

## Feasibility check done before fixing the scope

The lecture advises against running the full model on a MacBook. A short timing
of the companion model on this machine (Apple M3, 8 GPU cores, 8 GB memory,
PyTorch 2.16.0) gave a median of 1.05 s per step on the GPU and 2.85 s on the CPU,
for the full model at batch 64. At that speed 5,000 steps take about 1.5 hours
plus evaluation, so the model is **not** scaled down. Splitting each batch into two halves of 32
took 0.49 s per half and cut GPU memory from 4.4 GB to 2.3 GB, so the
full run accumulates gradients over two halves.

## Outcomes

| | Met? | Evidence |
|---|---|---|
| C1 | yes | `tests/test_data.py` |
| C2 | yes | `test_later_tokens_never_change_earlier_predictions` |
| C3 | yes | `test_batched_attention_equals_separate_heads`, `test_attention_matches_pytorch` |
| C4 | yes | `test_parameter_count_matches_the_companion_model` |
| C5 | **no** | The trained model started at 4.299 on training text, 0.125 above ln 65. Explained below. |
| C6 | yes | `test_can_memorise_one_batch` |
| C7 | yes | `test_resumed_run_is_identical_to_an_uninterrupted_one`, on CPU and Mac GPU |
| T1 | yes | 1 hour 42 minutes ([log](results/lecture/metrics.json)) |
| T2 | **no** | 1.569 at the last step. The best weights reach 1.485. Explained in the README under "Why it ends above the lecture's 1.48". |
| T3 | yes | Largest gap 0.013 ([results](results/lecture_steps.json)) |
| T4 | yes | 2.55 with one character, 1.48 with 256 (best weights); 2.53 and 1.57 (last step) ([results](results/lecture/evaluation.json)). The gain comes almost entirely from the first 8 characters. |
| T5 | yes | 29 characters for the best weights and 31 for the last step; 19 to 31 for real held-out text ([results](results/lecture/evaluation.json)) |
| R1 | yes | [Log](results/fresh_clone.txt) of the commands in a fresh clone, on the same laptop |
| R2 | yes | Checked claim by claim. Exceptions: the running times of `gpt.evaluate`, the quick start and `gpt.lecture_steps`, which are rough guides |
| R3 | yes | `git ls-files` contains only code, documents and small result files (under 0.6 MB) |

## Changes

No criterion was changed. This was learned along the way:

- **C5 was set too tight.** It assumed an untrained loss of almost exactly ln 65. The
  chosen initialisation gives logits with variance 384 × 0.02² ≈ 0.15, which adds about
  0.08 on average, and up to 0.18 depending on the seed
  ([measurement](results/untrained_loss.txt)). The criterion stays as written and is
  reported as not met. The unit test uses a limit of 0.25 and checks the initial weights directly.
- A second review pass after the first version found that the 1.48 comparison was not an
  identical setup, that resuming with changed settings was silently accepted, and that several
  plausible bugs would have passed the tests. The table above, the code and the tests were corrected.
- **Best weights added.** The plan was to report only the last step. The first full run overfitted after
  step 3,250, so training now also keeps the weights with the lowest validation loss. Both are reported,
  and T2 is still judged on the last step, as written.
