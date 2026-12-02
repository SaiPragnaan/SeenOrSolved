# Seen or Solved?

**Does a language model solve benchmark questions it saw during pretraining differently from ones it never saw?**

Most contamination studies guess what a model was trained on. This one doesn't have to. OLMo-7B-0424 was
pretrained on Dolma v1.7, which is public and indexed by [infini-gram](https://infini-gram.io), so for
every MMLU test question we can check exactly whether it was in the training data. We then test
whether the model's answers to those questions survive a change that keeps the content the same:
rotating the answer options so the correct answer moves to a different letter.

- **Learned the material:** accuracy stays the same when the options rotate, on seen and unseen questions alike.
- **Memorized "the answer is C":** accuracy drops on rotation, but only on the seen questions.

The headline number is the **difference in differences**: (accuracy lost under rotation on seen
questions) minus (the same on unseen questions), measured within each subject, with bootstrap
confidence intervals and a permutation test.

## Pipeline

| Step | Where | What it does | Output |
|---|---|---|---|
| 1. `sos-lookup` | laptop (needs api.infini-gram.io) | For each of the 14,042 test questions, counts how often the first 40 words of the question occur in Dolma. If found, also checks whether the correct answer appears within 100 tokens of it. | `data/lookup.jsonl` |
| 2. `sos-score` | GPU server | Standard 5-shot MMLU prompt, 4 option rotations per question, one forward pass each; reads log P(" A".." D") for the next token. | `results/scores/<model>.jsonl` |
| 3. `sos-analyze` | anywhere | Joins 1 and 2, computes per-question metrics, seen vs. unseen comparisons, CIs, p-values, figures. | `results/analysis/` |
| 4. `sos-inject` | GPU server | Planted contamination: LoRA fine-tunes Qwen2.5-1.5B on 1,600 test questions shown 0/1/4/16 times, in two leak formats, then scores and compares. | `results/inject/analysis/` |

Steps 1 and 2 are independent and can run at the same time. Both are resumable: if one stops, run the same
command again and it continues where it left off. Question ids are a hash of the question text, so the
laptop and the server agree on them without sharing files.

## Setup

```bash
# laptop (step 1 and 3)
pip install -e .
# GPU server (step 2 and 3)
pip install -e ".[gpu]"
# tests (CPU, no downloads, ~10 s)
pip install -e ".[gpu,test]" && pytest -q
```

## Run

```bash
# Step 1, laptop. Smoke test on 50 questions first, then the full run.
bash scripts/1_lookup.sh

# Step 2, server. Smoke test on 20 questions first, then all three models on 2 GPUs.
bash scripts/2_score.sh smoke
bash scripts/2_score.sh all          # or one model: bash scripts/2_score.sh olmo-7b-0424 0

# Step 3: copy data/lookup.jsonl from the laptop into the server's data/ folder (or the scores to the laptop), then
bash scripts/3_analyze.sh
```

If step 2 runs out of GPU memory, lower the batch size: `TOKEN_BUDGET=8192 bash scripts/2_score.sh`.

## Step 4: planted contamination (the controlled experiment)

Steps 1-3 find a *correlation* between "was in the training data" and behaviour. Step 4 *causes* the
contamination, so the answer is known in advance:

- 1,600 random MMLU test questions, split into 4 groups of 400, trained on **0, 1, 4 or 16 times**
  (the 0 group is the never-trained control).
- Mixed 1:1 with ordinary Wikipedia passages, plain language-modelling loss, one pass, LoRA (r=64)
  on Qwen2.5-1.5B: a small-scale imitation of a leaked page landing in pretraining data.
- **Two leak formats**, one fine-tune each:
  - `letter`: question + options + "Answer: C", an answer key;
  - `text`: question + "Answer: <the correct option's text>", a flashcard with no options or letter.

What it shows: how many exposures it takes before memorization appears, and **what the rotation test can
and cannot detect**. A letter leak should raise accuracy only in the original order (caught by rotation).
A text leak should raise accuracy in every order (invisible to rotation, so rotation underestimates
contamination of this kind).

```bash
bash scripts/4_inject.sh smoke   # ~10 min check
bash scripts/4_inject.sh         # full: 2 fine-tunes + scoring, roughly an hour on one L40
```

## Models

| tag | model | why |
|---|---|---|
| `olmo-7b-0424` | allenai/OLMo-7B-0424-hf | Trained on Dolma v1.7, the indexed corpus. Its seen/unseen labels are exact. |
| `qwen2.5-7b` | Qwen/Qwen2.5-7B | Closed training data. The Dolma label serves as a proxy for "this question is on the open web". |
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B | Same family, smaller: does memorization change with scale? |

## Metrics (per question, then averaged)

- **acc orig:** correct in the original option order (the usual MMLU number).
- **acc rotated:** mean correctness over the 3 rotations that move the answer.
- **Δ = acc orig − acc rotated:** reliance on the original layout. Near 0 for a model that knows the content.
- **consistent:** picks the same option content in all 4 rotations.
- **stale letter:** under rotation, picks the letter where the answer used to be. This is the clearest sign that the model memorized the letter rather than the answer.

## Design choices worth knowing

- **Why 40 words of the question?** Long enough that a match is almost never a coincidence; short enough that
  small formatting differences at the end of a long question don't hide a real match. Stems under 12 words
  are excluded as too generic. `sos-analyze --min-words 25` reruns everything on longer stems only.
- **Why within-subject comparisons?** Seen rates differ a lot by subject (high-school exam subjects are
  online more often), and subjects differ in difficulty. Comparing seen and unseen questions inside each
  subject removes that confound. The pooled number is reported too.
- **Why letter scoring and not generation?** It is the standard base-model MMLU protocol, deterministic,
  and needs one forward pass per prompt.
- **Few-shot examples stay fixed** across rotations; only the test question's options move.
- **Long prompts:** if a 5-shot prompt exceeds the model's context window, examples are dropped until it fits;
  the number kept is recorded per prompt (`n_shots`).

## Files

```
src/seenorsolved/data.py      MMLU loading, question ids, rotations, prompt format, probe strings
src/seenorsolved/lookup.py    infini-gram client (retries, backoff, resumable cache)
src/seenorsolved/score.py     batched letter-logprob scoring (right padding, OOM fallback, resumable)
src/seenorsolved/analyze.py   metrics, stratified bootstrap, permutation test, tables, figures
src/seenorsolved/inject.py    planted contamination: leak data, LoRA training, merge, analysis
tests/test_sos.py             CPU tests with a fake API and a tiny random model (16 tests)
models.tsv                    models to score
```
# SeenOrSolved
