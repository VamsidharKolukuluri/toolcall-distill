# toolcall-distill

Can a tool-calling agent be distilled from Claude Opus 5.5 into a **4-bit model that runs on a
laptop**? This repository fine-tunes two small open models with LoRA on the agent traces from
[fixtrace](https://github.com/VamsidharKolukuluri/fixtrace), runs each as the agent with the
real tools, and measures what survives.

**Short answer: it works at 4B and not at 1.5B.** The same 430 training examples and the same
settings were used for both students, and the rules for "works" and "useful" were written before
each was trained ([docs/protocol.md](docs/protocol.md)).

- **Qwen3-4B + LoRA: 69% task accuracy**, up from 46% untuned (+23 points, CI above 0) and 23
  points above keyword search. It passes both rules. It is also 3x faster than the untuned 4B,
  because it stops wandering. The teacher is at 96%.
- **Qwen2.5-1.5B + LoRA: 39%**, up from 0%. It learns to call the tools (94% of turns) but does
  not beat keyword search (46%), so by the rule it is **not useful**.

## Results

The task: name the pull request that fixed a real vLLM bug report, using git-history tools. Same
120 held-out reports as fixtrace, greedy decoding, at most 12 turns, on an Apple M3 Pro (18 GB).
Regenerate with `toolcall-distill report`; every number comes from the committed traces.

| system | accuracy [95% CI] | turns with a valid tool call | seconds per report |
|---|---:|---:|---:|
| Qwen2.5-1.5B 4-bit, not fine-tuned | 0.0% | 2.4% | 13.2 |
| **Qwen2.5-1.5B 4-bit + LoRA (this repo)** | **39.2%** [30.8, 48.3] | **93.9%** | 7.9 |
| Qwen3-4B 4-bit, not fine-tuned (2.7x larger) | 45.8% [36.7, 55.0] | 76.4% | 106.5 |
| **Qwen3-4B 4-bit + LoRA (this repo)** | **69.2%** [60.8, 77.5] | **98.8%** | 33.8 |
| BM25 top-1 (keyword search, no model) | 45.8% | – | – |
| Teacher: Claude Opus 5.5 agent | 95.8% [91.7, 99.2] | 100% | 6.7 |

| paired comparison (same reports) | difference | 95% CI | verdict under the protocol |
|---|---:|---:|---|
| fine-tuned 4B − untuned 4B | +23.3 pts | [+13.3, +33.3] | distillation **works** |
| fine-tuned 4B − BM25 | +23.3 pts | [+13.3, +34.2] | student is **useful** |
| fine-tuned 4B − teacher | −26.7 pts | [−35.0, −18.3] | gap remains |
| fine-tuned 4B − fine-tuned 1.5B | +30.0 pts | [+20.0, +40.0] | 43 / 7 reports only one got right |
| fine-tuned 1.5B − untuned 1.5B | +39.2 pts | [+30.8, +48.3] | distillation **works** |
| fine-tuned 1.5B − BM25 | −6.7 pts | [−18.3, +5.0] | student is **not useful** |
| fine-tuned 1.5B − teacher | −56.7 pts | [−65.0, −47.5] | large gap |
| fine-tuned 1.5B − untuned 4B | −6.7 pts | [−17.5, +5.0] | not separable; 20 / 28 reports only one got right |
| untuned 4B − BM25 | 0.0 pts | [−10.8, +10.8] | a bigger model alone is **not useful** either |

### What fine-tuning changed in the 4B

| on 120 test reports | untuned 4B | fine-tuned 4B | teacher |
|---|---:|---:|---:|
| named the right fix | 55 | 83 | 115 |
| gave an answer | 73 | 116 | 119 |
| right when it answered | 75.3% | 71.6% | 96.6% |
| the fix appeared in a tool result, but it did not name it | 29 | 10 | 5 |
| the fix never appeared in any tool result | 36 | 27 | 0 |
| tool calls per report | 4.8 | 3.3 | 2.3 |
| malformed calls | 24 | 6 | 0 |
| seconds per report (mean / median) | 106.5 / 56.5 | 33.8 / 13.6 | 6.7 / 5.0 |

- **It finishes.** The untuned model gave no answer on 47 reports; the fine-tuned one on 4. That
  is where the gain comes from: precision when it answers is about the same (75% and 72%).
- **It kept its judgement where the 1.5B did not.** Trained on the same examples, the 1.5B
  student is right 42% of the time when it answers and the 4B 72%.
- **When one search is enough, it is nearly as good as the teacher.** On 82 reports it searches
  once and submits, and 72 of those are right (88%).
- **The main remaining failure is a loop.** On 27 reports it makes the identical `file_history`
  call four or more times (ten times on 19 of them), then guesses; 4 of those are right. These
  runs average 100 s against 13 s for the one-search runs. Usually the path does not exist and
  the tool's reply says to check it with `find_files`, which the model never calls.
- **It dropped a good habit.** The untuned 4B opened commits before answering (`show_commit`:
  214 uses). The fine-tuned one never does, although 76 of the 430 training targets are
  `show_commit` calls. The 1.5B student shows the same gap.

### The loop is a symptom, not the cause

The obvious fix for the loop is to stop it. I tested that on **60 reports that nothing had
touched before** (the part of the train-period pool that was never sampled, in
[`data/tasks/dev.jsonl`](data/tasks/dev.jsonl)), so the 120 test reports were not used to tune it.
With `--repeat-guard`, a repeated identical call gets a reply telling the model to do something
else or submit, in place of the same tool result.

| on 60 dev reports, fine-tuned 4B | no guard | with guard |
|---|---:|---:|
| named the right fix | 40 (66.7%) | 41 (68.3%) |
| gave an answer | 56 | 60 |
| repeated calls | 132 | 106 |
| seconds per report | 39.7 | 32.4 |

- **It does not help**: +1 report (paired difference +1.7 points, CI [0.0, +5.0]). The dev
  accuracy without the guard (66.7%) also confirms the test result (69.2%) on fresh reports.
- **Why**: on 14 of the 15 dev reports where it loops, the fix was never in any tool result.
  The first search missed, and the model has no working way to recover: it asks for the history
  of a path it guessed, and when pushed off that it re-runs nearly the same search with a
  path filter. Breaking the loop makes it give up sooner, not search better.
- When it searches once and submits, it is right on 35 of 39 dev reports.
- The guard is off by default and was not run on the test reports. A further 47 never-used
  test-period reports are kept in `data/tasks/test2.jsonl` for whatever is tried next.

### More recovery examples made it more careful and worse

The first training set dropped every example over 4000 tokens: 71 of 501, all late turns of
long traces, which is where the teacher recovers from a missed search. For 22 of the 167
training reports even the final `submit` was dropped. A third run kept them by blanking the
oldest tool results until each example fits (`data/sft2`), with the same rule at inference.
Settings and stopping rule were written first ([docs/protocol.md](docs/protocol.md)): it had to
get 43 of the 60 dev reports (the current adapter gets 40) to be run on test reports.

| on 60 dev reports, Qwen3-4B + LoRA | first dataset | with the long examples |
|---|---:|---:|
| named the right fix | 40 (66.7%) | 32 (53.3%) |
| gave an answer | 56 | 36 |
| right when it answered | 71.4% | 88.9% |
| tool calls per report | 3.6 | 6.2 |
| `show_commit` uses | 0 | 88 |

- **It failed the rule (32 < 43), so it was not run on any test report.** Paired difference
  −13.3 points, CI [−26.7, 0.0].
- **It did learn what the long examples show**: it opens commits before answering and searches
  again after a miss, and it is right 89% of the time when it answers.
- **But it stopped finishing.** 24 reports end with no answer, 8 of them after the fix had
  already appeared in a result. The typical run repeats one search five to ten times until the
  turns run out, which is the untuned model's failure coming back.
- So the two adapters sit at two ends: the first answers almost always and is right 71% of the
  time; this one is right 89% of the time and answers 60% of the time. Neither knows when to stop
  searching and commit. 71 extra examples were enough to change the habit and not enough to
  teach the judgement.
- Training: 500 iterations, 123 minutes, validation loss 3.18 → 0.62. The weights are not
  committed (the adapter is not used); the log, settings and all 60 traces are.

### Where the 1.5B student fails

| on 120 test reports | student | teacher |
|---|---:|---:|
| named the right fix | 47 | 115 |
| the fix appeared in a tool result, but it answered something else | 21 | 5 |
| the fix never appeared in any tool result | 52 | 0 |

- **It searches once and stops.** The student averages 1.8 tool calls and never opens a commit
  (`show_commit`: 0 uses, against 68 for the teacher). When its first query misses, it submits
  the best-looking wrong commit with "high" confidence instead of searching again.
- **Its queries are worse.** The fix is the top line of a search result on 37 reports for the
  student and 82 for the teacher.
- **The base model cannot do the task at all.** It writes a plan in prose and never emits a
  tool call (9 valid calls in 369 turns), so every run ends without an answer.

### What it cost

- Teacher traces: 200 train reports with Opus 5.5, $7.57. 186 were correct and were kept.
- Training: 430 examples (one per assistant turn), LoRA on the last 16 layers, 5.3M trainable
  parameters (0.34%), 400 iterations, 43 minutes on the laptop GPU. Validation loss 1.36 → 0.83.
- The adapter is 20 MB and is committed (`data/adapters/qwen1.5b-lora/`).
- Second student, Qwen3-4B: the same examples and settings, 7.3M trainable parameters (0.18%),
  97 minutes, validation loss 3.11 → 0.63. The adapter is 29 MB (`data/adapters/qwen3-4b-lora/`).

### Fine-tuned 1.5B against an untuned 4B

The obvious alternative to fine-tuning is a bigger model off the shelf. Qwen3-4B does use the
tools without any training, and it works differently from the student:

| on 120 test reports | fine-tuned 1.5B | untuned 4B |
|---|---:|---:|
| accuracy | 39.2% | 45.8% |
| gave an answer | 113 | 73 |
| right when it answered | 41.6% | 75.3% |
| tool calls per report | 1.8 | 4.8 |
| `show_commit` uses | 0 | 214 |
| seconds per report | 7.9 | 106.5 |

- **The 4B model investigates, the student guesses.** The 4B opens commits before answering and
  is right three times out of four when it answers. But it gives no answer on 47 reports (it
  runs out of turns or stops calling tools), so its overall accuracy is the same as keyword search.
- **The student is 13 times faster** and answers almost every report, at about half the
  precision. The two are not separable on accuracy with 120 reports.
- Neither clears the bar. What the 4B has (checking a commit before submitting) is exactly what
  the student lacks, which made the 4B the next student. Its settings and decision rules were
  added to the protocol before it was trained; the result is at the top of this page.

## How it works

1. **Traces to examples** ([`data.py`](src/toolcall_distill/data.py)). Each assistant turn in a
   correct teacher trace becomes one example: everything before the turn is the prompt, the
   tool call is the target, and the loss covers the target only. Report bodies and tool results
   are clipped (3000 and 2000 characters) to fit a 4096-token window, identically at training
   and inference. Train and validation are split by report.
2. **Fine-tune** with `mlx-lm` LoRA (`toolcall-distill train`).
3. **Evaluate as an agent** ([`mlx_backend.py`](src/toolcall_distill/mlx_backend.py)). The local
   model plugs into fixtrace's LangGraph loop as a backend, emits Qwen-format `<tool_call>` JSON,
   and gets real tool results back. Calls are validated against the tool schemas; malformed ones
   are counted.

## What I would try next

- Teach when to stop searching, which both 4B adapters get wrong in opposite directions. That
  needs more teacher traces on hard reports (only 24 of the 186 training traces contain a turn
  after a missed search), which costs API money. `dev.jsonl` and the still-unused `test2.jsonl`
  are there to run it cleanly.
- Sample instead of decoding greedily. After a search that finds the fix the teacher submits
  about twice as often as it opens the commit, and greedy decoding always takes the more common
  action, which is my reading of why the first adapter never calls `show_commit`. Not tested.
- Constrained decoding for the tool-call JSON (6 malformed calls remain on the 4B, 21 on the 1.5B).

## Known limits

- One task, one training run per student, one seed. The settings were fixed in advance and not
  tuned.
- The 4B experiment was planned after seeing the untuned 4B's test score, and the protocol says
  so. No test report was used for training.
- The student sees shorter inputs than the teacher did (clipped bodies and tool results).
- Three changes were made after the protocol was written, all before any test evaluation, and
  all are listed at the end of [docs/protocol.md](docs/protocol.md).
- Timings were taken while other programs were running on the machine.

## Run it

```bash
# fixtrace must be checked out next to this repository (it provides the tools, tasks and traces)
git clone https://github.com/VamsidharKolukuluri/fixtrace.git
git clone https://github.com/VamsidharKolukuluri/toolcall-distill.git && cd toolcall-distill
uv sync && uv run pytest                 # 5 offline tests
# (set up fixtrace's vLLM history first: see its README)
uv run toolcall-distill report           # re-score from committed traces
uv run toolcall-distill data             # rebuild the training set from teacher traces
uv run toolcall-distill train            # 43 min on an M3 Pro
uv run toolcall-distill eval --adapter qwen1.5b-lora --name qwen2.5-1.5b-lora

# the second student (97 min to train, about 70 min to evaluate)
uv run toolcall-distill train --model mlx-community/Qwen3-4B-Instruct-2507-4bit --name qwen3-4b-lora
uv run toolcall-distill eval --model mlx-community/Qwen3-4B-Instruct-2507-4bit --adapter qwen3-4b-lora --name qwen3-4b-lora
```

Apache-2.0. Third-party content is listed in [NOTICE](NOTICE).
