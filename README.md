# toolcall-distill

Can a tool-calling agent be distilled from Claude Opus 5.5 into a **4-bit 1.5B model that runs on a
laptop**? This repository fine-tunes Qwen2.5-1.5B with LoRA on the agent traces from
[fixtrace](https://github.com/VamsidharKolukuluri/fixtrace), runs the result as the agent with
the real tools, and measures what survives.

**Short answer: the behaviour transfers, the judgement does not.** Fine-tuning takes the small
model from never calling a tool to a well-formed call on 94% of turns, and from 0% to 39% task
accuracy. But it does not beat a plain keyword search (46%), and the teacher is at 96%. By the
rule written before training ([docs/protocol.md](docs/protocol.md)), the student is **not useful
yet**, and this README says so.

## Results

The task: name the pull request that fixed a real vLLM bug report, using git-history tools. Same
120 held-out reports as fixtrace, greedy decoding, at most 12 turns, on an Apple M3 Pro (18 GB).
Regenerate with `toolcall-distill report`; every number comes from the committed traces.

| system | accuracy [95% CI] | turns with a valid tool call | seconds per report |
|---|---:|---:|---:|
| Qwen2.5-1.5B 4-bit, not fine-tuned | 0.0% | 2.4% | 13.2 |
| **Qwen2.5-1.5B 4-bit + LoRA (this repo)** | **39.2%** [30.8, 48.3] | **93.9%** | 7.9 |
| Qwen3-4B 4-bit, not fine-tuned (2.7x larger) | 45.8% [36.7, 55.0] | 76.4% | 106.5 |
| BM25 top-1 (keyword search, no model) | 45.8% | – | – |
| Teacher: Claude Opus 5.5 agent | 95.8% [91.7, 99.2] | 100% | 6.7 |

| paired comparison (same reports) | difference | 95% CI | verdict under the protocol |
|---|---:|---:|---|
| fine-tuned − not fine-tuned | +39.2 pts | [+30.8, +48.3] | distillation **works** |
| fine-tuned − BM25 | −6.7 pts | [−18.3, +5.0] | student is **not useful** yet |
| fine-tuned − teacher | −56.7 pts | [−65.0, −47.5] | large gap |
| fine-tuned 1.5B − untuned 4B | −6.7 pts | [−17.5, +5.0] | not separable; 20 / 28 reports only one got right |
| untuned 4B − BM25 | 0.0 pts | [−10.8, +10.8] | a bigger model alone is **not useful** either |

### Where the student fails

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
  the student lacks, which makes the 4B the natural next student.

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

- Train on more and longer traces: the teacher solves most reports in two turns, so the data
  under-represents recovery after a failed search (only 430 examples).
- Fine-tune Qwen3-4B. Untuned it already checks commits before answering (75% right when it
  answers) but fails to finish on 47 of 120 reports; the traces here target exactly that.
- Constrained decoding for the tool-call JSON (21 malformed calls remain).

## Known limits

- One task, one training run, one seed. The settings were fixed in advance and not tuned.
- The student sees shorter inputs than the teacher did (clipped bodies and tool results).
- Three changes were made after the protocol was written, all before any test evaluation, and
  all are listed at the end of [docs/protocol.md](docs/protocol.md).
- Timings were taken while other programs were running on the machine.

## Run it

```bash
# fixtrace must be checked out next to this repository (it provides the tools, tasks and traces)
git clone https://github.com/VamsidharKolukuluri/fixtrace.git
git clone https://github.com/VamsidharKolukuluri/toolcall-distill.git && cd toolcall-distill
uv sync && uv run pytest                 # 3 offline tests
# (set up fixtrace's vLLM history first: see its README)
uv run toolcall-distill report           # re-score from committed traces
uv run toolcall-distill data             # rebuild the training set from teacher traces
uv run toolcall-distill train            # 43 min on an M3 Pro
uv run toolcall-distill eval --adapter qwen1.5b-lora --name qwen2.5-1.5b-lora
```

Apache-2.0. Third-party content is listed in [NOTICE](NOTICE).
