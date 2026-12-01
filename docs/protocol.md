# Protocol (written before any student was trained or evaluated)

**Question.** Claude Opus 5.5 solves the fixtrace task (name the pull request that fixed a vLLM bug
report, using git-history tools) at a cost per report and with a network round trip. How much of
that behaviour survives in a 4-bit 1.5B model fine-tuned on Opus's tool-call traces and run on a
laptop?

**Data.** Teacher traces come from the fixtrace `train` split (reports filed 2026-08-01 to
2026-09-30). Only traces where the teacher named the right pull request are kept. Each assistant
turn becomes one example; the loss covers the tool call only. 10% of the reports are held out
for validation loss. Nothing from the `test` split is used for training or for choosing settings.

**Student and settings, fixed in advance.** `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, LoRA on
the last 16 layers, 400 iterations, batch 1, learning rate 1e-4, max sequence 4096 tokens, seed 0.
One training run. If it fails for a mechanical reason (out of memory, bad data format) it is
fixed and re-run, and that is recorded here.

**Evaluation.** The same 120 `test` reports as fixtrace, with the real tools, greedy decoding,
at most 12 turns. Report bodies are clipped to 3000 characters and tool results to 2000 for
every local model (the teacher saw 6000 for both).

Systems: (1) the student without fine-tuning, (2) the fine-tuned student, (3) BM25 top-1,
(4) the teacher. If time allows, (5) Qwen3-4B-Instruct 4-bit without fine-tuning, as "just use a
bigger local model".

**Primary metric.** Accuracy (exact pull request). **Secondary:** share of turns with a
well-formed tool call, turns and seconds per report on an M3 Pro, adapter size.

**Decision rules.**
- Distillation "works" if fine-tuned minus not-fine-tuned accuracy has a paired-bootstrap 95% CI
  above 0.
- The student is "useful" only if it also beats BM25 top-1 with a CI above 0. A tool-calling
  model that loses to one keyword search is not worth running.
- The gap to the teacher is reported as is.

## Changes after the protocol was written

- 2026-11-29, before training: 65 of 558 examples were longer than the 4096-token training
  window. The trainer cuts a long sequence at the end, which would remove the target, so examples
  above 4000 tokens are dropped when the dataset is built. No setting was changed.
- 2026-11-29, before any test evaluation: a three-report smoke test on the train split showed the
  base model writing prose for all 12 turns and never calling a tool (about 55 s per report). Local
  runs now stop after 3 consecutive turns with no well-formed tool call and count as wrong. The
  rule applies to every local model, fine-tuned or not.

## Second student: Qwen3-4B (written 2026-12-01, before it was trained)

**Why.** The untuned 4B model scored 45.8% on the test reports: right 75% of the time when it
answered, but with no answer on 47 of 120. The question is whether the same teacher traces fix
the unfinished runs without teaching it the 1.5B student's habit of answering after one search.

**Settings, fixed in advance.** `mlx-community/Qwen3-4B-Instruct-2507-4bit`, the same 430 train
and 54 validation examples (all fit the 4000-token limit under this model's chat template), and
the same settings as the first student: LoRA on the last 16 layers, 400 iterations, batch 1,
learning rate 1e-4, max sequence 4096, seed 0. One training run; the final adapter is the one
evaluated, whatever the validation curve looks like. A mechanical failure (out of memory) may be
fixed by lowering the number of layers, and that is recorded here.

**Evaluation.** Unchanged: the same 120 test reports, tools, clipping, 12-turn limit and
give-up rule.

**Decision rules.** The same two: fine-tuning "works" if fine-tuned 4B minus untuned 4B has a
paired-bootstrap 95% CI above 0, and the model is "useful" only if it beats BM25 top-1 with a CI
above 0. Caveat stated in advance: the untuned 4B's test result was seen before this was
written, and it motivated the experiment. No test report is used for training.

## Repeat guard (written 2026-12-01, after its dev run, before any test run)

The fine-tuned 4B repeats an identical `file_history` call on 27 test reports. That was seen in
the test traces, so a fix could not be tuned on them. The task pools held reports that no run
had used: 60 from the train period (`data/tasks/dev.jsonl`) and 47 from the test period
(`data/tasks/test2.jsonl`), rebuilt with the same seed and checked to reproduce the committed
samples exactly. The guard (one design, written before its dev run) replaces what the model
reads for a repeated identical call with a fixed message. The plan was to freeze it on dev and
then run it on the test reports. On dev it made no difference (40 → 41 of 60), so I decided
after seeing that not to spend a test run on it; `test2.jsonl` is still unused.

