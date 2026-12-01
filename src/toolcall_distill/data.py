"""Turn the teacher's agent traces into fine-tuning examples.

One example per assistant turn: everything before the turn is the prompt, the turn itself
(its tool calls) is the target. Training masks the prompt, so the loss is on the tool calls
only. Only traces where the teacher found the right fix are used.

The student has a short context window, so the report body and every tool result are
clipped to the same limits at training time and at inference time (`BODY_CHARS`,
`RESULT_CHARS`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from fixtrace.env import SYSTEM_PROMPT, TOOLS, clip, task_prompt
from fixtrace.tasks import Task

BODY_CHARS = 3000
RESULT_CHARS = 2000
MAX_TURNS = 12
OMITTED = "(omitted)"


def oai_tools() -> list[dict[str, Any]]:
    """The fixtrace tool schemas in the OpenAI/Qwen function format."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in TOOLS]


def system_and_user(task: Task) -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT.format(max_turns=MAX_TURNS)},
            {"role": "user", "content": task_prompt(task, BODY_CHARS)}]


def assistant_message(text: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text or ""}
    if calls:
        msg["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                             for c in calls]
    return msg


def tool_messages(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [{"role": "tool", "name": r["name"], "content": clip(r["content"], RESULT_CHARS)} for r in results]


def trace_to_examples(trace: dict[str, Any], task: Task) -> list[dict[str, Any]]:
    """One {"messages", "tools"} example per assistant turn that makes at least one tool call."""
    messages = system_and_user(task)
    examples = []
    for turn in trace["turns"]:
        if not turn["calls"]:
            break  # a turn with no call was followed by a nudge the student never sees in training
        target = assistant_message("", turn["calls"])
        examples.append({"messages": [*messages, target], "tools": oai_tools()})
        messages = [*messages, target, *tool_messages(turn["results"])]
    return examples


def omit_oldest_results(messages: list[dict[str, Any]], too_long) -> list[dict[str, Any]]:
    """Blank tool results, oldest first, until `too_long(messages)` is false or none are left.

    The same rule is used on a training example and on a live conversation, so a long run looks
    the same to the model in both.
    """
    messages = list(messages)
    for i, m in enumerate(messages):
        if not too_long(messages):
            break
        if m["role"] == "tool" and m["content"] != OMITTED:
            messages[i] = {**m, "content": OMITTED}
    return messages


def build_dataset(traces: dict[str, dict[str, Any]], tasks: dict[str, Task], out_dir: Path,
                  valid_fraction: float = 0.1, seed: int = 0, n_tokens=None,
                  max_tokens: int = 4000, omit_to_fit: bool = False) -> dict[str, Any]:
    """Write train.jsonl / valid.jsonl, split by task so no report is in both.

    `n_tokens(example)` counts tokens; examples above `max_tokens` are dropped, because the
    trainer would otherwise cut the end of the sequence, which is the target. With
    `omit_to_fit`, an example that is too long first has its oldest tool results blanked, and
    is dropped only if that is not enough.
    """
    good = sorted(i for i, t in traces.items()
                  if i in tasks and (t.get("answer") or {}).get("pr_number") == tasks[i].gold_pr)
    rng = random.Random(seed)
    rng.shuffle(good)
    n_valid = max(1, round(len(good) * valid_fraction))
    parts = {"valid": good[:n_valid], "train": good[n_valid:]}
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"teacher_traces": len(traces), "teacher_correct": len(good)}
    for name, ids in parts.items():
        rows = [ex for i in ids for ex in trace_to_examples(traces[i], tasks[i])]
        fitted = 0
        if omit_to_fit and n_tokens is not None:
            for ex in rows:
                if n_tokens(ex) > max_tokens:
                    ex["messages"] = omit_oldest_results(
                        ex["messages"], lambda ms, ex=ex: n_tokens({**ex, "messages": ms}) > max_tokens)
                    fitted += n_tokens(ex) <= max_tokens
        kept = [ex for ex in rows if n_tokens is None or n_tokens(ex) <= max_tokens]
        dropped, rows = len(rows) - len(kept), kept
        rng.shuffle(rows)
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        stats[name] = {"tasks": len(ids), "examples": len(rows), "dropped_too_long": dropped,
                       "fitted_by_omitting_results": fitted}
    return stats
