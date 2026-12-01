"""A local MLX model as a fixtrace agent backend (Qwen tool-call chat format)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from fixtrace.agent import ToolCall, Turn
from fixtrace.env import TOOLS

from .data import assistant_message, oai_tools, omit_oldest_results, tool_messages

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
MAX_NEW_TOKENS = 320
MAX_PROMPT_TOKENS = 7500
MAX_IDLE_TURNS = 3  # consecutive turns without a well-formed tool call before giving up
REPEATED = (
    "You already made this exact call and it returned the same result. Do not repeat it. "
    "Make a different call (another query, or find_files to check a path), or submit the best "
    "candidate you have seen."
)
_REQUIRED = {t["name"]: set(t["input_schema"]["required"]) for t in TOOLS}
_KNOWN = {t["name"]: set(t["input_schema"]["properties"]) for t in TOOLS}


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], int]:
    """Return (well-formed calls, number of malformed <tool_call> blocks)."""
    calls, bad = [], 0
    blocks = TOOL_CALL.findall(text)
    if not blocks and "<tool_call>" in text:
        bad += 1  # opened but never closed, or not JSON
    for raw in blocks:
        try:
            obj = json.loads(raw)
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name not in _KNOWN or not isinstance(args, dict) or not _REQUIRED[name] <= set(args):
                raise ValueError
            calls.append({"name": name, "args": {k: v for k, v in args.items() if k in _KNOWN[name]}})
        except (ValueError, KeyError, TypeError):
            bad += 1
    return calls, bad


class MLXBackend:
    """Greedy decoding with a local model. One instance is reused across tasks."""

    def __init__(self, model_id: str, adapter: str | None = None, name: str | None = None,
                 repeat_guard: bool = False, max_prompt_tokens: int = MAX_PROMPT_TOKENS) -> None:
        from mlx_lm import load

        self.model, self.tokenizer = load(model_id, adapter_path=adapter)
        self.name = name or (model_id.split("/")[-1] + ("+lora" if adapter else ""))
        self._messages: list[dict[str, Any]] = []
        self._n = 0
        self._idle = 0
        self.repeat_guard = repeat_guard
        self.max_prompt_tokens = max_prompt_tokens
        self._seen: set[str] = set()
        self._repeats: set[str] = set()  # ids of calls that repeat an earlier one in this task

    def start(self, system: str, tools: list[dict], prompt: str) -> None:
        self._messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        self._idle = 0
        self._seen, self._repeats = set(), set()

    def _render(self) -> list[int]:
        ids = self.tokenizer.apply_chat_template(self._messages, tools=oai_tools(),
                                                 add_generation_prompt=True)
        return list(ids if isinstance(ids, list) else ids["input_ids"])

    def _prompt(self) -> list[int]:
        # A long conversation can outgrow the window: blank the oldest tool results first.
        def too_long(messages: list[dict[str, Any]]) -> bool:
            self._messages = messages
            return len(self._render()) > self.max_prompt_tokens

        self._messages = omit_oldest_results(self._messages, too_long)
        return self._render()

    def step(self, results: list[dict[str, str]], note: str | None) -> Turn:
        from mlx_lm import generate

        # The trace keeps the tool's real output; only what the model reads is replaced.
        if self.repeat_guard:
            results = [{**r, "content": REPEATED} if r["id"] in self._repeats else r for r in results]
        self._messages += tool_messages(results)
        if note:
            self._messages.append({"role": "user", "content": note})
        ids = self._prompt()
        t0 = time.time()
        text = generate(self.model, self.tokenizer, prompt=ids, max_tokens=MAX_NEW_TOKENS, verbose=False)
        calls, bad = parse_tool_calls(text)
        self._messages.append(assistant_message("" if calls else text[:500], calls))
        out = []
        for c in calls:
            self._n += 1
            out.append(ToolCall(f"c{self._n}", c["name"], c["args"]))
            key = json.dumps([c["name"], c["args"]], sort_keys=True)
            if key in self._seen:
                self._repeats.add(out[-1].id)
            self._seen.add(key)
        self._idle = 0 if calls else self._idle + 1
        return Turn(text="" if calls else text[:500], calls=out,
                    error="no_tool_calls" if self._idle >= MAX_IDLE_TURNS else None,
                    usage={"input_tokens": len(ids), "output_tokens": len(self.tokenizer.encode(text)),
                           "malformed_calls": bad,
                           "repeated_calls": sum(1 for c in out if c.id in self._repeats),
                           "gen_ms": int(1000 * (time.time() - t0))})
