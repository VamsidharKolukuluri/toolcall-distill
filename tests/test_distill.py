"""Offline tests: no model is loaded."""

from __future__ import annotations

import json

from fixtrace.tasks import Task

from toolcall_distill import data as D
from toolcall_distill.mlx_backend import parse_tool_calls

TASK = Task(id="issue:9", number=9, title="[Bug]: crash", body="x" * 5000, created_at="2026-09-01T00:00:00Z",
            gold_pr=200, gold_sha="b" * 40, gold_merged_at="2026-09-03T00:00:00+00:00", gold_release=None,
            split="train")


def trace(pr: int) -> dict:
    return {"task_id": "issue:9", "answer": {"pr_number": pr}, "turns": [
        {"text": "", "calls": [{"id": "1", "name": "search_commits", "args": {"query": "crash"}}],
         "results": [{"id": "1", "name": "search_commits", "content": "y" * 9000}], "usage": {}},
        {"text": "", "calls": [{"id": "2", "name": "submit",
                                "args": {"pr_number": pr, "confidence": "high", "reason": "r"}}],
         "results": [{"id": "2", "name": "submit", "content": "Answer recorded."}], "usage": {}},
    ]}


def test_one_example_per_turn_with_clipped_context():
    exs = D.trace_to_examples(trace(200), TASK)
    assert len(exs) == 2
    first, second = exs
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert len(first["messages"][1]["content"]) < D.BODY_CHARS + 200, "report body is clipped"
    assert len(second["messages"][3]["content"]) < D.RESULT_CHARS + 50, "tool result is clipped"
    call = second["messages"][-1]["tool_calls"][0]["function"]
    assert call == {"name": "submit", "arguments": {"pr_number": 200, "confidence": "high", "reason": "r"}}
    assert {t["function"]["name"] for t in first["tools"]} >= {"search_commits", "submit"}


def test_only_correct_teacher_traces_become_training_data(tmp_path):
    tasks = {"issue:9": TASK, "issue:10": Task(**{**TASK.__dict__, "id": "issue:10", "number": 10}),
             "issue:11": Task(**{**TASK.__dict__, "id": "issue:11", "number": 11})}
    traces = {"issue:9": trace(200), "issue:10": {**trace(200), "task_id": "issue:10"},
              "issue:11": {**trace(999), "task_id": "issue:11"}}
    stats = D.build_dataset(traces, tasks, tmp_path)
    assert stats["teacher_correct"] == 2
    assert stats["train"]["tasks"] + stats["valid"]["tasks"] == 2
    rows = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert rows and all("999" not in json.dumps(r["messages"][-1]) for r in rows)


def test_parse_tool_calls_accepts_valid_and_counts_malformed():
    ok = '<tool_call>\n{"name": "search_commits", "arguments": {"query": "a", "bogus": 1}}\n</tool_call>'
    calls, bad = parse_tool_calls(ok)
    assert calls == [{"name": "search_commits", "args": {"query": "a"}}] and bad == 0
    for text in ('<tool_call>{"name": "search_commits", "arguments": {}}</tool_call>',  # missing required
                 '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>',  # unknown tool
                 '<tool_call>{"name": "submit", "arguments": {"pr_number": 1',  # never closed
                 "<tool_call>not json</tool_call>"):
        assert parse_tool_calls(text) == ([], 1)
    assert parse_tool_calls("I think it is PR 200.") == ([], 0)
    two = ok + '\n<tool_call>{"name": "find_files", "arguments": "{\\"pattern\\": \\"x\\"}"}</tool_call>'
    assert [c["name"] for c in parse_tool_calls(two)[0]] == ["search_commits", "find_files"]


class _Tok:
    def apply_chat_template(self, messages, **_):
        return [0] * len(messages)

    def encode(self, text):
        return text.split()


def _backend(monkeypatch, outputs, guard):
    import mlx_lm

    from toolcall_distill.mlx_backend import MLXBackend

    it = iter(outputs)
    monkeypatch.setattr(mlx_lm, "generate", lambda *a, **k: next(it))
    b = MLXBackend.__new__(MLXBackend)  # skip loading a model
    b.model, b.tokenizer, b.name, b._n, b._idle = None, _Tok(), "stub", 0, 0
    b.repeat_guard, b._seen, b._repeats, b.max_prompt_tokens = guard, set(), set(), 7500
    return b


def test_repeat_guard_replaces_what_the_model_reads_for_a_repeated_call(monkeypatch):
    from toolcall_distill.mlx_backend import REPEATED

    call = '<tool_call>\n{"name": "file_history", "arguments": {"path": "a.py"}}\n</tool_call>'
    for guard in (True, False):
        b = _backend(monkeypatch, [call, call, call], guard)
        b.start("sys", [], "report")
        first = b.step([], None)
        second = b.step([{"id": first.calls[0].id, "name": "file_history", "content": "none"}], None)
        assert first.usage["repeated_calls"] == 0 and second.usage["repeated_calls"] == 1
        b.step([{"id": second.calls[0].id, "name": "file_history", "content": "none"}], None)
        seen = [m["content"] for m in b._messages if m["role"] == "tool"]
        assert seen == (["none", REPEATED] if guard else ["none", "none"])
    b.start("sys", [], "next report")
    assert not b._seen and not b._repeats, "state is per task"


def test_oldest_tool_results_are_blanked_first_until_the_example_fits():
    msgs = [{"role": "user", "content": "u"}, {"role": "tool", "content": "a" * 50},
            {"role": "assistant", "content": ""}, {"role": "tool", "content": "b" * 50}]
    size = lambda ms: sum(len(m["content"]) for m in ms)  # noqa: E731
    out = D.omit_oldest_results(msgs, lambda ms: size(ms) > 70)
    assert [m["content"] for m in out][1::2] == [D.OMITTED, "b" * 50]
    assert msgs[1]["content"] == "a" * 50, "the input is not modified"
    assert D.omit_oldest_results(msgs, lambda ms: False) == msgs
