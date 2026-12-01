"""Command line: build the dataset, fine-tune, evaluate students with the real tools, report."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import typer
from fixtrace import evals
from fixtrace.agent import run_task
from fixtrace.repo import History
from fixtrace.tasks import load_tasks

from . import data as D

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path(__file__).resolve().parents[2]
FIXTRACE = ROOT.parent / "fixtrace"
DATA = ROOT / "data"
RUNS = DATA / "runs"
RESULTS = ROOT / "results"
TEACHER_RUN = "claude-opus-5-5-medium"


def _history() -> History:
    return History(FIXTRACE / "data" / "vllm.git", FIXTRACE / "data" / "index")


def _tasks(split: str):
    # train and test come from fixtrace; dev and test2 are the unsampled rest of the same pools
    local = DATA / "tasks" / f"{split}.jsonl"
    return load_tasks(local if local.exists() else FIXTRACE / "data" / "tasks" / f"{split}.jsonl")


@app.command()
def data(teacher: str = TEACHER_RUN, student: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
         out: str = "sft", omit_to_fit: bool = False) -> None:
    """Build train/valid examples from the teacher's correct traces on the train split."""
    traces = evals.read_traces(FIXTRACE / "data" / "runs" / f"{teacher}-train")
    tasks = {t.id: t for t in _tasks("train")}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(student)

    def n_tokens(ex) -> int:
        ids = tok.apply_chat_template(ex["messages"], tools=ex["tools"])
        return len(ids if isinstance(ids, list) else ids["input_ids"])

    stats = D.build_dataset(traces, tasks, DATA / out, n_tokens=n_tokens, omit_to_fit=omit_to_fit)
    stats["teacher"] = teacher
    stats["limits"] = {"body_chars": D.BODY_CHARS, "result_chars": D.RESULT_CHARS}
    (DATA / out / "stats.json").write_text(json.dumps(stats, indent=1))
    typer.echo(json.dumps(stats))


@app.command()
def train(model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit", name: str = "qwen1.5b-lora",
          iters: int = 400, layers: int = 16, lr: float = 1e-4, max_seq: int = 4096,
          dataset: str = "sft") -> None:
    """LoRA fine-tune with mlx-lm; the loss covers only the assistant's tool calls."""
    out = DATA / "adapters" / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--model", model, "--train", "--data", str(DATA / dataset),
           "--adapter-path", str(out), "--iters", str(iters), "--batch-size", "1",
           "--num-layers", str(layers),
           "--learning-rate", str(lr), "--max-seq-length", str(max_seq), "--mask-prompt",
           "--steps-per-report", "20", "--steps-per-eval", "100", "--val-batches", "20",
           "--save-every", "100", "--seed", "0", "--grad-checkpoint"]
    t0 = time.time()
    with (out / "train.log").open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    (out / "run.json").write_text(json.dumps({"cmd": cmd[1:], "seconds": round(time.time() - t0),
                                              "returncode": proc.returncode}, indent=1))
    typer.echo(f"exit {proc.returncode} in {time.time() - t0:.0f}s -> {out}")
    raise typer.Exit(proc.returncode)


@app.command("eval")
def eval_(model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit", adapter: str = "", name: str = "",
          split: str = "test", limit: int = 0, repeat_guard: bool = False,
          max_prompt_tokens: int = 7500) -> None:
    """Run a local model as the agent, with the real tools, and save its traces."""
    from .mlx_backend import MLXBackend

    backend = MLXBackend(model, str(DATA / "adapters" / adapter) if adapter else None, name or None,
                         repeat_guard=repeat_guard, max_prompt_tokens=max_prompt_tokens)
    h = _history()
    todo = _tasks(split)
    todo = todo[:limit] if limit else todo
    out = RUNS / f"{backend.name}-{split}"
    out.mkdir(parents=True, exist_ok=True)
    right = 0
    for n, task in enumerate(todo, 1):
        path = out / f"{task.id.replace(':', '_')}.json"
        if path.exists():
            trace = json.loads(path.read_text())
        else:
            trace = run_task(backend, h, task, D.MAX_TURNS, D.RESULT_CHARS, D.BODY_CHARS)
            path.write_text(json.dumps(trace, indent=1))
        ok = (trace["answer"] or {}).get("pr_number") == task.gold_pr
        right += ok
        typer.echo(f"[{n}/{len(todo)}] {task.id} {'OK ' if ok else 'no '} turns={len(trace['turns'])} "
                   f"{trace['seconds']}s acc={right / n:.3f}")


@app.command()
def report(split: str = "test") -> None:
    """Score every student run, and the teacher and BM25 on the same reports."""
    h = _history()
    by_id = {t.id: t for t in _tasks(split)}
    systems: dict[str, dict] = {}
    correct: dict[str, dict[str, bool]] = {}
    sources = [(p, p.name.removesuffix(f"-{split}")) for p in sorted(RUNS.glob(f"*-{split}"))]
    sources.append((FIXTRACE / "data" / "runs" / f"{TEACHER_RUN}-{split}", f"teacher {TEACHER_RUN}"))
    for run_dir, name in sources:
        traces = evals.read_traces(run_dir) if run_dir.exists() else {}
        rows = [evals.score_trace(traces[i], by_id[i], h) for i in sorted(traces) if i in by_id]
        if not rows:
            continue
        s = evals.summarize(rows)
        turns = [t for i in traces if i in by_id for t in traces[i]["turns"]]
        s["turns_with_valid_call"] = sum(1 for t in turns if t["calls"]) / max(1, len(turns))
        s["malformed_calls"] = sum(t["usage"].get("malformed_calls", 0) for t in turns)
        s["tools_used"] = {}
        for t in turns:
            for c in t["calls"]:
                s["tools_used"][c["name"]] = s["tools_used"].get(c["name"], 0) + 1
        systems[name] = s
        correct[name] = {r["task_id"]: r["correct"] for r in rows}
    bm = FIXTRACE / "data" / "runs" / f"bm25-{split}" / "rows.jsonl"
    if bm.exists():
        rows = [json.loads(line) for line in bm.read_text().splitlines()]
        correct["bm25"] = {r["task_id"]: r["correct"] for r in rows if r["task_id"] in by_id}
        systems["bm25"] = {"n": len(correct["bm25"]),
                           "accuracy": sum(correct["bm25"].values()) / len(correct["bm25"])}
    pairs = {}
    names = list(correct)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids = set(correct[a]) & set(correct[b])
            if len(ids) >= 20:
                pairs[f"{a} - {b}"] = evals.paired_diff({k: correct[a][k] for k in ids},
                                                        {k: correct[b][k] for k in ids})
    RESULTS.mkdir(exist_ok=True)
    out = {"split": split, "systems": systems, "paired": pairs}
    (RESULTS / f"summary-{split}.json").write_text(json.dumps(out, indent=1))
    typer.echo(json.dumps(out, indent=1))
