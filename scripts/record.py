"""Run an agent task N times and record every step as an event log.

    python3 scripts/record.py --model lmstudio:google/gemma-4-12b-qat --task bookshop --runs 10

Each run becomes recordings/<model>/<task>/run-NN.jsonl: one JSON event per line.
Events (the same format the app will use later):
    run_started          task, instructions, tools, provider, model, draw, temperature, context, max_turns
    step_started         node ("model" or "tool"), turn, tool
    sent                 turn, parts (what the model is about to be sent, with token estimates), limit
    model_call_finished  turn, text, thinking, tool_calls, prompt_tokens, completion_tokens, latency_ms, logprobs
    tool_called          turn, id, name, arguments, result, valid
    error                message
    run_finished         stop_reason, answer, passed, reasons, turns, totals
Every event also has seq (its position) and t (seconds since the run started).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from providers import Provider, ProviderError, make  # noqa: E402
from tasks import IMPLS, TASKS, check, validate_args  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "recordings"


def est_tokens(text: str) -> int:
    """A rough local estimate (about 4 characters per token). The provider's own count is recorded too."""
    return math.ceil(len(text) / 4) if text else 0


def tool_summary(tools: list[dict]) -> str:
    return "\n".join(f"{t['name']}({', '.join(t['parameters'].get('properties', {}))}): {t['description']}"
                     for t in tools)


def context_parts(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Split what the model is about to be sent into labelled parts, in the order it reads them."""
    parts = [{"kind": "instructions", "label": "Instructions", "text": messages[0]["content"]},
             {"kind": "tools", "label": "Tool descriptions", "text": tool_summary(tools),
              "wire": json.dumps(tools)}]
    seen_task = False
    for m in messages[1:]:
        if m["role"] == "user":
            parts.append({"kind": "task" if not seen_task else "user", "label": "Task" if not seen_task else "You",
                          "text": m["content"]})
            seen_task = True
        elif m["role"] == "assistant":
            calls = "; ".join(f"{c['name']}({_args_text(c['arguments'])})" for c in m.get("tool_calls") or [])
            text = " ".join(x for x in [m.get("content") or "", f"→ {calls}" if calls else ""] if x)
            parts.append({"kind": "history", "label": "Its earlier reply", "text": text})
        elif m["role"] == "tool":
            parts.append({"kind": "tool_result", "label": f"Result of {m.get('name', 'tool')}", "text": m["content"]})
    for p in parts:
        p["tokens"] = est_tokens(p.pop("wire", None) or p["text"])
    return parts


def _args_text(args) -> str:
    if isinstance(args, str):
        return args
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


def looks_like_text_tool_call(text: str, names: list[str]) -> bool:
    """A model that writes the tool call as plain text instead of making it (a common small-model failure)."""
    if "<tool_call>" in text or "<|tool_call" in text:
        return True
    return any(re.search(r'"name"\s*:\s*"%s"' % re.escape(n), text) for n in names)


def run_once(provider: Provider, task_id: str, draw: int, *, temperature: float | None = 0.7,
             context: int = 8192, max_turns: int = 8, logprobs: bool = False) -> list[dict]:
    task = TASKS[task_id]
    tools, specs = task["tools"], {t["name"]: t for t in task["tools"]}
    events: list[dict] = []
    t0 = time.monotonic()

    def emit(kind: str, **kw):
        events.append({"seq": len(events), "t": round(time.monotonic() - t0, 3), "type": kind, **kw})

    emit("run_started", task=task_id, title=task["title"], instructions=task["instructions"], task_text=task["task"],
         tools=[t["name"] for t in tools], provider=provider.name, model=provider.model, extra=provider.extra,
         draw=draw, seed=draw,
         temperature=temperature, context=context, max_turns=max_turns,
         recorded_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))

    messages = [{"role": "system", "content": task["instructions"]}, {"role": "user", "content": task["task"]}]
    called: list[str] = []
    answer, stop, turn = None, "turn_limit", 0
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "model_ms": 0, "tool_calls": 0, "invalid_tool_calls": 0,
              "text_tool_calls": 0}

    for turn in range(1, max_turns + 1):
        emit("step_started", node="model", turn=turn)
        parts = context_parts(messages, tools)
        emit("sent", turn=turn, parts=parts, limit=context, est_tokens=sum(p["tokens"] for p in parts))
        try:
            r = provider.chat(messages, tools, temperature=temperature, seed=draw, context=context, logprobs=logprobs)
        except ProviderError as e:
            emit("error", turn=turn, message=str(e))
            stop = "error"
            break
        calls = [{"id": f"call_{turn}_{i}", "name": c["name"], "arguments": c["arguments"]}
                 for i, c in enumerate(r.tool_calls)]
        as_text = not calls and looks_like_text_tool_call(r.text, list(specs))
        emit("model_call_finished", turn=turn, text=r.text, thinking=r.thinking, tool_calls=calls,
             tool_call_as_text=as_text, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
             latency_ms=r.latency_ms, finish_reason=r.finish_reason, logprobs=r.logprobs)
        totals["prompt_tokens"] += r.prompt_tokens or 0
        totals["completion_tokens"] += r.completion_tokens or 0
        totals["model_ms"] += r.latency_ms
        messages.append({"role": "assistant", "content": r.text, **({"tool_calls": calls} if calls else {})})

        if not calls:
            totals["text_tool_calls"] += int(as_text)
            answer, stop = r.text, "answered"
            break

        for c in calls:
            totals["tool_calls"] += 1
            emit("step_started", node="tool", turn=turn, tool=c["name"])
            spec = specs.get(c["name"])
            args, err = (None, f"there is no tool called '{c['name']}'") if spec is None \
                else validate_args(spec, c["arguments"])
            if err:
                result, valid = f"Error: {err}", False
                totals["invalid_tool_calls"] += 1
            else:
                result, valid = IMPLS[c["name"]](**args), True
                called.append(c["name"])
            emit("tool_called", turn=turn, id=c["id"], name=c["name"], arguments=args if valid else c["arguments"],
                 result=result, valid=valid, dry=False)
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": result})

    verdict = check(task_id, answer, called)
    emit("run_finished", stop_reason=stop, answer=answer, passed=verdict["passed"], reasons=verdict["reasons"],
         turns=turn, called=called, totals=totals, seconds=round(time.monotonic() - t0, 2))
    return events


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def save(events: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
    tmp.replace(out)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="provider:model, e.g. lmstudio:google/gemma-4-12b-qat")
    ap.add_argument("--task", default="all", help=f"one of {', '.join(TASKS)} or 'all'")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--first-draw", type=int, default=1, help="draw (and seed) of the first run")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--extra", type=json.loads, default=None,
                    help='extra request fields as JSON, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    ap.add_argument("--tag", default="", help="added to the recordings folder name, e.g. no-thinking")
    ap.add_argument("--out", type=Path, default=RECORDINGS)
    a = ap.parse_args(argv)

    provider = make(a.model, a.extra)
    tasks = list(TASKS) if a.task == "all" else [a.task]
    for task_id in tasks:
        folder = a.out / slug(f"{provider.name}-{provider.model}" + (f"-{a.tag}" if a.tag else "")) / task_id
        draws = range(a.first_draw, a.first_draw + a.runs)
        print(f"{provider.name}:{provider.model} · {task_id} · {a.runs} runs", flush=True)

        def one(draw):
            events = run_once(provider, task_id, draw, temperature=a.temperature, context=a.context,
                              max_turns=a.max_turns, logprobs=a.logprobs)
            save(events, folder / f"run-{draw:02d}.jsonl")
            end = events[-1]
            mark = "passed" if end["passed"] else "failed: " + "; ".join(end["reasons"])
            print(f"  run {draw:2d}: {end['stop_reason']} after {end['turns']} turn(s), {mark} "
                  f"({end['seconds']} s)", flush=True)
            return end

        with cf.ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
            ends = list(pool.map(one, draws))
        passed = sum(e["passed"] for e in ends)
        print(f"  → {passed}/{len(ends)} passed\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
