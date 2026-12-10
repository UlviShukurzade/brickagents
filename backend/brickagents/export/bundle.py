"""A download: the exported agent, its tests (runs you made in the app, replayed), and how to run it.

A run goes into the tests only if it replays faithfully under the design as it is now: replayed
through the app's runner, it uses exactly the replies the model gave, in order, and stops the same
way with the same answer. Replaying it is also how each request's fingerprint is found, so the
download's tests can check that the exported agent sends exactly what the app sent.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import zipfile

from .. import db
from ..jobs import design_hash
from ..providers import Provider, ProviderError, Reply, for_model
from ..runtime.keys import request_key
from ..runtime.runner import run_to_list
from ..templates import get_template, recordings
from .plain import _needs, plain_files
from .state import comparable

PAID_BASES = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com"}


def who_for(params: dict) -> dict:
    """The model as the app describes it (the same as when the run was recorded), without needing a key."""
    try:
        return for_model(params).describe()
    except ProviderError:                       # a paid model and no key on this computer: describe it anyway
        kind = params.get("provider", "")
        return {"provider": kind, "model": str(params.get("model", "")), "base": PAID_BASES.get(kind, ""), "extra": {}}


class _ByOrder(Provider):
    """Answers each request with the recorded run's next reply, in order, and writes down its fingerprint."""

    def __init__(self, who: dict, queue: list[dict], draw: int, book: dict):
        self.who, self.queue, self.draw, self.book = who, queue, draw, book

    def describe(self) -> dict:
        return self.who

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None) -> Reply:
        if not self.queue:
            raise ProviderError("the recorded run has no more replies")
        key = request_key(self.who, messages, tools, temperature=temperature, seed=seed, context=context, draw=self.draw)
        reply = self.queue.pop(0)
        self.book[key] = reply
        return Reply(**reply)


def _replies(events: list[dict]) -> list[dict]:
    """The model's replies in a recorded run, in the order it gave them."""
    return [{"text": e.get("text", ""), "thinking": e.get("thinking", ""),
             "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in e.get("tool_calls") or []],
             "prompt_tokens": e.get("prompt_tokens"), "completion_tokens": e.get("completion_tokens"),
             "finish_reason": e.get("finish_reason"), "latency_ms": e.get("latency_ms") or 0}
            for e in events if e["type"] == "model_call_finished" and not e.get("replayed")]


def replay(graph: dict, events: list[dict], name: str, expect: dict | None = None) -> dict | None:
    """One recorded run, replayed under the design as it is now. None if it doesn't replay faithfully."""
    start = next((e for e in events if e["type"] == "run_started"), None)
    end = next((e for e in reversed(events) if e["type"] == "run_finished"), None)
    if not start or not end or start.get("from_turn") or end.get("stop_reason") in ("error", "stopped", None):
        return None
    recorded = _replies(events)
    approvals = [bool(e.get("approved")) for e in events if e["type"] == "human"]
    try:
        now = dt.datetime.fromisoformat(start["recorded_at"]).strftime("%A, %H:%M")
    except (KeyError, ValueError):
        now = "Saturday, 14:30"
    draw = int(start.get("draw") or 1)
    queue, book, answers = list(recorded), {}, list(approvals)
    try:
        again = run_to_list(graph, task=start.get("task_text", ""), draw=draw, dry_run=bool(start.get("dry_run", True)),
                            now=now, expect=expect, ask_human=lambda b, s: answers.pop(0) if answers else True,
                            provider_for=lambda p: _ByOrder(who_for(p), queue, draw, book))
    except Exception:  # noqa: BLE001 - a run that can't be replayed is simply left out
        return None
    last = again[-1]
    faithful = (not queue and _replies(again) == recorded and last["stop_reason"] == end["stop_reason"]
                and last.get("answer") == end.get("answer"))
    if not faithful:
        return None
    return {"name": name, "task": start.get("task_text", ""), "draw": draw, "dry_run": bool(start.get("dry_run", True)),
            "now": now, "approvals": approvals, "expect": expect, "replies": book, "steps": comparable(again)}


def recorded_runs(graph: dict, project: dict | None, limit: int = 10) -> list[dict]:
    """Runs of this design to test the download with: yours from the app, newest first, then the template's."""
    design = design_hash(graph)
    tests = (project or {}).get("tests") or []
    tchecks = (project or {}).get("checks") or {}

    def expect_for(task: str) -> dict | None:
        own = next((t["checks"] for t in tests if t["task"] == task), None)
        return own or (tchecks.get("expect") if tchecks.get("task") == task else None)

    out, seen = [], set()
    if project:
        for row in db.runs(project["id"], limit=300):
            if len(out) >= limit:
                break
            if row["design"] != design or row["status"] != "done" or (row["task"], row["draw"]) in seen:
                continue
            events = db.events(row["id"])
            task = next((e.get("task_text", "") for e in events if e["type"] == "run_started"), "")
            run = replay(graph, events, f"your run, try {row['draw']}", expect_for(task))
            if run:
                seen.add((row["task"], row["draw"]))
                out.append(run)
    tid = (project or {}).get("template")
    if tid and get_template(tid):
        sets = recordings(tid)
        for r in (sets[0]["runs"] if sets else [])[:5]:
            task = next((e.get("task_text", "") for e in r["events"] if e["type"] == "run_started"), "")
            run = replay(graph, r["events"], f"recorded with the template, try {r['draw']}", expect_for(task))
            if run:
                out.append(run)
    return out


TEST_FILE = '''"""Your agent's tests: each one is a run you made in Brick Agents, replayed.

    pytest                      replays them offline, no model needed. Each run must send exactly the
                                requests it sent in the app (checked by their fingerprints) and take
                                exactly the same steps.
    BRICK_MODEL=live pytest     sends the same tasks to the real model instead (it has to be running)
                                and checks the answers, the way the app's tests did.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import agent
from brick_agents.state import Replay, comparable

RECORDED = json.loads((Path(__file__).parent / "runs.json").read_text())
RUNS = RECORDED["runs"]
LIVE = os.environ.get("BRICK_MODEL") == "live"


def person(approvals):
    """Answers each Human check the way you did in the app."""
    answers = list(approvals)
    return lambda brick, show: answers.pop(0) if answers else True


def test_there_are_runs_to_replay():
    if not RUNS:
        pytest.skip("No runs to replay yet: run this design in Brick Agents, then download it again.")


@pytest.mark.parametrize("run", RUNS, ids=[r["name"] for r in RUNS])
def test_run(run):
    if LIVE:
        done = agent.run(run["task"], draw=run["draw"], ask_human=person(run["approvals"]), expect=run["expect"])
        end = done.events[-1]
        assert end["stop_reason"] != "error", next((e["message"] for e in done.events if e["type"] == "error"), "")
        if run["expect"]:
            assert end["passed"], "Not right this time: " + "; ".join(end["reasons"])
        return
    who = {id(agent.BRICKS[mid]["params"]): w for mid, w in RECORDED["who"].items()}
    done = agent.run(run["task"], draw=run["draw"], dry_run=run["dry_run"], now=run["now"],
                     ask_human=person(run["approvals"]), expect=run["expect"],
                     provider_for=lambda params: Replay(who[id(params)], run["replies"], run["draw"]))
    assert comparable(done.events) == run["steps"]
'''


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "agent"


def readme(name: str, graph: dict, runs: list[dict]) -> str:
    from ..graph import compile_plan
    needs = _needs(compile_plan(graph))
    n = len(runs)
    tests = (f"`pytest` replays {n} run{'s' if n != 1 else ''} you made in Brick Agents, offline: the same requests, "
             "the same replies, the same steps." if n else
             "There are no runs to replay yet: run this design in Brick Agents, then download it again.")
    return f"""# {name}

An agent built with Brick Agents, as plain Python. It needs nothing but Python 3.11 or newer.

## Run it

```bash
python agent.py
python agent.py "your own task"
```

{needs}

## Test it

```bash
pip install pytest
pytest
BRICK_MODEL=live pytest
```

{tests} With `BRICK_MODEL=live`, the same tasks go to the real model instead, and the answers are checked the way the app checked them.

## What's here

- `agent.py`: the whole agent in one file. The design (what each model is told and what it can use), the one loop every model goes round, and the path from brick to brick.
- `brick_agents/`: the app's own helpers, copied unchanged. How each model is called, what it is sent on each turn, and the built-in tools. So the requests are byte for byte the ones you studied in the app.
- `tests/`: the replayed runs (`runs.json`) and the test that replays them.
"""


def bundle_files(graph: dict, name: str, project: dict | None = None) -> tuple[dict[str, str], list[dict]]:
    """Every file of the plain Python download, by path, and the runs its tests replay."""
    from ..graph import compile_plan
    runs = recorded_runs(graph, project)
    plan = compile_plan(graph)
    who = {mid: who_for(n["params"]) for mid, n in plan["nodes"].items() if n["type"] in ("Model", "Specialist")}
    files = plain_files(graph, name)
    files["tests/__init__.py"] = ""
    files["tests/conftest.py"] = ("import sys\nfrom pathlib import Path\n\n"
                                  "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # agent.py, brick_agents/\n")
    files["tests/test_agent.py"] = TEST_FILE
    files["tests/runs.json"] = json.dumps({"who": who, "runs": runs}, indent=1, ensure_ascii=False)
    files["requirements.txt"] = "# agent.py itself needs only Python's standard library.\npytest\n"
    files["README.md"] = readme(name, graph, runs)
    return files, runs


def zip_bytes(files: dict[str, str], folder: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in sorted(files.items()):
            z.writestr(f"{folder}/{path}", text)
    return buf.getvalue()
