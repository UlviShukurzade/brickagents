"""Tests: a task plus checks, run ten times, with every failure put in a group and pinned to a turn.

A test is {id, name, task, checks}. The checks are the ones in runtime/checks.py:
contains_any, exact, must_call, must_not_call, max_turns.

classify() reads one run's events and says whether it passed and, if not, which group
the failure belongs to, the turn where it went wrong and the brick it went wrong on, so the editor
can open the run there and mark the brick on the canvas.
"""

from __future__ import annotations

import json
import re
import time
import uuid

from .runtime.checks import check

GROUPS = {
    "broke": "It broke",
    "looped": "It went round in circles",
    "limit": "It hit the turn limit",
    "wrong_tool": "It used the wrong tool",
    "bad_input": "It got a tool's inputs wrong",
    "no_tool": "It didn't use a tool",
    "wrong_answer": "The answer is wrong",
}
ORDER = list(GROUPS)


def _words(xs) -> list[str]:
    if isinstance(xs, str):
        xs = xs.split("\n")                    # one per line: "22,49" is a number, not two words
    return [str(x).strip() for x in xs or [] if str(x).strip()]


def clean_test(t: dict, old: dict | None = None) -> dict:
    """A test as stored: a name, a task, and only the checks that say something."""
    c = t.get("checks") or {}
    checks = {
        "contains_any": _words(c.get("contains_any")),
        "exact": str(c.get("exact") or "").strip(),
        "must_call": _words(c.get("must_call")),
        "must_not_call": _words(c.get("must_not_call")),
        "max_turns": int(c["max_turns"]) if str(c.get("max_turns") or "").strip().isdigit() and int(c["max_turns"]) > 0 else None,
    }
    task = str(t.get("task") or "").strip()
    if not task:
        raise ValueError("A test needs a task: what you ask the agent to do.")
    if not any(checks.values()):
        raise ValueError("A test needs at least one check, or it can't say right or wrong.")
    return {"id": (old or {}).get("id") or uuid.uuid4().hex[:8], "name": str(t.get("name") or task[:60]).strip(),
            "task": task, "checks": {k: v for k, v in checks.items() if v}, "created": (old or {}).get("created") or time.time()}


def _call(c: dict) -> str:
    args = ", ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in (c.get("arguments") or {}).items())
    return f"{c.get('name')}({args})"


def _short(text: str | None, n: int = 140) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(int(n), f"{n} times")


def _error(c: dict) -> str:
    """Why the program refused a call, as the model was told it."""
    return str(c.get("result", "")).removeprefix("Error: ")


def _asker(events: list[dict], call: dict) -> str | None:
    """The brick of the model that asked for this tool call: the latest turn before it that made the call."""
    before = [e for e in events if e["type"] == "model_call_finished" and e.get("seq", 0) < call.get("seq", 0)]
    for e in reversed(before):
        if any(c.get("id") == call.get("id") for c in e.get("tool_calls") or []):
            return e.get("brick")
    same = [e for e in before if e.get("thread") == call.get("thread")]
    return (same or before or [{}])[-1].get("brick")


def _offered(events: list[dict], name: str) -> str | None:
    """The first model (or specialist) that was sent a tool called `name` and so could have used it."""
    for e in events:
        if e["type"] == "sent" and not e.get("purpose"):
            for part in e.get("parts") or []:
                if part.get("kind") == "tools" and re.search(rf"(?m)^{re.escape(name)}\(", part.get("text") or ""):
                    return e.get("brick")
    return None


def _limit_brick(events: list[dict], graph: dict | None) -> str | None:
    """The Stop brick whose turn limit ended the run (the lowest limit, when there are several)."""
    if graph:
        stops = [n for n in graph.get("nodes", []) if n.get("type") == "Stop"]
        if stops:
            return min(stops, key=lambda n: int((n.get("params") or {}).get("max_turns", 8)))["id"]
    start = next((e for e in events if e["type"] == "run_started"), {})
    stops = [i for i, b in (start.get("bricks") or {}).items() if b.get("type") == "Stop"]
    return stops[0] if len(stops) == 1 else None


def classify(events: list[dict], checks: dict, done: bool = False, graph: dict | None = None) -> dict:
    """{passed, group, turn, brick, why} for one run. passed is None while it runs, and when it broke or was stopped.
    brick: the brick it went wrong on (a choice goes on the model that made it; refused inputs on the tool;
    a turn limit on its Stop brick; a Check that never passed on the Check).
    done: the run has ended (a run stopped while waiting for its turn ends with no events at all).
    graph: the design it ran, to find the Stop brick that holds the turn limit."""
    return {"brick": None, **_classify(events, checks, done, graph)}


def _classify(events: list[dict], checks: dict, done: bool, graph: dict | None) -> dict:
    end = next((e for e in reversed(events) if e["type"] == "run_finished"), None)
    if end is None:
        why = "Stopped before it started." if done else "Still running."
        return {"passed": None, "group": None, "turn": None, "why": why}
    stop, turns = end.get("stop_reason"), int(end.get("turns") or 0)
    answer = end.get("answer")
    called = end.get("called") or []
    # the agents' own steps: not inside a specialist, and not a Router's or a Check's own model call
    own = [e for e in events if not e.get("parent") and not e.get("purpose")]
    replies = [e for e in own if e["type"] == "model_call_finished"]
    calls = [e for e in events if e["type"] == "tool_called" and e.get("valid", True)]
    rejected = [e for e in events if e["type"] == "tool_called" and not e.get("valid", True)]
    unknown = [e for e in rejected if e.get("brick") is None]      # asked for a tool it doesn't have
    refused = [e for e in rejected if e.get("brick") is not None]  # a real tool, with inputs it doesn't take

    if stop == "stopped":
        return {"passed": None, "group": None, "turn": None, "why": "Stopped before it finished."}
    if stop == "error":
        err = next((e for e in events if e["type"] == "error"), {})
        # the brick whose model call broke: the last one sent a request
        sent = [e for e in events if e["type"] == "sent" and e.get("seq", 0) < err.get("seq", 1e18)]
        return {"passed": None, "group": "broke", "turn": err.get("turn") or turns or None,
                "brick": sent[-1].get("brick") if sent else None, "why": _short(err.get("message") or "It broke.", 220)}

    verdict = check(checks, answer if stop == "answered" else None, called, turns)
    if stop == "answered" and verdict["passed"]:
        return {"passed": True, "group": None, "turn": None, "why": "Right."}

    # the same request again and again: one call (same tool, same inputs, same history) made 3 times or more
    # (refused calls count too: asking again for what was just refused is the commonest loop of all)
    by_key: dict[tuple, list[dict]] = {}
    for c in (e for e in events if e["type"] == "tool_called"):
        by_key.setdefault((c.get("thread"), c.get("name"), json.dumps(c.get("arguments"), sort_keys=True)), []).append(c)
    loop = max(by_key.values(), key=len, default=[])
    too_long = stop == "turn_limit" or (checks.get("max_turns") and turns > int(checks["max_turns"]))
    if too_long:
        if len(loop) >= 3:
            c = loop[0]
            why = f"It asked for {_call(c)} again and again: {len(loop)} times with the same inputs."
            if not c.get("valid", True):
                why = (f"It asked for {_call(c)} again and again: {len(loop)} times, refused each time "
                       f"({_error(c)}).")
            return {"passed": False, "group": "looped", "turn": loop[1].get("turn"), "brick": _asker(events, loop[1]),
                    "why": why}
        most = turns if stop == "turn_limit" else checks["max_turns"]
        said = [e for e in events if e["type"] == "user_said"]
        if stop == "turn_limit" and said:      # a Conversation: the limit is for each message
            started = max([0] + [e.get("turn", 0) for e in events if e["seq"] < said[-1]["seq"] and isinstance(e.get("turn"), int)])
            why = (f"It was still going after {turns - started} turns on message {said[-1].get('index', 0) + 1}, "
                   "the most the Stop brick allows for each message.")
        else:
            why = (f"It was still going after {turns} turns, the most the Stop brick allows." if stop == "turn_limit"
                   else f"It took {turns} turns; the test allows {most}.")
        # the Stop brick's limit; a test's own limit isn't on any brick, so that goes on the model that took the turns
        brick = _limit_brick(events, graph) if stop == "turn_limit" else (replies[-1].get("brick") if replies else None)
        return {"passed": False, "group": "limit", "turn": turns, "brick": brick, "why": why}

    if stop == "check_failed":
        last_check = next((e for e in reversed(events) if e["type"] == "checked"), {})
        mine = [e for e in own if e["type"] == "model_call_finished"]
        return {"passed": False, "group": "wrong_answer", "turn": (mine[-1] if mine else {}).get("turn"),
                "brick": last_check.get("brick"),
                "why": f"Its answer never passed the Check ({times(last_check.get('fails', 0))}): "
                       f"{str(last_check.get('reason', '')).rstrip('.')}."}

    banned = [c for c in calls if c.get("name") in (checks.get("must_not_call") or [])]
    if banned:
        return {"passed": False, "group": "wrong_tool", "turn": banned[0].get("turn"), "brick": _asker(events, banned[0]),
                "why": f"It used {_call(banned[0])}, which the test says it shouldn't."}

    last = replies[-1] if replies else {}
    # the turns where a model could have used a tool: it was sent tool descriptions
    tool_turns = {e.get("turn") for e in own if e["type"] == "sent" and any(x.get("kind") == "tools" for x in e.get("parts") or [])}
    first_answer = next((r for r in replies if not r.get("tool_calls") and r.get("turn") in tool_turns), last)
    as_text = any(r.get("tool_call_as_text") for r in replies)
    missing = [n for n in checks.get("must_call") or [] if n not in called]
    if missing:
        # it did ask for the tool, but with inputs the tool doesn't take, so it never ran
        tried = [e for e in refused if e.get("name") in missing]
        if tried:
            return {"passed": False, "group": "bad_input", "turn": tried[0].get("turn"), "brick": tried[0].get("brick"),
                    "why": f"It asked for {_call(tried[0])}, but {_error(tried[0])}, so the tool never ran."}
        gone = [e for e in unknown if e.get("name") in missing]
        if gone:
            return {"passed": False, "group": "wrong_tool", "turn": gone[0].get("turn"), "brick": _asker(events, gone[0]),
                    "why": f"The test wants {gone[0].get('name')}, but the design has no tool by that name any more."}
        if not calls and unknown:
            return {"passed": False, "group": "wrong_tool", "turn": unknown[0].get("turn"), "brick": _asker(events, unknown[0]),
                    "why": f"It asked for {unknown[0].get('name')}, which isn't one of its tools."}
        if not calls and refused:
            return {"passed": False, "group": "wrong_tool", "turn": refused[0].get("turn"), "brick": _asker(events, refused[0]),
                    "why": f"It never asked for {' or '.join(missing)}. It asked for {_call(refused[0])} instead, "
                           f"and {_error(refused[0])}, so that didn't run either."}
        if not calls:
            why = (f"It wrote the call to {missing[0]} out as text instead of making it, so nothing ran." if as_text
                   else f"It answered without using {' or '.join(missing)}.")
            return {"passed": False, "group": "no_tool", "turn": first_answer.get("turn"), "brick": first_answer.get("brick"),
                    "why": why}
        used = sorted({c["name"] for c in calls})
        first = next((c for c in calls if not c.get("parent")), calls[0])
        return {"passed": False, "group": "wrong_tool", "turn": first.get("turn"),
                "brick": _offered(events, missing[0]) or _asker(events, first),
                "why": f"It used {', '.join(used)} but never {' or '.join(missing)}."}

    said = f"“{_short(answer)}”" if answer else "nothing"
    if not calls and as_text:
        return {"passed": False, "group": "no_tool", "turn": first_answer.get("turn"), "brick": first_answer.get("brick"),
                "why": f"It wrote a tool call out as text instead of making it, so nothing ran. It said {said}"}
    # the test didn't ask for a tool, so a wrong answer is a wrong answer; say if it used none, as a clue
    reason = verdict["reasons"][0] if verdict["reasons"] else "the answer is wrong"
    clue = " without using a tool" if not calls and tool_turns else ""
    return {"passed": False, "group": "wrong_answer", "turn": last.get("turn"), "brick": last.get("brick"),
            "why": f"{reason[0].upper()}{reason[1:]}. It said {said}{clue + '.' if clue else ''}"}


def summary(runs: list[dict]) -> dict:
    """Pass rate, flaky or not, and failures by group, from classified runs."""
    judged = [r for r in runs if r.get("passed") is not None]
    passed = sum(1 for r in judged if r["passed"])
    groups: dict[str, int] = {}
    for r in runs:
        if r.get("group"):
            groups[r["group"]] = groups.get(r["group"], 0) + 1
    return {"passed": passed, "judged": len(judged), "flaky": 0 < passed < len(judged),
            "groups": [{"group": g, "label": GROUPS[g], "count": groups[g]} for g in ORDER if g in groups]}
