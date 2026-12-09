"""Run again from a turn: rebuild what every model had been sent before turn k, from the events alone.

A run's events hold everything needed: the task, each model reply (its text and tool calls,
with the ids call_<turn>_<i>) and each tool result. Rebuilding the histories the way the
runner built them gives exactly the same messages, so turns before k need no model call
and no tool call. Then one thing can be changed (a tool result, the task, an earlier reply)
and the run goes on, live, from turn k.
"""

from __future__ import annotations

import copy


class ForkError(ValueError):
    pass


def _entry(hist: list[dict], message: str | None) -> None:
    """What the runner does when a run reaches a model (see Runner.model_loop)."""
    if message is None:
        return
    if not hist or (hist[-1].get("role") == "assistant" and hist[-1].get("content") != message):
        hist.append({"role": "user", "content": message})


def state_before(events: list[dict], turn: int, first_model: str) -> dict:
    """Everything the runner knew just before turn `turn`'s model call.

    Returns {brick, histories, called, prefix}: the model brick that takes turn `turn`, every model's
    history, the tools used so far, and the events before that turn (to show as replayed).
    """
    start = next((e for e in events if e["type"] == "run_started"), None)
    if start is None:
        raise ForkError("This run has no start, so it can't be run again from a turn.")
    histories: dict[str, list[dict]] = {}
    called: list[str] = []
    message = start.get("task_text", "")
    current: str | None = None
    prefix: list[dict] = []
    for e in events:
        kind = e["type"]
        if kind in ("run_started", "run_finished"):
            continue
        if kind in ("step_started", "sent") and e.get("node", "model") == "model" and e.get("turn") == turn:
            brick = e.get("brick") or first_model
            if brick != current:
                _entry(histories.setdefault(brick, []), message)
            return {"brick": brick, "histories": histories, "called": called, "prefix": prefix}
        prefix.append(e)
        if kind == "sent":
            brick = e.get("brick") or first_model
            if brick != current:                  # the run has reached a model: a new visit
                _entry(histories.setdefault(brick, []), message)
                current = brick
        elif kind == "model_call_finished":
            hist = histories.setdefault(current or first_model, [])
            calls = e.get("tool_calls") or []
            hist.append({"role": "assistant", "content": e.get("text", ""),
                         **({"tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["arguments"]} for c in calls]}
                            if calls else {})})
            if not calls:
                message = e.get("text", "")
        elif kind == "tool_called":
            histories.setdefault(current or first_model, []).append(
                {"role": "tool", "tool_call_id": e["id"], "name": e["name"], "content": e["result"]})
            if e.get("valid", True):
                called.append(e["name"])
    raise ForkError(f"This run has no turn {turn}.")


def apply_edits(state: dict, edits: list[dict]) -> dict:
    """Change messages in the history of the model that takes the turn: [{index, text}].

    The same change is made to the replayed events, so a changed tool result shows as changed."""
    state = copy.deepcopy(state)
    hist = state["histories"].get(state["brick"], [])
    changed_results: dict[str, str] = {}
    changed_replies: dict[int, str] = {}
    for ed in edits:
        i, text = int(ed["index"]), str(ed["text"])
        if not 0 <= i < len(hist):
            raise ForkError("That message isn't in what the model was sent.")
        m = hist[i]
        m["content"] = text
        if m["role"] == "tool":
            changed_results[m["tool_call_id"]] = text
        elif m["role"] == "assistant":
            changed_replies[sum(1 for x in hist[:i] if x["role"] == "assistant")] = text
    replies = 0
    for e in state["prefix"]:
        if e["type"] == "tool_called" and e.get("id") in changed_results:
            e["result"], e["edited"] = changed_results[e["id"]], True
        if e["type"] == "model_call_finished" and (e.get("brick") or state["brick"]) == state["brick"]:
            if replies in changed_replies:
                e["text"], e["edited"] = changed_replies[replies], True
            replies += 1
    return state


def label(m: dict, index: int) -> str:
    if m["role"] == "user":
        return "Task" if index == 0 else "Message"
    if m["role"] == "assistant":
        return "Its earlier reply"
    return f"Result of {m.get('name', 'a tool')}"
