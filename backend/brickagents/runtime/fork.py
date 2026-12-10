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

    Returns {brick, histories, called, asked, prefix, exchange, turn0}: the model brick that takes turn
    `turn`, every history (by thread: a model's own, or one call of a specialist), the tools used so far,
    how often each specialist was asked, the events before that turn (to show as replayed), and, in a
    conversation, which message it was answering and the turn count when that message arrived.
    """
    start = next((e for e in events if e["type"] == "run_started"), None)
    if start is None:
        raise ForkError("This run has no start, so it can't be run again from a turn.")
    histories: dict[str, list[dict]] = {}
    called: list[str] = []
    asked: dict[str, int] = {}
    message = start.get("task_text", "")
    current: str | None = None
    prefix: list[dict] = []
    exchange, turn0, last_turn = 0, 0, 0
    fails: dict[str, int] = {}

    def thread_of(e: dict) -> str:
        return e.get("thread") or e.get("brick") or first_model

    for e in events:
        kind = e["type"]
        if kind in ("run_started", "run_finished"):
            continue
        if kind in ("step_started", "sent") and e.get("node", "model") == "model" and e.get("turn") == turn:
            if e.get("purpose"):
                what = "a Router choosing a way out" if e["purpose"] == "route" else "a Check judging an answer"
                raise ForkError(f"That turn is {what}. Running again from it isn't possible yet: pick a turn of a model.")
            if e.get("parent"):
                raise ForkError("Running again from inside a specialist isn't possible yet. "
                                "Pick a turn of the model that asked it.")
            brick = e.get("brick") or first_model
            if thread_of(e) != current:
                _entry(histories.setdefault(thread_of(e), []), message)
            return {"brick": brick, "histories": histories, "called": called, "asked": asked, "prefix": prefix,
                    "exchange": exchange, "turn0": turn0, "fails": fails}
        prefix.append(e)
        if isinstance(e.get("turn"), int):
            last_turn = max(last_turn, e["turn"])
        if e.get("purpose"):                  # a Router's (or a Check's) own model call: not part of any conversation
            continue
        if kind == "user_said":               # the person's next message: it goes to the first model, from the start
            message, exchange, turn0, current = e.get("message", ""), int(e.get("index", 0)), last_turn, None
            fails = {}
        elif kind == "checked":
            fails[e.get("brick") or ""] = int(e.get("fails", 0))
            if e.get("feedback"):               # a Check sent the answer back, with its reason
                message, current = e["feedback"], None
        elif kind == "sent":
            t = thread_of(e)
            if t != current:                  # the run has reached a model: a new visit, or a specialist's fresh start
                if e.get("asked") is not None and t not in histories:
                    histories[t] = [{"role": "user", "content": e["asked"]}]
                    sid = e.get("brick") or ""
                    asked[sid] = max(asked.get(sid, 0), int(t.rsplit("#", 1)[-1]) if "#" in t else 1)
                else:
                    _entry(histories.setdefault(t, []), message)
                current = t
        elif kind == "model_call_finished":
            t = thread_of(e) if e.get("thread") else (current or first_model)
            hist = histories.setdefault(t, [])
            calls = e.get("tool_calls") or []
            hist.append({"role": "assistant", "content": e.get("text", ""),
                         **({"tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["arguments"]} for c in calls]}
                            if calls else {})})
            if not calls and not e.get("parent"):
                message = e.get("text", "")
        elif kind == "tool_called":
            t = e.get("thread") or current or first_model
            histories.setdefault(t, []).append(
                {"role": "tool", "tool_call_id": e["id"], "name": e["name"], "content": e["result"]})
            current = t                        # after a specialist answers, the asking model goes on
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
