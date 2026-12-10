"""One run of an exported agent: what each model has been sent so far, the turn count, and every step.

The steps are written down as the same events the Brick Agents app records, so a run here can be
compared with a run in the app, step for step. Replay answers from recorded replies, found by the
fingerprint of each request: if this code ever sent something different from what the app sent,
there would be no recorded reply for it, and the run would stop and say so.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Callable

from ..providers import Provider, ProviderError, Reply, for_model
from ..runtime.checks import check
from ..runtime.keys import request_key


class TurnLimit(Exception):
    """The run reached the Stop brick's turn limit."""


class RunState:
    """Everything one run knows: each model's conversation so far, the turn count, and every step."""

    def __init__(self, bricks: dict, *, max_turns: int, draw: int = 1, dry_run: bool = True,
                 provider_for: Callable[[dict], Provider] = for_model, now: str | None = None,
                 on_step: Callable[[dict], None] | None = None):
        self.bricks, self.max_turns, self.draw, self.dry_run = bricks, max_turns, draw, dry_run
        self.provider_for, self.on_step = provider_for, on_step
        self.now = now or dt.datetime.now().strftime("%A, %H:%M")     # what the clock tool says
        self.histories: dict[str, list[dict]] = {}     # each conversation: a model's own, or one ask of a specialist
        self.providers: dict[str, Provider] = {}
        self.turn = 0
        self.turn0 = 0                                   # the turn count when the current message arrived
        self.totals = {"prompt_tokens": 0, "completion_tokens": 0, "model_ms": 0, "tool_calls": 0,
                       "invalid_tool_calls": 0, "text_tool_calls": 0, "dry": 0}
        self.called: list[str] = []
        self.asked: dict[str, int] = {}                # how many times each specialist has been asked
        self.fails: dict[str, int] = {}                # how many times each Check has failed, for the current message
        self.events: list[dict] = []
        self.stop_brick: str | None = None
        self.t0 = time.monotonic()

    def emit(self, kind: str, **fields) -> dict:
        """Write down one step (as JSON would have it, so it compares with the app's)."""
        e = json.loads(json.dumps({"seq": len(self.events), "t": round(time.monotonic() - self.t0, 3), "type": kind,
                                   **fields}, default=str))
        self.events.append(e)
        if self.on_step:
            self.on_step(e)
        return e

    def provider(self, mid: str) -> Provider:
        if mid not in self.providers:
            self.providers[mid] = self.provider_for(self.bricks[mid]["params"])
        return self.providers[mid]

    def finish(self, stop: str, answer: str | None, expect: dict | None = None) -> dict:
        """The last step: why the run stopped, its answer, and (with checks) whether it was right."""
        final = answer if stop == "answered" else None
        verdict = check(expect, final, self.called, self.turn) if expect else {"passed": None, "reasons": []}
        if expect and stop in ("turn_limit", "rejected", "check_failed"):
            verdict = {"passed": False, "reasons": [{"turn_limit": "it hit the turn limit", "rejected": "a person said no",
                                                     "check_failed": "its answer never passed the Check"}[stop]]}
        elif stop in ("error", "stopped"):
            verdict = {"passed": None, "reasons": []}
        return self.emit("run_finished", stop_reason=stop, answer=final, passed=verdict["passed"],
                         reasons=verdict["reasons"], turns=self.turn, called=self.called, totals=self.totals,
                         seconds=round(time.monotonic() - self.t0, 2), brick=self.stop_brick)

    @property
    def answer(self) -> str | None:
        end = next((e for e in reversed(self.events) if e["type"] == "run_finished"), None)
        return end and end["answer"]


class Replay(Provider):
    """A model that answers from recorded replies, found by the fingerprint of each request.

    who: the model as the app described it when the replies were recorded (provider, model, settings)."""

    def __init__(self, who: dict, replies: dict[str, dict], draw: int):
        self.who, self.replies, self.draw = who, replies, draw
        self.name, self.model = who.get("provider", "replay"), who.get("model", "")

    def describe(self) -> dict:
        return self.who

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None) -> Reply:
        key = request_key(self.who, messages, tools, temperature=temperature, seed=seed, context=context, draw=self.draw)
        if key not in self.replies:
            raise ProviderError("There's no recorded reply for this request, so this code sent something the "
                                "recorded run didn't. (Request fingerprint " + key[:12] + ".)")
        reply = self.replies[key]
        if "error" in reply:                        # the recorded run broke here: so does this one, the same way
            raise ProviderError(reply["error"])
        return Reply(**{**reply, "cached": True})


VOLATILE = {"seq", "t", "latency_ms", "seconds", "cached", "recorded_at"}


def comparable(events: list[dict]) -> list[dict]:
    """A run's steps without what may differ between two runs of the same thing: timings, whether a reply came
    from a recording, and the app's longer run header. Two runs that took the same steps compare equal."""
    out = []
    for e in events:
        e = {k: v for k, v in e.items() if k not in VOLATILE}
        if e["type"] == "run_started":
            e = {k: e.get(k) for k in ("type", "task_text", "draw", "max_turns")}
        if e["type"] == "run_finished":
            e["totals"] = {k: v for k, v in (e.get("totals") or {}).items() if k != "model_ms"}
        out.append(e)
    return out
