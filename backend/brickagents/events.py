"""The event log: one format for live runs, recordings and tests.

A run is a list of events, one JSON object per line in a .jsonl file. Every
event has seq (its position), t (seconds since the run started) and type.
The editor's player reads only these events, so a recording and a live run
look the same to it. frontend/src/events.ts mirrors these models; keep them in step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Event(BaseModel):
    model_config = ConfigDict(extra="allow")    # newer fields don't break older readers
    seq: int
    t: float
    brick: str | None = None        # the brick this step belongs to (older recordings don't say)
    thread: str | None = None       # whose history it belongs to: a model's own, or one call of a specialist ("b#2")
    parent: str | None = None       # inside a specialist: the tool call that asked it


class RunStarted(_Event):
    type: Literal["run_started"]
    task: str = ""                  # the template or task id
    title: str = ""
    instructions: str = ""
    task_text: str = ""
    tools: list[str] = []
    provider: str = ""
    model: str = ""
    draw: int = 1
    seed: int | None = None
    temperature: float | None = None
    context: int = 8192
    max_turns: int = 8
    recorded_at: str = ""


class StepStarted(_Event):
    type: Literal["step_started"]
    node: str                       # "model" or "tool"
    turn: int
    tool: str | None = None


class Part(BaseModel):
    model_config = ConfigDict(extra="allow")
    kind: str                       # instructions | tools | task | user | history | tool_result
    label: str
    text: str
    tokens: int                     # a local estimate; the provider's own total is in model_call_finished


class Sent(_Event):
    type: Literal["sent"]
    turn: int
    parts: list[Part]
    cut: list[Part] = []            # history that Memory cut: the model doesn't see it
    asked: str | None = None        # a specialist's first turn: what it was asked
    limit: int
    est_tokens: int = 0


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    arguments: dict | str


class ModelCallFinished(_Event):
    type: Literal["model_call_finished"]
    turn: int
    text: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = []
    tool_call_as_text: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = 0
    finish_reason: str | None = None


class ToolCalled(_Event):
    type: Literal["tool_called"]
    turn: int
    id: str
    name: str
    arguments: dict | str
    result: str
    valid: bool = True
    dry: bool = False


class Routed(_Event):
    type: Literal["routed"]
    route: str
    target: str
    by: str | None = None           # "model": a model picked the way out
    reply: str | None = None        # what that model said
    message: str | None = None      # the message it routed


class UserSaid(_Event):
    type: Literal["user_said"]      # a Conversation's next message arrives
    message: str
    index: int = 0
    of: int = 1


class Checked(_Event):
    type: Literal["checked"]        # a Check looked at an answer
    passed: bool
    reason: str = ""
    by: str = "rule"
    fails: int = 0
    tries: int = 1
    feedback: str | None = None     # what was sent back to the model, when it failed and may try again
    message: str | None = None      # the answer it looked at


class Waiting(_Event):
    type: Literal["waiting"]
    show: str = ""                  # what the person is asked to approve


class Human(_Event):
    type: Literal["human"]
    approved: bool


class Error(_Event):
    type: Literal["error"]
    message: str
    turn: int | None = None


class RunFinished(_Event):
    type: Literal["run_finished"]
    stop_reason: str                # answered | turn_limit | error | stopped | rejected | check_failed
    answer: str | None = None
    passed: bool | None = None
    reasons: list[str] = []
    turns: int = 0
    seconds: float = 0


Event = Annotated[Union[RunStarted, StepStarted, Sent, ModelCallFinished, ToolCalled, Routed, UserSaid, Checked, Waiting,
                        Human, Error, RunFinished],
                  Field(discriminator="type")]
_events = TypeAdapter(list[Event])


def parse(lines: list[dict]) -> list[_Event]:
    """Check a run's events; raises pydantic.ValidationError if any is malformed."""
    events = _events.validate_python(lines)
    if not events or events[0].type != "run_started":
        raise ValueError("a run must begin with run_started")
    if [e.seq for e in events] != list(range(len(events))):
        raise ValueError("events must be numbered 0, 1, 2, … in order")
    return events


def load(path: Path) -> list[dict]:
    """A run file, as plain dicts, after checking it."""
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    parse(lines)
    return lines
