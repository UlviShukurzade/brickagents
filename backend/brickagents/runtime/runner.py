"""The loop: run an agent design, one step at a time, and write down every step as an event.

It follows compile_plan(): from the Task to a Model; the Model reads everything it is
sent and either asks for tools (they run, their results go back to it, and it goes
again) or answers; the answer goes on to the next brick (Stop, a Router, a Human check
or another Model, which gets the answer as its task). It copies LangGraph's semantics
for this small set: one brick per step, a history that only grows, a visible turn limit.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Callable

from ..graph import compile_plan
from ..providers import Provider, ProviderError, for_model
from . import context
from .checks import check
from .rules import (check_rule, judge_instructions, looks_like_text_tool_call, route_for, route_from_reply,  # noqa: F401
                    route_instructions, spec_of, specialist_spec, verdict_from_reply)
from .knowledge import passages, search
from .tools import check_args, run_tool

Emit = Callable[..., dict]
AskHuman = Callable[[str, str], bool]        # (brick id, what to show) -> approved?
PartialFn = Callable[[str, int, str, str], None]   # (brick, turn, new text, new thinking)


class Stopped(Exception):
    pass


class TurnLimit(Exception):
    pass


class Runner:
    def __init__(self, graph: dict, *, emit: Emit, task: str | None = None, draw: int = 1, dry_run: bool = True,
                 ask_human: AskHuman | None = None, stopped: Callable[[], bool] = lambda: False,
                 partial: PartialFn | None = None, provider_for: Callable[[dict], Provider] = for_model,
                 wrap: Callable[[Provider], Provider] = lambda p: p, expect: dict | None = None,
                 resume: dict | None = None, now: str | None = None):
        self.plan = compile_plan(graph)
        self.graph = graph
        self.nodes = self.plan["nodes"]
        self.emit, self.draw, self.dry_run = emit, draw, dry_run
        self.ask_human = ask_human or (lambda brick, show: True)
        self.stopped, self.partial = stopped, partial
        self.provider_for, self.wrap, self.expect = provider_for, wrap, expect
        self.resume = resume            # run again from a turn: see runtime/fork.py
        start = next(n for n in self.nodes.values() if n["type"] in ("Task", "Conversation"))
        self.conversation = start["type"] == "Conversation"
        if self.conversation:
            # a person's messages, one per line: each runs the flow from the start, the models remember the rest
            lines = task.splitlines() if task is not None else str(start["params"].get("messages", "")).splitlines()
            self.messages = [m.strip() for m in lines if m.strip()]
            self.task = "\n".join(self.messages)
        else:
            self.task = task if task is not None else str(start["params"].get("task", ""))
            self.messages = [self.task]
        stops = [n["params"].get("max_turns", 8) for n in self.nodes.values() if n["type"] == "Stop"]
        self.max_turns = int(min(stops) if stops else 8)
        self.histories: dict[str, list[dict]] = {}
        self.providers: dict[str, Provider] = {}
        self.turn = 0
        self.turn0 = 0                  # the turn count when the current message arrived: the limit is per message
        self.totals = {"prompt_tokens": 0, "completion_tokens": 0, "model_ms": 0, "tool_calls": 0,
                       "invalid_tool_calls": 0, "text_tool_calls": 0, "dry": 0}
        self.called: list[str] = []
        self.asked: dict[str, int] = {}          # how many times each specialist has been asked
        self.fails: dict[str, int] = {}          # how many times each Check has failed, for the current message
        self.started = dt.datetime.now(dt.timezone.utc)
        self.now = now or self.started.strftime("%A, %H:%M")      # what the clock tool says

    # ------------------------------------------------------------ helpers
    def provider(self, mid: str) -> Provider:
        if mid not in self.providers:
            self.providers[mid] = self.wrap(self.provider_for(self.nodes[mid]["params"]))
        return self.providers[mid]

    def tools_of(self, mid: str) -> dict[str, tuple[str, dict]]:
        """A Model's tools by name: (brick id, how the model is told about it). Specialists are tools too."""
        return {self.nodes[t]["params"].get("name"): (t, spec_of(self.nodes[t])) for t in self.nodes[mid]["tools"]}

    def check(self):
        if self.stopped():
            raise Stopped()

    # ------------------------------------------------------------ the run
    def run(self) -> dict:
        t0 = time.monotonic()
        first = self.plan["start"]
        fp = self.nodes[first]["params"] if self.nodes[first]["type"] == "Model" else {}
        forked = {"forked_from": self.resume.get("source"), "from_turn": self.resume["turn"] + 1,
                  "edits": self.resume.get("edits", [])} if self.resume else {}
        self.emit("run_started", task="design", title="", instructions=fp.get("instructions", ""), task_text=self.task,
                  tools=list(self.tools_of(first)) if fp else [], provider=fp.get("provider", ""), model=fp.get("model", ""),
                  draw=self.draw, seed=self.draw, temperature=fp.get("temperature"), context=int(fp.get("context", 8192)),
                  max_turns=self.max_turns, dry_run=self.dry_run, recorded_at=self.started.isoformat(timespec="seconds"),
                  bricks={i: {"type": n["type"], "name": n["params"].get("name") or n["params"].get("model")}
                          for i, n in self.nodes.items()}, **forked)
        answer, stop, stop_brick = None, "answered", None
        start_at = 0
        if self.resume:
            # the turns before: as they happened (with the change), no model and no tool called
            for e in self.resume["prefix"]:
                self.emit(e["type"], **{k: v for k, v in e.items() if k not in ("seq", "t", "type")}, replayed=True)
            self.histories = {k: [dict(m) for m in v] for k, v in self.resume["histories"].items()}
            self.called = list(self.resume["called"])
            self.asked = dict(self.resume.get("asked", {}))
            self.fails = dict(self.resume.get("fails", {}))
            self.turn = self.resume["turn"]
            start_at = self.resume.get("exchange", 0)
            if start_at >= len(self.messages):
                raise ValueError(f"That turn answered message {start_at + 1}, but there are only {len(self.messages)} now.")
            if self.resume["brick"] not in self.nodes or self.nodes[self.resume["brick"]]["type"] != "Model":
                raise ValueError("The model that took that turn isn't in this design any more.")
        try:
            for index in range(start_at, len(self.messages)):
                if self.resume and index == start_at:          # going on from the turn it was run again from
                    current, message = self.resume["brick"], None
                    self.turn0 = self.resume.get("turn0", 0)
                else:
                    current, message = first, self.messages[index]
                    self.turn0 = self.turn
                    self.fails = {}
                    if self.conversation:
                        self.emit("user_said", message=message, index=index, of=len(self.messages))
                stop_brick = None
                while current:
                    self.check()
                    node = self.nodes[current]
                    kind = node["type"]
                    if kind == "Model":
                        answer = self.model_loop(current, message)
                        message, current = answer, node["answer"]
                    elif kind == "Router":
                        by_model = node["params"].get("decides") == "a model"
                        reply = self.ask_model(current, message, "route") if by_model else None
                        route = route_from_reply(node["params"], reply) if by_model else route_for(node["params"], message)
                        target = node["routes"][route]
                        self.emit("routed", brick=current, route=route, target=target, message=message,
                                  **({"by": "model", "reply": reply} if by_model else {}))
                        current = target
                    elif kind == "Check":
                        by_model = node["params"].get("checks") == "a model"
                        ok, reason = (verdict_from_reply(self.ask_model(current, message, "check"))
                                      if by_model else check_rule(node["params"], message))
                        fails = self.fails[current] = self.fails.get(current, 0) + (not ok)
                        tries = int(node["params"].get("tries", 2))
                        seen = {"brick": current, "passed": ok, "reason": reason, "by": "model" if by_model else "rule",
                                "fails": fails, "tries": tries, "message": message}
                        if ok:
                            self.emit("checked", **seen)
                            current = node["pass"]
                        elif node["retry"] is None or fails >= tries:
                            self.emit("checked", **seen)
                            stop, current = "check_failed", None
                        else:                  # the reason goes back, and the model tries again
                            message = f"Your answer wasn't accepted: {reason.rstrip('.')}. Try again."
                            self.emit("checked", **seen, feedback=message)
                            current = node["retry"]
                    elif kind == "HumanCheck":
                        self.emit("waiting", brick=current, show=message)
                        ok = self.ask_human(current, message)
                        self.check()
                        self.emit("human", brick=current, approved=ok)
                        current = node["approve"] if ok else node["reject"]
                        if current is None:
                            stop = "rejected"
                    elif kind == "Stop":
                        stop_brick = current
                        break
                    else:
                        current = node.get("next")
                if stop != "answered":
                    break
        except Stopped:
            stop = "stopped"
        except TurnLimit:
            stop = "turn_limit"
        except ProviderError as e:
            self.emit("error", message=str(e), turn=self.turn)
            stop = "error"
        final = answer if stop == "answered" else None
        verdict = check(self.expect, final, self.called, self.turn) if self.expect else {"passed": None, "reasons": []}
        if self.expect and stop in ("turn_limit", "rejected", "check_failed"):
            verdict = {"passed": False, "reasons": [{"turn_limit": "it hit the turn limit", "rejected": "a person said no",
                                                     "check_failed": "its answer never passed the Check"}[stop]]}
        elif stop in ("error", "stopped"):
            verdict = {"passed": None, "reasons": []}    # a run that broke or was stopped isn't right or wrong
        return self.emit("run_finished", stop_reason=stop, answer=final, passed=verdict["passed"],
                         reasons=verdict["reasons"], turns=self.turn, called=self.called, totals=self.totals,
                         seconds=round(time.monotonic() - t0, 2), brick=stop_brick)

    def ask_model(self, rid: str, message: str, purpose: str) -> str:
        """A Router or a Check that a model decides: one model call, with its own instructions and the message.
        It is a turn like any other (it counts toward the limit, and it is shown), marked with its purpose
        ("route" or "check") so it is never taken for the agent's own answer."""
        p = self.nodes[rid]["params"]
        instructions = route_instructions(p) if purpose == "route" else judge_instructions(p)
        self.check()
        if self.turn - self.turn0 >= self.max_turns:
            raise TurnLimit()
        self.turn += 1
        turn = self.turn
        limit = int(p.get("context", 8192))
        messages, parts, cut = context.build(instructions, [], [{"role": "user", "content": message or ""}],
                                             None, limit=limit, opening="Message" if purpose == "route" else "The answer")
        where = {"brick": rid, "thread": rid, "parent": None, "purpose": purpose}
        self.emit("step_started", node="model", turn=turn, **where)
        self.emit("sent", turn=turn, parts=parts, cut=cut, limit=limit, est_tokens=sum(x["tokens"] for x in parts), **where)
        on_delta = (lambda t, th: self.partial(rid, turn, t, th)) if self.partial else None
        r = self.provider(rid).chat(messages, [], temperature=p.get("temperature"), seed=self.draw, context=limit,
                                    on_delta=on_delta)
        self.emit("model_call_finished", turn=turn, text=r.text, thinking=r.thinking, tool_calls=[],
                  tool_call_as_text=False, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                  latency_ms=r.latency_ms, finish_reason=r.finish_reason, cached=r.cached, **where)
        self.totals["prompt_tokens"] += r.prompt_tokens or 0
        self.totals["completion_tokens"] += r.completion_tokens or 0
        self.totals["model_ms"] += r.latency_ms
        return r.text

    def model_loop(self, mid: str, message: str | None, *, thread: str | None = None, parent: str | None = None,
                   asked: str | None = None) -> str:
        """One Model's turns until it answers. Raises TurnLimit if the run's turn limit comes first.

        thread: whose history this is (a specialist starts a fresh one each time it is asked);
        parent: the tool call that asked a specialist; asked: what it was asked."""
        thread = thread or mid
        p = self.nodes[mid]["params"]
        hist = self.histories.setdefault(thread, [])
        if message is not None and (not hist or (hist[-1].get("role") == "assistant" and hist[-1].get("content") != message)):
            hist.append({"role": "user", "content": message})
        tools = self.tools_of(mid)
        specs = [s for _, s in tools.values()]
        memory = self.nodes[self.nodes[mid]["memory"]]["params"] if self.nodes[mid]["memory"] else None
        docs = self.nodes[self.nodes[mid]["knowledge"]]["params"] if self.nodes[mid].get("knowledge") else None
        pool = passages(docs.get("documents", "")) if docs else []
        provider = self.provider(mid)
        where = {"brick": mid, "thread": thread, "parent": parent}
        first = True
        while True:
            self.check()
            if self.turn - self.turn0 >= self.max_turns:
                raise TurnLimit()
            self.turn += 1
            turn = self.turn
            # with Documents: search them for the latest message, and paste the best passages in
            found = search(pool, context.query_of(hist), int(docs.get("top", 2))) if docs else None
            messages, parts, cut = context.build(str(p.get("instructions", "")), specs, hist, memory,
                                                 limit=int(p.get("context", 8192)),
                                                 opening="Request" if self.nodes[mid]["type"] == "Specialist" else "Task",
                                                 found=[t for _, t in found] if found is not None else None)
            self.emit("step_started", node="model", turn=turn, **where)
            self.emit("sent", turn=turn, parts=parts, cut=cut, limit=int(p.get("context", 8192)),
                      est_tokens=sum(x["tokens"] for x in parts), **where, **({"asked": asked} if first and asked is not None else {}),
                      **({"found": [i for i, _ in found]} if found is not None else {}))
            first = False
            on_delta = (lambda t, th: self.partial(mid, turn, t, th)) if self.partial else None
            r = provider.chat(messages, specs, temperature=p.get("temperature"), seed=self.draw,
                              context=int(p.get("context", 8192)), on_delta=on_delta)
            calls = [{"id": f"call_{turn}_{i}", "name": c["name"], "arguments": c["arguments"]}
                     for i, c in enumerate(r.tool_calls)]
            as_text = not calls and looks_like_text_tool_call(r.text, list(tools))
            self.emit("model_call_finished", turn=turn, text=r.text, thinking=r.thinking, tool_calls=calls,
                      tool_call_as_text=as_text, prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                      latency_ms=r.latency_ms, finish_reason=r.finish_reason, cached=r.cached, **where)
            self.totals["prompt_tokens"] += r.prompt_tokens or 0
            self.totals["completion_tokens"] += r.completion_tokens or 0
            self.totals["model_ms"] += r.latency_ms
            hist.append({"role": "assistant", "content": r.text, **({"tool_calls": calls} if calls else {})})
            if not calls:
                self.totals["text_tool_calls"] += int(as_text)
                return r.text
            for c in calls:
                self.check()
                self.totals["tool_calls"] += 1
                tid, spec = tools.get(c["name"], (None, None))
                self.emit("step_started", node="tool", brick=tid, turn=turn, tool=c["name"], thread=thread, parent=parent)
                args, err = (None, f"there is no tool called '{c['name']}'") if spec is None \
                    else check_args(spec, c["arguments"])
                dry = False
                if err:
                    result, valid = f"Error: {err}", False
                    self.totals["invalid_tool_calls"] += 1
                elif self.nodes[tid]["type"] == "Specialist":
                    # a specialist: its own loop, from a fresh start, knowing only what it was asked
                    self.asked[tid] = self.asked.get(tid, 0) + 1
                    request = args.get("request", "")
                    result = self.model_loop(tid, request, thread=f"{tid}#{self.asked[tid]}", parent=c["id"],
                                             asked=request)
                    valid = True
                    self.called.append(c["name"])
                else:
                    result, dry = run_tool(self.nodes[tid]["params"], args, dry_run=self.dry_run, now=self.now)
                    valid = True
                    self.called.append(c["name"])
                    self.totals["dry"] += int(dry)
                self.emit("tool_called", brick=tid, turn=turn, id=c["id"], name=c["name"],
                          arguments=args if valid else c["arguments"], result=result, valid=valid, dry=dry,
                          thread=thread, parent=parent)
                hist.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": result})


def run_to_list(graph: dict, **kw) -> list[dict]:
    """Run a design and return its events (for tests and scripts)."""
    events: list[dict] = []
    t0 = time.monotonic()

    def emit(kind, **fields):
        e = {"seq": len(events), "t": round(time.monotonic() - t0, 3), "type": kind, **fields}
        events.append(json.loads(json.dumps(e, default=str)))
        return e

    Runner(graph, emit=emit, **kw).run()
    return events


def found_for(nodes: dict, mid: str, history: list[dict]) -> list[str] | None:
    """The passages a model's Documents would paste in for this history (None: it has no documents)."""
    node = nodes[mid]
    if not node.get("knowledge"):
        return None
    docs = nodes[node["knowledge"]]["params"]
    return [t for _, t in search(passages(docs.get("documents", "")), context.query_of(history), int(docs.get("top", 2)))]


def move_of(calls: list[dict], text: str, tool_names: list[str]) -> str:
    """The model's choice on a turn, as the tree names it."""
    if calls:
        return " + ".join(c["name"] for c in calls)
    return "wrote the call as text" if looks_like_text_tool_call(text, tool_names) else "answer"


def next_move(graph: dict, state: dict, *, draw: int, provider_for: Callable[[dict], Provider] = for_model,
              wrap: Callable[[Provider], Provider] = lambda p: p) -> dict:
    """One model call at the turn `state` stops before, and nothing else: no tool runs, no loop.

    Asks exactly what the runner would ask (same messages, tools and settings), so ten of these
    with ten draws show how the model chooses on that turn, and nothing after it adds noise."""
    plan = compile_plan(graph)
    nodes = plan["nodes"]
    mid = state["brick"]
    if mid not in nodes or nodes[mid]["type"] != "Model":
        raise ValueError("The model that took that turn isn't in this design any more.")
    p = nodes[mid]["params"]
    specs = [spec_of(nodes[t]) for t in nodes[mid]["tools"]]
    memory = nodes[nodes[mid]["memory"]]["params"] if nodes[mid]["memory"] else None
    limit = int(p.get("context", 8192))
    messages, _, _ = context.build(str(p.get("instructions", "")), specs, state["histories"].get(mid, []), memory,
                                   found=found_for(nodes, mid, state["histories"].get(mid, [])),
                                   limit=limit)
    r = wrap(provider_for(p)).chat(messages, specs, temperature=p.get("temperature"), seed=draw, context=limit)
    return {"draw": draw, "move": move_of(r.tool_calls, r.text, [s["name"] for s in specs]), "text": r.text,
            "thinking": r.thinking, "calls": r.tool_calls, "cached": r.cached}


def ask_why(graph: dict, state: dict, *, provider_for: Callable[[dict], Provider] = for_model) -> str:
    """What the model says it will do on that turn, and why: a claim, not the cause."""
    plan = compile_plan(graph)
    nodes = plan["nodes"]
    mid = state["brick"]
    p = nodes[mid]["params"]
    specs = [spec_of(nodes[t]) for t in nodes[mid]["tools"]]
    memory = nodes[nodes[mid]["memory"]]["params"] if nodes[mid]["memory"] else None
    messages, _, _ = context.build(str(p.get("instructions", "")), specs, state["histories"].get(mid, []), memory,
                                   found=found_for(nodes, mid, state["histories"].get(mid, [])),
                                   limit=int(p.get("context", 8192)))
    question = ("Before you do anything: in one or two sentences, what will you do next, and why? "
                + (f"Your tools are: {context.tool_summary(specs)}" if specs else "You have no tools."))
    r = provider_for(p).chat(messages + [{"role": "user", "content": question}], [], temperature=0, seed=1,
                             context=int(p.get("context", 8192)))
    return (r.text or r.thinking).strip()
