"""Change one thing and see whether the model's choice changes: "Why this tool?".

Take one turn of a run. Ask the model again, ten times, exactly what it was asked (the
control), and ten times with one thing switched off: a sentence of its instructions, a
tool's description, a tool, or a message it was sent. Only that one turn is asked, so
nothing after it adds noise. Then count how often it made the same choice as in the run,
with and without, and say in plain words whether the difference is clear or could be chance.

The sweep does the same for every sentence of the instructions, five tries each, and ranks
them by how much switching each one off moved the choice.
"""

from __future__ import annotations

import copy
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from . import providers
from .jobs import slots_for
from .recorder import Cached
from .runtime.fork import ForkError, state_before
from .graph import compile_plan
from .runtime import context
from .runtime.rules import (check_rule, judge_instructions, route_for, route_from_reply, route_instructions,
                            spec_of, verdict_from_reply)
from .runtime.runner import ask_why, found_for, move_of, next_move
from .stats import verdict

_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SPLIT.split(text or "") if s.strip()]


def first_message(nodes: dict) -> str:
    """What a run starts with: the Task's words, or a Conversation's first message."""
    start = next(n for n in nodes.values() if n["type"] in ("Task", "Conversation"))
    if start["type"] == "Conversation":
        return next((m.strip() for m in str(start["params"].get("messages", "")).splitlines() if m.strip()), "")
    return str(start["params"].get("task", ""))


def walk_to_model(plan: dict, message: str, decide: Callable[[str, str, str], str] | None = None) -> dict:
    """From where a run starts to its first Model, the way the runner goes: past Routers, Checks and Human checks.

    A Router or a Check by a rule is decided by the words alone. One that a model decides needs that model:
    decide(brick, message, purpose) asks it, as the runner would. Without decide, the walk stops there.
    A Human check is taken as approved. Returns {brick: the Model reached or None, message: what it is sent,
    path: the steps on the way, waits: the brick a model decides (when there was no decide),
    ends: why the run ends before any Model, or None}."""
    nodes = plan["nodes"]
    current, path, fails = plan["start"], [], {}
    out = lambda **kw: {"brick": None, "message": message, "path": path, "waits": None, "ends": None, **kw}
    for _ in range(100):
        node = nodes[current]
        kind = node["type"]
        if kind == "Model":
            return out(brick=current)
        if kind == "Router":
            by_model = node["params"].get("decides") == "a model"
            if by_model and decide is None:
                return out(waits=current)
            route = (route_from_reply(node["params"], decide(current, message, "route")) if by_model
                     else route_for(node["params"], message))
            path.append({"brick": current, "type": kind, "by": "model" if by_model else "rule", "route": route})
            current = node["routes"][route]
        elif kind == "Check":
            by_model = node["params"].get("checks") == "a model"
            if by_model and decide is None:
                return out(waits=current)
            ok, reason = (verdict_from_reply(decide(current, message, "check")) if by_model
                          else check_rule(node["params"], message))
            fails[current] = fails.get(current, 0) + (not ok)
            path.append({"brick": current, "type": kind, "by": "model" if by_model else "rule", "passed": ok,
                         "reason": reason})
            if ok:
                current = node["pass"]
            elif node["retry"] is None or fails[current] >= int(node["params"].get("tries", 2)):
                return out(ends=f"The task doesn't pass the Check ({reason.rstrip('.')}), so the run ends "
                                "before any model is asked.")
            else:                      # as the runner does: the reason goes on to the brick that tries again
                message = f"Your answer wasn't accepted: {reason.rstrip('.')}. Try again."
                current = node["retry"]
        elif kind == "HumanCheck":
            path.append({"brick": current, "type": kind, "approved": True})
            current = node["approve"]
        elif kind == "Stop":
            last = path[-1] if path else {}
            how = (f"the Router sends it its “{last['route']}” way, straight to a Stop" if last.get("type") == "Router"
                   else "it goes straight to a Stop")
            return out(ends=f"With this task, {how}, so no model is asked.")
        else:
            current = node.get("next")
    raise ForkError("The run goes round in a loop before it reaches a Model.")


def model_turn(nodes: dict, mid: str, message: str) -> tuple[dict, dict]:
    """The state just before a Model's first turn, sent this message, and what it will be sent then."""
    hist = [{"role": "user", "content": message}]
    p = nodes[mid]["params"]
    specs = [spec_of(nodes[t]) for t in nodes[mid]["tools"]]
    memory = nodes[nodes[mid]["memory"]]["params"] if nodes[mid]["memory"] else None
    limit = int(p.get("context", 8192))
    _, parts, _ = context.build(str(p.get("instructions", "")), specs, hist, memory, limit=limit,
                                found=found_for(nodes, mid, hist))
    every = sum(x["tokens"] for x in parts if x["kind"] in ("instructions", "documents", "tools"))
    preview = {"brick": mid, "parts": parts, "est_tokens": sum(x["tokens"] for x in parts), "limit": limit,
               "every_turn": every, "tools": [s["name"] for s in specs], "provider": p.get("provider")}
    return {"brick": mid, "histories": {mid: hist}, "called": [], "asked": {}, "prefix": []}, preview


def first_turn(graph: dict) -> tuple[dict, dict]:
    """Before any run: the state just before the first model's first turn, and what it will be sent then.

    Returns (state, preview). preview: {brick, parts, est_tokens, limit, every_turn, tools, path, waits}. every_turn
    is what the model is sent again on every turn whatever happens (its instructions, documents and tool
    descriptions). path: the Routers, Checks and Human checks the run passes on the way (see walk_to_model).
    No model is called: when a Router or a Check that a model decides comes first, brick is None and waits
    names it (the first-move tries ask it)."""
    plan = compile_plan(graph)
    w = walk_to_model(plan, first_message(plan["nodes"]))
    if w["ends"]:
        raise ForkError(w["ends"])
    if w["waits"]:
        return {"brick": None}, {"brick": None, "parts": [], "est_tokens": 0, "limit": 0, "every_turn": 0, "tools": [],
                                 "path": w["path"], "waits": w["waits"]}
    state, preview = model_turn(plan["nodes"], w["brick"], w["message"])
    return state, {**preview, "path": w["path"], "waits": None}


def _decider(plan: dict, draw: int) -> Callable[[str, str, str], str]:
    """Asks a Router's or a Check's model exactly what the runner asks it on this draw (Runner.ask_model)."""
    def decide(rid: str, message: str, purpose: str) -> str:
        p = plan["nodes"][rid]["params"]
        instructions = route_instructions(p) if purpose == "route" else judge_instructions(p)
        limit = int(p.get("context", 8192))
        messages, _, _ = context.build(instructions, [], [{"role": "user", "content": message or ""}], None,
                                       limit=limit, opening="Message" if purpose == "route" else "The answer")
        return Cached(providers.for_model(p), draw, use_cache=True).chat(
            messages, [], temperature=p.get("temperature"), seed=draw, context=limit).text
    return decide


def choice_at(events: list[dict], turn: int) -> str:
    """What the model chose on that turn of the run."""
    start = next((e for e in events if e["type"] == "run_started"), {})
    fin = next((e for e in events if e["type"] == "model_call_finished" and e.get("turn") == turn
                and not e.get("replayed")), None) or \
        next((e for e in events if e["type"] == "model_call_finished" and e.get("turn") == turn), None)
    if fin is None:
        raise ForkError(f"This run has no turn {turn}.")
    return move_of(fin.get("tool_calls") or [], fin.get("text", ""), start.get("tools", []))


def apply_change(graph: dict, state: dict, change: dict) -> tuple[dict, dict, str]:
    """The design and history with one thing switched off, and that change in plain words."""
    g, st = copy.deepcopy(graph), copy.deepcopy(state)
    mid = st["brick"]
    model = next((n for n in g["nodes"] if n["id"] == mid), None)
    if model is None:
        raise ForkError("The model that took that turn isn't in this design any more.")
    kind = change.get("kind")
    tool_ids = {e["target"] for e in g["edges"] if e["source"] == mid and e.get("sourceHandle") == "tools"}
    tools = {n["params"].get("name"): n for n in g["nodes"] if n["id"] in tool_ids}       # tools and specialists
    if kind == "sentence":
        sents = sentences(model["params"].get("instructions", ""))
        i = int(change.get("index", -1))
        if not 0 <= i < len(sents):
            raise ForkError("That sentence isn't in the instructions.")
        gone = sents.pop(i)
        model["params"]["instructions"] = " ".join(sents)
        return g, st, f"without the sentence “{gone}”"
    if kind in ("tool_description", "tool"):
        name = change.get("tool")
        if name not in tools:
            raise ForkError(f"This model has no tool called {name}.")
        specialist = tools[name]["type"] == "Specialist"
        if kind == "tool_description":
            tools[name]["params"]["description"] = ""
            return g, st, f"with {name}'s description switched off"
        g["nodes"] = [n for n in g["nodes"] if n["id"] != tools[name]["id"]]
        g["edges"] = [e for e in g["edges"] if tools[name]["id"] not in (e["source"], e["target"])]
        return g, st, f"without the specialist {name}" if specialist else f"without the {name} tool"
    if kind == "message":
        hist = st["histories"].get(mid, [])
        i = int(change.get("index", -1))
        if not 0 <= i < len(hist):
            raise ForkError("That message isn't in what the model was sent.")
        hist[i]["content"] = str(change.get("text", ""))
        what = {"tool": "that tool result", "assistant": "its earlier reply", "user": "that message"}[hist[i]["role"]]
        return g, st, f"with {what} left out" if not change.get("text") else f"with {what} changed"
    raise ForkError("Unknown kind of change.")


class Experiment:
    def __init__(self, kind: str, total: int):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.total, self.done = kind, total, 0
        self.status, self.error = "running", None
        self.result: dict = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def state(self) -> dict:
        with self.lock:
            return {"id": self.id, "kind": self.kind, "status": self.status, "done": self.done, "total": self.total,
                    "error": self.error, "result": copy.deepcopy(self.result)}


class Experiments:
    def __init__(self):
        self.items: dict[str, Experiment] = {}

    def get(self, eid: str) -> Experiment | None:
        return self.items.get(eid)

    def _ask(self, exp: Experiment, graph: dict, state: dict | Callable[[int], dict], draws: list[int],
             on_move: Callable[[dict], None]):
        """Ask the turn once per draw, a few at a time (two on a model on this computer).

        state: the same for every draw, or worked out for each draw (when a model decides the way to the first
        Model). A state with no brick is a draw that never reached a model: its `ended` move is passed on."""
        slots = slots_for(graph)

        def one(draw: int):
            if exp.stop.is_set():
                return
            with slots:
                st = state(draw) if callable(state) else state
                m = (st["ended"] if st.get("brick") is None else
                     {**next_move(graph, st, draw=draw, wrap=lambda p: Cached(p, draw, use_cache=True)), "brick": st["brick"]})
                m["path"] = st.get("path", [])
            with exp.lock:
                exp.done += 1
                on_move(m)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, draws))

    def _run(self, exp: Experiment, work: Callable[[], None]):
        try:
            work()
            exp.status = "done"
        except Exception as e:  # noqa: BLE001 - say why the experiment broke instead of hanging
            exp.status, exp.error = "error", f"{type(e).__name__}: {e}"

    def start_why(self, graph: dict, events: list[dict], turn: int, change: dict, *, n: int = 10,
                  first_model: str, ask: bool = True) -> Experiment:
        state = state_before(events, turn, first_model)
        choice = choice_at(events, turn)
        g2, st2, words = apply_change(graph, state, change)
        exp = Experiment("why", 2 * n)
        exp.result = {"turn": turn, "choice": choice, "change": change, "change_words": words, "n": n,
                      "control": [], "changed": [], "verdict": None, "reason": None}
        draws = list(range(1, n + 1))

        def work():
            if ask:
                try:
                    exp.result["reason"] = ask_why(graph, state, provider_for=providers.for_model)
                except Exception:  # noqa: BLE001 - the reason is a nice-to-have
                    exp.result["reason"] = None
            self._ask(exp, graph, state, draws, lambda m: exp.result["control"].append(_slim(m)))
            self._ask(exp, g2, st2, draws, lambda m: exp.result["changed"].append(_slim(m)))
            c = sum(m["move"] == choice for m in exp.result["control"])
            d = sum(m["move"] == choice for m in exp.result["changed"])
            exp.result["control"].sort(key=lambda m: m["draw"])
            exp.result["changed"].sort(key=lambda m: m["draw"])
            exp.result["verdict"] = {**verdict(c, n, d, n), "control": c, "changed": d}

        self.items[exp.id] = exp
        threading.Thread(target=self._run, args=(exp, work), daemon=True).start()
        return exp

    def start_first(self, graph: dict, *, n: int = 5) -> Experiment:
        """Before any run: ask the first model's first turn n times (the same draws as a run's first n tries,
        so an unchanged design comes back from the recording), and count what it does first."""
        state, preview = first_turn(graph)
        exp = Experiment("first", n)
        # by_brick: the moves of each Model reached; picks: what a Router's or Check's model decided before it
        exp.result = {"preview": preview, "n": n, "moves": [], "counts": {}, "by_brick": {}, "picks": {},
                      "previews": {preview["brick"]: preview} if preview["brick"] else {}}
        draws = list(range(1, n + 1))
        waits = preview["waits"]
        if waits:
            plan = compile_plan(graph)
            first = first_message(plan["nodes"])

            def state(draw: int) -> dict:
                # each draw asks the deciding model first, as a run on that draw would, then the Model it leads to
                w = walk_to_model(plan, first, _decider(plan, draw))
                if w["brick"] is None:
                    return {"brick": None, "path": w["path"], "ended": {"draw": draw, "move": "ended", "text": w["ends"]}}
                st, pv = model_turn(plan["nodes"], w["brick"], w["message"])
                with exp.lock:
                    exp.result["previews"].setdefault(w["brick"], {**pv, "path": w["path"], "waits": None})
                return {**st, "path": w["path"]}

        def work():
            def seen(m):
                r = exp.result
                r["moves"].append(_slim(m))
                r["counts"][m["move"]] = r["counts"].get(m["move"], 0) + 1
                mine = r["by_brick"].setdefault(m.get("brick") or "", {})
                mine[m["move"]] = mine.get(m["move"], 0) + 1
                step = next((x for x in m.get("path", []) if x["brick"] == waits), None)
                if step:
                    pick = step.get("route") or ("passed" if step.get("passed") else "failed")
                    r["picks"][pick] = r["picks"].get(pick, 0) + 1
            self._ask(exp, graph, state if waits else {**state, "path": preview["path"]}, draws, seen)
            exp.result["moves"].sort(key=lambda m: m["draw"])

        self.items[exp.id] = exp
        while len(self.items) > 50:                    # keep the most recent; older ones were for older edits
            self.items.pop(next(iter(self.items)))
        threading.Thread(target=self._run, args=(exp, work), daemon=True).start()
        return exp

    def start_sweep(self, graph: dict, events: list[dict], turn: int, *, n: int = 5, first_model: str) -> Experiment:
        state = state_before(events, turn, first_model)
        choice = choice_at(events, turn)
        model = next(x for x in graph["nodes"] if x["id"] == state["brick"])
        sents = sentences(model["params"].get("instructions", ""))
        if not sents:
            raise ForkError("This model has no instructions to try without.")
        exp = Experiment("sweep", n * (len(sents) + 1))
        exp.result = {"turn": turn, "choice": choice, "n": n, "control": None, "rows": []}
        draws = list(range(1, n + 1))

        def work():
            control: list[dict] = []
            self._ask(exp, graph, state, draws, control.append)
            c = sum(m["move"] == choice for m in control)
            exp.result["control"] = c
            for i, s in enumerate(sents):
                if exp.stop.is_set():
                    break
                g2, st2, _ = apply_change(graph, state, {"kind": "sentence", "index": i})
                moves: list[dict] = []
                self._ask(exp, g2, st2, draws, moves.append)
                d = sum(m["move"] == choice for m in moves)
                exp.result["rows"].append({"index": i, "sentence": s, "changed": d, "control": c,
                                           "moves": sorted(m["move"] for m in moves), **verdict(c, n, d, n)})
            exp.result["rows"].sort(key=lambda r: (-(abs(r["control"] - r["changed"])), r["index"]))

        self.items[exp.id] = exp
        threading.Thread(target=self._run, args=(exp, work), daemon=True).start()
        return exp


def _slim(m: dict) -> dict:
    return {"draw": m["draw"], "move": m["move"], "text": (m.get("text") or "")[:400],
            "thinking": (m.get("thinking") or "")[:600], "cached": m.get("cached", False), "brick": m.get("brick")}


experiments = Experiments()
