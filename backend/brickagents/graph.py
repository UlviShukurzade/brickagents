"""Check an agent design and say, in plain words, what is wrong with it.

A design is JSON:
    {"nodes": [{"id", "type", "params", "position"}],
     "edges": [{"id", "source", "sourceHandle", "target", "targetHandle"}]}
Handles are the port ids from bricks.py ("answer", "tools", "route:refund", …).

analyze() never raises: it returns an Analysis with one error or warning per brick,
like Brick's shape checks. compile_plan() turns a design without errors into the
small structure the runner follows (each brick: where the run goes next).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .bricks import KINDS, defaults, ports_of

NAME_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


@dataclass
class NodeReport:
    error: str | None = None
    warning: str | None = None


@dataclass
class Analysis:
    ok: bool = True
    issues: list[str] = field(default_factory=list)
    nodes: dict[str, NodeReport] = field(default_factory=dict)
    edges_bad: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


class CompileError(ValueError):
    def __init__(self, analysis: Analysis):
        first = analysis.issues[0] if analysis.issues else "The design has a problem."
        super().__init__(first)
        self.analysis = analysis


def _params(node: dict) -> dict:
    return {**defaults(node["type"]), **(node.get("params") or {})} if node.get("type") in KINDS else {}


class _Design:
    """The design with its wires sorted by port, so the checks read simply."""

    def __init__(self, graph: dict):
        self.nodes = {n["id"]: n for n in graph.get("nodes", []) if n.get("id")}
        self.params = {i: _params(n) for i, n in self.nodes.items()}
        self.bad_edges: list[tuple[str, str]] = []       # (edge id, why)
        self.out: dict[tuple[str, str], list[str]] = {}  # (node, port) -> target node ids
        self.into: dict[tuple[str, str], list[str]] = {} # (node, port) -> source node ids
        for e in graph.get("edges", []):
            s, t = self.nodes.get(e.get("source")), self.nodes.get(e.get("target"))
            eid = e.get("id") or f"{e.get('source')}->{e.get('target')}"
            if not s or not t:
                self.bad_edges.append((eid, "A wire points to a brick that no longer exists."))
                continue
            sp = {p.id: p for p in ports_of(s)}.get(e.get("sourceHandle") or "")
            tp = {p.id: p for p in ports_of(t)}.get(e.get("targetHandle") or "")
            if not sp or not tp or sp.dir != "out" or tp.dir != "in" or sp.kind != tp.kind:
                self.bad_edges.append((eid, f"A wire from {KINDS[s['type']].label} to {KINDS[t['type']].label} "
                                            "connects ports that don't fit together."))
                continue
            self.out.setdefault((s["id"], sp.id), []).append(t["id"])
            self.into.setdefault((t["id"], tp.id), []).append(s["id"])

    def of(self, kind: str) -> list[str]:
        return [i for i, n in self.nodes.items() if n.get("type") == kind]

    def flow_next(self, nid: str) -> list[str]:
        return [t for p in ports_of(self.nodes[nid]) if p.dir == "out" and p.kind == "flow"
                for t in self.out.get((nid, p.id), [])]

    def reach(self, starts: list[str], step) -> set[str]:
        seen, todo = set(), list(starts)
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo.extend(step(n))
        return seen


def analyze(graph: dict) -> Analysis:
    d = _Design(graph)
    a = Analysis(nodes={i: NodeReport() for i in d.nodes})

    def err(nid, msg):
        if not a.nodes[nid].error:
            a.nodes[nid].error = msg

    def warn(nid, msg):
        if not a.nodes[nid].warning:
            a.nodes[nid].warning = msg

    for nid, n in d.nodes.items():
        if n.get("type") not in KINDS:
            err(nid, f"Unknown brick “{n.get('type')}”.")
    for eid, why in d.bad_edges:
        a.edges_bad.append(eid)
        a.issues.append(why)

    tasks, stops, models = d.of("Task"), d.of("Stop"), d.of("Model")
    if not tasks:
        a.issues.append("Add a Task: it's where every run starts.")
    for extra in tasks[1:]:
        err(extra, "Use one Task. Every run starts from a single task.")
    if not models:
        a.issues.append("Add a Model: it's the part that reads and decides.")
    if not stops:
        a.issues.append("Add a Stop so the agent can finish.")

    reached = d.reach(tasks[:1], d.flow_next)
    finishes = d.reach(stops, lambda n: [s for (t, _), srcs in d.into.items() if t == n
                                         and _ in {p.id for p in ports_of(d.nodes[n]) if p.kind == "flow"}
                                         for s in srcs])

    for nid in tasks[:1]:
        if not str(d.params[nid].get("task", "")).strip():
            warn(nid, "Write the task: it's the first thing the model reads.")
        if not d.out.get((nid, "next")):
            err(nid, "Connect the Task to a Model, so the run has somewhere to start.")

    def same_names(nid):
        names = [d.params[t].get("name") for t in d.out.get((nid, "tools"), [])]
        dup = next((x for x in names if names.count(x) > 1), None)
        if dup:
            err(nid, f"Two of its tools are both called {dup}. The model couldn't tell them apart.")

    for nid in models:
        p = d.params[nid]
        if not str(p.get("model", "")).strip():
            err(nid, "Choose which model runs here.")
        if not d.out.get((nid, "answer")):
            err(nid, "Its answer goes nowhere. Connect it to Stop.")
        elif nid not in finishes:
            err(nid, "Nothing it says ever reaches a Stop, so the run could never end.")
        if tasks and nid not in reached:
            warn(nid, "Nothing leads here from the Task, so it never runs.")
        if len(d.into.get((nid, "memory"), [])) > 1:
            err(nid, "One Memory per model: it can only be sent one history.")
        same_names(nid)
        if not str(p.get("instructions", "")).strip():
            warn(nid, "No instructions: it only gets the task.")

    # a specialist starts when a model asks it, and answers that model
    asks = lambda nid: [t for t in d.out.get((nid, "tools"), []) if d.nodes[t].get("type") == "Specialist"]  # noqa: E731
    for nid in d.of("Specialist"):
        p = d.params[nid]
        if not NAME_OK.match(str(p.get("name", ""))):
            err(nid, "Give it a name to be asked by (letters, digits and _ only), like weather_expert.")
        if not str(p.get("model", "")).strip():
            err(nid, "Choose which model runs here.")
        if nid in d.reach(asks(nid), asks):
            err(nid, "These specialists ask each other in a circle, so a run could never end.")
        same_names(nid)
        if not d.into.get((nid, "asked")):
            warn(nid, "No model asks it, so it never runs. Connect a Model's tools port to it.")
        elif not str(p.get("description", "")).strip():
            warn(nid, "Nothing under “What it's good at”. The model that asks it only knows it from that.")
        elif not str(p.get("instructions", "")).strip():
            warn(nid, "No instructions: it only gets the request.")

    called = {t for (s, port), ts in d.out.items() if port == "tools" for t in ts}
    for nid in d.of("Tool"):
        p = d.params[nid]
        if not NAME_OK.match(str(p.get("name", ""))):
            err(nid, "Give it a name with letters, digits and _ only, like search_shelf.")
        if p.get("source") == "fixed answer" and not str(p.get("reply", "")).strip():
            err(nid, "Write the fixed answer it gives.")
        if nid not in called:
            warn(nid, "No model can ask for it. Connect a Model's tools port to it.")
        elif not str(p.get("description", "")).strip():
            warn(nid, "No description. The model only knows a tool from its description.")

    used_memory = {s for (t, port), srcs in d.into.items() if port == "memory" for s in srcs}
    for nid in d.of("Memory"):
        if nid not in used_memory:
            warn(nid, "Not connected to a Model, so it does nothing.")

    for nid in d.of("Router"):
        outs = [p for p in ports_of(d.nodes[nid]) if p.dir == "out"]
        if len(outs) < 2:
            err(nid, "Add a way out besides “otherwise”: one per line, like refund: refund.")
        for p in outs:
            if not d.out.get((nid, p.id)):
                err(nid, f"Way out “{p.label}” isn't connected.")
                break

    for nid in d.of("HumanCheck"):
        if not d.out.get((nid, "approve")):
            err(nid, "Connect “approve”, so the run can go on.")
        elif not d.out.get((nid, "reject")):
            warn(nid, "“reject” isn't connected, so rejecting ends the run.")

    for nid in stops:
        if tasks and nid not in reached:
            warn(nid, "Nothing reaches this Stop.")

    # a circle of bricks with no model in it would go round forever without anyone deciding to stop
    non_model = [n for n in d.nodes if d.nodes[n].get("type") not in ("Model",)]
    for nid in non_model:
        loop = d.reach([x for x in d.flow_next(nid) if d.nodes[x].get("type") != "Model"],
                       lambda n: [x for x in d.flow_next(n) if d.nodes[x].get("type") != "Model"])
        if nid in loop:
            err(nid, "These bricks go round in a circle without a model, so the run could never end.")

    errors = [r.error for r in a.nodes.values() if r.error]
    a.ok = not errors and not a.issues
    for nid, r in a.nodes.items():
        if r.error:
            kind = KINDS.get(d.nodes[nid].get("type"))
            a.issues.append(f"{kind.label if kind else 'Brick'}: {r.error}")
    return a


def compile_plan(graph: dict) -> dict:
    """Where the run goes from each brick. Raises CompileError if the design has errors."""
    a = analyze(graph)
    if not a.ok:
        raise CompileError(a)
    d = _Design(graph)
    plan = {"start": d.out[(d.of("Task")[0], "next")][0], "nodes": {}}
    for nid, n in d.nodes.items():
        entry = {"type": n["type"], "params": d.params[nid]}
        if n["type"] == "Task":
            entry["next"] = d.out[(nid, "next")][0]
        if n["type"] in ("Model", "Specialist"):
            entry["answer"] = (d.out.get((nid, "answer")) or [None])[0]
            entry["tools"] = d.out.get((nid, "tools"), [])
            entry["memory"] = (d.into.get((nid, "memory")) or [None])[0]
        if n["type"] == "Router":
            entry["routes"] = {p.label: d.out[(nid, p.id)][0] for p in ports_of(n) if p.dir == "out"}
        if n["type"] == "HumanCheck":
            entry["approve"] = d.out[(nid, "approve")][0]
            entry["reject"] = (d.out.get((nid, "reject")) or [None])[0]
        plan["nodes"][nid] = entry
    return plan
