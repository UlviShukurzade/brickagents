"""Helpers for checking an export against the app: a fake model that decides from what it's sent,
a wrapper that writes down each request's fingerprint, loading an exported agent.py, and comparing runs."""

from __future__ import annotations

import hashlib
import importlib
import json
import random
import sys
from dataclasses import asdict

from brickagents.providers import Provider, ProviderError, Reply
from brickagents.runtime.keys import request_key

SAYS = ["refund please", "I have a question?", "22.49", "museum", "Go to the beach.", "No idea.", "REFUND NOW",
        "Money back?", '<tool_call>{"name": "lookup"}</tool_call>', "Rain all day, so the museum.", ""]
VALUES = ["Dune", "Lisbon", "Saturday", "2*12.99", "Le Guin", "Porto", "ana@example.com", "hello"]


class Dice(Provider):
    """A fake model that decides from a fingerprint of everything it is sent: the same request always gets the
    same reply, and different requests get different ones. It asks for tools (sometimes with wrong inputs, or a
    tool it doesn't have), asks two at once, answers, writes a call out as text, and now and then breaks."""

    name, model, base = "dice", "dice", ""

    def __init__(self, breaks: bool = True):
        self.breaks = breaks
        self.extra = {}

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None) -> Reply:
        h = hashlib.sha256(json.dumps([messages, tools, seed], sort_keys=True).encode()).hexdigest()
        rnd = random.Random(h)
        if self.breaks and rnd.random() < 0.03:
            raise ProviderError("The model server said no (HTTP 500): it broke on purpose.")
        if tools and rnd.random() < 0.62:
            calls = []
            for _ in range(1 if rnd.random() < 0.8 else 2):
                t = rnd.choice(tools)
                props = list(t["parameters"].get("properties", {}))
                args = {k: rnd.choice(VALUES) for k in props}
                roll = rnd.random()
                if roll < 0.08 and args:
                    args.pop(next(iter(args)))                      # a missing input
                elif roll < 0.12:
                    args["colour"] = "blue"                         # an input it doesn't take
                name = t["name"] if rnd.random() > 0.05 else "no_such_tool"
                calls.append({"name": name, "arguments": args if rnd.random() > 0.3 else json.dumps(args)})
            return Reply(tool_calls=calls, prompt_tokens=rnd.randint(50, 900), completion_tokens=rnd.randint(5, 60))
        text = rnd.choice(SAYS)
        if tools and rnd.random() < 0.08:
            text = json.dumps({"name": rnd.choice(tools)["name"], "arguments": {}})     # the call, written as text
        return Reply(text=text, prompt_tokens=rnd.randint(50, 900), completion_tokens=rnd.randint(5, 60),
                     finish_reason="stop")


class KeyLog(Provider):
    """Wraps a model and writes down each request's fingerprint and its reply (or its error)."""

    def __init__(self, inner: Provider, draw: int, log: dict):
        self.inner, self.draw, self.log = inner, draw, log
        self.name, self.model, self.base, self.extra = inner.name, inner.model, inner.base, inner.extra
        log.setdefault("keys", [])
        log.setdefault("replies", {})

    def describe(self) -> dict:
        return self.inner.describe()

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None) -> Reply:
        key = request_key(self.describe(), messages, tools, temperature=temperature, seed=seed, context=context,
                          draw=self.draw)
        self.log["keys"].append(key)
        try:
            reply = self.inner.chat(messages, tools, temperature=temperature, seed=seed, context=context)
        except ProviderError as e:
            self.log["replies"][key] = {"error": str(e)}
            raise
        self.log["replies"][key] = {k: v for k, v in asdict(reply).items() if k != "cached"}
        return reply


def export_replay(who: dict, replies: dict, draw: int):
    """The exported agent's own Replay (its copied brick_agents/state.py), so its own error type is raised."""
    return importlib.import_module("brick_agents.state").Replay(who, replies, draw)


def load_export(files: dict[str, str], where) -> object:
    """Write an export's files into a folder and import its agent.py, fresh."""
    for path, text in files.items():
        f = where / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    for name in [m for m in sys.modules if m == "agent" or m == "brick_agents" or m.startswith("brick_agents.")]:
        del sys.modules[name]
    sys.path.insert(0, str(where))
    try:
        return importlib.import_module("agent")
    finally:
        sys.path.remove(str(where))


from brickagents.export.state import comparable as steps  # noqa: E402,F401 - the same rule the downloads use


# ---------------------------------------------------------------- random designs
TASKS = ["Price of two copies of Dune?", "Should I go to the beach in Lisbon on Saturday?", "Refund my order, please.",
         "What time is it?", "Tell Ana the plan.", "I have a question about Le Guin?"]
BUILTIN_TOOLS = {
    "search_shelf": {"description": "Search the shelves by title or author.", "inputs": "query: A title or an author."},
    "calculator": {"description": "Calculate an expression.", "inputs": "expression: The expression."},
    "get_weather": {"description": "The forecast for a city on a day.", "inputs": "city: The city.\nday: The day."},
    "clock": {"description": "The day and time now.", "inputs": ""},
    "send_message": {"description": "Send a message to someone.", "inputs": "to: Who.\ntext: What."},
}


def random_design(seed: int) -> dict:
    """A random valid design: one to three Models in a chain, maybe a Router (sometimes looping back) or a Human
    check, Memory that keeps everything, the last few messages, or what fits a small context, tools, fixed answers,
    and specialists (sometimes with specialists of their own)."""
    from brickagents.bricks import defaults

    rnd = random.Random(seed)
    nodes, edges = [], []
    count = {"n": 0}

    def node(kind, **params):
        count["n"] += 1
        nid = f"{kind.lower()}{count['n']}"
        nodes.append({"id": nid, "type": kind, "params": {**defaults(kind), **params}, "position": {"x": 0, "y": 0}})
        return nid

    def edge(s, sh, t, th):
        edges.append({"id": f"e{len(edges)}", "source": s, "sourceHandle": sh, "target": t, "targetHandle": th})

    names = iter(f"t{i}" for i in range(100))

    def give_tools(owner, depth):
        for _ in range(rnd.randint(0 if depth else 1, 3)):
            roll = rnd.random()
            if roll < (0.45 if depth == 0 else 0.35):
                b = rnd.choice(list(BUILTIN_TOOLS))
                t = node("Tool", name=f"{b}_{next(names)}", source="built-in", builtin=b, **BUILTIN_TOOLS[b])
            elif roll < (0.6 if depth == 0 else 0.45):
                t = node("Tool", name=f"fixed_{next(names)}", source="fixed answer", inputs="q: anything",
                         description="Always says the same.", reply=rnd.choice(["It is 22.49.", "Closed on Sundays.", "Yes."]))
            elif depth < 2:
                t = node("Specialist", name=f"expert_{next(names)}", description="Knows things. Ask it anything.",
                         instructions=rnd.choice(["You check facts.", "You are a weather expert.", "Answer briefly."]),
                         temperature=rnd.choice([0, 0.7]))
                give_tools(t, depth + 1)
            else:
                continue
            edge(owner, "tools", t, "in" if nodes[-1]["type"] == "Tool" or t.startswith("tool") else "asked")

    def model():
        m = node("Model", instructions=rnd.choice(["Use the tools, then answer.", "", "Be brief. Never guess."]),
                 temperature=rnd.choice([0, 0.7, 1.0]), context=rnd.choice([1300, 1600, 2400, 8192]))
        give_tools(m, 0)
        keep = rnd.choice([None, "everything", "last messages", "what fits", "what fits"])
        if keep == "what fits":
            nodes[[n["id"] for n in nodes].index(m)]["params"]["context"] = rnd.choice([1150, 1200, 1300])
        if keep:
            mem = node("Memory", keep=keep, last=rnd.randint(1, 4))
            edge(mem, "out", m, "memory")
        return m

    task = node("Task", task=rnd.choice(TASKS))
    stop = node("Stop", max_turns=rnd.choice([2, 3, 4, 6, 9]))
    m1 = model()
    edge(task, "next", m1, "in")
    shape = rnd.choice(["one", "chain", "router", "loop", "human", "human-reject"])
    if shape == "one":
        edge(m1, "answer", stop, "in")
    elif shape == "chain":
        m2 = model()
        edge(m1, "answer", m2, "in")
        edge(m2, "answer", stop, "in")
    elif shape in ("router", "loop"):
        r = node("Router", routes="refund: refund, money\nquestion: ?")
        edge(m1, "answer", r, "in")
        m2 = model()
        edge(r, "route:refund", m2, "in")
        edge(m2, "answer", stop, "in")
        edge(r, "route:question", m1 if shape == "loop" else stop, "in")
        edge(r, "otherwise", stop, "in")
    else:
        h = node("HumanCheck")
        edge(m1, "answer", h, "in")
        edge(h, "approve", stop, "in")
        if shape == "human-reject":
            m2 = model()
            edge(h, "reject", m2, "in")
            edge(m2, "answer", stop, "in")
    # fix the target handles of tools edges: Tools take "in", Specialists "asked"
    kind = {n["id"]: n["type"] for n in nodes}
    for e in edges:
        if e["sourceHandle"] == "tools":
            e["targetHandle"] = "asked" if kind[e["target"]] == "Specialist" else "in"
    return {"nodes": nodes, "edges": edges}
