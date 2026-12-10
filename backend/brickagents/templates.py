"""Starting designs, each with recorded runs so it plays before any model is installed.

Recordings live in recordings/<template>/<model>/run-NN.jsonl, in the event format
from events.py. They were made by scripts/record.py with the same task, instructions
and tools as the template (a test checks that they still match).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .bricks import defaults
from .events import load
from .runtime.checks import describe

RECORDINGS = Path(__file__).resolve().parent / "recordings"
DEFAULT_SET = "lmstudio-qwen-qwen3.5-4b-no-thinking"   # the default local model, picked in the M0 bake-off

# How recorded models are shown. Unknown ones show their folder name.
MODEL_NAMES = {
    "lmstudio-google-gemma-4-12b-qat": ("Gemma 4 12B", "on this Mac, through LM Studio"),
    "lmstudio-qwen-qwen3.5-4b-no-thinking": ("Qwen 3.5 4B", "on this Mac, through LM Studio"),
    "lmstudio-qwen-qwen3.5-4b": ("Qwen 3.5 4B, thinking first", "on this Mac, through LM Studio. Slower, and it writes to itself before acting"),
}

TOOLS = {
    "search_shelf": {
        "description": "Search the bookshop's shelves by title or author. Returns matching books with price and whether they are in stock.",
        "inputs": "query: A title, an author, or part of either.",
    },
    "calculator": {
        "description": "Calculate an arithmetic expression exactly, for example '84 * 0.75 * 1.21'.",
        "inputs": "expression: The expression to calculate.",
    },
    "get_weather": {
        "description": "Get the weather forecast for a city on a given day of the week.",
        "inputs": "city: The city.\nday: e.g. Saturday",
    },
}

TEMPLATES = [
    {
        "id": "bookshop", "name": "Look it up", "subtitle": "An agent is a loop",
        "description": "A bookshop helper that searches the shelves and adds up prices. Watch the model ask for a tool, "
                       "read the result, and decide again.",
        "instructions": "You are the helper at a small bookshop. Use the tools to look things up instead of guessing. "
                        "Keep answers short.",
        "task": "I want every Ursula K. Le Guin book you have in stock. How much do they cost together?",
        "tools": ["search_shelf", "calculator"],
        "expect": {"contains_any": ["22.49"], "must_call": ["search_shelf"]},
    },
    {
        "id": "weather", "name": "Only what it's sent", "subtitle": "It knows only what is in front of it",
        "description": "A day planner that checks the forecast before it advises. Click a turn to see everything the "
                       "model was sent, and nothing else.",
        "instructions": "You help people plan their day. Check the forecast before you advise. "
                        "Answer in one or two sentences.",
        "task": "I'm in Lisbon on Saturday. Should I plan the beach or the museum?",
        "tools": ["get_weather"],
        "expect": {"contains_any": ["museum"], "must_call": ["get_weather"]},
    },
    {
        "id": "specialist", "name": "Ask a specialist", "subtitle": "A model can ask another model",
        "description": "A day planner that can't check the weather itself, so it asks a weather expert: a second model "
                       "with its own tool. The expert starts fresh and knows only what it was asked.",
        "instructions": "You help people plan their day. You can't check the weather yourself: ask weather_expert. "
                        "Answer in one or two sentences.",
        "task": "I'm in Lisbon on Saturday. Should I plan the beach or the museum?",
        "specialist": {"name": "weather_expert",
                       "description": "Knows the weather anywhere. Ask it in plain words: it looks the forecast "
                                           "up and tells you what it means.",
                       "instructions": "You are a weather expert. Look the forecast up with get_weather, then say "
                                       "in one sentence what it means for the plan you were asked about.",
                       "tools": ["get_weather"]},
        "expect": {"contains_any": ["museum"], "must_call": ["weather_expert"]},
    },
    {
        "id": "pricing", "name": "Ten answers", "subtitle": "It doesn't take the same path twice",
        "description": "A price question with a calculator to hand. Run it ten times: some runs use the calculator, "
                       "some work it out in their head.",
        "instructions": "You help shoppers with prices. Keep answers short.",
        "task": "A jacket costs €84. It's 25% off, and then 21% VAT is added to the discounted price. What do I pay?",
        "tools": ["calculator"],
        "expect": {"contains_any": ["76.23"]},
    },
]

# the loop laid out as a compass: Task above the Model, tools to its right, Memory to its left, Stop below
X_MODEL, Y_MODEL = 280, 190


def graph_for(t: dict) -> dict:
    def node(nid, kind, x, y, **params):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **params}, "position": {"x": x, "y": y}}

    def edge(s, sh, tt, th):
        return {"id": f"e-{s}-{sh}-{tt}", "source": s, "sourceHandle": sh, "target": tt, "targetHandle": th}

    nodes = [
        node("task", "Task", X_MODEL + 20, 0, task=t["task"]),
        node("model", "Model", X_MODEL, Y_MODEL, instructions=t["instructions"]),
        node("memory", "Memory", X_MODEL - 300, Y_MODEL + 140),
        node("stop", "Stop", X_MODEL + 20, Y_MODEL + 360),
    ]
    edges = [edge("task", "next", "model", "in"), edge("memory", "out", "model", "memory"),
             edge("model", "answer", "stop", "in")]
    if "specialist" in t:
        # the specialist sits where a tool would, with its own tool further right
        sp = t["specialist"]
        nodes.append(node("expert", "Specialist", X_MODEL + 420, Y_MODEL - 20, instructions=sp["instructions"],
                          name=sp["name"], description=sp["description"]))
        edges.append(edge("model", "tools", "expert", "asked"))
        for i, name in enumerate(sp["tools"]):
            nodes.append(node(f"tool-{name}", "Tool", X_MODEL + 800, Y_MODEL - 20 + i * 230, name=name, source="built-in",
                              builtin=name, **TOOLS[name]))
            edges.append(edge("expert", "tools", f"tool-{name}", "in"))
        return {"nodes": nodes, "edges": edges}
    n = len(t["tools"])
    for i, name in enumerate(t["tools"]):
        y = Y_MODEL + 20 if n == 1 else Y_MODEL - 110 + i * 230
        nodes.append(node(f"tool-{name}", "Tool", X_MODEL + 400, y, name=name, source="built-in", builtin=name,
                          **TOOLS[name]))
        edges.append(edge("model", "tools", f"tool-{name}", "in"))
    return {"nodes": nodes, "edges": edges}


def list_templates() -> list[dict]:
    return [{**{k: t[k] for k in ("id", "name", "subtitle", "description")}, "graph": graph_for(t),
             "recorded": [m["id"] for m in recordings(t["id"])], "checks": checks_for(t)} for t in TEMPLATES]


def checks_for(t: dict) -> dict:
    """The template's check, and the task it was written for (it only applies to that task)."""
    return {"task": t["task"], "expect": t["expect"], "words": describe(t["expect"])}


def get_template(tid: str) -> dict | None:
    return next((t for t in TEMPLATES if t["id"] == tid), None)


@lru_cache(maxsize=16)
def _load_set(folder: Path) -> tuple:
    return tuple({"draw": run[0]["draw"], "events": run} for run in (load(p) for p in sorted(folder.glob("run-*.jsonl"))))


def recordings(tid: str) -> list[dict]:
    """The recorded run sets for a template, one per model, each a list of runs."""
    base = RECORDINGS / tid
    if not get_template(tid) or not base.is_dir():
        return []
    out = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        runs = list(_load_set(folder))
        if not runs:
            continue
        name, where = MODEL_NAMES.get(folder.name, (folder.name, ""))
        first = runs[0]["events"][0]
        out.append({"id": folder.name, "name": name, "where": where, "model": first.get("model"),
                    "provider": first.get("provider"), "recorded_at": first.get("recorded_at", "")[:10],
                    "runs": runs})
    # the default model first
    out.sort(key=lambda r: (r["id"] != DEFAULT_SET, r["id"]))
    return out
