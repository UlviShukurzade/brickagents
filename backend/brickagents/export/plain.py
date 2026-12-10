"""Write a design out as plain Python: agent.py, plus the app's own helpers copied next to it unchanged.

agent.py holds the whole agent in one readable file: the design as data, the one loop every
model goes round (model_loop, copied from export/loop.py), and the path from brick to brick,
written out for this design. brick_agents/ holds the helpers, copied with inspect.getsource,
so the requests an exported agent sends are byte for byte the ones the app sent.
"""

from __future__ import annotations

import inspect
import pprint
import re

from .. import providers
from ..graph import compile_plan
from ..runtime import checks, context, keys, rules, tools
from . import loop, state

# copied into brick_agents/ as they are; only their imports of each other change
COPIED = {"providers.py": providers, "context.py": context, "tools.py": tools, "checks.py": checks,
          "keys.py": keys, "rules.py": rules, "state.py": state}
_REWRITE = [("from ..providers import", "from .providers import"), ("from ..runtime.", "from .")]


def copy_module(mod) -> str:
    src = inspect.getsource(mod)
    for a, b in _REWRITE:
        src = src.replace(a, b)
    if re.search(r"^\s*from \.\.", src, re.M):
        raise ValueError(f"{mod.__name__} still imports from the app, so it can't be copied as it is.")
    return src


def _needs(plan: dict) -> str:
    """What has to be running for the agent to work, in plain words."""
    seen = []
    for n in plan["nodes"].values():
        if n["type"] not in ("Model", "Specialist"):
            continue
        p = n["params"]
        where = {"lmstudio": "LM Studio, with {m} loaded or downloaded", "ollama": "Ollama, with {m} pulled",
                 "openai": "OPENAI_API_KEY set, for {m}", "anthropic": "ANTHROPIC_API_KEY set, for {m}"}
        line = where.get(p.get("provider"), "{m}").format(m=p.get("model"))
        if line not in seen:
            seen.append(line)
    return "It needs " + "; and ".join(seen) + "." if seen else ""


def _order(plan: dict) -> list[str]:
    """The flow bricks in the order a run meets them (models, routers, human checks, stops)."""
    out, todo = [], [plan["start"]]
    while todo:
        nid = todo.pop(0)
        if nid is None or nid in out or nid not in plan["nodes"]:
            continue
        out.append(nid)
        n = plan["nodes"][nid]
        todo += [n.get("answer"), n.get("next"), *(n.get("routes") or {}).values(), n.get("approve"), n.get("reject")]
    return out


def _label(n: dict) -> str:
    p = n["params"]
    return {"Model": f"Model: {p.get('model')}", "Router": "Router", "HumanCheck": "Human check",
            "Stop": "Stop"}.get(n["type"], n["type"])


def _flow(plan: dict) -> list[str]:
    """The path from brick to brick, written out for this design."""
    lines = []
    for i, nid in enumerate(_order(plan)):
        n = plan["nodes"][nid]
        head = "if" if i == 0 else "elif"
        lines.append(f"            {head} step == {nid!r}:{' ' * max(1, 30 - len(nid))}# {_label(n)}")
        if n["type"] == "Model":
            lines += [f"                answer = message = model_loop(r, {nid!r}, message)",
                      f"                step = {n['answer']!r}"]
        elif n["type"] == "Router":
            lines += [f"                route = route_for(BRICKS[{nid!r}][\"params\"], message)",
                      f"                step = {n['routes']!r}[route]",
                      f"                r.emit(\"routed\", brick={nid!r}, route=route, target=step)"]
        elif n["type"] == "HumanCheck":
            lines += [f"                r.emit(\"waiting\", brick={nid!r}, show=message)",
                      f"                ok = ask_human({nid!r}, message)",
                      f"                r.emit(\"human\", brick={nid!r}, approved=ok)",
                      f"                step = {n['approve']!r} if ok else {n.get('reject')!r}"]
            if n.get("reject") is None:
                lines += ["                if not ok:",
                          "                    stop = \"rejected\"     # nothing is wired to its 'reject': the run ends here"]
        elif n["type"] == "Stop":
            lines += [f"                r.stop_brick = {nid!r}",
                      "                break"]
        else:
            lines += [f"                step = {n.get('next')!r}"]
    lines += ["            else:",
              "                step = None"]
    return lines


AGENT_DOC = '''"""{name}: an agent built with Brick Agents.

    python agent.py                     run it on its own task
    python agent.py "another task"      or on yours

{needs}

Everything the agent does is in this file: the design (what each model is told and what
it can use), the one loop every model goes round, and the path from brick to brick.
brick_agents/ holds the app's own helpers, copied unchanged: how each model is called,
what it is sent on each turn, and the built-in tools.
"""
'''


def render_agent(graph: dict, name: str) -> str:
    plan = compile_plan(graph)
    nodes = plan["nodes"]
    task = next((n["params"].get("task", "") for n in nodes.values() if n["type"] == "Task"), "")
    stops = [int(n["params"].get("max_turns", 8)) for n in nodes.values() if n["type"] == "Stop"]
    has = {n["type"] for n in nodes.values()}
    imports = ["from __future__ import annotations", "",
               "from brick_agents import context",
               "from brick_agents.providers import ProviderError, for_model",
               "from brick_agents.rules import looks_like_text_tool_call, " + ("route_for, " if "Router" in has else "") + "spec_of",
               "from brick_agents.state import RunState, TurnLimit",
               "from brick_agents.tools import check_args, run_tool"]
    bricks = {nid: n for nid, n in nodes.items() if n["type"] != "Task"}
    out = [AGENT_DOC.format(name=name, needs=_needs(plan)).rstrip(), "", *imports, "",
           "# ---------------------------------------------------------------- the design",
           f"TASK = {task!r}",
           f"START = {plan['start']!r}{' ' * 10}# where a run goes first, after the task",
           f"MAX_TURNS = {min(stops) if stops else 8}{' ' * 14}# the Stop brick's turn limit: model turns, counted across all models",
           "",
           "# every brick: its settings, and where it leads (answer, tools, memory, routes)",
           "BRICKS = " + pprint.pformat(bricks, width=110, sort_dicts=False),
           "", "",
           "# ---------------------------------------------------------------- the loop every model goes round",
           inspect.getsource(loop.model_loop).rstrip(),
           "", "",
           "# ---------------------------------------------------------------- the path from brick to brick",
           "def run(task: str = TASK, *, draw: int = 1, dry_run: bool = True, ask_human=None, provider_for=for_model,",
           "        now: str | None = None, expect: dict | None = None, on_step=None) -> RunState:",
           '    """Run the agent once, from the task to the end. Returns the run: run.answer, and run.events (every step).',
           "",
           "    draw: which try this is (it is the model's seed). dry_run: tools that change things are faked.",
           '    ask_human(brick, show) -> bool answers a Human check (in the terminal, by default)."""',
           "    ask_human = ask_human or ask_in_terminal",
           "    r = RunState(BRICKS, max_turns=MAX_TURNS, draw=draw, dry_run=dry_run, provider_for=provider_for, now=now,",
           "                 on_step=on_step)",
           "    r.emit(\"run_started\", task_text=task, draw=draw, max_turns=MAX_TURNS, dry_run=dry_run)",
           "    step, message, answer, stop = START, task, None, \"answered\"",
           "    try:",
           "        while step:",
           *_flow(plan),
           "    except TurnLimit:",
           "        stop = \"turn_limit\"",
           "    except ProviderError as e:",
           "        r.emit(\"error\", message=str(e), turn=r.turn)",
           "        stop = \"error\"",
           "    r.finish(stop, answer, expect)",
           "    return r",
           "", "",
           inspect.getsource(loop.ask_in_terminal).rstrip(),
           "", "",
           inspect.getsource(loop.say).rstrip(),
           "", "",
           'if __name__ == "__main__":',
           "    import sys",
           "",
           "    done = run(\" \".join(sys.argv[1:]) or TASK, on_step=say)",
           "    end = done.events[-1]",
           "    print(\"\\n\" + (done.answer or f\"No answer: the run stopped ({end['stop_reason']}).\"))",
           ""]
    return "\n".join(out)


def plain_files(graph: dict, name: str) -> dict[str, str]:
    """The exported agent's files, by path."""
    files = {"agent.py": render_agent(graph, name),
             "brick_agents/__init__.py": '"""Helpers copied from Brick Agents, unchanged. See agent.py."""\n'}
    for fname, mod in COPIED.items():
        files[f"brick_agents/{fname}"] = copy_module(mod)
    return files
