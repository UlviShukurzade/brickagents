"""Many runs of one task, as a tree that splits where the runs went different ways.

A run becomes a list of moves: which tool(s) the model asked for, or that it answered.
The same move repeated in a row folds into one ("search_shelf ×3"). Runs that made the
same moves share a branch; the branch is as thick as the number of runs that took it.
The editor draws the same tree (frontend/src/player.ts); this one is for tests and summaries.
"""

from __future__ import annotations


def moves_of(events: list[dict]) -> list[tuple[str, int]]:
    out: list[list] = []
    for e in events:
        if e["type"] == "model_call_finished":
            calls = e.get("tool_calls") or []
            label = " + ".join(c["name"] for c in calls) if calls else \
                ("wrote the call as text" if e.get("tool_call_as_text") else "answer")
        elif e["type"] == "error":
            label = "error"
        else:
            continue
        if out and out[-1][0] == label and label != "answer":
            out[-1][1] += 1
        else:
            out.append([label, 1])
    return [(m, n) for m, n in out]


def tree(runs: list[list[dict]]) -> dict:
    """{label, runs: [index…], children: [...], ends: [index…]} from the root ("start")."""
    root = {"label": "start", "runs": [], "children": [], "ends": []}
    for i, events in enumerate(runs):
        node = root
        node["runs"].append(i)
        for label, _ in moves_of(events):
            child = next((c for c in node["children"] if c["label"] == label), None)
            if child is None:
                child = {"label": label, "runs": [], "children": [], "ends": []}
                node["children"].append(child)
            child["runs"].append(i)
            node = child
        if events and events[-1]["type"] == "run_finished":
            node["ends"].append(i)
    return root


def paths(runs: list[list[dict]]) -> dict[str, int]:
    """How many runs took each path, most common first."""
    counts: dict[str, int] = {}
    for events in runs:
        key = " > ".join(f"{m}×{n}" if n > 1 else m for m, n in moves_of(events))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
