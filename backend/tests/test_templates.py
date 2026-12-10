"""Shipped recordings: valid event logs that still match the templates they belong to."""

from brickagents.events import parse
from brickagents.templates import TEMPLATES, get_template, graph_for, recordings


def test_every_template_has_recordings_that_match_it():
    for t in TEMPLATES:
        sets = recordings(t["id"])
        assert sets, f"{t['id']} has no recordings"
        g = graph_for(t)
        first = {e["target"] for e in g["edges"] if e["source"] == "model" and e["sourceHandle"] == "tools"}
        tools = {n["params"]["name"] for n in g["nodes"] if n["id"] in first}
        every = {n["params"]["name"] for n in g["nodes"] if n["type"] in ("Tool", "Specialist")}
        for s in sets:
            assert len(s["runs"]) >= 10
            for run in s["runs"]:
                events = parse(run["events"])
                start = events[0]
                assert start.task_text == t["task"], (s["id"], "task text changed")
                assert start.instructions == t["instructions"], (s["id"], "instructions changed")
                assert set(start.tools) == tools
                called = {e.name for e in events if e.type == "tool_called"}
                assert called <= every
                assert events[-1].type == "run_finished"


def test_unknown_template():
    assert get_template("nope") is None and recordings("nope") == []
