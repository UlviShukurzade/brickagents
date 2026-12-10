"""The plain-word checks: each kind of mistake is caught on the right brick."""

import copy

import pytest

from brickagents.bricks import catalog, ports_of
from brickagents.graph import CompileError, analyze, compile_plan
from brickagents.templates import TEMPLATES, graph_for


def loop():
    return graph_for(TEMPLATES[0])   # Task → Model ⇄ two tools, Memory, Stop


def without_edge(g, source, handle):
    g = copy.deepcopy(g)
    g["edges"] = [e for e in g["edges"] if not (e["source"] == source and e["sourceHandle"] == handle)]
    return g


def node(g, nid):
    return next(n for n in g["nodes"] if n["id"] == nid)


def test_templates_are_clean():
    for t in TEMPLATES:
        a = analyze(graph_for(t))
        assert a.ok, a.issues
        assert all(not r.error and not r.warning for r in a.nodes.values())


def test_empty_design_says_what_to_add():
    a = analyze({"nodes": [], "edges": []})
    assert not a.ok
    assert a.issues == ["Add a Task or a Conversation: it's where every run starts.", "Add a Model: it's the part that reads and decides.",
                        "Add a Stop so the agent can finish."]


def test_answer_that_goes_nowhere():
    a = analyze(without_edge(loop(), "model", "answer"))
    assert a.nodes["model"].error == "Its answer goes nowhere. Connect it to Stop."
    assert a.nodes["stop"].warning == "Nothing reaches this Stop."
    assert not a.ok and any(i.startswith("Model: ") for i in a.issues)


def test_task_not_connected():
    a = analyze(without_edge(loop(), "task", "next"))
    assert a.nodes["task"].error.startswith("Connect the Task to a Model")
    assert a.nodes["model"].warning == "Nothing leads here from the start, so it never runs."


def test_tool_nobody_can_call_and_bad_names():
    g = without_edge(loop(), "model", "tools")
    a = analyze(g)
    assert a.nodes["tool-calculator"].warning.startswith("No model can ask for it")
    g = loop()
    node(g, "tool-calculator")["params"]["name"] = "add up"
    assert analyze(g).nodes["tool-calculator"].error.startswith("Give it a name with letters")
    node(g, "tool-calculator")["params"]["name"] = "search_shelf"
    assert analyze(g).nodes["model"].error == \
        "Two of its tools are both called search_shelf. The model couldn't tell them apart."


def test_description_and_fixed_answer():
    g = loop()
    node(g, "tool-calculator")["params"]["description"] = ""
    assert analyze(g).nodes["tool-calculator"].warning.startswith("No description")
    node(g, "tool-calculator")["params"].update(source="fixed answer", reply="")
    assert analyze(g).nodes["tool-calculator"].error == "Write the fixed answer it gives."


def test_wires_must_fit_their_ports():
    g = loop()
    g["edges"].append({"id": "odd", "source": "memory", "sourceHandle": "out", "target": "tool-calculator",
                       "targetHandle": "in"})
    a = analyze(g)
    assert a.edges_bad == ["odd"] and not a.ok


def test_router_needs_its_ways_out_connected():
    g = loop()
    g["nodes"].append({"id": "r", "type": "Router", "params": {"routes": "done: thanks"}, "position": {"x": 0, "y": 0}})
    g["edges"] = [e for e in g["edges"] if not (e["source"] == "model" and e["sourceHandle"] == "answer")]
    g["edges"] += [{"id": "a", "source": "model", "sourceHandle": "answer", "target": "r", "targetHandle": "in"},
                   {"id": "b", "source": "r", "sourceHandle": "route:done", "target": "stop", "targetHandle": "in"}]
    a = analyze(g)
    assert a.nodes["r"].error == "Way out “otherwise” isn't connected."
    g["edges"].append({"id": "c", "source": "r", "sourceHandle": "otherwise", "target": "model", "targetHandle": "in"})
    assert analyze(g).ok
    assert [p.id for p in ports_of(node(g, "r"))] == ["in", "route:done", "otherwise"]


def test_a_circle_without_a_model_is_caught():
    g = loop()
    g["nodes"] += [{"id": "h", "type": "HumanCheck", "params": {}, "position": {"x": 0, "y": 0}},
                   {"id": "r", "type": "Router", "params": {"routes": "x: x"}, "position": {"x": 0, "y": 0}}]
    g["edges"] += [{"id": "1", "source": "h", "sourceHandle": "approve", "target": "r", "targetHandle": "in"},
                   {"id": "2", "source": "r", "sourceHandle": "route:x", "target": "h", "targetHandle": "in"},
                   {"id": "3", "source": "r", "sourceHandle": "otherwise", "target": "h", "targetHandle": "in"}]
    a = analyze(g)
    assert a.nodes["h"].error == "These bricks go round in a circle without a model, so the run could never end."


def test_compile_plan():
    plan = compile_plan(loop())
    assert plan["start"] == "model"
    m = plan["nodes"]["model"]
    assert m["answer"] == "stop" and m["memory"] == "memory"
    assert sorted(m["tools"]) == ["tool-calculator", "tool-search_shelf"]
    with pytest.raises(CompileError, match="Add a Stop"):
        compile_plan({"nodes": [n for n in loop()["nodes"] if n["type"] != "Stop"], "edges": []})


def test_catalog_has_every_kind_with_ports():
    kinds = {k["type"]: k for k in catalog()["kinds"]}
    assert list(kinds) == ["Task", "Conversation", "Model", "Tool", "Specialist", "Documents", "Memory", "Router", "Check", "HumanCheck", "Stop"]
    assert {p["id"] for p in kinds["Model"]["ports"]} == {"in", "memory", "knowledge", "tools", "answer"}
    assert {p["id"] for p in kinds["Specialist"]["ports"]} == {"asked", "knowledge", "tools"}
