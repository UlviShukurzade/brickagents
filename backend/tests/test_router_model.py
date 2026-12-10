"""A Router that a model decides: one model call that picks a way out, visible as a turn of its own."""

from __future__ import annotations

import pytest
from test_conversation import Listener

from brickagents.bricks import defaults
from brickagents.graph import analyze
from brickagents.providers import Reply
from brickagents.runtime.fork import ForkError, state_before
from brickagents.runtime.rules import route_from_reply, route_instructions
from brickagents.runtime.runner import run_to_list
from brickagents.testing import classify

ROUTES = "refund: the person wants their money back\nquestion: they're asking something"


def design(decides="a model", routes=ROUTES):
    def node(nid, kind, **p):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **p}, "position": {"x": 0, "y": 0}}
    nodes = [node("task", "Task", task="My book arrived torn. I want my money back."),
             node("first", "Model", instructions="Say what the person wants, in one sentence."),
             node("router", "Router", decides=decides, routes=routes),
             node("refunds", "Model", instructions="You handle refunds."),
             node("stop", "Stop")]
    e = lambda i, s, sh, t, th: {"id": i, "source": s, "sourceHandle": sh, "target": t, "targetHandle": th}  # noqa: E731
    edges = [e("a", "task", "next", "first", "in"), e("b", "first", "answer", "router", "in"),
             e("c", "router", "route:refund", "refunds", "in"), e("d", "router", "route:question", "stop", "in"),
             e("f", "router", "otherwise", "stop", "in"), e("g", "refunds", "answer", "stop", "in")]
    return {"nodes": nodes, "edges": edges}


@pytest.mark.parametrize("reply, way", [("refund", "refund"), ("Refund.", "refund"), ("question", "question"),
                                        ("I'd say refund, not question", "refund"), ("No idea", "otherwise"),
                                        ("refunds", "otherwise"), ("", "otherwise")])
def test_the_way_out_is_the_first_name_in_the_reply(reply, way):
    assert route_from_reply({"routes": ROUTES}, reply) == way


def test_the_model_is_told_the_ways_out_and_to_answer_with_a_name():
    text = route_instructions({"routes": ROUTES})
    assert "- refund: the person wants their money back" in text and "- otherwise: anything else" in text
    assert text.startswith("You decide where a message goes next.")


def test_a_model_decides_the_way_in_a_turn_of_its_own():
    model = Listener([Reply(text="They want their money back."), Reply(text="refund"), Reply(text="Refund sent.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    end = events[-1]
    assert end["answer"] == "Refund sent." and end["turns"] == 3
    routed = next(e for e in events if e["type"] == "routed")
    assert (routed["route"], routed["target"], routed["by"], routed["reply"]) == ("refund", "refunds", "model", "refund")
    sent = next(e for e in events if e["type"] == "sent" and e.get("purpose") == "route")
    assert sent["brick"] == "router" and sent["turn"] == 2
    assert [x["label"] for x in sent["parts"]] == ["Instructions", "Message"]
    assert model.sent[1][1] == {"role": "user", "content": "They want their money back."}
    # the next model gets the first model's answer, not the Router's one word
    assert model.sent[2][-1] == {"role": "user", "content": "They want their money back."}


def test_a_rule_router_makes_no_model_call():
    model = Listener([Reply(text="I want a refund."), Reply(text="Done.")])
    events = run_to_list(design(decides="a rule", routes="refund: refund\nquestion: ?"), provider_for=lambda p: model)
    assert len(model.sent) == 2 and next(e for e in events if e["type"] == "routed")["route"] == "refund"
    assert "by" not in next(e for e in events if e["type"] == "routed")


def test_running_again_skips_the_routers_turn_and_refuses_to_start_on_it():
    model = Listener([Reply(text="They want their money back."), Reply(text="refund"), Reply(text="Refund sent.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    with pytest.raises(ForkError, match="Router choosing a way out"):
        state_before(events, 2, "first")
    st = state_before(events, 3, "first")
    assert st["brick"] == "refunds"
    assert st["histories"]["refunds"] == [{"role": "user", "content": "They want their money back."}]
    assert "router" not in st["histories"]


def test_a_failed_test_never_points_at_the_routers_turn():
    model = Listener([Reply(text="They want their money back."), Reply(text="refund"), Reply(text="Sorry, no.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    r = classify(events, {"contains_any": ["refund sent"]})
    assert (r["group"], r["turn"]) == ("wrong_answer", 3)


def test_wiring_checks_for_a_router_a_model_decides():
    g = design(routes="refund:\nquestion: they're asking something")
    assert analyze(g).nodes["router"].warning.startswith("Say what “refund” is for")
    g = design()
    next(n for n in g["nodes"] if n["id"] == "router")["params"]["model"] = ""
    assert analyze(g).nodes["router"].error == "Choose which model decides."


def test_a_download_with_a_router_a_model_decides_passes_its_own_tests(tmp_path):
    from exporthelp import combo_designs
    from test_export import unpack_and_test

    from brickagents import providers
    from brickagents.export.bundle import bundle_files
    from brickagents.runtime.runner import run_to_list as _run
    for which in (0, 1):                     # a Router a model decides; a Check a model decides
        g = combo_designs()[which]
        events = _run(g, provider_for=lambda p: Listener([Reply(text="refund please"), Reply(text="Yes, it answers.")]))
        project = {"id": f"x{which}", "name": "x", "template": None, "tests": []}
        import brickagents.export.bundle as b
        original = b.recorded_runs
        b.recorded_runs = lambda graph, project, limit=10: [b.replay(graph, events, "a run")]
        try:
            files, runs = bundle_files(g, "x", project)
        finally:
            b.recorded_runs = original
        assert runs and runs[0] is not None
        out = unpack_and_test(files, tmp_path / str(which))
        assert out.returncode == 0, out.stdout[-600:]
    assert providers.override is None


def test_running_again_from_a_checks_turn_is_refused():
    from test_check import design as check_design
    model = Listener([Reply(text="Beach."), Reply(text="No."), Reply(text="Museum."), Reply(text="Yes.")])
    events = run_to_list(check_design(checks="a model", question="Museum?"), provider_for=lambda p: model)
    with pytest.raises(ForkError, match="a Check judging an answer"):
        state_before(events, 2, "model")
