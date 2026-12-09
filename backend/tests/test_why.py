"""Why this tool? One change, one turn, ten tries each way, and an honest verdict."""

import time

from fastapi.testclient import TestClient

from brickagents import providers
from brickagents.experiments import apply_change, choice_at, sentences
from brickagents.providers import Provider, Reply, Scripted
from brickagents.runtime.fork import state_before
from brickagents.runtime.runner import next_move, run_to_list
from brickagents.server import app
from brickagents.stats import fisher_two_sided, verdict
from brickagents.templates import TEMPLATES, graph_for

client = TestClient(app)


def call(name, **args):
    return {"name": name, "arguments": args}


class Reads(Provider):
    """A fake model that searches only when its instructions tell it to look things up,
    and only for draws 1-9 even then: a choice that depends on one sentence, like a real model's."""
    name, model = "reads", "reads"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None):
        self.calls += 1
        if tools == []:
            return Reply(text="I'll search the shelf first, because the instructions say to look things up.")
        told = "look things up" in messages[0]["content"]
        described = any(t["name"] == "search_shelf" and t["description"] for t in tools)
        if not any(m["role"] == "tool" for m in messages) and told and described and seed != 10:
            return Reply(tool_calls=[{"name": "search_shelf", "arguments": {"query": "Le Guin"}}], prompt_tokens=50)
        return Reply(text="About €20.", prompt_tokens=50)


def test_fisher_and_the_words():
    assert round(fisher_two_sided(9, 1, 2, 8), 4) == 0.0055
    assert fisher_two_sided(5, 5, 5, 5) == 1.0
    assert verdict(9, 10, 2, 10)["words"] == "A clear change."
    assert verdict(7, 10, 3, 10)["level"] == "maybe"
    assert verdict(6, 10, 5, 10)["words"] == "No sign it matters. With 10 tries, only big effects show up."
    assert verdict(10, 10, 10, 10)["words"] == "No change at all."


def test_sentences():
    assert sentences("Use the tools. Keep it short! Why? ") == ["Use the tools.", "Keep it short!", "Why?"]


def test_one_turn_is_asked_again_and_nothing_else_runs():
    model = Reads()
    events = run_to_list(graph_for(TEMPLATES[0]), provider_for=lambda p: model)
    assert choice_at(events, 1) == "search_shelf"
    st = state_before(events, 1, "model")
    calls = model.calls
    moves = [next_move(graph_for(TEMPLATES[0]), st, draw=d, provider_for=lambda p: model)["move"] for d in range(1, 11)]
    assert moves.count("search_shelf") == 9 and model.calls == calls + 10      # one call per try, no tools run


def test_switching_things_off():
    g = graph_for(TEMPLATES[0])
    events = run_to_list(g, provider_for=lambda p: Reads())
    st = state_before(events, 1, "model")
    g2, _, words = apply_change(g, st, {"kind": "sentence", "index": 1})
    assert words == "without the sentence “Use the tools to look things up instead of guessing.”"
    assert "look things up" not in next(n for n in g2["nodes"] if n["id"] == "model")["params"]["instructions"]
    g3, _, words = apply_change(g, st, {"kind": "tool", "tool": "calculator"})
    assert words == "without the calculator tool" and not any(n["id"] == "tool-calculator" for n in g3["nodes"])
    _, _, words = apply_change(g, st, {"kind": "tool_description", "tool": "search_shelf"})
    assert words == "with search_shelf's description switched off"


def wait(eid, tries=500):
    for _ in range(tries):
        s = client.get(f"/api/experiments/{eid}").json()
        if s["status"] != "running":
            return s
        time.sleep(0.02)
    raise AssertionError("the experiment never finished")


def test_why_this_tool_through_the_api(monkeypatch):
    model = Reads()
    monkeypatch.setattr(providers, "override", model)
    g = graph_for(TEMPLATES[0])
    b = client.post("/api/batches", json={"graph": g, "n": 1}).json()
    rid = b["runs"][0]["id"]
    for _ in range(300):
        if client.get(f"/api/runs/{rid}").json()["status"] == "done":
            break
        time.sleep(0.02)
    source = {"run_id": rid}
    r = client.post("/api/why", json={"graph": g, "source": source, "turn": 1, "n": 10,
                                      "change": {"kind": "sentence", "index": 1}}).json()
    s = wait(r["id"])
    res = s["result"]
    assert s["status"] == "done" and res["choice"] == "search_shelf"
    assert res["verdict"]["control"] == 9 and res["verdict"]["changed"] == 0
    assert res["verdict"]["words"] == "A clear change."
    assert res["reason"].startswith("I'll search the shelf first")
    assert len(res["control"]) == 10 and [m["draw"] for m in res["changed"]] == list(range(1, 11))
    # a change that doesn't matter
    r = client.post("/api/why", json={"graph": g, "source": source, "turn": 1, "n": 10, "ask": False,
                                      "change": {"kind": "tool", "tool": "calculator"}}).json()
    assert wait(r["id"])["result"]["verdict"]["words"] == "No change at all."
    bad = client.post("/api/why", json={"graph": g, "source": source, "turn": 1, "change": {"kind": "sentence", "index": 9}})
    assert bad.status_code == 400 and "isn't in the instructions" in bad.json()["detail"]


def test_the_sweep_ranks_the_sentence_that_matters_first(monkeypatch):
    monkeypatch.setattr(providers, "override", Reads())
    g = graph_for(TEMPLATES[0])
    events = run_to_list(g, provider_for=lambda p: Reads())
    from brickagents.experiments import experiments
    exp = experiments.start_sweep(g, events, 1, n=5, first_model="model")
    s = wait(exp.id)
    rows = s["result"]["rows"]
    assert s["result"]["control"] == 5 and len(rows) == 3
    assert rows[0]["sentence"] == "Use the tools to look things up instead of guessing." and rows[0]["changed"] == 0
    assert all(r["changed"] == 5 for r in rows[1:])
