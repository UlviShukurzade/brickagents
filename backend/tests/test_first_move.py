"""Before any run: what the first model will be sent, and what it does first across a few tries."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
from test_conversation import chat_design

from brickagents import providers
from brickagents.experiments import first_turn
from brickagents.providers import Reply, Scripted
from brickagents.runtime.runner import run_to_list
from brickagents.server import app
from brickagents.templates import get_template, graph_for

client = TestClient(app)


def test_the_preview_is_exactly_what_the_first_turn_of_a_run_sends():
    g = graph_for(get_template("specialist"))
    state, preview = first_turn(g)
    events = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(text="ok")]}))
    sent = next(e for e in events if e["type"] == "sent")
    assert preview["parts"] == sent["parts"] and preview["brick"] == "model"
    assert preview["every_turn"] == sum(x["tokens"] for x in sent["parts"] if x["kind"] in ("instructions", "tools"))
    assert preview["tools"] == ["weather_expert"]


def test_a_conversation_previews_its_first_message():
    _, preview = first_turn(chat_design())
    assert [x["text"] for x in preview["parts"] if x["kind"] == "task"] == ["Hi, I'm Ana. I'm allergic to peanuts."]


def test_five_tries_of_the_first_move_are_counted():
    g = graph_for(get_template("bookshop"))
    search = {"name": "search_shelf", "arguments": {"query": "Le Guin"}}
    providers.override = Scripted({d: [Reply(tool_calls=[search])] if d != 3 else [Reply(text="About 30 euros.")]
                                   for d in range(1, 6)})
    try:
        r = client.post("/api/firstmove", json={"graph": g, "n": 5}).json()
        assert r["preview"]["brick"] == "model"
        for _ in range(100):
            s = client.get(f"/api/experiments/{r['id']}").json()
            if s["status"] != "running":
                break
            time.sleep(0.05)
    finally:
        providers.override = None
    assert s["status"] == "done" and s["result"]["counts"] == {"search_shelf": 4, "answer": 1}
    assert [m["draw"] for m in s["result"]["moves"]] == [1, 2, 3, 4, 5]


def test_the_preview_needs_a_model_to_start_with():
    g = graph_for(get_template("bookshop"))
    g["nodes"] = [n for n in g["nodes"] if n["type"] != "Model"]
    assert client.post("/api/preview", json=g).status_code == 400


# ---------------------------------------------------------------- a Router or a Check before the first Model
def front(decides="a rule", check=None, task="Do you have a book about whales?"):
    """Task → (Check) → Router → 'outside' (weather) or 'shop' (books) Model, otherwise a Stop."""
    from brickagents.bricks import defaults

    def node(nid, kind, **p):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **p}, "position": {"x": 0, "y": 0}}
    nodes = [node("task", "Task", task=task),
             node("router", "Router", decides=decides, routes="weather: sunny, rain\nbooks: book"),
             node("outside", "Model", instructions="You plan days out."),
             node("shop", "Model", instructions="You sell books."),
             node("t1", "Tool", name="get_weather", builtin="get_weather"),
             node("t2", "Tool", name="search_shelf", builtin="search_shelf"),
             node("stop", "Stop")]
    e = lambda i, s, sh, t, th: {"id": i, "source": s, "sourceHandle": sh, "target": t, "targetHandle": th}  # noqa: E731
    edges = [e("b", "router", "route:weather", "outside", "in"), e("c", "router", "route:books", "shop", "in"),
             e("d", "router", "otherwise", "stop", "in"), e("f", "outside", "answer", "stop", "in"),
             e("g", "shop", "answer", "stop", "in"), e("h", "outside", "tools", "t1", "in"),
             e("i", "shop", "tools", "t2", "in")]
    if check:
        nodes.append(node("check", "Check", **check))
        edges += [e("a", "task", "next", "check", "in"), e("p", "check", "pass", "router", "in"),
                  e("r", "check", "retry", "shop", "in")]
    else:
        edges.append(e("a", "task", "next", "router", "in"))
    return {"nodes": nodes, "edges": edges}


def first_sent(g, brick, **kw):
    events = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(text="ok")], 2: [Reply(text="ok")]}), **kw)
    return next(e for e in events if e["type"] == "sent" and e["brick"] == brick)


def test_a_rule_router_before_the_models_is_followed_to_the_model_it_picks():
    g = front()
    providers.override = model = Scripted({1: [Reply(text="ok")]})
    try:
        state, preview = first_turn(g)
    finally:
        providers.override = None
    assert model.calls == 0                       # a rule needs no model
    assert preview["brick"] == state["brick"] == "shop" and preview["waits"] is None
    assert preview["path"] == [{"brick": "router", "type": "Router", "by": "rule", "route": "books"}]
    assert preview["parts"] == first_sent(g, "shop")["parts"] and preview["tools"] == ["search_shelf"]


def test_a_check_before_the_model_sends_its_reason_on_as_the_run_does():
    g = front(check={"checks": "a rule", "must_not_contain": "whales", "tries": 2})
    _, preview = first_turn(g)
    assert preview["brick"] == "shop" and preview["path"][0]["passed"] is False
    assert preview["parts"] == first_sent(g, "shop")["parts"]
    assert any("wasn't accepted" in x["text"] for x in preview["parts"] if x["kind"] == "task")


def test_when_the_run_ends_before_any_model_it_says_why():
    r = client.post("/api/preview", json=front(task="Hello there"))
    assert r.status_code == 400 and "“otherwise” way, straight to a Stop" in r.json()["detail"]
    r = client.post("/api/preview", json=front(check={"checks": "a rule", "must_not_contain": "whales", "tries": 1}))
    assert r.status_code == 400 and "doesn't pass the Check" in r.json()["detail"]


def test_a_router_a_model_decides_is_asked_on_each_try_as_a_run_would():
    g = front(decides="a model")
    search = {"name": "search_shelf", "arguments": {"query": "whales"}}
    script = {1: [Reply(text="books"), Reply(tool_calls=[search])], 2: [Reply(text="books"), Reply(tool_calls=[search])],
              3: [Reply(text="weather"), Reply(text="Go to the beach.")], 4: [Reply(text="no idea")]}
    providers.override = model = Scripted(script)
    try:
        _, preview = first_turn(g)
        assert model.calls == 0 and preview["brick"] is None and preview["waits"] == "router"
        r = client.post("/api/firstmove", json={"graph": g, "n": 4}).json()
        for _ in range(100):
            s = client.get(f"/api/experiments/{r['id']}").json()
            if s["status"] != "running":
                break
            time.sleep(0.05)
    finally:
        providers.override = None
    res = s["result"]
    assert s["status"] == "done" and res["picks"] == {"books": 2, "weather": 1, "otherwise": 1}
    assert res["by_brick"] == {"shop": {"search_shelf": 2}, "outside": {"answer": 1}, "": {"ended": 1}}
    assert res["counts"] == {"search_shelf": 2, "answer": 1, "ended": 1}
    assert [m["brick"] for m in res["moves"]] == ["shop", "shop", "outside", None]
    # what the Model it reached is sent is what a run on that draw sends it
    events = run_to_list(g, draw=1, provider_for=lambda p: Scripted(script))
    sent = next(e for e in events if e["type"] == "sent" and e["brick"] == "shop")
    assert res["previews"]["shop"]["parts"] == sent["parts"]


def test_the_deciding_model_is_asked_exactly_what_a_run_asks_it():
    from brickagents.experiments import _decider
    from brickagents.graph import compile_plan

    class Rec(Scripted):
        def chat(self, messages, tools, **kw):
            self.asked = getattr(self, "asked", []) + [(messages, tools, kw["temperature"], kw["seed"], kw["context"])]
            return super().chat(messages, tools, **kw)

    g = front(decides="a model")
    ran = Rec({3: [Reply(text="books"), Reply(text="ok")]})
    run_to_list(g, draw=3, provider_for=lambda p: ran)
    providers.override = tried = Rec({3: [Reply(text="books")]})
    try:
        assert _decider(compile_plan(g), 3)("router", "Do you have a book about whales?", "route") == "books"
    finally:
        providers.override = None
    assert tried.asked[0] == ran.asked[0]          # same words, settings and draw, so a recorded run answers it
