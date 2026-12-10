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
