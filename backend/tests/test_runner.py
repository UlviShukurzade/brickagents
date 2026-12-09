"""The runner, with a scripted model: every kind of brick, the limits, Memory cuts, the dry run and the cache."""

import copy
import time

from fastapi.testclient import TestClient

from brickagents import providers
from brickagents.events import parse
from brickagents.providers import Reply, Scripted
from brickagents.recorder import Cached
from brickagents.runtime.context import build
from brickagents.runtime.runner import route_for, run_to_list
from brickagents.server import app
from brickagents.templates import TEMPLATES, graph_for


def bookshop():
    return graph_for(TEMPLATES[0])


def call(name, **args):
    return {"name": name, "arguments": args}


GOOD = [Reply(tool_calls=[call("search_shelf", query="Le Guin")]),
        Reply(tool_calls=[{"name": "calculator", "arguments": '{"expression": "9.99 + 12.50"}'}]),
        Reply(text="Two are in stock; together they cost €22.49.")]


def kinds(events):
    return [e["type"] for e in events]


def node(g, nid):
    return next(n for n in g["nodes"] if n["id"] == nid)


def test_a_run_goes_round_the_loop_and_records_every_step():
    events = run_to_list(bookshop(), provider_for=lambda p: Scripted({1: GOOD}))
    parse(events)                                           # a valid event log, like the recordings
    assert kinds(events).count("model_call_finished") == 3 and kinds(events).count("tool_called") == 2
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["turns"] == 3 and end["brick"] == "stop"
    assert end["answer"].endswith("€22.49.") and end["called"] == ["search_shelf", "calculator"]
    tools = [e for e in events if e["type"] == "tool_called"]
    assert [t["brick"] for t in tools] == ["tool-search_shelf", "tool-calculator"]
    assert tools[1]["result"] == "22.49"
    sent = [e for e in events if e["type"] == "sent"]
    assert all(s["brick"] == "model" for s in sent)
    assert [p["kind"] for p in sent[2]["parts"]] == ["instructions", "tools", "task", "history", "tool_result",
                                                     "history", "tool_result"]
    assert events[0]["bricks"]["tool-calculator"] == {"type": "Tool", "name": "calculator"}


def test_bad_tool_calls_are_fed_back_as_errors():
    script = [Reply(tool_calls=[call("search_books", q="x")]), Reply(tool_calls=[{"name": "calculator", "arguments": "{oops"}]),
              Reply(text='{"name": "search_shelf", "arguments": {"query": "Le Guin"}}')]
    events = run_to_list(bookshop(), provider_for=lambda p: Scripted({1: script}))
    tools = [e for e in events if e["type"] == "tool_called"]
    assert [t["valid"] for t in tools] == [False, False]
    assert tools[0]["result"] == "Error: there is no tool called 'search_books'" and tools[0]["brick"] is None
    assert events[-1]["totals"]["invalid_tool_calls"] == 2 and events[-1]["totals"]["text_tool_calls"] == 1


def test_the_turn_limit_on_stop():
    g = bookshop()
    node(g, "stop")["params"]["max_turns"] = 2
    loop = [Reply(tool_calls=[call("calculator", expression="1+1")])]
    end = run_to_list(g, provider_for=lambda p: Scripted({1: loop}))[-1]
    assert end["stop_reason"] == "turn_limit" and end["turns"] == 2 and end["answer"] is None


def test_memory_keeping_the_last_messages_cuts_the_task_and_says_so():
    g = bookshop()
    node(g, "memory")["params"].update(keep="last messages", last=2)
    events = run_to_list(g, provider_for=lambda p: Scripted({1: GOOD}))
    third = [e for e in events if e["type"] == "sent"][2]
    assert [p["kind"] for p in third["cut"]] == ["task", "history", "tool_result"]
    assert [p["kind"] for p in third["parts"]] == ["instructions", "tools", "history", "tool_result"]


def test_context_never_starts_with_an_orphaned_result():
    hist = [{"role": "user", "content": "t"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "x", "arguments": {}}]},
            {"role": "tool", "tool_call_id": "a", "name": "x", "content": "r"}]
    messages, parts, cut = build("i", [], hist, {"keep": "last messages", "last": 1})
    assert [m["role"] for m in messages] == ["system"] and len(cut) == 3


def test_a_dry_run_fakes_tools_that_change_things():
    g = bookshop()
    t = node(g, "tool-calculator")
    t["params"].update(name="send_message", builtin="send_message", inputs="to: who\ntext: what", source="built-in")
    script = [Reply(tool_calls=[call("send_message", to="Ana", text="Hi")]), Reply(text="Sent.")]
    dry = [e for e in run_to_list(g, provider_for=lambda p: Scripted({1: script})) if e["type"] == "tool_called"][0]
    assert dry["dry"] and dry["result"] == "Done."
    real = [e for e in run_to_list(g, provider_for=lambda p: Scripted({1: script}), dry_run=False)
            if e["type"] == "tool_called"][0]
    assert not real["dry"] and real["result"] == "Message sent to Ana."


def with_router(g):
    g = copy.deepcopy(g)
    g["nodes"].append({"id": "r", "type": "Router", "params": {"routes": "sorry: sorry, can't"}, "position": {"x": 0, "y": 0}})
    g["nodes"].append({"id": "h", "type": "HumanCheck", "params": {}, "position": {"x": 0, "y": 0}})
    g["edges"] = [e for e in g["edges"] if e["sourceHandle"] != "answer"]
    g["edges"] += [
        {"id": "1", "source": "model", "sourceHandle": "answer", "target": "r", "targetHandle": "in"},
        {"id": "2", "source": "r", "sourceHandle": "route:sorry", "target": "h", "targetHandle": "in"},
        {"id": "3", "source": "r", "sourceHandle": "otherwise", "target": "stop", "targetHandle": "in"},
        {"id": "4", "source": "h", "sourceHandle": "approve", "target": "stop", "targetHandle": "in"},
    ]
    return g


def test_router_and_human_check():
    assert route_for({"routes": "refund: refund, money back"}, "I want my MONEY BACK") == "refund"
    assert route_for({"routes": "refund: refund"}, "hello") == "otherwise"
    g = with_router(bookshop())
    happy = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(text="All good.")]}))
    assert [e["route"] for e in happy if e["type"] == "routed"] == ["otherwise"] and happy[-1]["stop_reason"] == "answered"
    asked = []
    sorry = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(text="Sorry, I can't.")]}),
                        ask_human=lambda b, show: asked.append((b, show)) or False)
    assert asked == [("h", "Sorry, I can't.")]
    assert kinds(sorry)[-3:] == ["waiting", "human", "run_finished"] and sorry[-1]["stop_reason"] == "rejected"


def test_two_models_pass_a_note():
    g = bookshop()
    g["nodes"].append({"id": "writer", "type": "Model", "params": {**node(g, "model")["params"], "instructions": "Write it up."},
                       "position": {"x": 0, "y": 0}})
    g["edges"] = [e for e in g["edges"] if e["sourceHandle"] != "answer"]
    g["edges"] += [{"id": "a", "source": "model", "sourceHandle": "answer", "target": "writer", "targetHandle": "in"},
                   {"id": "b", "source": "writer", "sourceHandle": "answer", "target": "stop", "targetHandle": "in"}]
    replies = {"model": [Reply(text="NOTE: two books, €22.49")], "writer": [Reply(text="You'll pay €22.49.")]}
    events = run_to_list(g, provider_for=lambda p: Scripted({1: replies["writer" if p["instructions"] == "Write it up." else "model"]}))
    sent = [e for e in events if e["type"] == "sent"]
    assert [s["brick"] for s in sent] == ["model", "writer"]
    assert sent[1]["parts"][1] == {"kind": "task", "label": "Task", "text": "NOTE: two books, €22.49", "tokens": 6}
    assert events[-1]["answer"] == "You'll pay €22.49."


def test_a_replay_from_the_cache_makes_no_model_calls():
    model = Scripted({7: GOOD})
    first = run_to_list(bookshop(), draw=7, provider_for=lambda p: model, wrap=lambda p: Cached(p, 7, use_cache=True))
    assert model.calls == 3
    again = Scripted({7: [Reply(text="something else")]})
    second = run_to_list(bookshop(), draw=7, provider_for=lambda p: again, wrap=lambda p: Cached(p, 7, use_cache=True))
    assert again.calls == 0                                          # every answer came from the recording
    same = lambda evs: [(e["type"], e.get("text"), e.get("result")) for e in evs if e["type"] != "run_started"]  # noqa: E731
    assert same(first) == same(second)
    assert all(e["cached"] for e in second if e["type"] == "model_call_finished")
    other_draw = Scripted({8: [Reply(text="A different run.")]})
    third = run_to_list(bookshop(), draw=8, provider_for=lambda p: other_draw, wrap=lambda p: Cached(p, 8, use_cache=True))
    assert other_draw.calls == 1 and third[-1]["answer"] == "A different run."


def wait(client, rid, status="done", tries=200):
    for _ in range(tries):
        s = client.get(f"/api/runs/{rid}").json()
        if s["status"] == status:
            return s
        time.sleep(0.02)
    raise AssertionError(f"run {rid} never reached {status}: {s['status']}")


def test_runs_through_the_api(monkeypatch):
    monkeypatch.setattr(providers, "override", Scripted({1: GOOD, 2: GOOD}))
    client = TestClient(app)
    assert all(v["ok"] for v in client.get("/api/models").json().values())
    p = client.post("/api/projects", json={"template": "bookshop"}).json()
    r = client.post("/api/runs", json={"graph": p["graph"], "project_id": p["id"]}).json()
    s = wait(client, r["id"])
    assert s["events"][-1]["stop_reason"] == "answered" and s["partial"] is None
    more = client.get(f"/api/runs/{r['id']}?since=5").json()["events"]
    assert more[0]["seq"] == 5
    r2 = client.post("/api/runs", json={"graph": p["graph"], "project_id": p["id"]}).json()
    assert r2["draw"] == r["draw"] + 1                               # each press of ▶ is a fresh draw
    wait(client, r2["id"])
    assert [x["id"] for x in client.get(f"/api/projects/{p['id']}/runs").json()] == [r2["id"], r["id"]]
    bad = client.post("/api/runs", json={"graph": {"nodes": [], "edges": []}})
    assert bad.status_code == 400 and "Add a Task" in bad.json()["detail"]
    client.delete(f"/api/projects/{p['id']}")


def test_a_human_check_waits_for_an_answer_through_the_api(monkeypatch):
    monkeypatch.setattr(providers, "override", Scripted({1: [Reply(text="Sorry, I can't.")]}))
    client = TestClient(app)
    g = with_router(bookshop())
    r = client.post("/api/runs", json={"graph": g, "draw": 1}).json()
    s = wait(client, r["id"], "waiting")
    assert s["waiting"] == "h"
    assert client.post(f"/api/runs/{r['id']}/answer", json={"approve": True}).json() == {"ok": True}
    s = wait(client, r["id"])
    assert [e for e in s["events"] if e["type"] == "human"][0]["approved"] is True
    assert s["events"][-1]["stop_reason"] == "answered"


def test_stopping_a_run(monkeypatch):
    monkeypatch.setattr(providers, "override", Scripted({1: [Reply(text="Sorry")]}))
    client = TestClient(app)
    r = client.post("/api/runs", json={"graph": with_router(bookshop()), "draw": 1}).json()
    wait(client, r["id"], "waiting")
    client.post(f"/api/runs/{r['id']}/stop")
    assert wait(client, r["id"])["events"][-1]["stop_reason"] == "stopped"
