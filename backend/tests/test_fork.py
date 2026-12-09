"""Running again from a turn: the history before it is rebuilt exactly, and only the turns after it call the model."""

import time

from fastapi.testclient import TestClient

from brickagents import providers
from brickagents.providers import Reply, Scripted
from brickagents.recorder import Cached
from brickagents.runtime.context import build, keep
from brickagents.runtime.fork import ForkError, apply_edits, state_before
from brickagents.runtime.runner import run_to_list
from brickagents.server import app
from brickagents.templates import TEMPLATES, graph_for

client = TestClient(app)


def call(name, **args):
    return {"name": name, "arguments": args}


THREE_TURNS = [Reply(tool_calls=[call("search_shelf", query="Le Guin")]),
               Reply(tool_calls=[{"name": "calculator", "arguments": '{"expression": "9.99 + 12.50"}'}]),
               Reply(text="Together they cost €22.49.")]


class Listening(Scripted):
    """A scripted model that remembers exactly what it was sent."""

    def __init__(self, scripts):
        super().__init__(scripts)
        self.sent = []

    def chat(self, messages, tools, **kw):
        self.sent.append([dict(m) for m in messages])
        return super().chat(messages, tools, **kw)


def bookshop():
    return graph_for(TEMPLATES[0])


def test_the_rebuilt_history_is_exactly_what_the_model_was_sent():
    model = Listening({1: THREE_TURNS})
    events = run_to_list(bookshop(), provider_for=lambda p: model)
    params = next(n for n in bookshop()["nodes"] if n["id"] == "model")["params"]
    for turn in (1, 2, 3):
        st = state_before(events, turn, "model")
        assert st["brick"] == "model"
        messages, _, _ = build(params["instructions"], [], st["histories"]["model"], None)
        assert messages[1:] == model.sent[turn - 1][1:]          # everything after the instructions
    st = state_before(events, 3, "model")
    assert st["called"] == ["search_shelf", "calculator"]
    assert [e["type"] for e in st["prefix"]][:3] == ["step_started", "sent", "model_call_finished"]


def test_a_fork_with_a_change_only_calls_the_model_from_that_turn():
    model = Scripted({1: THREE_TURNS})
    events = run_to_list(bookshop(), provider_for=lambda p: model)
    st = state_before(events, 2, "model")
    hist = st["histories"]["model"]
    assert [m["role"] for m in hist] == ["user", "assistant", "tool"]
    changed = apply_edits(st, [{"index": 2, "text": '- "A Wizard of Earthsea" by Ursula K. Le Guin: €9.99, in stock'}])
    again = Scripted({1: [THREE_TURNS[1], Reply(text="Just one: €9.99.")]})
    forked = run_to_list(bookshop(), provider_for=lambda p: again, resume={**changed, "turn": 1, "edits": []})
    assert again.calls == 2                                       # turns 2 and 3; turn 1 came back as it was
    replayed = [e for e in forked if e.get("replayed")]
    assert [e["type"] for e in replayed] == ["step_started", "sent", "model_call_finished", "step_started", "tool_called"]
    tool = next(e for e in replayed if e["type"] == "tool_called")
    assert tool["edited"] and "Wizard" in tool["result"] and "Left Hand" not in tool["result"]
    assert forked[0]["from_turn"] == 2
    sent2 = next(e for e in forked if e["type"] == "sent" and not e.get("replayed"))
    assert sent2["turn"] == 2 and "Left Hand" not in sent2["parts"][-1]["text"]
    assert forked[-1]["answer"] == "Just one: €9.99." and forked[-1]["turns"] == 3


def test_a_fork_with_no_change_comes_back_from_the_recording():
    model = Scripted({4: THREE_TURNS})
    wrap = lambda p: Cached(p, 4, use_cache=True)  # noqa: E731
    events = run_to_list(bookshop(), draw=4, provider_for=lambda p: model, wrap=wrap)
    assert model.calls == 3
    st = state_before(events, 2, "model")
    forked = run_to_list(bookshop(), draw=4, provider_for=lambda p: model, wrap=wrap, resume={**st, "turn": 1})
    assert model.calls == 3                                       # nothing changed: no model call at all
    assert forked[-1]["answer"] == events[-1]["answer"]


def test_bad_forks_say_why():
    events = run_to_list(bookshop(), provider_for=lambda p: Scripted({1: THREE_TURNS}))
    try:
        state_before(events, 9, "model")
        raise AssertionError("expected an error")
    except ForkError as e:
        assert str(e) == "This run has no turn 9."
    try:
        apply_edits(state_before(events, 2, "model"), [{"index": 7, "text": "x"}])
        raise AssertionError("expected an error")
    except ForkError as e:
        assert "isn't in what the model was sent" in str(e)


def test_memory_keeps_what_fits():
    hist = [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "y" * 400},
            {"role": "user", "content": "z" * 40}]
    kept, cut = keep(hist, {"keep": "what fits"}, budget=130)
    assert [m["content"][0] for m in kept] == ["y", "z"] and len(cut) == 1
    _, parts, cut_parts = build("i", [], hist, {"keep": "what fits"}, limit=1024 + 30)
    assert [p["kind"] for p in cut_parts] == ["task", "history"] and parts[-1]["text"] == "z" * 40


def wait_batch(bid, tries=400):
    for _ in range(tries):
        s = client.get(f"/api/batches/{bid}").json()
        if s["status"] == "done":
            return s
        time.sleep(0.02)
    raise AssertionError("never finished")


def test_forking_a_template_recording_through_the_api(monkeypatch):
    monkeypatch.setattr(providers, "override", Scripted({d: [Reply(text="Plan a museum day.")] for d in range(1, 11)}))
    g = graph_for(TEMPLATES[1])                      # "Only what it's sent": weather → advice
    rec = client.get("/api/templates/weather/recordings").json()[0]
    source = {"template": "weather", "set": rec["id"], "draw": rec["runs"][0]["draw"]}
    t = client.post("/api/turn", json={"graph": g, "source": source, "turn": 2}).json()
    assert [m["label"] for m in t["messages"]] == ["Task", "Its earlier reply", "Result of get_weather"]
    sunny = "Lisbon, Saturday: sunny, 26°C, no wind."
    f = client.post("/api/fork", json={"graph": g, "source": source, "turn": 2, "n": 1,
                                       "edits": [{"index": 2, "text": sunny}]}).json()
    assert [r["draw"] for r in f["runs"]] == [source["draw"]]
    s = wait_batch(f["id"])
    events = s["runs"][0]["events"]
    assert events[0]["from_turn"] == 2 and events[0]["edits"] == [{"index": 2, "text": sunny}]
    live_sent = next(e for e in events if e["type"] == "sent" and not e.get("replayed"))
    assert live_sent["parts"][-1]["text"] == sunny
    ten = client.post("/api/fork", json={"graph": g, "source": source, "turn": 2, "n": 10, "edits": []}).json()
    assert [r["draw"] for r in ten["runs"]] == list(range(1, 11))
    wait_batch(ten["id"])
    assert client.post("/api/turn", json={"graph": g, "source": {"run_id": "nope"}, "turn": 1}).status_code == 404


def test_forking_inside_the_second_of_two_models():
    g = bookshop()
    model = next(n for n in g["nodes"] if n["id"] == "model")
    g["nodes"].append({"id": "writer", "type": "Model", "params": {**model["params"], "instructions": "Write it up."},
                       "position": {"x": 0, "y": 0}})
    g["edges"] = [e for e in g["edges"] if e["sourceHandle"] != "answer"]
    g["edges"] += [{"id": "a", "source": "model", "sourceHandle": "answer", "target": "writer", "targetHandle": "in"},
                   {"id": "b", "source": "writer", "sourceHandle": "answer", "target": "stop", "targetHandle": "in"}]
    pick = lambda p: Scripted({1: [Reply(text="You'll pay €22.49.")] if p["instructions"] == "Write it up."  # noqa: E731
                               else [Reply(text="NOTE: €22.49")]})
    events = run_to_list(g, provider_for=pick)
    st = state_before(events, 2, "model")
    assert st["brick"] == "writer" and st["histories"]["writer"] == [{"role": "user", "content": "NOTE: €22.49"}]
    changed = apply_edits(st, [{"index": 0, "text": "NOTE: €99"}])
    seen = []
    listen = lambda p: Listening({1: [Reply(text="ok")]}) if p["instructions"] != "Write it up." else seen.append(Listening({1: [Reply(text="You'll pay €99.")]})) or seen[-1]  # noqa: E731
    forked = run_to_list(g, provider_for=listen, resume={**changed, "turn": 1})
    assert seen[0].sent[0][1] == {"role": "user", "content": "NOTE: €99"}
    assert forked[-1]["answer"] == "You'll pay €99."
