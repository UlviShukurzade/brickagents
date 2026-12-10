"""A Conversation: a person's messages, one after another, and the models remember the earlier ones."""

from __future__ import annotations

from brickagents.bricks import defaults
from brickagents.graph import analyze
from brickagents.providers import Provider, Reply
from brickagents.runtime.fork import state_before
from brickagents.runtime.runner import run_to_list

CHAT = ["Hi, I'm Ana. I'm allergic to peanuts.", "What should I cook tonight?", "And for dessert?"]


def chat_design(messages=CHAT, keep="everything", last=2, max_turns=8):
    def node(nid, kind, **p):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **p}, "position": {"x": 0, "y": 0}}
    nodes = [node("chat", "Conversation", messages="\n".join(messages)),
             node("model", "Model", instructions="You are a cooking helper."),
             node("memory", "Memory", keep=keep, last=last),
             node("stop", "Stop", max_turns=max_turns)]
    edges = [{"id": "a", "source": "chat", "sourceHandle": "next", "target": "model", "targetHandle": "in"},
             {"id": "b", "source": "memory", "sourceHandle": "out", "target": "model", "targetHandle": "memory"},
             {"id": "c", "source": "model", "sourceHandle": "answer", "target": "stop", "targetHandle": "in"}]
    return {"nodes": nodes, "edges": edges}


class Listener(Provider):
    """Answers in order, and keeps what it was sent each time."""
    name, model, base, extra = "listener", "listener", "", {}

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def chat(self, messages, tools, **kw):
        self.sent.append([dict(m) for m in messages])
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return Reply(text=r.text, tool_calls=[dict(c) for c in r.tool_calls])


ANSWERS = [Reply(text="Hi Ana!"), Reply(text="A tomato pasta."), Reply(text="Fruit salad.")]


def test_each_message_runs_and_the_model_remembers_the_earlier_ones():
    model = Listener(ANSWERS)
    events = run_to_list(chat_design(), provider_for=lambda p: model)
    said = [e for e in events if e["type"] == "user_said"]
    assert [(e["index"], e["message"], e["of"]) for e in said] == [(i, m, 3) for i, m in enumerate(CHAT)]
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["answer"] == "Fruit salad." and end["turns"] == 3
    assert end["brick"] == "stop"
    # the third call: everything said so far, in order
    assert [(m["role"], m["content"]) for m in model.sent[2]] == [
        ("system", "You are a cooking helper."), ("user", CHAT[0]), ("assistant", "Hi Ana!"),
        ("user", CHAT[1]), ("assistant", "A tomato pasta."), ("user", CHAT[2])]


def test_memory_keeping_the_last_messages_forgets_the_allergy():
    model = Listener(ANSWERS)
    run_to_list(chat_design(keep="last messages", last=2), provider_for=lambda p: model)
    third = model.sent[2]
    assert [m["content"] for m in third[1:]] == ["A tomato pasta.", CHAT[2]]
    assert not any("peanuts" in m["content"] for m in third)


def test_the_turn_limit_counts_each_message_on_its_own():
    lookups = [Reply(tool_calls=[{"name": "nope", "arguments": {}}]), Reply(text="ok")] * 3
    events = run_to_list(chat_design(max_turns=2), provider_for=lambda p: Listener(lookups))
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["turns"] == 6           # 2 turns for each of 3 messages
    events = run_to_list(chat_design(max_turns=1), provider_for=lambda p: Listener(lookups))
    assert events[-1]["stop_reason"] == "turn_limit" and events[-1]["turns"] == 1


def test_running_again_from_a_turn_in_the_middle_carries_on_with_the_next_messages():
    events = run_to_list(chat_design(), provider_for=lambda p: Listener(ANSWERS))
    st = state_before(events, 2, "model")
    assert st["exchange"] == 1 and st["turn0"] == 1
    assert [m["content"] for m in st["histories"]["model"]] == [CHAT[0], "Hi Ana!", CHAT[1]]
    again = Listener([Reply(text="A peanut-free curry."), Reply(text="Sorbet.")])
    forked = run_to_list(chat_design(), provider_for=lambda p: again, resume={**st, "turn": 1})
    live = [e for e in forked if not e.get("replayed")]
    assert [e["message"] for e in live if e["type"] == "user_said"] == [CHAT[2]]      # message 2 goes on, then 3
    assert forked[-1]["answer"] == "Sorbet." and len(again.sent) == 2
    assert [m["content"] for m in again.sent[1][1:]] == [CHAT[0], "Hi Ana!", CHAT[1], "A peanut-free curry.", CHAT[2]]


def test_a_tests_task_is_the_messages_one_per_line():
    model = Listener(ANSWERS)
    events = run_to_list(chat_design(), provider_for=lambda p: model, task="Hello\n\nWhat now?")
    assert [e["message"] for e in events if e["type"] == "user_said"] == ["Hello", "What now?"]
    assert events[0]["task_text"] == "Hello\nWhat now?"


def test_a_conversation_needs_messages_and_comes_alone():
    g = chat_design(messages=[])
    assert analyze(g).nodes["chat"].error == "Write what the person says, one message per line."
    g = chat_design()
    g["nodes"].append({"id": "task", "type": "Task", "params": {"task": "x"}, "position": {"x": 0, "y": 0}})
    a = analyze(g)
    assert a.nodes["task"].error == a.nodes["chat"].error == "Use one Task or one Conversation. Every run starts from a single place."


def test_a_single_task_run_has_no_conversation_steps():
    from brickagents.templates import get_template, graph_for
    events = run_to_list(graph_for(get_template("bookshop")), provider_for=lambda p: Listener([Reply(text="ok")]))
    assert not [e for e in events if e["type"] == "user_said"]


def test_the_turn_limit_failure_says_it_is_per_message():
    from brickagents.testing import classify
    loops = [Reply(text="Hi!"), Reply(tool_calls=[{"name": "nope", "arguments": {}}])]
    events = run_to_list(chat_design(max_turns=2), provider_for=lambda p: Listener(loops))
    r = classify(events, {"contains_any": ["x"]})
    assert r["why"] == "It was still going after 2 turns on message 2, the most the Stop brick allows for each message."


def test_running_again_into_a_message_that_was_removed_says_so():
    from fastapi.testclient import TestClient

    from brickagents.server import app
    client = TestClient(app)
    events = run_to_list(chat_design(), provider_for=lambda p: Listener(ANSWERS))
    from brickagents import db
    db.add_run({"id": "convrun", "project_id": None, "design": "d", "draw": 1, "model": "m", "provider": "p", "task": "",
                "dry_run": True})
    for e in events:
        db.add_event("convrun", e)
    db.finish_run("convrun", "done", "answered", 3)
    shorter = chat_design(messages=CHAT[:2])
    r = client.post("/api/fork", json={"graph": shorter, "source": {"run_id": "convrun"}, "turn": 3, "edits": []})
    assert r.status_code == 400 and "the Conversation now has 2 messages" in r.json()["detail"]


def test_the_backend_reads_conversation_and_check_events():
    from brickagents.events import parse
    from test_check import design as check_design
    events = run_to_list(chat_design(), provider_for=lambda p: Listener(ANSWERS))
    assert [e.type for e in parse(events)][:2] == ["run_started", "user_said"]
    events = run_to_list(check_design(), provider_for=lambda p: Listener([Reply(text="Museum.")]))
    assert "checked" in [e.type for e in parse(events)]
