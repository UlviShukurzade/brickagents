"""Ten runs of a design: draws, the cache, the tree, checks, stopping and answering."""

import time

from fastapi.testclient import TestClient

from brickagents import providers
from brickagents.providers import Reply, Scripted
from brickagents.runtime.checks import check, describe
from brickagents.templates import TEMPLATES, graph_for
from brickagents.trajectory import moves_of, paths, tree
from brickagents.server import app

client = TestClient(app)


def call(name, **args):
    return {"name": name, "arguments": args}


LOOKS_UP = [Reply(tool_calls=[call("search_shelf", query="Le Guin")]), Reply(text="Together €22.49.")]
GUESSES = [Reply(text="About €20, I think.")]
LOOPS = [Reply(tool_calls=[call("calculator", expression="1+1")])]


def scripts(n=10):
    """Draws 1–7 look it up and get it right, 8–9 guess, 10 loops until the turn limit."""
    return {d: LOOKS_UP if d <= 7 else GUESSES if d <= 9 else LOOPS for d in range(1, n + 1)}


def wait_batch(bid, tries=400):
    for _ in range(tries):
        s = client.get(f"/api/batches/{bid}").json()
        if s["status"] == "done":
            return s
        time.sleep(0.02)
    raise AssertionError("the batch never finished")


def start(graph, **kw):
    r = client.post("/api/batches", json={"graph": graph, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_checks():
    expect = {"contains_any": ["22.49"], "must_call": ["search_shelf"]}
    assert check(expect, "It's €22,49.", ["search_shelf"]) == {"passed": True, "reasons": []}
    assert check(expect, "About 20", []) == {"passed": False, "reasons": [
        "the answer doesn't contain 22.49", "it never used search_shelf"]}
    assert check(None, "x", []) == {"passed": None, "reasons": []}
    assert describe(expect) == "Right if the answer contains 22.49 and it uses search_shelf."


def test_ten_runs_split_and_the_same_draws_come_back_from_the_recording(monkeypatch):
    model = Scripted(scripts())
    monkeypatch.setattr(providers, "override", model)
    g = graph_for(TEMPLATES[0])
    checks = {"expect": TEMPLATES[0]["expect"]}
    b = start(g, n=10, checks=checks)
    assert [r["draw"] for r in b["runs"]] == list(range(1, 11)) and b["offset"] == 0
    s = wait_batch(b["id"])
    runs = [r["events"] for r in s["runs"]]
    ends = [r[-1] for r in runs]
    assert sum(e["passed"] for e in ends) == 7
    assert ends[7]["reasons"] == ["the answer doesn't contain 22.49", "it never used search_shelf"]
    assert ends[9]["stop_reason"] == "turn_limit" and ends[9]["reasons"] == ["it hit the turn limit"]
    assert paths(runs) == {"search_shelf > answer": 7, "answer": 2, "calculator×8": 1}
    t = tree(runs)
    assert [(c["label"], len(c["runs"])) for c in t["children"]] == [("search_shelf", 7), ("answer", 2), ("calculator", 1)]
    calls = model.calls

    # the same design again: the same ten tries, straight from the recording, no model calls
    again = wait_batch(start(g, n=10, checks=checks)["id"])
    assert model.calls == calls
    assert tree([r["events"] for r in again["runs"]]) == t
    assert all(e["cached"] for r in again["runs"] for e in r["events"] if e["type"] == "model_call_finished")

    # new tries: the next draws, which the model really answers
    fresh = start(g, n=3, fresh=True)
    assert fresh["offset"] == 10 and [r["draw"] for r in fresh["runs"]] == [11, 12, 13]
    wait_batch(fresh["id"])
    assert model.calls > calls


def test_a_seeded_model_gives_the_same_tree_every_time(monkeypatch):
    """The same draws give the same runs, from the model itself (not only from the recording)."""
    from brickagents import db
    g = graph_for(TEMPLATES[2])
    replies = {d: [Reply(text=f"€76.23 ({d})")] if d % 3 else
               [Reply(tool_calls=[call("calculator", expression="84*0.75*1.21")]), Reply(text="€76.23")] for d in range(1, 11)}
    trees = []
    for _ in range(2):
        db.execute("DELETE FROM cache")                       # make the model answer again, live
        model = Scripted(replies)
        monkeypatch.setattr(providers, "override", model)
        s = wait_batch(start(g, n=10)["id"])
        assert model.calls > 0
        trees.append(tree([r["events"] for r in s["runs"]]))
    assert trees[0] == trees[1]
    assert sorted((c["label"], len(c["runs"])) for c in trees[0]["children"]) == [("answer", 7), ("calculator", 3)]


def test_moves_fold_repeats():
    events = [{"type": "model_call_finished", "tool_calls": [call("a")]} for _ in range(3)] + \
             [{"type": "model_call_finished", "tool_calls": []}]
    assert moves_of(events) == [("a", 3), ("answer", 1)]


def test_stopping_a_batch_stops_the_queued_runs_too(monkeypatch):
    slow = Scripted(scripts())
    orig = slow.chat

    def chat(*a, **k):
        time.sleep(0.05)
        return orig(*a, **k)

    slow.chat = chat
    monkeypatch.setattr(providers, "override", slow)
    b = start(graph_for(TEMPLATES[0]), n=10, fresh=True)
    client.post(f"/api/batches/{b['id']}/stop")
    s = wait_batch(b["id"])
    reasons = [r["events"][-1]["stop_reason"] if r["events"] else "stopped" for r in s["runs"]]
    assert reasons.count("stopped") >= 6          # four could be running; the queued ones never start


def test_runs_wait_one_at_a_time_on_a_local_model(monkeypatch):
    # with a real local model only two run at once; the others wait in the queue
    from brickagents import jobs
    monkeypatch.setattr(providers, "override", None)
    assert jobs.slots_for(graph_for(TEMPLATES[0])) is jobs._SLOTS["local"]
    g = graph_for(TEMPLATES[0])
    next(n for n in g["nodes"] if n["type"] == "Model")["params"]["provider"] = "openai"
    assert jobs.slots_for(g) is jobs._SLOTS["cloud"]
