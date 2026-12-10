"""A Check: looks at an answer; if it fails, the reason goes back to the model and it tries again."""

from __future__ import annotations

from test_conversation import Listener

from brickagents.bricks import defaults
from brickagents.graph import analyze
from brickagents.providers import Reply
from brickagents.runtime.fork import state_before
from brickagents.runtime.runner import run_to_list
from brickagents.testing import classify


def design(retry=True, tries=2, start=("Task", "task", "Beach or museum on Saturday in Lisbon?"), **check):
    def node(nid, kind, **p):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **p}, "position": {"x": 0, "y": 0}}
    kind, key, text = start
    nodes = [node("start", kind, **{key: text}), node("model", "Model", instructions="Plan the day."),
             node("check", "Check", tries=tries, **(check or {"must_contain": "museum"})), node("stop", "Stop")]
    e = lambda i, s, sh, t, th: {"id": i, "source": s, "sourceHandle": sh, "target": t, "targetHandle": th}  # noqa: E731
    edges = [e("a", "start", "next", "model", "in"), e("b", "model", "answer", "check", "in"),
             e("c", "check", "pass", "stop", "in")]
    if retry:
        edges.append(e("d", "check", "retry", "model", "in"))
    return {"nodes": nodes, "edges": edges}


def test_a_failed_check_sends_the_reason_back_and_the_next_answer_passes():
    model = Listener([Reply(text="Go to the beach."), Reply(text="Go to the museum.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    checks = [e for e in events if e["type"] == "checked"]
    assert [(c["passed"], c["fails"], c["reason"]) for c in checks] == [(False, 1, "it doesn't contain “museum”"), (True, 1, "")]
    assert checks[0]["feedback"] == "Your answer wasn't accepted: it doesn't contain “museum”. Try again."
    assert model.sent[1][-2:] == [{"role": "assistant", "content": "Go to the beach."},
                                  {"role": "user", "content": checks[0]["feedback"]}]
    end = events[-1]
    assert (end["stop_reason"], end["answer"], end["brick"], end["turns"]) == ("answered", "Go to the museum.", "stop", 2)


def test_out_of_tries_the_run_ends_and_says_why():
    events = run_to_list(design(tries=2), provider_for=lambda p: Listener([Reply(text="Beach!")]),
                         expect={"contains_any": ["museum"]})
    end = events[-1]
    assert (end["stop_reason"], end["passed"], end["reasons"], end["turns"]) == (
        "check_failed", False, ["its answer never passed the Check"], 2)
    r = classify(events, {"contains_any": ["museum"]})
    assert (r["group"], r["turn"], r["brick"]) == ("wrong_answer", 2, "check")   # on the Check that never let it by
    assert r["why"] == "Its answer never passed the Check (twice): it doesn't contain “museum”."


def test_with_nothing_to_send_it_back_to_a_failure_ends_the_run():
    events = run_to_list(design(retry=False), provider_for=lambda p: Listener([Reply(text="Beach!")]))
    assert events[-1]["stop_reason"] == "check_failed" and events[-1]["turns"] == 1
    assert "feedback" not in next(e for e in events if e["type"] == "checked")


def test_a_model_can_judge_in_a_turn_of_its_own():
    model = Listener([Reply(text="Go to the beach."), Reply(text="No, it ignores the rain."),
                      Reply(text="The museum, since it rains."), Reply(text="Yes. It plans for the rain.")])
    events = run_to_list(design(checks="a model", question="Does it plan for the rain?"), provider_for=lambda p: model)
    judged = [e for e in events if e["type"] == "sent" and e.get("purpose") == "check"]
    assert [x["label"] for x in judged[0]["parts"]] == ["Instructions", "The answer"]
    assert model.sent[1][1] == {"role": "user", "content": "Go to the beach."}          # the judge sees only the answer
    checks = [e for e in events if e["type"] == "checked"]
    assert [(c["passed"], c["by"], c["reason"]) for c in checks] == [
        (False, "model", "it ignores the rain."), (True, "model", "It plans for the rain.")]
    assert events[-1]["answer"] == "The museum, since it rains." and events[-1]["turns"] == 4


def test_running_again_remembers_the_feedback_and_the_tries_used():
    events = run_to_list(design(tries=3), provider_for=lambda p: Listener([Reply(text="Beach!")]))
    st = state_before(events, 2, "model")
    assert st["fails"] == {"check": 1}
    assert st["histories"]["model"][-1]["content"].startswith("Your answer wasn't accepted")
    again = Listener([Reply(text="Beach again."), Reply(text="Beach, still.")])
    forked = run_to_list(design(tries=3), provider_for=lambda p: again, resume={**st, "turn": 1})
    live = [e for e in forked if e["type"] == "checked" and not e.get("replayed")]
    assert [c["fails"] for c in live] == [2, 3] and forked[-1]["stop_reason"] == "check_failed"


def test_each_message_of_a_conversation_gets_fresh_tries():
    g = design(tries=1, start=("Conversation", "messages", "Beach or museum?\nAnd Sunday?"), retry=False)
    events = run_to_list(g, provider_for=lambda p: Listener([Reply(text="Museum."), Reply(text="The museum again.")]))
    assert [c["fails"] for c in events if c["type"] == "checked"] == [0, 0] and events[-1]["stop_reason"] == "answered"


def test_wiring_checks_for_a_check():
    assert analyze(design(must_contain="")).nodes["check"].error.startswith("Say what it checks")
    assert analyze(design(retry=False)).nodes["check"].warning.startswith("“try again” isn't connected")
    assert analyze(design(checks="a model", question="")).nodes["check"].error.startswith("Write the yes/no question")
    g = design()
    g["edges"] = [x for x in g["edges"] if x["sourceHandle"] != "pass"]
    assert analyze(g).nodes["check"].error == "Connect “pass”, so the run can go on."


def test_the_checks_message_is_labelled_as_the_checks():
    model = Listener([Reply(text="Go to the beach."), Reply(text="Go to the museum.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    second = [e for e in events if e["type"] == "sent"][1]
    assert [x["label"] for x in second["parts"]] == ["Instructions", "Task", "Its earlier reply", "Sent back by the Check"]


def test_a_reason_ending_in_a_full_stop_isnt_doubled():
    model = Listener([Reply(text="Beach."), Reply(text="No. It never says when."), Reply(text="Museum."), Reply(text="Yes.")])
    events = run_to_list(design(checks="a model", question="Does it say when?"), provider_for=lambda p: model)
    first = next(e for e in events if e["type"] == "checked")
    assert first["feedback"] == "Your answer wasn't accepted: it never says when. Try again."


def test_documents_are_searched_for_the_persons_message_on_a_retry_too():
    from brickagents.bricks import defaults as d
    g = design(must_contain="five days")
    g["nodes"].append({"id": "docs", "type": "Documents", "position": {"x": 0, "y": 0},
                       "params": {**d("Documents"), "documents": "A refund for an order takes five days.\n\nThe shop is closed on Saturday."}})
    g["edges"].append({"id": "k", "source": "docs", "sourceHandle": "out", "target": "model", "targetHandle": "knowledge"})
    g["nodes"][0]["params"]["task"] = "How long does a refund take?"
    events = run_to_list(g, provider_for=lambda p: Listener([Reply(text="A week."), Reply(text="Five days.")]))
    assert [e["found"] for e in events if e["type"] == "sent"] == [[0], [0]]       # the retry still finds the refund passage
