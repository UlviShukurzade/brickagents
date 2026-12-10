"""Documents: the program searches them each turn and pastes the best passages into what the model is sent."""

from __future__ import annotations

from test_conversation import Listener

from brickagents.bricks import defaults
from brickagents.graph import analyze
from brickagents.providers import Reply
from brickagents.runtime.knowledge import passages, search, words
from brickagents.runtime.runner import run_to_list

SHOP = ("Dune costs 12.99 and is in stock.\n\nThe shop is closed on Sundays.\n\n"
        "Refunds take five days and need the receipt.\n\nWe deliver in Lisbon and Porto.")


def design(start="Task", text="Is the shop open on Sundays?", docs=SHOP, top=2):
    def node(nid, kind, **p):
        return {"id": nid, "type": kind, "params": {**defaults(kind), **p}, "position": {"x": 0, "y": 0}}
    key = "messages" if start == "Conversation" else "task"
    nodes = [node("start", start, **{key: text}), node("model", "Model", instructions="You help at a bookshop."),
             node("docs", "Documents", documents=docs, top=top), node("stop", "Stop")]
    e = lambda i, s, sh, t, th: {"id": i, "source": s, "sourceHandle": sh, "target": t, "targetHandle": th}  # noqa: E731
    return {"nodes": nodes, "edges": [e("a", "start", "next", "model", "in"), e("b", "docs", "out", "model", "knowledge"),
                                      e("c", "model", "answer", "stop", "in")]}


def test_passages_are_paragraphs_and_the_search_counts_shared_words():
    pool = passages(SHOP)
    assert len(pool) == 4 and pool[1] == "The shop is closed on Sundays."
    assert words("Is the shop open on Sundays?") == {"shop", "open", "sundays"}
    assert search(pool, "Is the shop open on Sundays?", 2) == [(1, "The shop is closed on Sundays.")]
    assert search(pool, "How long do refunds take? I have the receipt.", 1) == [(2, pool[2])]
    assert search(pool, "Tell me a joke", 2) == []


def test_the_model_is_sent_only_the_best_passages():
    model = Listener([Reply(text="No, it's closed on Sundays.")])
    events = run_to_list(design(), provider_for=lambda p: model)
    system = model.sent[0][0]["content"]
    assert system == ("You help at a bookshop.\n\nFrom the documents (the passages that best match the latest message):\n"
                      "[1] The shop is closed on Sundays.")
    assert "Refunds" not in system and "12.99" not in system
    sent = next(e for e in events if e["type"] == "sent")
    assert [x["label"] for x in sent["parts"]] == ["Instructions", "From the documents", "Task"]
    assert sent["found"] == [1]


def test_when_nothing_matches_the_model_is_told_so():
    model = Listener([Reply(text="Hello!")])
    events = run_to_list(design(text="Tell me a joke"), provider_for=lambda p: model)
    assert model.sent[0][0]["content"].endswith("From the documents: nothing matched this message.")
    assert next(e for e in events if e["type"] == "sent")["found"] == []


def test_each_message_of_a_conversation_is_searched_on_its_own():
    model = Listener([Reply(text="Yes, 12.99."), Reply(text="Five days.")])
    run_to_list(design(start="Conversation", text="How much is Dune?\nHow long do refunds take?"),
                provider_for=lambda p: model)
    assert "[1] Dune costs 12.99" in model.sent[0][0]["content"]
    assert "[1] Refunds take five days" in model.sent[1][0]["content"] and "Dune costs" not in model.sent[1][0]["content"]


def test_a_specialist_can_have_documents_too():
    from brickagents.templates import get_template, graph_for
    g = graph_for(get_template("specialist"))
    g["nodes"].append({"id": "docs", "type": "Documents", "position": {"x": 0, "y": 0},
                       "params": {**defaults("Documents"), "documents": "Lisbon: the beach is cold in winter."}})
    g["edges"].append({"id": "k", "source": "docs", "sourceHandle": "out", "target": "expert", "targetHandle": "knowledge"})
    assert analyze(g).ok
    ask = Reply(tool_calls=[{"name": "weather_expert", "arguments": {"request": "Is the Lisbon beach cold?"}}])
    model = Listener([ask, Reply(text="Cold in winter."), Reply(text="Museum.")])
    run_to_list(g, provider_for=lambda p: model)
    assert "[1] Lisbon: the beach is cold in winter." in model.sent[1][0]["content"]       # the expert's call
    assert "From the documents" not in model.sent[0][0]["content"]                         # not the planner's


def test_wiring_checks_for_documents():
    assert analyze(design(docs="  ")).nodes["docs"].error.startswith("Paste some text")
    g = design()
    g["edges"] = [x for x in g["edges"] if x["source"] != "docs"]
    assert analyze(g).nodes["docs"].warning.startswith("No model reads it")
    g = design()
    g["nodes"].append({**g["nodes"][2], "id": "docs2"})
    g["edges"].append({"id": "x", "source": "docs2", "sourceHandle": "out", "target": "model", "targetHandle": "knowledge"})
    assert analyze(g).nodes["model"].error == "One Documents brick per model: put all the text in one."


def test_accented_and_non_latin_words_count():
    pool = passages("Bakıda şənbə günü yağış yağacaq.\n\nВ Москве в субботу солнечно.")
    assert search(pool, "Şənbə günü Bakıda hava necədir?", 1) == [(0, pool[0])]
    assert search(pool, "Что в субботу в Москве?", 1) == [(1, pool[1])]


def test_why_this_tool_sends_what_the_run_sent_with_the_documents():
    from brickagents.runtime.fork import state_before
    from brickagents.runtime.runner import next_move
    from brickagents.providers import Provider

    class Key(Provider):
        name, model, base, extra = "k", "k", "", {}

        def __init__(self):
            self.sent = []

        def chat(self, messages, tools, **kw):
            self.sent.append(messages)
            return Reply(text="Closed on Sundays.")
    run_model, why_model = Key(), Key()
    events = run_to_list(design(), provider_for=lambda p: run_model)
    next_move(design(), state_before(events, 1, "model"), draw=1, provider_for=lambda p: why_model)
    assert why_model.sent[0] == run_model.sent[0]
