"""Tests (the Test tab): saving them, running each n times, and where each failure goes."""

import time

from fastapi.testclient import TestClient

from brickagents import providers
from brickagents.providers import Reply, Scripted
from brickagents.runtime.runner import run_to_list
from brickagents.templates import get_template, graph_for
from brickagents.server import app
from brickagents.testing import classify, clean_test, summary

client = TestClient(app)

SEARCH = {"name": "search_shelf", "arguments": {"query": "Dune"}}
CALC = {"name": "calculator", "arguments": {"expression": "2*12.99*0.85"}}
BOOK = {"contains_any": ["22.49"], "must_call": ["search_shelf"]}


def shop():
    return graph_for(get_template("bookshop"))


def run(script, checks=BOOK, graph=None):
    events = run_to_list(graph or shop(), provider_for=lambda p: Scripted({1: script}), expect=checks)
    return classify(events, checks)


def test_a_right_run_passes():
    r = run([Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC]), Reply(text="That's 22.08... no, 22.49.")])
    assert r == {"passed": True, "group": None, "turn": None, "brick": None, "why": "Right."}


def test_answering_without_a_tool_is_no_tool_at_the_turn_it_answered():
    r = run([Reply(text="About 25 euros.")])
    assert (r["passed"], r["group"], r["turn"], r["brick"]) == (False, "no_tool", 1, "model")
    assert r["why"] == "It answered without using search_shelf."


def test_a_call_written_as_text_says_so():
    r = run([Reply(text='{"name": "search_shelf", "arguments": {"query": "Dune"}}')])
    assert r["group"] == "no_tool" and "out as text" in r["why"]


def test_the_wrong_answer_is_pinned_to_the_final_turn():
    r = run([Reply(tool_calls=[SEARCH]), Reply(text="It costs 25.98.")])
    assert (r["group"], r["turn"], r["brick"]) == ("wrong_answer", 2, "model")
    assert r["why"] == "The answer doesn't contain 22.49. It said “It costs 25.98.”"


def test_a_banned_tool_is_the_wrong_tool_at_the_turn_it_was_used():
    r = run([Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC]), Reply(text="22.49")],
            checks={**BOOK, "must_not_call": ["calculator"]})
    assert (r["group"], r["turn"], r["brick"]) == ("wrong_tool", 2, "model")   # the model chose it


def test_asking_again_and_again_is_looped_and_otherwise_the_limit():
    r = run([Reply(tool_calls=[SEARCH])])
    assert (r["group"], r["turn"], r["brick"]) == ("looped", 2, "model")
    assert r["why"] == 'It asked for search_shelf(query: "Dune") again and again: 8 times with the same inputs.'
    g = shop()
    next(n for n in g["nodes"] if n["type"] == "Stop")["params"]["max_turns"] = 2
    r = run([Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC])], graph=g)
    assert (r["group"], r["turn"], r["brick"]) == ("limit", 2, "stop")     # the Stop brick holds the limit


def test_too_many_turns_for_the_test():
    r = run([Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC]), Reply(text="22.49")], checks={**BOOK, "max_turns": 2})
    assert (r["passed"], r["group"]) == (False, "limit") and r["why"] == "It took 3 turns; the test allows 2."
    assert r["brick"] == "model"      # the test's own limit is on no brick: it goes on the model that took the turns


def test_exact_answers_ignore_case_spacing_and_the_full_stop():
    r = run([Reply(tool_calls=[SEARCH]), Reply(text=" 22.49. ")], checks={"exact": "22.49", "must_call": ["search_shelf"]})
    assert r["passed"] is True


def test_a_broken_run_is_neither_right_nor_wrong():
    class Down(Scripted):
        def chat(self, *a, **k):
            raise providers.ProviderError("LM Studio isn't running.")
    events = run_to_list(shop(), provider_for=lambda p: Down({}), expect=BOOK)
    r = classify(events, BOOK)
    assert (r["passed"], r["group"]) == (None, "broke") and "isn't running" in r["why"]
    assert r["brick"] == "model"


def test_summary_marks_flaky_tests():
    runs = [{"passed": True, "group": None}] * 7 + [{"passed": False, "group": "wrong_answer"}] * 2 + [{"passed": None, "group": "broke"}]
    s = summary(runs)
    assert (s["passed"], s["judged"], s["flaky"]) == (7, 9, True)
    assert [(g["group"], g["count"]) for g in s["groups"]] == [("broke", 1), ("wrong_answer", 2)]
    assert summary([{"passed": True, "group": None}] * 3)["flaky"] is False


def test_clean_test_needs_a_task_and_a_check():
    t = clean_test({"task": " Price of two Dunes? ", "checks": {"contains_any": "22.49\n22,49\n", "max_turns": "4", "exact": ""}})
    assert t["task"] == "Price of two Dunes?" and t["checks"] == {"contains_any": ["22.49", "22,49"], "max_turns": 4}
    for bad in ({"task": "", "checks": BOOK}, {"task": "x", "checks": {}}):
        try:
            clean_test(bad)
            raise AssertionError("expected an error")
        except ValueError:
            pass


def test_the_api_saves_runs_and_remembers_tests():
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    project = client.get(f"/api/projects/{pid}").json()
    assert [t["task"] for t in project["tests"]] == [get_template("bookshop")["task"]]
    t2 = client.post(f"/api/projects/{pid}/tests", json={"name": "Never the calculator", "task": "How much is one Dune?",
                                                         "checks": {"must_not_call": ["calculator"]}}).json()
    assert client.post(f"/api/projects/{pid}/tests", json={"task": "x", "checks": {}}).status_code == 400
    # the editor's autosave doesn't lose them
    client.put(f"/api/projects/{pid}", json={"name": "Renamed", "graph": project["graph"]})
    assert len(client.get(f"/api/projects/{pid}").json()["tests"]) == 2

    providers.override = Scripted({d: [Reply(tool_calls=[SEARCH]), Reply(text="22.49" if d % 2 else "25.98")]
                                   for d in range(1, 5)})
    try:
        s = client.post(f"/api/projects/{pid}/tests/run", json={"graph": project["graph"], "n": 4}).json()
        for _ in range(100):
            if s["status"] == "done":
                break
            time.sleep(0.05)
            s = client.get(f"/api/suites/{s['id']}").json()
    finally:
        providers.override = None
    first, second = s["tests"]
    assert [r["passed"] for r in first["runs"]] == [True, False, True, False] and first["flaky"]
    assert first["groups"] == [{"group": "wrong_answer", "label": "The answer is wrong", "count": 2}]
    assert second["passed"] == 4 and not second["flaky"]
    # the results are kept with the project, for this design
    saved = client.get(f"/api/projects/{pid}").json()["results"]
    design = client.post("/api/analyze", json=project["graph"]).json()["design"]
    assert saved[first["test"]]["design"] == design and saved[t2["id"]]["passed"] == 4
    # a dot opens its run
    run = client.get(f"/api/runs/{first['runs'][1]['run_id']}").json()
    assert run["events"][0]["task_text"] == get_template("bookshop")["task"]
    # editing a test forgets its old results
    client.put(f"/api/projects/{pid}/tests/{t2['id']}", json={"checks": {"must_not_call": ["search_shelf"]}})
    assert t2["id"] not in client.get(f"/api/projects/{pid}").json()["results"]
    client.delete(f"/api/projects/{pid}/tests/{t2['id']}")
    assert len(client.get(f"/api/projects/{pid}").json()["tests"]) == 1


def test_words_with_a_comma_match_themselves():
    from brickagents.runtime.checks import check
    assert check({"contains_any": ["Paris, France"]}, "Fly to Paris, France.", [])["passed"] is True
    assert check({"contains_any": ["22,49"]}, "It costs 22,49 euros.", [])["passed"] is True
    assert check({"contains_any": ["22,49"]}, "It costs 22.49 euros.", [])["passed"] is True


def test_saves_landing_at_once_dont_undo_each_other():
    import threading
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    graph = client.get(f"/api/projects/{pid}").json()["graph"]
    errors = []

    def add(i):
        r = client.post(f"/api/projects/{pid}/tests", json={"name": f"t{i}", "task": f"Task {i}", "checks": {"contains_any": ["x"]}})
        if r.status_code != 200:
            errors.append(r.text)

    def autosave(i):
        client.put(f"/api/projects/{pid}", json={"name": f"Name {i}", "graph": graph})

    threads = [threading.Thread(target=f, args=(i,)) for i in range(15) for f in (add, autosave)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(client.get(f"/api/projects/{pid}").json()["tests"]) == 16       # the template's own + 15


def test_no_tool_points_at_the_model_that_had_tools():
    # a first Model with no tools hands over to a second one that has the shop's tools and answers from its head
    g = shop()
    m = next(n for n in g["nodes"] if n["id"] == "model")
    g["nodes"].append({**m, "id": "first", "params": {**m["params"], "instructions": "Pass the question on."}})
    g["edges"] = [e for e in g["edges"] if not (e["source"] == "task")]
    g["edges"] += [{"id": "t", "source": "task", "sourceHandle": "next", "target": "first", "targetHandle": "in"},
                   {"id": "f", "source": "first", "sourceHandle": "answer", "target": "model", "targetHandle": "in"}]
    events = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(text="Two Dunes, please price them."),
                                                                  Reply(text="About 25 euros.")]}), expect=BOOK)
    r = classify(events, BOOK)
    assert (r["group"], r["turn"], r["brick"]) == ("no_tool", 2, "model")      # not "first", which had no tools


def test_a_local_specialist_makes_the_run_local():
    from brickagents.jobs import _SLOTS, slots_for
    g = graph_for(get_template("specialist"))
    next(n for n in g["nodes"] if n["id"] == "model")["params"]["provider"] = "openai"
    assert slots_for(g) is _SLOTS["local"]
    next(n for n in g["nodes"] if n["id"] == "expert")["params"]["provider"] = "anthropic"
    assert slots_for(g) is _SLOTS["cloud"]


def test_a_loop_is_one_call_made_three_times_not_any_repeats():
    a = {"name": "search_shelf", "arguments": {"query": "Dune"}}
    b = {"name": "calculator", "arguments": {"expression": "2*12.99"}}
    g = shop()
    next(n for n in g["nodes"] if n["type"] == "Stop")["params"]["max_turns"] = 5
    script = [Reply(tool_calls=[a]), Reply(tool_calls=[b]), Reply(tool_calls=[a]), Reply(tool_calls=[b]),
              Reply(tool_calls=[{"name": "calculator", "arguments": {"expression": "3*12.99"}}])]
    assert run(script, graph=g)["group"] == "limit"           # each call made twice: not a loop
    r = run([Reply(tool_calls=[a])], graph=g)
    assert (r["group"], r["turn"]) == ("looped", 2) and "5 times" in r["why"]


def test_wrong_inputs_are_their_own_group_at_the_turn_it_tried():
    bad = {"name": "search_shelf", "arguments": {"title": "Dune"}}
    r = run([Reply(tool_calls=[bad]), Reply(tool_calls=[bad]), Reply(text="About 25.")])
    assert (r["group"], r["turn"], r["brick"]) == ("bad_input", 1, "tool-search_shelf")   # the tool that refused
    assert r["why"] == "It asked for search_shelf(title: \"Dune\"), but missing the input 'query', so the tool never ran."


def test_a_wrong_answer_stays_a_wrong_answer_when_the_test_needs_no_tool():
    r = run([Reply(text="Hi there")], checks={"exact": "hello"})
    assert r["group"] == "wrong_answer" and r["why"].endswith("It said “Hi there” without using a tool.")


def test_stopping_a_test_run_keeps_the_results_from_before():
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    graph = client.get(f"/api/projects/{pid}").json()["graph"]

    class Slow(Scripted):
        delay = 0.0

        def chat(self, *a, **k):
            time.sleep(self.delay)
            return super().chat(*a, **k)

    def wait(s):
        for _ in range(400):
            if s["status"] == "done":
                return s
            time.sleep(0.05)
            s = client.get(f"/api/suites/{s['id']}").json()
        return s

    providers.override = Slow({d: [Reply(tool_calls=[SEARCH]), Reply(text="22.49")] for d in range(1, 21)})
    try:
        wait(client.post(f"/api/projects/{pid}/tests/run", json={"graph": graph, "n": 10}).json())
        before = client.get(f"/api/projects/{pid}").json()["results"]
        Slow.delay = 0.3
        s = client.post(f"/api/projects/{pid}/tests/run", json={"graph": graph, "n": 10, "fresh": True}).json()
        time.sleep(0.1)
        client.post(f"/api/suites/{s['id']}/stop")
        s = wait(client.get(f"/api/suites/{s['id']}").json())
        time.sleep(0.5)
    finally:
        providers.override = None
    assert s["stopped"] is True
    assert {x["why"] for t in s["tests"] for x in t["runs"]} <= {"Stopped before it finished.", "Stopped before it started.", "Right."}
    assert client.get(f"/api/projects/{pid}").json()["results"] == before


def test_refused_and_unknown_calls_land_in_the_right_group():
    calc_bad = {"name": "calculator", "arguments": {"expr": "2*12.99"}}
    r = run([Reply(tool_calls=[calc_bad]), Reply(text="About 25.")])
    assert r["group"] == "wrong_tool" and r["why"].startswith("It never asked for search_shelf. It asked for calculator(")
    r = run([Reply(tool_calls=[{"name": "lookup_price", "arguments": {"q": "x"}}]), Reply(text="About 25.")],
            checks={"must_call": ["lookup_price"]})
    assert r["group"] == "wrong_tool" and "no tool by that name" in r["why"]
    r = run([Reply(tool_calls=[{"name": "nope", "arguments": {}}]), Reply(text="About 25.")])
    assert r["group"] == "wrong_tool" and r["why"] == "It asked for nope, which isn't one of its tools."


def test_asking_again_for_what_was_refused_is_a_loop():
    r = run([Reply(tool_calls=[{"name": "search_shelf", "arguments": {"title": "Dune"}}])])
    assert (r["group"], r["turn"]) == ("looped", 2)
    assert "8 times, refused each time (missing the input 'query')" in r["why"]
    r = run([Reply(tool_calls=[{"name": "nope", "arguments": {}}])], checks={"contains_any": ["22.49"]})
    assert r["group"] == "looped" and "there is no tool called 'nope'" in r["why"]


def test_stop_after_the_run_already_finished_changes_nothing():
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    graph = client.get(f"/api/projects/{pid}").json()["graph"]
    providers.override = Scripted({d: [Reply(tool_calls=[SEARCH]), Reply(text="22.49")] for d in range(1, 21)})
    try:
        s = client.post(f"/api/projects/{pid}/tests/run", json={"graph": graph, "n": 3}).json()
        for _ in range(100):
            if client.get(f"/api/projects/{pid}").json().get("results"):
                break
            time.sleep(0.05)
        assert client.post(f"/api/suites/{s['id']}/stop").json()["stopped"] is False
        st = client.get(f"/api/suites/{s['id']}").json()
    finally:
        providers.override = None
    assert st["status"] == "done" and st["stopped"] is False


def test_renaming_a_test_keeps_its_results_and_changing_it_drops_them():
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    graph = client.get(f"/api/projects/{pid}").json()["graph"]
    providers.override = Scripted({d: [Reply(tool_calls=[SEARCH]), Reply(text="22.49")] for d in range(1, 21)})
    try:
        s = client.post(f"/api/projects/{pid}/tests/run", json={"graph": graph, "n": 2}).json()
        for _ in range(100):
            if client.get(f"/api/projects/{pid}").json().get("results"):
                break
            time.sleep(0.05)
    finally:
        providers.override = None
    tid = s["tests"][0]["test"]
    client.put(f"/api/projects/{pid}/tests/{tid}", json={"name": "A new name"})
    assert tid in client.get(f"/api/projects/{pid}").json()["results"]
    client.put(f"/api/projects/{pid}/tests/{tid}", json={"checks": {"contains_any": ["23"]}})
    assert tid not in client.get(f"/api/projects/{pid}").json()["results"]


def test_a_specialist_nothing_asks_doesnt_change_where_the_run_goes():
    from brickagents.jobs import _SLOTS, slots_for
    g = shop()
    next(n for n in g["nodes"] if n["type"] == "Model")["params"]["provider"] = "openai"
    g["nodes"].append({"id": "lonely", "type": "Specialist", "params": {"provider": "lmstudio", "model": "x", "name": "lonely"}})
    assert slots_for(g) is _SLOTS["cloud"]


def test_each_failure_lands_on_the_brick_it_went_wrong_on():
    # two Stops: the lower limit ends the run, so that Stop gets it
    g = shop()
    g["nodes"].append({"id": "stop2", "type": "Stop", "position": {"x": 0, "y": 0}, "params": {"max_turns": 3}})
    g["edges"].append({"id": "x", "source": "model", "sourceHandle": "answer", "target": "stop2", "targetHandle": "in"})
    events = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC])]}),
                         expect=BOOK)
    assert classify(events, BOOK, graph=g)["brick"] == "stop2"
    assert classify(events, BOOK)["brick"] is None        # without the design, two Stops can't be told apart

    # a specialist going round in circles: on the specialist, not on the model that asked it
    from test_specialists import ASK, Two, design
    g = design()
    loop = Reply(tool_calls=[{"name": "get_weather", "arguments": {"city": "Lisbon", "day": "Saturday"}}])
    events = run_to_list(g, provider_for=lambda p: Two([ASK, Reply(text="Museum.")], [loop]),
                         expect={"contains_any": ["museum"]})
    r = classify(events, {"contains_any": ["museum"]}, graph=g)
    assert (r["group"], r["brick"]) == ("looped", "expert")


def test_a_test_run_says_where_each_try_went_wrong():
    from brickagents.jobs import Suite

    class J:
        def __init__(self, events, graph):
            import threading
            self.id, self.draw, self.status, self.events, self.graph, self.lock = "j1", 1, "done", events, graph, threading.Lock()

    class B:
        def __init__(self, jobs):
            self.jobs = jobs

    g = shop()
    next(n for n in g["nodes"] if n["type"] == "Stop")["params"]["max_turns"] = 2
    events = run_to_list(g, provider_for=lambda p: Scripted({1: [Reply(tool_calls=[SEARCH]), Reply(tool_calls=[CALC])]}),
                         expect=BOOK)
    suite = Suite(None, "d", [{"id": "t1", "checks": BOOK}], [B([J(events, g)])])
    (res,) = suite.results()
    assert (res["runs"][0]["group"], res["runs"][0]["brick"]) == ("limit", "stop")


def test_a_specialists_own_tool_left_unused_lands_on_the_specialist():
    from test_specialists import ASK, Two, design
    g = design()
    checks = {"contains_any": ["museum"], "must_call": ["get_weather"]}
    events = run_to_list(g, provider_for=lambda p: Two([ASK, Reply(text="Museum.")], [Reply(text="Sunny, go to the beach.")]),
                         expect=checks)
    r = classify(events, checks, graph=g)
    assert (r["group"], r["brick"]) == ("wrong_tool", "expert")   # the planner did ask; the expert never looked it up


def test_a_model_that_cant_be_reached_breaks_on_its_own_brick():
    from test_specialists import PLANNER, Two, design
    g = design()

    def no_key(name):
        def provider_for(p):
            if p.get("name") == name or (name == "model" and not p.get("name")):
                raise providers.ProviderError("There's no API key for that provider.")
            return Two(PLANNER, [Reply(text="Rain.")])
        return provider_for

    for who, brick in (("weather_expert", "expert"), ("model", "model")):
        events = run_to_list(g, provider_for=no_key(who), expect={"contains_any": ["museum"]})
        r = classify(events, {"contains_any": ["museum"]}, graph=g)
        assert (r["group"], r["brick"]) == ("broke", brick), who
