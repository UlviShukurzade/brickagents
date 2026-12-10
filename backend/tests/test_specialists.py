"""A model that asks another model, like a tool: wiring, the nested run, the turn limit, forks."""

import copy

from brickagents.graph import analyze
from brickagents.providers import Reply, Scripted
from brickagents.runtime.fork import ForkError, apply_edits, state_before
from brickagents.runtime.runner import next_move, run_to_list
from brickagents.templates import get_template, graph_for


def design():
    return graph_for(get_template("specialist"))


def node(g, nid):
    return next(n for n in g["nodes"] if n["id"] == nid)


class Two(Scripted):
    """The planner asks the expert; the expert looks the forecast up and answers; the planner answers."""

    def __init__(self, planner, expert):
        super().__init__({1: [Reply()]})
        self.planner, self.expert = list(planner), list(expert)
        self.sent = {"planner": [], "expert": []}

    def chat(self, messages, tools, **kw):
        self.calls += 1
        who = "expert" if messages[0]["content"].startswith("You are a weather expert") else "planner"
        self.sent[who].append([dict(m) for m in messages])
        script = self.planner if who == "planner" else self.expert
        r = script.pop(0) if len(script) > 1 else script[0]
        return Reply(text=r.text, tool_calls=[dict(c) for c in r.tool_calls], prompt_tokens=40)


ASK = Reply(tool_calls=[{"name": "weather_expert", "arguments": {"request": "Weather in Lisbon on Saturday, for a beach day?"}}])
EXPERT = [Reply(tool_calls=[{"name": "get_weather", "arguments": {"city": "Lisbon", "day": "Saturday"}}]),
          Reply(text="Heavy rain all day: not a beach day.")]
PLANNER = [ASK, Reply(text="Rain is coming, so plan the museum.")]


def test_the_template_is_clean_and_the_expert_is_a_tool():
    a = analyze(design())
    assert a.ok, a.issues


def test_wiring_rules_for_specialists():
    g = design()
    node(g, "expert")["params"]["name"] = "weather expert"
    assert analyze(g).nodes["expert"].error.startswith("Give it a name to be asked by")
    # a specialist can't be wired like a Model: it has no flow ports
    g = design()
    g["edges"].append({"id": "x", "source": "expert", "sourceHandle": "answer", "target": "stop", "targetHandle": "in"})
    assert "x" in analyze(g).edges_bad
    # two specialists that ask each other
    g = design()
    g["nodes"].append({**node(g, "expert"), "id": "other", "params": {**node(g, "expert")["params"], "name": "other"}})
    g["edges"] += [{"id": "y", "source": "expert", "sourceHandle": "tools", "target": "other", "targetHandle": "asked"},
                   {"id": "z", "source": "other", "sourceHandle": "tools", "target": "expert", "targetHandle": "asked"}]
    assert "ask each other in a circle" in analyze(g).nodes["expert"].error
    g = design()
    node(g, "expert")["params"]["description"] = ""
    assert analyze(g).nodes["expert"].warning.startswith("Nothing under “What it's good at”")
    g = design()
    g["edges"] = [e for e in g["edges"] if e["target"] != "expert"]
    assert analyze(g).nodes["expert"].warning.startswith("No model asks it")


def test_the_expert_runs_its_own_loop_inside_the_planners_tool_call():
    model = Two(PLANNER, EXPERT)
    events = run_to_list(design(), provider_for=lambda p: model)
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["answer"] == "Rain is coming, so plan the museum."
    assert end["turns"] == 4 and end["called"] == ["get_weather", "weather_expert"]
    # the expert started fresh: it knew only what it was asked
    assert [m["role"] for m in model.sent["expert"][0]] == ["system", "user"]
    assert model.sent["expert"][0][1]["content"] == "Weather in Lisbon on Saturday, for a beach day?"
    # and the planner got the expert's answer back as a tool result
    assert model.sent["planner"][1][-1] == {"role": "tool", "tool_call_id": "call_1_0", "name": "weather_expert",
                                            "content": "Heavy rain all day: not a beach day."}
    sent = [e for e in events if e["type"] == "sent"]
    assert [(e["brick"], e["thread"], e["parent"]) for e in sent] == [
        ("model", "model", None), ("expert", "expert#1", "call_1_0"), ("expert", "expert#1", "call_1_0"),
        ("model", "model", None)]
    assert sent[1]["asked"] == "Weather in Lisbon on Saturday, for a beach day?"
    assert [x["label"] for x in sent[1]["parts"]] == ["Instructions", "Tool descriptions", "Request"]
    asked = [e for e in events if e["type"] == "tool_called" and e["name"] == "weather_expert"][0]
    assert asked["brick"] == "expert" and asked["thread"] == "model" and asked["parent"] is None


def test_the_turn_limit_counts_the_experts_turns_too():
    g = design()
    node(g, "stop")["params"]["max_turns"] = 2
    loops = [Reply(tool_calls=[{"name": "get_weather", "arguments": {"city": "Lisbon", "day": "Saturday"}}])]
    end = run_to_list(g, provider_for=lambda p: Two(PLANNER, loops))[-1]
    assert end["stop_reason"] == "turn_limit" and end["turns"] == 2


def test_running_again_after_the_expert_answered_and_not_from_inside_it():
    model = Two(PLANNER, EXPERT)
    events = run_to_list(design(), provider_for=lambda p: model)
    st = state_before(events, 4, "model")
    assert st["brick"] == "model" and st["asked"] == {"expert": 1}
    assert st["histories"]["model"] == model.sent["planner"][1][1:]          # exactly what the planner was sent
    assert st["histories"]["expert#1"][0] == {"role": "user", "content": "Weather in Lisbon on Saturday, for a beach day?"}
    sunny = apply_edits(st, [{"index": 2, "text": "Sunny and warm: a perfect beach day."}])
    again = Two([Reply(text="Go to the beach!")], EXPERT)
    forked = run_to_list(design(), provider_for=lambda p: again, resume={**sunny, "turn": 3})
    assert again.calls == 1 and forked[-1]["answer"] == "Go to the beach!"
    assert [e for e in forked if e["type"] == "tool_called" and e["name"] == "weather_expert"][0]["edited"]
    try:
        state_before(events, 2, "model")
        raise AssertionError("expected an error")
    except ForkError as e:
        assert "inside a specialist" in str(e)


def test_change_one_thing_works_on_the_planner_with_a_specialist():
    events = run_to_list(design(), provider_for=lambda p: Two(PLANNER, EXPERT))
    st = state_before(events, 1, "model")
    m = next_move(design(), st, draw=1, provider_for=lambda p: Two(PLANNER, EXPERT))
    assert m["move"] == "weather_expert"
    g = copy.deepcopy(design())
    g["nodes"] = [n for n in g["nodes"] if n["id"] != "expert"]
    g["edges"] = [e for e in g["edges"] if "expert" not in (e["source"], e["target"])]
    m = next_move(g, st, draw=1, provider_for=lambda p: Two([Reply(text="Museum.")], EXPERT))
    assert m["move"] == "answer"


def test_change_one_thing_can_switch_off_a_specialist_or_its_description():
    from brickagents.experiments import apply_change
    events = run_to_list(design(), provider_for=lambda p: Two(PLANNER, EXPERT))
    st = state_before(events, 1, "model")
    g, _, words = apply_change(design(), st, {"kind": "tool_description", "tool": "weather_expert"})
    assert node(g, "expert")["params"]["description"] == "" and words == "with weather_expert's description switched off"
    g, _, words = apply_change(design(), st, {"kind": "tool", "tool": "weather_expert"})
    assert "expert" not in {n["id"] for n in g["nodes"]} and words == "without the specialist weather_expert"


class Many(Scripted):
    """Each model by the start of its instructions, with its own script."""

    def __init__(self, scripts):
        super().__init__({1: [Reply()]})
        self.scripts = {k: list(v) for k, v in scripts.items()}

    def chat(self, messages, tools, **kw):
        self.calls += 1
        who = next(k for k in self.scripts if messages[0]["content"].startswith(k))
        s = self.scripts[who]
        r = s.pop(0) if len(s) > 1 else s[0]
        return Reply(text=r.text, tool_calls=[dict(c) for c in r.tool_calls], prompt_tokens=40)


def test_a_specialist_can_ask_its_own_specialist():
    g = design()
    exp = node(g, "expert")
    g["nodes"].append({"id": "lookup", "type": "Specialist", "position": {"x": 0, "y": 0},
                       "params": {**exp["params"], "name": "forecast_lookup", "description": "Looks forecasts up.",
                                  "instructions": "You look forecasts up with get_weather."}})
    g["edges"] = [e for e in g["edges"] if not (e["source"] == "expert" and e["sourceHandle"] == "tools")]
    g["edges"] += [{"id": "a", "source": "expert", "sourceHandle": "tools", "target": "lookup", "targetHandle": "asked"},
                   {"id": "b", "source": "lookup", "sourceHandle": "tools", "target": "tool-get_weather", "targetHandle": "in"}]
    assert analyze(g).ok, analyze(g).issues
    model = Many({
        "You help": [ASK, Reply(text="Rain all day, so the museum.")],
        "You are a weather expert": [Reply(tool_calls=[{"name": "forecast_lookup", "arguments": {"request": "Lisbon, Saturday"}}]),
                                     Reply(text="Rainy: not a beach day.")],
        "You look forecasts up": [Reply(tool_calls=[{"name": "get_weather", "arguments": {"city": "Lisbon", "day": "Saturday"}}]),
                                  Reply(text="Heavy rain, 80%.")],
    })
    events = run_to_list(g, provider_for=lambda p: model)
    end = events[-1]
    assert end["stop_reason"] == "answered" and end["turns"] == 6
    sent = [(e["brick"], e["thread"], e["parent"]) for e in events if e["type"] == "sent"]
    assert sent == [("model", "model", None), ("expert", "expert#1", "call_1_0"), ("lookup", "lookup#1", "call_2_0"),
                    ("lookup", "lookup#1", "call_2_0"), ("expert", "expert#1", "call_1_0"), ("model", "model", None)]
    # the inner specialist was sent only what the outer one asked it
    inner = next(e for e in events if e["type"] == "sent" and e["brick"] == "lookup")
    assert inner["asked"] == "Lisbon, Saturday"


def test_two_models_in_a_row_can_ask_the_same_specialist():
    g = design()
    m = node(g, "model")
    g["nodes"].append({**m, "id": "writer", "params": {**m["params"], "instructions": "Write it up nicely."}})
    g["edges"] = [e for e in g["edges"] if not (e["source"] == "model" and e["sourceHandle"] == "answer")]
    g["edges"] += [{"id": "c", "source": "model", "sourceHandle": "answer", "target": "writer", "targetHandle": "in"},
                   {"id": "d", "source": "writer", "sourceHandle": "answer", "target": "stop", "targetHandle": "in"},
                   {"id": "f", "source": "writer", "sourceHandle": "tools", "target": "expert", "targetHandle": "asked"}]
    assert analyze(g).ok, analyze(g).issues
    model = Many({"You help": PLANNER, "Write it up": [ASK, Reply(text="Museum day: it will pour.")],
                  "You are a weather expert": EXPERT})
    events = run_to_list(g, provider_for=lambda p: model)
    assert events[-1]["answer"] == "Museum day: it will pour."
    # asked twice, a fresh start each time: the second ask is sent only its instructions and the request
    assert [e["thread"] for e in events if e["type"] == "sent" and e["brick"] == "expert" and e.get("asked")] == ["expert#1", "expert#2"]
    second = [e for e in events if e["type"] == "sent" and e["thread"] == "expert#2"][0]
    assert [x["label"] for x in second["parts"]] == ["Instructions", "Tool descriptions", "Request"]


def test_after_running_again_a_specialist_asked_again_starts_fresh_even_after_an_empty_request():
    empty = Reply(tool_calls=[{"name": "weather_expert", "arguments": {"request": ""}}])
    first = Two([empty, Reply(text="Museum.")], EXPERT)
    events = run_to_list(design(), provider_for=lambda p: first)
    assert [e for e in events if e["type"] == "sent" and e["brick"] == "expert"][0]["asked"] == ""
    st = state_before(events, 4, "model")
    assert st["asked"] == {"expert": 1} and st["histories"]["expert#1"][0] == {"role": "user", "content": ""}
    again = Two([Reply(tool_calls=[{"name": "weather_expert", "arguments": {"request": "Lisbon?"}}]), Reply(text="ok")], EXPERT)
    forked = run_to_list(design(), provider_for=lambda p: again, resume={**st, "turn": 3})
    assert [e["thread"] for e in forked if e["type"] == "sent" and not e.get("replayed")][1] == "expert#2"
    assert [(m["role"], m["content"]) for m in again.sent["expert"][0]][1:] == [("user", "Lisbon?")]


def test_a_specialist_needs_no_tools_of_its_own():
    # a second model to ask, like a critic or a translator: it answers from its own instructions
    g = design()
    g["nodes"] = [n for n in g["nodes"] if n["id"] != "tool-get_weather"]
    g["edges"] = [e for e in g["edges"] if e["target"] != "tool-get_weather"]
    node(g, "expert")["params"].update(instructions="You are a weather expert who knows Lisbon well. Answer from what you know.")
    a = analyze(g)
    assert a.ok and not a.nodes["expert"].error and not a.nodes["expert"].warning, a.nodes["expert"]
    model = Two(PLANNER, [Reply(text="Rainy season: likely wet, so not a beach day.")])
    events = run_to_list(g, provider_for=lambda p: model)
    assert events[-1]["stop_reason"] == "answered" and events[-1]["turns"] == 3
    first = [e for e in events if e["type"] == "sent" and e["brick"] == "expert"][0]
    assert [x["label"] for x in first["parts"]] == ["Instructions", "Request"]     # no tools, nothing else
