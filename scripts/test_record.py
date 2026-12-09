"""Tests for the M0 recorder, with a scripted model (no real model needed).

    uv run --with pytest pytest scripts -q
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from providers import Anthropic, OpenAICompat, Reply, Scripted  # noqa: E402
from record import context_parts, load, run_once, save  # noqa: E402
from summarize import summarize  # noqa: E402
from tasks import calculator, check, search_shelf, validate_args  # noqa: E402


def good_bookshop():
    return [Reply(tool_calls=[{"name": "search_shelf", "arguments": {"query": "Le Guin"}}]),
            Reply(tool_calls=[{"name": "calculator", "arguments": '{"expression": "9.99 + 12.50"}'}]),
            Reply(text="You have two in stock; together they cost €22.49.")]


def test_tools():
    assert "out of stock" in search_shelf("le guin") and search_shelf("le guin").count("\n") == 2
    assert calculator("84 * 0.75 * 1.21") == "76.23"
    assert calculator("25% of 84").startswith("Error")
    assert calculator("__import__('os')").startswith("Error")


def test_a_good_run_is_recorded_step_by_step():
    events = run_once(Scripted({1: good_bookshop()}), "bookshop", 1)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "run_started" and kinds[-1] == "run_finished"
    assert kinds.count("model_call_finished") == 3 and kinds.count("tool_called") == 2
    end = events[-1]
    assert end["passed"] and end["stop_reason"] == "answered" and end["turns"] == 3
    assert [e["seq"] for e in events] == list(range(len(events)))
    # the context grows each turn: the third call sees both tool results
    sent = [e for e in events if e["type"] == "sent"]
    assert [p["kind"] for p in sent[2]["parts"]] == [
        "instructions", "tools", "task", "history", "tool_result", "history", "tool_result"]
    # tool call ids are ours, so the same run always sends the same messages
    assert [e["id"] for e in events if e["type"] == "tool_called"] == ["call_1_0", "call_2_0"]


def test_bad_tool_calls_are_counted_and_fed_back():
    script = [Reply(tool_calls=[{"name": "search_books", "arguments": {"q": "x"}}]),
              Reply(tool_calls=[{"name": "calculator", "arguments": "{not json"}]),
              Reply(text='{"name": "search_shelf", "arguments": {"query": "Le Guin"}}')]
    end = run_once(Scripted({1: script}), "bookshop", 1)[-1]
    assert end["totals"]["invalid_tool_calls"] == 2 and end["totals"]["text_tool_calls"] == 1
    assert not end["passed"]


def test_turn_limit_and_errors():
    loop = [Reply(tool_calls=[{"name": "calculator", "arguments": {"expression": "1+1"}}])]
    end = run_once(Scripted({1: loop}), "pricing", 1, max_turns=3)[-1]
    assert end["stop_reason"] == "turn_limit" and end["turns"] == 3


def test_check():
    assert check("pricing", "You pay €76,23.", [])["passed"]
    assert check("weather", "Go to the museum.", [])["reasons"] == ["never called get_weather"]


def test_validate_args():
    spec = {"parameters": {"properties": {"query": {"type": "string"}}, "required": ["query"]}}
    assert validate_args(spec, '{"query": "x"}') == ({"query": "x"}, None)
    assert validate_args(spec, {})[1] == "missing required argument 'query'"
    assert validate_args(spec, {"query": 3})[1] == "argument 'query' should be text"


def test_wire_formats():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1_0", "name": "a", "arguments": {"x": 1}},
                {"id": "call_1_1", "name": "b", "arguments": '{"y": 2}'}]},
            {"role": "tool", "tool_call_id": "call_1_0", "name": "a", "content": "r1"},
            {"role": "tool", "tool_call_id": "call_1_1", "name": "b", "content": "r2"}]
    oa = OpenAICompat("m")._messages(msgs)
    assert json.loads(oa[2]["tool_calls"][0]["function"]["arguments"]) == {"x": 1}
    assert oa[3] == {"role": "tool", "tool_call_id": "call_1_0", "content": "r1"}
    an = Anthropic.__new__(Anthropic)
    system, am = an._messages(msgs)
    assert system == "s" and am[1]["content"][1]["input"] == {"y": 2}
    assert len(am) == 3 and [b["tool_use_id"] for b in am[2]["content"]] == ["call_1_0", "call_1_1"]


def test_save_load_and_summary(tmp_path: Path):
    for draw in (1, 2):
        save(run_once(Scripted({1: good_bookshop(), 2: [Reply(text="About €20.")]}), "bookshop", draw),
             tmp_path / "m" / "bookshop" / f"run-{draw:02d}.jsonl")
    assert load(tmp_path / "m" / "bookshop" / "run-01.jsonl")[-1]["passed"]
    s = summarize(tmp_path / "m" / "bookshop")
    assert s["runs"] == 2 and s["passed"] == 1 and s["valid_tool_calls"] == 1.0


def test_context_parts_estimate():
    parts = context_parts([{"role": "system", "content": "x" * 40}, {"role": "user", "content": "hi"}], [])
    assert parts[0]["tokens"] == 10 and parts[2]["kind"] == "task"
