"""Bake-off table from the recordings: how well each model did each task.

    python3 scripts/summarize.py            # all models in recordings/
    python3 scripts/summarize.py --md       # as a Markdown table
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import RECORDINGS, load  # noqa: E402


def summarize(folder: Path) -> dict:
    runs = [load(p) for p in sorted(folder.glob("run-*.jsonl"))]
    ends = [r[-1] for r in runs if r and r[-1]["type"] == "run_finished"]
    calls = [e for r in runs for e in r if e["type"] == "model_call_finished"]
    tool_calls = sum(e["totals"]["tool_calls"] for e in ends)
    invalid = sum(e["totals"]["invalid_tool_calls"] for e in ends)
    as_text = sum(e["totals"]["text_tool_calls"] for e in ends)
    attempts = tool_calls + as_text          # a tool call written as text is a failed attempt
    first = runs[0][0] if runs else {}
    return {
        "model": folder.parent.name, "task": folder.name, "runs": len(ends),
        "passed": sum(e["passed"] for e in ends),
        "answered": sum(e["stop_reason"] == "answered" for e in ends),
        "errors": sum(e["stop_reason"] == "error" for e in ends),
        "valid_tool_calls": (tool_calls - invalid) / attempts if attempts else None,
        "tool_calls": tool_calls, "text_tool_calls": as_text,
        "sec_per_turn": st.mean(c["latency_ms"] for c in calls) / 1000 if calls else None,
        "turns": st.mean(e["turns"] for e in ends) if ends else None,
        "logprobs": any(c.get("logprobs") for c in calls),
    }


def rows(root: Path = RECORDINGS) -> list[dict]:
    return [summarize(task) for model in sorted(p for p in root.iterdir() if p.is_dir())
            for task in sorted(p for p in model.iterdir() if p.is_dir())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    a = ap.parse_args(argv)
    head = ["Model", "Task", "Right", "Valid tool calls", "Calls as text", "Avg turns", "Sec per turn", "Logprobs"]
    table = []
    for r in rows(a.root):
        pct = "–" if r["valid_tool_calls"] is None else f"{r['valid_tool_calls']:.0%} of {r['tool_calls'] + r['text_tool_calls']}"
        table.append([r["model"], r["task"], f"{r['passed']}/{r['runs']}", pct, str(r["text_tool_calls"]),
                      f"{r['turns']:.1f}", f"{r['sec_per_turn']:.1f}" if r["sec_per_turn"] else "–",
                      "yes" if r["logprobs"] else "no"])
    if a.md:
        print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for t in table:
            print("| " + " | ".join(t) + " |")
    else:
        widths = [max(len(x) for x in col) for col in zip(head, *table)]
        for line in [head, *table]:
            print("  ".join(x.ljust(w) for x, w in zip(line, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
