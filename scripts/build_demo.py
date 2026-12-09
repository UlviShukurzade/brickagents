"""Put the recorded runs inside the demo page, so it opens offline as one file.

    python3 scripts/build_demo.py
    → demo/watch-it-think.html
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import RECORDINGS, ROOT, load  # noqa: E402
from tasks import TASKS  # noqa: E402

SRC = ROOT / "demo" / "watch-it-think.src.html"
OUT = ROOT / "demo" / "watch-it-think.html"

# Display names for the models we may have recorded. Unknown ones fall back to their id.
NAMES = {
    "lmstudio-google-gemma-4-12b-qat": ("Gemma 4 12B, on this Mac", "Gemma 4 12B (local)"),
    "lmstudio-qwen-qwen3.5-9b": ("Qwen 3.5 9B, on this Mac", "Qwen 3.5 9B (local)"),
    "lmstudio-qwen-qwen3.5-4b-no-thinking": ("Qwen 3.5 4B, on this Mac", "Qwen 3.5 4B"),
    "lmstudio-qwen-qwen3.5-4b": ("Qwen 3.5 4B thinking first, on this Mac", "Qwen 4B, thinks first"),
}
KEEP = {"run_started", "sent", "model_call_finished", "tool_called", "error", "run_finished"}


def slim(event: dict) -> dict:
    e = {k: v for k, v in event.items() if k not in ("logprobs",)}
    return e


def main() -> int:
    models, runs, dates = [], {}, set()
    for folder in sorted(p for p in RECORDINGS.iterdir() if p.is_dir()):
        per_task = {}
        for task_id in TASKS:
            files = sorted((folder / task_id).glob("run-*.jsonl"))
            if not files:
                continue
            per_task[task_id] = []
            for f in files:
                events = [slim(e) for e in load(f) if e["type"] in KEEP]
                if events[-1]["type"] != "run_finished":
                    continue
                dates.add(events[0]["recorded_at"][:10])
                per_task[task_id].append({"draw": events[0]["draw"], "events": events})
        if len(per_task) == len(TASKS):
            label, short = NAMES.get(folder.name, (folder.name, folder.name))
            models.append({"id": folder.name, "label": label, "short": short.replace(" (local)", "")})
            runs[folder.name] = per_task
    order = ["lmstudio-qwen-qwen3.5-4b-no-thinking", "lmstudio-qwen-qwen3.5-4b", "lmstudio-google-gemma-4-12b-qat"]
    models.sort(key=lambda m: order.index(m["id"]) if m["id"] in order else 99)
    if not models:
        print("No complete recordings yet (every task needs runs). Run scripts/record.py first.")
        return 1
    tasks = {tid: {"title": t["title"], "task": t["task"], "instructions": t["instructions"],
                   "tools": [{"name": x["name"], "description": x["description"]} for x in t["tools"]]}
             for tid, t in TASKS.items()}
    note = ("Real runs, recorded on a 16 GB MacBook (M1 Pro) on " + ", ".join(sorted(dates)) +
            ". Model times are real. Each tool step is held for 1.4 s so you can see it.")
    data = {"models": models, "tasks": tasks, "runs": runs, "note": note}
    html = SRC.read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    OUT.write_text(html)
    size = OUT.stat().st_size / 1024
    print(f"Wrote {OUT.relative_to(ROOT)} ({size:.0f} KB): " +
          ", ".join(f"{m['short']}: {sum(len(v) for v in runs[m['id']].values())} runs" for m in models))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
