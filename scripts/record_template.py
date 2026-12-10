"""Record a template's runs with the app's own runner, so the template plays before a model is installed.

    cd backend && uv run python ../scripts/record_template.py specialist --runs 10

Runs the template's design as it ships (the Model brick's model, thinking off), draws 1..N,
and writes backend/brickagents/recordings/<template>/<model folder>/run-NN.jsonl.
Needs the model server running (LM Studio with the model on disk).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from brickagents.runtime.runner import run_to_list  # noqa: E402
from brickagents.templates import RECORDINGS, get_template, graph_for  # noqa: E402

FOLDERS = {("lmstudio", "qwen/qwen3.5-4b", False): "lmstudio-qwen-qwen3.5-4b-no-thinking",
           ("lmstudio", "qwen/qwen3.5-4b", True): "lmstudio-qwen-qwen3.5-4b"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("template")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=2)
    a = ap.parse_args(argv)
    t = get_template(a.template)
    if not t:
        print(f"No template called {a.template}.")
        return 1
    g = graph_for(t)
    m = next(n["params"] for n in g["nodes"] if n["id"] == "model")
    folder = RECORDINGS / t["id"] / FOLDERS.get((m["provider"], m["model"], bool(m.get("thinking"))),
                                                f"{m['provider']}-{m['model'].replace('/', '-')}")

    def one(draw: int) -> list[dict]:
        events = run_to_list(g, draw=draw, expect=t.get("expect"))
        end = events[-1]
        print(f"  run {draw:2d}: {end['stop_reason']} after {end['turns']} turn(s), "
              f"{'right' if end['passed'] else 'not right: ' + '; '.join(end['reasons'])}", flush=True)
        return events

    with cf.ThreadPoolExecutor(max_workers=a.parallel) as pool:
        runs = list(pool.map(one, range(1, a.runs + 1)))
    # a run that broke (the model server down, a model missing) must never replace a good recording
    broken = [i + 1 for i, ev in enumerate(runs) if ev[-1]["stop_reason"] in ("error", "stopped")]
    if broken:
        print(f"Runs {broken} broke, so nothing was written. Is the model server running?")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("run-*.jsonl"):           # a smaller set than last time leaves no old runs behind
        old.unlink()
    for draw, events in enumerate(runs, 1):
        (folder / f"run-{draw:02d}.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
    print(f"{sum(bool(ev[-1]['passed']) for ev in runs)}/{len(runs)} right → {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
