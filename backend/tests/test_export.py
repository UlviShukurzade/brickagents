"""An exported agent does what the app does: the same steps, and the same requests, byte for byte."""

from __future__ import annotations

import pytest
from exporthelp import Dice, KeyLog, export_replay, load_export, steps

from brickagents.export.plain import plain_files
from brickagents.runtime.runner import run_to_list
from brickagents.templates import TEMPLATES, graph_for

NOW = "Saturday, 14:30"


def approve_some(brick: str, show: str) -> bool:
    return len(show or "") % 3 != 0          # the same person, deciding the same way, in both


def both(graph: dict, tmp_path, draw: int, task: str | None = None):
    """Run a design in the app and as an exported agent. The export answers only from what the app's run recorded."""
    log: dict = {}
    dice = Dice()
    app = run_to_list(graph, provider_for=lambda p: KeyLog(dice, draw, log), draw=draw, now=NOW,
                      ask_human=approve_some, task=task)
    agent = load_export(plain_files(graph, "Test agent"), tmp_path)
    seen: dict = {}
    run = agent.run(task if task is not None else agent.TASK, draw=draw, now=NOW, ask_human=approve_some,
                    provider_for=lambda p: KeyLog(export_replay(dice.describe(), log["replies"], draw), draw, seen))
    return app, run.events, log.get("keys", []), seen.get("keys", [])


@pytest.mark.parametrize("tid", [t["id"] for t in TEMPLATES])
@pytest.mark.parametrize("draw", [1, 2, 3, 4, 5])
def test_every_template_exports_to_the_same_run(tid, draw, tmp_path):
    graph = graph_for(next(t for t in TEMPLATES if t["id"] == tid))
    app, exported, app_keys, export_keys = both(graph, tmp_path, draw)
    assert export_keys == app_keys and app_keys
    assert steps(exported) == steps(app)


def test_thirty_random_designs_are_valid_and_varied():
    from exporthelp import random_design

    from brickagents.graph import analyze
    kinds = set()
    for seed in range(30):
        g = random_design(seed)
        a = analyze(g)
        assert a.ok, (seed, a.issues)
        kinds |= {n["type"] for n in g["nodes"]} | {f"memory:{n['params']['keep']}" for n in g["nodes"] if n["type"] == "Memory"}
    assert kinds >= {"Router", "HumanCheck", "Specialist", "Memory", "memory:last messages", "memory:what fits"}


@pytest.mark.parametrize("which", range(3))
def test_designs_combining_the_newer_bricks_export_to_the_same_run(which, tmp_path):
    from exporthelp import combo_designs

    from brickagents.graph import analyze
    g = combo_designs()[which]
    assert analyze(g).ok, analyze(g).issues
    for draw in range(1, 9):
        app, exported, app_keys, export_keys = both(g, tmp_path / str(draw), draw)
        assert export_keys == app_keys
        assert steps(exported) == steps(app), (which, draw)


@pytest.mark.parametrize("seed", range(60))
def test_random_designs_export_to_the_same_run(seed, tmp_path):
    from exporthelp import random_design
    g = random_design(seed)
    for draw in (1, 2, 3):
        app, exported, app_keys, export_keys = both(g, tmp_path / str(draw), draw)
        assert export_keys == app_keys
        assert steps(exported) == steps(app), (seed, draw)


# ---------------------------------------------------------------- the download
def unpack_and_test(files: dict, where, env_extra: dict | None = None):
    import io
    import os
    import subprocess
    import sys
    import zipfile

    from brickagents.export.bundle import zip_bytes
    zipfile.ZipFile(io.BytesIO(zip_bytes(files, "agent"))).extractall(where)
    env = {k: v for k, v in os.environ.items() if k != "BRICK_MODEL"} | (env_extra or {})
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=where / "agent",
                          capture_output=True, text=True, env=env)


@pytest.mark.parametrize("tid", [t["id"] for t in TEMPLATES])
def test_a_template_download_passes_its_own_pytest_and_fails_when_changed(tid, tmp_path):
    from brickagents.export.bundle import bundle_files
    from brickagents.templates import checks_for
    t = next(t for t in TEMPLATES if t["id"] == tid)
    project = {"id": "p" + tid, "name": t["name"], "template": tid, "checks": checks_for(t), "tests": []}
    files, runs = bundle_files(graph_for(t), t["name"], project)
    assert len(runs) == 5 and all(r["expect"] == t["expect"] for r in runs)
    ok = unpack_and_test(files, tmp_path / "good")
    assert ok.returncode == 0 and "6 passed" in ok.stdout, ok.stdout[-800:]
    # change the start of the model's instructions, inside the design data (not a comment that happens to match)
    src = files["agent.py"]
    chunk = t["instructions"][:24]
    j = src.index(chunk, src.index("BRICKS = "))
    bad = {**files, "agent.py": src[:j] + chunk.upper() + src[j + len(chunk):]}
    out = unpack_and_test(bad, tmp_path / "bad")
    assert out.returncode != 0 and "5 failed" in out.stdout, out.stdout[-800:]


def test_your_own_runs_go_into_the_download(tmp_path):
    import time

    from fastapi.testclient import TestClient

    from brickagents import providers, store
    from brickagents.export.bundle import bundle_files
    from brickagents.providers import Reply, Scripted
    from brickagents.server import app
    client = TestClient(app)
    pid = client.post("/api/projects", json={"template": "bookshop"}).json()["id"]
    graph = client.get(f"/api/projects/{pid}").json()["graph"]
    search = {"name": "search_shelf", "arguments": {"query": "Le Guin"}}
    providers.override = Scripted({d: [Reply(tool_calls=[search]), Reply(text=f"That's {20 + d}.")] for d in range(1, 4)})
    try:
        b = client.post("/api/batches", json={"graph": graph, "project_id": pid, "n": 3, "dry_run": True}).json()
        for _ in range(100):
            if client.get(f"/api/batches/{b['id']}").json()["status"] == "done":
                break
            time.sleep(0.05)
        files, runs = bundle_files(graph, "Mine", store.get_project(pid))
    finally:
        providers.override = None
    mine = [r for r in runs if r["name"].startswith("your run")]
    assert len(mine) == 3 and {r["draw"] for r in mine} == {1, 2, 3}
    ok = unpack_and_test(files, tmp_path)
    assert ok.returncode == 0, ok.stdout[-800:]
