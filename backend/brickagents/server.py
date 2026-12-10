"""The Brick Agents API, and the editor itself when it has been built."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, db, store, testing
from .bricks import catalog
from .graph import CompileError, analyze, conversation_messages
from .experiments import experiments, first_turn, sentences
from .jobs import design_hash, manager
from .runtime.fork import ForkError, apply_edits, label, state_before
from .providers import available
from .templates import checks_for, get_template, graph_for, list_templates, recordings

app = FastAPI(title="Brick Agents", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def bad(msg: str, code: int = 400):
    raise HTTPException(code, msg)


@app.get("/api/system")
def system() -> dict:
    return {"name": "Brick Agents", "version": __version__}


@app.get("/api/catalog")
def get_catalog() -> dict:
    return catalog()


@app.get("/api/templates")
def templates() -> list[dict]:
    return list_templates()


@app.get("/api/templates/{tid}/recordings")
def template_recordings(tid: str) -> list[dict]:
    if not get_template(tid):
        bad("No such template.", 404)
    return recordings(tid)


@app.post("/api/analyze")
def post_analyze(graph: dict = Body(...)) -> dict:
    return {**analyze(graph).to_json(), "design": design_hash(graph)}


# ---------------------------------------------------------------- models and runs
@app.get("/api/models")
def models() -> dict:
    """Which places to run a model are reachable right now, and the models each has."""
    return available()


@app.post("/api/runs")
def start_run(body: dict = Body(...)) -> dict:
    """Run a design live. {graph, project_id?, task?, dry_run?=true, use_cache?=false, draw?}"""
    graph = body.get("graph") or bad("Send the design to run.")
    try:
        job = manager.start(graph, project_id=body.get("project_id"), task=body.get("task"),
                            dry_run=bool(body.get("dry_run", True)), use_cache=bool(body.get("use_cache", False)),
                            draw=body.get("draw"))
    except CompileError as e:
        bad(f"Can't run this design yet: {e}")
    return {"id": job.id, "draw": job.draw}


@app.post("/api/batches")
def start_batch(body: dict = Body(...)) -> dict:
    """Run a design n times (10 by default): {graph, project_id?, n?, dry_run?, fresh?, checks?}.
    The same tries as last time unless fresh: an unchanged design comes back from the recording."""
    graph = body.get("graph") or bad("Send the design to run.")
    try:
        batch = manager.start_batch(graph, n=body.get("n", 10), project_id=body.get("project_id"),
                                    dry_run=bool(body.get("dry_run", True)), fresh=bool(body.get("fresh")),
                                    expect=(body.get("checks") or {}).get("expect"))
    except CompileError as e:
        bad(f"Can't run this design yet: {e}")
    return {"id": batch.id, "offset": batch.offset, "runs": [{"id": j.id, "draw": j.draw} for j in batch.jobs]}


@app.get("/api/batches/{batch_id}")
def batch_state(batch_id: str, since: str = "") -> dict:
    """since: one cursor per run, comma-separated (how many events of each the editor already has)."""
    batch = manager.batch(batch_id) or bad("No such batch.", 404)
    cursors = [int(x) for x in since.split(",") if x.strip().isdigit()]
    return batch.state(cursors)


@app.post("/api/batches/{batch_id}/stop")
def stop_batch(batch_id: str) -> dict:
    batch = manager.batch(batch_id) or bad("No such batch.", 404)
    for j in batch.jobs:
        manager.stop(j.id)
    return {"ok": True}


@app.post("/api/batches/{batch_id}/answer")
def answer_batch(batch_id: str, body: dict = Body(...)) -> dict:
    """A person's answer to every run waiting at a Human check: {approve: true|false}."""
    batch = manager.batch(batch_id) or bad("No such batch.", 404)
    answered = sum(manager.answer(j.id, bool(body.get("approve"))) for j in batch.jobs)
    return {"answered": answered}


def _source_events(source: dict) -> tuple[list[dict], int]:
    """A run to go back into: one of yours ({run_id}) or a template's recording ({template, set, draw})."""
    if source.get("run_id"):
        st = manager.state(str(source["run_id"]), 0) or bad("No such run.", 404)
        return st["events"], st["draw"]
    for s in recordings(str(source.get("template", ""))):
        if s["id"] == source.get("set"):
            run = next((r for r in s["runs"] if r["draw"] == source.get("draw")), None)
            if run:
                return run["events"], run["draw"]
    bad("No such recording.", 404)


def _first_model(graph: dict) -> str:
    return next((n["id"] for n in graph.get("nodes", []) if n.get("type") == "Model"), "model")


def _state(body: dict) -> dict:
    events, _ = _source_events(body.get("source") or {})
    try:
        return state_before(events, int(body.get("turn", 1)), _first_model(body.get("graph") or {}))
    except ForkError as e:
        bad(str(e))


@app.post("/api/turn")
def turn_history(body: dict = Body(...)) -> dict:
    """What a model had been sent before a turn, as messages you can change: {graph, source, turn}."""
    st = _state(body)
    hist = st["histories"].get(st["brick"], [])
    return {"brick": st["brick"], "messages": [
        {"index": i, "role": m["role"], "label": label(m, i), "text": m.get("content") or "",
         "calls": [f"{c['name']}" for c in m.get("tool_calls") or []]} for i, m in enumerate(hist)]}


@app.post("/api/fork")
def fork(body: dict = Body(...)) -> dict:
    """Run again from a turn, with some of what the model was sent changed:
    {graph, source, turn, edits: [{index, text}], n?, project_id?, dry_run?, checks?}.
    The turns before come back as they were (no model calls); from that turn on it runs live."""
    graph = body.get("graph") or bad("Send the design to run.")
    try:
        st = apply_edits(_state(body), body.get("edits") or [])
    except ForkError as e:
        bad(str(e))
    _, draw = _source_events(body.get("source") or {})
    start = next((x for x in graph.get("nodes", []) if x.get("type") in ("Task", "Conversation")), None)
    if start and start["type"] == "Conversation":
        have = len(conversation_messages(start.get("params", {})))
        if st.get("exchange", 0) >= have:
            bad(f"That turn answered message {st['exchange'] + 1}, but the Conversation now has {have} "
                f"message{'s' if have != 1 else ''}. Put the message back, or pick an earlier turn.")
    n = max(1, min(20, int(body.get("n", 1))))
    resume = {**st, "turn": int(body.get("turn", 1)) - 1, "source": body.get("source"), "edits": body.get("edits") or []}
    try:
        batch = manager.start_batch(graph, n=n, project_id=body.get("project_id"), dry_run=bool(body.get("dry_run", True)),
                                    expect=(body.get("checks") or {}).get("expect"), resume=resume,
                                    draws=[draw] if n == 1 else None)
    except CompileError as e:
        bad(f"Can't run this design yet: {e}")
    return {"id": batch.id, "offset": batch.offset, "runs": [{"id": j.id, "draw": j.draw} for j in batch.jobs]}


@app.post("/api/why")
def why(body: dict = Body(...)) -> dict:
    """Switch one thing off on one turn and ask that turn again, n times with and n times without:
    {graph, source, turn, change: {kind: sentence|tool_description|tool|message, index?|tool?|text?}, n?, ask?}."""
    graph = body.get("graph") or bad("Send the design.")
    events, _ = _source_events(body.get("source") or {})
    try:
        exp = experiments.start_why(graph, events, int(body.get("turn", 1)), body.get("change") or {},
                                    n=max(2, min(30, int(body.get("n", 10)))), first_model=_first_model(graph),
                                    ask=bool(body.get("ask", True)))
    except (ForkError, CompileError) as e:
        bad(str(e))
    return {"id": exp.id}


@app.post("/api/why/sweep")
def why_sweep(body: dict = Body(...)) -> dict:
    """Try the turn without each sentence of the instructions in turn: {graph, source, turn, n?}."""
    graph = body.get("graph") or bad("Send the design.")
    events, _ = _source_events(body.get("source") or {})
    try:
        exp = experiments.start_sweep(graph, events, int(body.get("turn", 1)), n=max(2, min(20, int(body.get("n", 5)))),
                                      first_model=_first_model(graph))
    except (ForkError, CompileError) as e:
        bad(str(e))
    return {"id": exp.id}


@app.post("/api/preview")
def preview(graph: dict = Body(...)) -> dict:
    """What the first model will be sent on its first turn, before any run: no model is called."""
    try:
        return first_turn(graph)[1]
    except (ForkError, CompileError) as e:
        bad(str(e))


@app.post("/api/firstmove")
def first_move(body: dict = Body(...)) -> dict:
    """Ask the first model's first turn n times (5 by default), to see what it does first: {graph, n?}."""
    graph = body.get("graph") or bad("Send the design.")
    try:
        exp = experiments.start_first(graph, n=max(1, min(10, int(body.get("n", 5)))))
    except (ForkError, CompileError) as e:
        bad(str(e))
    return {"id": exp.id, "preview": exp.result["preview"]}


@app.get("/api/experiments/{eid}")
def experiment(eid: str) -> dict:
    exp = experiments.get(eid) or bad("No such experiment.", 404)
    return exp.state()


@app.post("/api/experiments/{eid}/stop")
def stop_experiment(eid: str) -> dict:
    exp = experiments.get(eid) or bad("No such experiment.", 404)
    exp.stop.set()
    return {"ok": True}


@app.post("/api/sentences")
def split_sentences(body: dict = Body(...)) -> dict:
    """How the instructions split into sentences (what the sweep and 'switch off' work with)."""
    return {"sentences": sentences(str(body.get("text", "")))}


@app.get("/api/runs/{run_id}")
def run_state(run_id: str, since: int = 0) -> dict:
    return manager.state(run_id, max(0, since)) or bad("No such run.", 404)


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict:
    return {"ok": manager.stop(run_id)}


@app.post("/api/runs/{run_id}/answer")
def answer_run(run_id: str, body: dict = Body(...)) -> dict:
    """A person's answer to a Human check: {approve: true|false}."""
    if not manager.answer(run_id, bool(body.get("approve"))):
        bad("This run isn't waiting for an answer.", 409)
    return {"ok": True}


@app.get("/api/projects/{pid}/runs")
def project_runs(pid: str) -> list[dict]:
    return db.runs(pid)


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def projects() -> list[dict]:
    return store.list_projects()


@app.post("/api/projects")
def create_project(body: dict = Body(...)) -> dict:
    """{template: id} starts from a template; {graph, name} saves a design as a new project."""
    tid = body.get("template")
    if tid:
        t = get_template(tid)
        if not t:
            bad("No such template.", 404)
        # a template comes with one test already: its own task and its own check
        first = testing.clean_test({"name": t["task"], "task": t["task"], "checks": t["expect"]})
        return store.save_project({"name": t["name"], "template": tid, "graph": graph_for(t), "checks": checks_for(t),
                                   "tests": [first]})
    graph = body.get("graph") or {"nodes": [], "edges": []}
    return store.save_project({"name": str(body.get("name") or "Untitled agent"), "template": None, "graph": graph})


@app.get("/api/projects/{pid}")
def get_project(pid: str) -> dict:
    return store.get_project(pid) or bad("No such project.", 404)


@app.put("/api/projects/{pid}")
def put_project(pid: str, body: dict = Body(...)) -> dict:
    # only the name and the design come from the editor; tests and their results are changed by their own routes
    done = store.update_project(pid, lambda p: p.update({k: body[k] for k in ("name", "graph") if k in body}))
    if not done:
        bad("No such project.", 404)
    return done[0]


# ---------------------------------------------------------------- tests (the Test tab)
def _project(pid: str) -> dict:
    return store.get_project(pid) or bad("No such project.", 404)


@app.post("/api/projects/{pid}/tests")
def add_test(pid: str, body: dict = Body(...)) -> dict:
    """Save a task and its checks as a test: {name?, task, checks: {contains_any, exact, must_call, must_not_call, max_turns}}."""
    _project(pid)
    try:
        test = testing.clean_test(body)
    except ValueError as e:
        bad(str(e))
    store.update_project(pid, lambda p: p.update(tests=[*p.get("tests", []), test]))
    return test


@app.put("/api/projects/{pid}/tests/{tid}")
def edit_test(pid: str, tid: str, body: dict = Body(...)) -> dict:
    old = next((t for t in _project(pid).get("tests", []) if t["id"] == tid), None) or bad("No such test.", 404)
    try:
        test = testing.clean_test({**old, **body}, old)
    except ValueError as e:
        bad(str(e))

    def change(p):
        p["tests"] = [test if t["id"] == tid else t for t in p.get("tests", [])]
        if (test["task"], test["checks"]) != (old["task"], old["checks"]):
            p.get("results", {}).pop(tid, None)      # its old results were for the old task or checks; a new name keeps them
    store.update_project(pid, change)
    return test


@app.delete("/api/projects/{pid}/tests/{tid}")
def delete_test(pid: str, tid: str) -> dict:
    def change(p):
        p["tests"] = [t for t in p.get("tests", []) if t["id"] != tid]
        p.get("results", {}).pop(tid, None)
    store.update_project(pid, change) or bad("No such project.", 404)
    return {"ok": True}


@app.post("/api/projects/{pid}/tests/run")
def run_tests(pid: str, body: dict = Body(...)) -> dict:
    """Run every test (or only: [ids]) n times on the design: {graph, n?, dry_run?, fresh?, only?}."""
    project = _project(pid)
    graph = body.get("graph") or bad("Send the design to run.")
    tests = [t for t in project.get("tests", []) if not body.get("only") or t["id"] in body["only"]]
    if not tests:
        bad("There are no tests to run yet.")

    def save(results: list[dict]) -> None:
        # only tests that still exist, unchanged since the run started (a changed test's old results don't count)
        def change(p):
            now = {t["id"]: t for t in p.get("tests", [])}
            ran = {t["id"]: t for t in tests}
            keep = {r["test"]: r for r in results if r["test"] in now and now[r["test"]]["checks"] == ran[r["test"]]["checks"]
                    and now[r["test"]]["task"] == ran[r["test"]]["task"]}
            p["results"] = {**p.get("results", {}), **keep}
        store.update_project(pid, change)

    try:
        suite = manager.start_suite(graph, tests, n=body.get("n", 10), project_id=pid,
                                    dry_run=bool(body.get("dry_run", True)), fresh=bool(body.get("fresh")), on_done=save)
    except CompileError as e:
        bad(f"Can't run this design yet: {e}")
    return suite.state()


@app.get("/api/suites/{suite_id}")
def suite_state(suite_id: str) -> dict:
    suite = manager.suite(suite_id) or bad("No such test run.", 404)
    return suite.state()


@app.post("/api/suites/{suite_id}/stop")
def stop_suite(suite_id: str) -> dict:
    suite = manager.suite(suite_id) or bad("No such test run.", 404)
    return {"ok": True, "stopped": suite.stop()}     # False: it had already finished, and its results stand


@app.delete("/api/projects/{pid}")
def delete_project(pid: str) -> dict:
    store.delete_project(pid)
    return {"ok": True}


# ---------------------------------------------------------------- the editor
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Any:
        if path == "api" or path.startswith("api/"):
            bad("No such API route.", 404)
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST.resolve() in f.parents:
            return FileResponse(f)
        # always check for a newer index.html, so a rebuilt editor shows up on the next reload
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})
else:
    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"message": "The editor isn't built yet. Run `npm install && npm run build` in frontend/, "
                           "or use the dev server (`npm run dev`, port 5174)."}
