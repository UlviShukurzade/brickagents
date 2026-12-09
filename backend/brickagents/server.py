"""The Brick Agents API, and the editor itself when it has been built."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, db, store
from .bricks import catalog
from .graph import CompileError, analyze
from .jobs import manager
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
    return analyze(graph).to_json()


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
        return store.save_project({"name": t["name"], "template": tid, "graph": graph_for(t), "checks": checks_for(t)})
    graph = body.get("graph") or {"nodes": [], "edges": []}
    return store.save_project({"name": str(body.get("name") or "Untitled agent"), "template": None, "graph": graph})


@app.get("/api/projects/{pid}")
def get_project(pid: str) -> dict:
    return store.get_project(pid) or bad("No such project.", 404)


@app.put("/api/projects/{pid}")
def put_project(pid: str, body: dict = Body(...)) -> dict:
    old = store.get_project(pid)
    if not old:
        bad("No such project.", 404)
    keep = {k: old[k] for k in ("id", "created", "template", "checks") if k in old}
    return store.save_project({**old, **{k: body[k] for k in ("name", "graph") if k in body}, **keep})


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
