"""The Brick Agents API, and the editor itself when it has been built."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, store
from .bricks import catalog
from .graph import analyze
from .templates import get_template, graph_for, list_templates, recordings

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
        return store.save_project({"name": t["name"], "template": tid, "graph": graph_for(t)})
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
    keep = {k: old[k] for k in ("id", "created", "template") if k in old}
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
