"""On-disk storage for projects (plain JSON files, easy to diff and share)."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

DATA_DIR = Path(os.environ.get("BRICKAGENTS_DATA", Path(__file__).resolve().parents[2] / "data"))
PROJECTS = DATA_DIR / "projects"
PROJECTS.mkdir(parents=True, exist_ok=True)
_lock = threading.RLock()                     # one change to the project files at a time


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:8]}.tmp")      # its own: two writes never share one
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def list_projects() -> list[dict]:
    out = []
    for p in PROJECTS.glob("*.json"):
        d = read_json(p)
        if d:
            out.append({k: d.get(k) for k in ("id", "name", "updated", "created", "template")})
    return sorted(out, key=lambda d: d.get("updated") or 0, reverse=True)


def get_project(pid: str) -> dict | None:
    if not pid.isalnum():
        return None
    return read_json(PROJECTS / f"{pid}.json")


def save_project(project: dict) -> dict:
    with _lock:
        return _save(project)


def _save(project: dict) -> dict:
    project.setdefault("id", new_id())
    if not str(project["id"]).isalnum():
        raise ValueError("bad project id")
    project.setdefault("created", time.time())
    project["updated"] = time.time()
    write_json(PROJECTS / f"{project['id']}.json", project)
    return project


def update_project(pid: str, change) -> tuple[dict, object] | None:
    """Read a project, change it and save it in one go. The editor's autosave, a new test and a finished
    test run can land at the same moment; without this, one would silently undo the other.
    change(project) edits the project in place and may return a value. Returns (saved project, that value)."""
    with _lock:
        project = get_project(pid)
        if project is None:
            return None
        value = change(project)
        return save_project(project), value


def delete_project(pid: str) -> None:
    if pid.isalnum():
        with _lock:                                  # a change already on its way can't write it back afterwards
            (PROJECTS / f"{pid}.json").unlink(missing_ok=True)
