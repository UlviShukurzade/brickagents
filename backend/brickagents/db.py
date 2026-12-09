"""Runs, their events, and the model-call cache, in one SQLite file next to the projects.

Projects stay as JSON files (easy to diff and share). Runs and recordings need lookups by
hash and cheap deletes, which a folder of files does badly, so they live here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from .store import DATA_DIR

PATH = DATA_DIR / "runs.db"
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, project_id TEXT, design TEXT, draw INTEGER, model TEXT, provider TEXT,
  status TEXT, stop_reason TEXT, turns INTEGER, task TEXT, created REAL, finished REAL, dry_run INTEGER
);
CREATE INDEX IF NOT EXISTS runs_by_project ON runs(project_id, created);
CREATE INDEX IF NOT EXISTS runs_by_design ON runs(design, draw);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT, seq INTEGER, data TEXT, PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS cache (
  key TEXT PRIMARY KEY, reply TEXT, created REAL, hits INTEGER DEFAULT 0
);
"""


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(PATH, check_same_thread=False, isolation_level=None)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
    return _conn


def execute(sql: str, args: tuple = ()) -> list[tuple]:
    with _lock:
        return conn().execute(sql, args).fetchall()


# ---------------------------------------------------------------- runs
def add_run(run: dict) -> None:
    execute("INSERT INTO runs (id, project_id, design, draw, model, provider, status, task, created, dry_run) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run["id"], run.get("project_id"), run["design"], run["draw"], run.get("model"), run.get("provider"),
             "running", run.get("task", ""), time.time(), int(run.get("dry_run", True))))


def finish_run(run_id: str, status: str, stop_reason: str | None, turns: int) -> None:
    execute("UPDATE runs SET status=?, stop_reason=?, turns=?, finished=? WHERE id=?",
            (status, stop_reason, turns, time.time(), run_id))


def add_event(run_id: str, event: dict) -> None:
    execute("INSERT OR REPLACE INTO events (run_id, seq, data) VALUES (?,?,?)",
            (run_id, event["seq"], json.dumps(event, ensure_ascii=False, default=str)))


def events(run_id: str, since: int = 0) -> list[dict]:
    return [json.loads(d) for (d,) in execute("SELECT data FROM events WHERE run_id=? AND seq>=? ORDER BY seq",
                                              (run_id, since))]


def run(run_id: str) -> dict | None:
    rows = execute("SELECT id, project_id, design, draw, model, provider, status, stop_reason, turns, task, created, "
                   "finished, dry_run FROM runs WHERE id=?", (run_id,))
    return _row(rows[0]) if rows else None


def runs(project_id: str, limit: int = 50) -> list[dict]:
    return [_row(r) for r in execute(
        "SELECT id, project_id, design, draw, model, provider, status, stop_reason, turns, task, created, finished, "
        "dry_run FROM runs WHERE project_id=? ORDER BY created DESC LIMIT ?", (project_id, limit))]


def _row(r) -> dict:
    keys = ["id", "project_id", "design", "draw", "model", "provider", "status", "stop_reason", "turns", "task",
            "created", "finished", "dry_run"]
    return dict(zip(keys, r))


def next_draw(design: str) -> int:
    (n,), = execute("SELECT COALESCE(MAX(draw), 0) FROM runs WHERE design=?", (design,))
    return n + 1


def mark_interrupted() -> None:
    """Runs that were going when the app stopped will never finish."""
    execute("UPDATE runs SET status='stopped', stop_reason='stopped' WHERE status IN ('running', 'waiting')")


def delete_run(run_id: str) -> None:
    execute("DELETE FROM events WHERE run_id=?", (run_id,))
    execute("DELETE FROM runs WHERE id=?", (run_id,))


# ---------------------------------------------------------------- the cache
def cache_get(key: str) -> dict | None:
    rows = execute("SELECT reply FROM cache WHERE key=?", (key,))
    if not rows:
        return None
    execute("UPDATE cache SET hits = hits + 1 WHERE key=?", (key,))
    return json.loads(rows[0][0])


def cache_put(key: str, reply: dict) -> None:
    execute("INSERT OR REPLACE INTO cache (key, reply, created) VALUES (?,?,?)",
            (key, json.dumps(reply, ensure_ascii=False), time.time()))
