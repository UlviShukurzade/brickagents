"""Runs going in the background, one thread each, read by the editor a little at a time.

The editor polls GET /api/runs/{id}?since=N every quarter second and gets the events it
hasn't seen, plus the words of the model call in progress (streamed as they arrive).
Like Brick's training runs: a thread per run, a stop flag, and nothing to wait on.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict

from . import db
from .graph import compile_plan
from .recorder import Cached
from .runtime.runner import Runner


def design_hash(graph: dict) -> str:
    """The design without where its bricks sit: moving a brick doesn't make it a new design."""
    nodes = sorted(({"id": n["id"], "type": n["type"], "params": n.get("params", {})} for n in graph.get("nodes", [])),
                   key=lambda n: n["id"])
    edges = sorted((e.get("source"), e.get("sourceHandle"), e.get("target"), e.get("targetHandle"))
                   for e in graph.get("edges", []))
    return hashlib.sha256(json.dumps([nodes, edges], sort_keys=True, default=str).encode()).hexdigest()[:16]


class Job:
    def __init__(self, project_id: str | None, graph: dict, task: str | None, draw: int, dry_run: bool, use_cache: bool):
        self.id = uuid.uuid4().hex[:12]
        self.project_id, self.graph, self.task = project_id, graph, task
        self.draw, self.dry_run, self.use_cache = draw, dry_run, use_cache
        self.design = design_hash(graph)
        self.events: list[dict] = []
        self.partial: dict | None = None
        self.status = "running"
        self.waiting: str | None = None
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.answered = threading.Event()
        self.answer = True
        self.t0 = time.monotonic()
        self.cached = None

    # called from the run's thread
    def emit(self, kind: str, **fields) -> dict:
        with self.lock:
            e = json.loads(json.dumps({"seq": len(self.events), "t": round(time.monotonic() - self.t0, 3),
                                       "type": kind, **fields}, default=str))
            self.events.append(e)
            if kind == "sent":
                self.partial = {"brick": fields.get("brick"), "turn": fields.get("turn"), "text": "", "thinking": ""}
            elif kind == "model_call_finished":
                self.partial = None
        db.add_event(self.id, e)
        return e

    def on_partial(self, brick: str, turn: int, text: str, thinking: str) -> None:
        with self.lock:
            if self.partial and self.partial.get("turn") == turn:
                self.partial["text"] += text
                self.partial["thinking"] += thinking

    def ask_human(self, brick: str, show: str) -> bool:
        self.status, self.waiting = "waiting", brick
        self.answered.clear()
        while not self.answered.wait(0.2):
            if self.stop_flag.is_set():
                break
        self.status, self.waiting = "running", None
        return self.answer

    def run(self) -> None:
        stop_reason, turns = "error", 0
        try:
            def wrap(p):
                self.cached = Cached(p, self.draw, self.use_cache)
                return self.cached
            runner = Runner(self.graph, emit=self.emit, task=self.task, draw=self.draw, dry_run=self.dry_run,
                            ask_human=self.ask_human, stopped=self.stop_flag.is_set, partial=self.on_partial, wrap=wrap)
            end = runner.run()
            stop_reason, turns = end.get("stop_reason"), end.get("turns", 0)
        except Exception as e:  # noqa: BLE001 - a run that breaks must still end, and say why
            self.emit("error", message=f"The run broke: {type(e).__name__}: {e}")
            self.emit("run_finished", stop_reason="error", answer=None, passed=None, reasons=[], turns=turns)
        finally:
            with self.lock:
                self.partial, self.status = None, "done"
            db.finish_run(self.id, "done", stop_reason, turns)

    def state(self, since: int = 0) -> dict:
        with self.lock:
            return {"id": self.id, "status": self.status, "waiting": self.waiting, "draw": self.draw,
                    "events": self.events[since:], "partial": dict(self.partial) if self.partial else None,
                    "now": round(time.monotonic() - self.t0, 3)}


class JobManager:
    def __init__(self, keep: int = 24):
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.keep = keep
        self.lock = threading.Lock()
        db.mark_interrupted()

    def start(self, graph: dict, *, project_id: str | None = None, task: str | None = None, dry_run: bool = True,
              use_cache: bool = False, draw: int | None = None) -> Job:
        compile_plan(graph)                       # raises CompileError with a plain-word reason
        design = design_hash(graph)
        job = Job(project_id, graph, task, draw or db.next_draw(design), dry_run, use_cache)
        model = next((n["params"] for n in graph["nodes"] if n["type"] == "Model"), {})
        db.add_run({"id": job.id, "project_id": project_id, "design": design, "draw": job.draw,
                    "model": model.get("model"), "provider": model.get("provider"), "task": task or "",
                    "dry_run": dry_run})
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > self.keep:
                old_id, old = next(iter(self.jobs.items()))
                if old.status != "done":
                    break
                self.jobs.pop(old_id)
        threading.Thread(target=job.run, daemon=True, name=f"run-{job.id}").start()
        return job

    def get(self, run_id: str) -> Job | None:
        return self.jobs.get(run_id)

    def state(self, run_id: str, since: int = 0) -> dict | None:
        job = self.get(run_id)
        if job:
            return job.state(since)
        row = db.run(run_id)
        if not row:
            return None
        return {"id": run_id, "status": "done", "waiting": None, "draw": row["draw"], "events": db.events(run_id, since),
                "partial": None, "now": None}

    def stop(self, run_id: str) -> bool:
        job = self.get(run_id)
        if job:
            job.stop_flag.set()
        return bool(job)

    def answer(self, run_id: str, approve: bool) -> bool:
        job = self.get(run_id)
        if not job or job.status != "waiting":
            return False
        job.answer = approve
        job.answered.set()
        return True


manager = JobManager()
