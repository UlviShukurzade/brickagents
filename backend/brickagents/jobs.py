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

from . import db, providers, testing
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


# How many runs go at once. A model on this computer shares one GPU (and 16 GB of memory),
# so two at a time; a hosted model can take more.
_SLOTS = {"local": threading.Semaphore(2), "cloud": threading.Semaphore(4), "test": threading.Semaphore(4)}


def slots_for(graph: dict) -> threading.Semaphore:
    if providers.override is not None:
        return _SLOTS["test"]
    # specialists count too: one model on this computer is enough to make the whole run share its GPU
    asked = {e.get("target") for e in graph.get("edges", []) if e.get("targetHandle") == "asked"}
    p = lambda n: n.get("params", {})  # noqa: E731
    calls = [n for n in graph.get("nodes", []) if n.get("type") == "Model"
             or (n.get("type") == "Specialist" and n.get("id") in asked)
             or (n.get("type") == "Router" and p(n).get("decides") == "a model")
             or (n.get("type") == "Check" and p(n).get("checks") == "a model")]
    kinds = {p(n).get("provider", "lmstudio") for n in calls} or {"lmstudio"}
    return _SLOTS["local" if kinds & {"lmstudio", "ollama"} else "cloud"]


class Job:
    def __init__(self, project_id: str | None, graph: dict, task: str | None, draw: int, dry_run: bool, use_cache: bool,
                 expect: dict | None = None, resume: dict | None = None, auto_approve: bool = False):
        self.id = uuid.uuid4().hex[:12]
        self.project_id, self.graph, self.task = project_id, graph, task
        self.draw, self.dry_run, self.use_cache, self.expect, self.resume = draw, dry_run, use_cache, expect, resume
        self.design = design_hash(graph)
        self.events: list[dict] = []
        self.partial: dict | None = None
        self.status = "queued"
        self.waiting: str | None = None
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.answered = threading.Event()
        self.answer = True
        self.t0 = time.monotonic()
        self.cached = None
        self.auto_approve = auto_approve          # tests don't wait for a person at a Human check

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
        if self.auto_approve:
            return True
        self.status, self.waiting = "waiting", brick
        self.answered.clear()
        while not self.answered.wait(0.2):
            if self.stop_flag.is_set():
                break
        self.status, self.waiting = "running", None
        return self.answer

    def run(self) -> None:
        stop_reason, turns = "error", 0
        slots = slots_for(self.graph)
        while not slots.acquire(timeout=0.2):          # wait for a free place in the queue
            if self.stop_flag.is_set():
                with self.lock:
                    self.status = "done"
                db.finish_run(self.id, "done", "stopped", 0)
                return
        self.t0 = time.monotonic()                      # its clock starts when it really starts
        self.status = "running"
        try:
            def wrap(p):
                self.cached = Cached(p, self.draw, self.use_cache)
                return self.cached
            runner = Runner(self.graph, emit=self.emit, task=self.task, draw=self.draw, dry_run=self.dry_run,
                            ask_human=self.ask_human, stopped=self.stop_flag.is_set, partial=self.on_partial, wrap=wrap,
                            expect=self.expect, resume=self.resume)
            end = runner.run()
            stop_reason, turns = end.get("stop_reason"), end.get("turns", 0)
        except Exception as e:  # noqa: BLE001 - a run that breaks must still end, and say why
            self.emit("error", message=f"The run broke: {type(e).__name__}: {e}")
            self.emit("run_finished", stop_reason="error", answer=None, passed=None, reasons=[], turns=turns)
        finally:
            slots.release()
            with self.lock:
                self.partial, self.status = None, "done"
            db.finish_run(self.id, "done", stop_reason, turns)

    def state(self, since: int = 0) -> dict:
        with self.lock:
            return {"id": self.id, "status": self.status, "waiting": self.waiting, "draw": self.draw,
                    "events": self.events[since:], "partial": dict(self.partial) if self.partial else None,
                    "now": round(time.monotonic() - self.t0, 3) if self.status != "queued" else 0}


class Batch:
    """Several runs of the same design: draws offset+1 … offset+n."""

    def __init__(self, jobs: list[Job], offset: int):
        self.id = uuid.uuid4().hex[:12]
        self.jobs, self.offset = jobs, offset

    def state(self, cursors: list[int]) -> dict:
        runs = [j.state(cursors[i] if i < len(cursors) else 0) for i, j in enumerate(self.jobs)]
        statuses = {r["status"] for r in runs}
        status = "waiting" if "waiting" in statuses else "done" if statuses == {"done"} else "running"
        return {"id": self.id, "status": status, "offset": self.offset, "runs": runs}


class Suite:
    """Every test of a project, each run n times on one design. Saves its results when the last run ends."""

    def __init__(self, project_id: str | None, design: str, tests: list[dict], batches: list[Batch], on_done=None):
        self.id = uuid.uuid4().hex[:12]
        self.project_id, self.design, self.tests, self.batches, self.on_done = project_id, design, tests, batches, on_done
        self.judged: dict[str, dict] = {}         # run id -> classify() of a finished run
        self.saved = False
        self.stopped = False                      # stopped by a person: its half-done results are not kept
        self.lock = threading.Lock()

    def results(self) -> list[dict]:
        out = []
        for test, batch in zip(self.tests, self.batches):
            runs = []
            for j in batch.jobs:
                if j.status == "done" and j.id not in self.judged:
                    with j.lock:
                        events = list(j.events)
                    self.judged[j.id] = testing.classify(events, test["checks"], done=True, graph=j.graph)
                verdict = self.judged.get(j.id) or {"passed": None, "group": None, "turn": None, "brick": None, "why": ""}
                runs.append({"run_id": j.id, "draw": j.draw, "status": j.status, **verdict})
            out.append({"test": test["id"], "design": self.design, "at": time.time(), "runs": runs,
                        **testing.summary(runs)})
        return out

    def state(self) -> dict:
        with self.lock:
            results = self.results()
            done = all(r["status"] == "done" for t in results for r in t["runs"])
            if done and not self.saved and self.on_done and not self.stopped:
                self.saved = True
                self.on_done(results)
        return {"id": self.id, "status": "done" if done else "running", "stopped": self.stopped, "design": self.design,
                "tests": results}

    def stop(self) -> bool:
        """Stop the runs still going. A suite that already finished is not stopped: its results stand."""
        with self.lock:
            if self.saved or all(j.status == "done" for b in self.batches for j in b.jobs):
                return False
            self.stopped = True
        for b in self.batches:
            for j in b.jobs:
                j.stop_flag.set()
        return True


class JobManager:
    def __init__(self, keep: int = 64):
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.batches: OrderedDict[str, Batch] = OrderedDict()
        self.suites: OrderedDict[str, Suite] = OrderedDict()
        self.keep = keep
        self.lock = threading.Lock()
        db.mark_interrupted()

    def start_batch(self, graph: dict, *, n: int = 10, project_id: str | None = None, dry_run: bool = True,
                    fresh: bool = False, expect: dict | None = None, resume: dict | None = None,
                    draws: list[int] | None = None, task: str | None = None, auto_approve: bool = False,
                    keep: bool = True) -> Batch:
        """n runs of a design. The same draws as last time unless fresh, so an unchanged design replays from the
        recording (no model calls) and a changed one only pays for what changed."""
        compile_plan(graph)
        n = max(1, min(20, int(n)))
        offset = db.next_draw(design_hash(graph)) - 1 if fresh else 0
        draws = draws or [offset + i + 1 for i in range(n)]
        jobs = [self.start(graph, project_id=project_id, dry_run=dry_run, use_cache=True, draw=d, expect=expect,
                           resume=resume, task=task, auto_approve=auto_approve) for d in draws]
        batch = Batch(jobs, offset)
        if not keep:
            return batch
        with self.lock:
            self.batches[batch.id] = batch
            while len(self.batches) > 8:
                self.batches.popitem(last=False)
        return batch

    def batch(self, batch_id: str) -> Batch | None:
        return self.batches.get(batch_id)

    def start_suite(self, graph: dict, tests: list[dict], *, n: int = 10, project_id: str | None = None,
                    dry_run: bool = True, fresh: bool = False, on_done=None) -> Suite:
        """Each test n times on this design: its own task, its own checks, Human checks approved."""
        compile_plan(graph)
        n = max(1, min(20, int(n)))
        offset = db.next_draw(design_hash(graph)) - 1 if fresh else 0    # every test gets the same tries
        draws = [offset + i + 1 for i in range(n)]
        batches = [self.start_batch(graph, n=n, project_id=project_id, dry_run=dry_run, draws=draws, expect=t["checks"],
                                    task=t["task"], auto_approve=True, keep=False) for t in tests]
        suite = Suite(project_id, design_hash(graph), tests, batches, on_done)
        with self.lock:
            self.suites[suite.id] = suite
            while len(self.suites) > 4:
                self.suites.popitem(last=False)

        def watch() -> None:                       # save the results when the last run ends, watched or not
            while any(j.status != "done" for b in batches for j in b.jobs):
                time.sleep(0.25)
            suite.state()
        threading.Thread(target=watch, daemon=True, name=f"suite-{suite.id}").start()
        return suite

    def suite(self, suite_id: str) -> Suite | None:
        return self.suites.get(suite_id)

    def start(self, graph: dict, *, project_id: str | None = None, task: str | None = None, dry_run: bool = True,
              use_cache: bool = False, draw: int | None = None, expect: dict | None = None,
              resume: dict | None = None, auto_approve: bool = False) -> Job:
        compile_plan(graph)                       # raises CompileError with a plain-word reason
        design = design_hash(graph)
        job = Job(project_id, graph, task, draw or db.next_draw(design), dry_run, use_cache, expect, resume, auto_approve)
        model = next((n["params"] for n in graph["nodes"] if n["type"] == "Model"), {})
        db.add_run({"id": job.id, "project_id": project_id, "design": design, "draw": job.draw,
                    "model": model.get("model"), "provider": model.get("provider"), "task": task or "",
                    "dry_run": dry_run})
        with self.lock:
            self.jobs[job.id] = job
            for old_id in [k for k, j in self.jobs.items() if j.status == "done"][: max(0, len(self.jobs) - self.keep)]:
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
