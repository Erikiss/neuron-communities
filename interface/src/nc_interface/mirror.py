"""Mirroring: bring the detail files of chosen communities (or all of them) into the local store.

A *plan* lists the detail files of a set of communities; running it downloads
what is missing, politely (rate limited, few connections, resumable - files
that are already mirrored are skipped, so an interrupted run simply continues).

The whole release is small (1,941 files, about 25 MB on the wire), so a full
mirror takes roughly eight minutes at the default four requests per second and
makes everything work offline: neuron look-ups, overlaps, full-text search over
descriptions and prompts.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog
from .upstream import ABSENT, INDEX_FILES, PRESENT, CommunitySource, FetchResult, community_path

_log = logging.getLogger("nc_interface")


def _error_text(exc: BaseException) -> str:
    """What the client of a job reads about the exception that ended it: an error of the operating system
    without the path it names (the log has it); job errors reach every API and MCP client."""
    if isinstance(exc, OSError):
        _log.error("mirror job: %s", exc)
        return f"{type(exc).__name__}: {exc.strerror or 'the operating system refused'} (see the server log)"
    return f"{type(exc).__name__}: {exc}"


class QueueFull(ValueError):
    """Too many mirror jobs are waiting already; the same request may succeed later."""


#: Typical size of one detail file (bytes on the wire, bytes uncompressed), measured on the
#: 2026-11-12 release.  Only used for estimates before anything has been mirrored.
TYPICAL_DETAIL_BYTES: tuple[int, int] = (14_000, 38_000)
TYPICAL_INDEX_BYTES: tuple[int, int] = (378_000, 1_820_000)


@dataclass
class MirrorPlan:
    communities: list[str]
    #: relative path -> kind (``detail`` or ``index``)
    files: dict[str, str] = field(default_factory=dict)
    present: int = 0
    absent: int = 0
    missing: list[str] = field(default_factory=list)
    #: What qualifies a plan by a query, as a search's notes do (neuron filters and in:prompts see only the
    #: mirrored communities; the seed sort:random drew): :meth:`Communities.plan_mirror` fills it in.
    notes: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        """Communities in the plan: what a server's per-job limit counts."""
        return len(self.communities)

    def estimate(self) -> dict[str, Any]:
        """Rough size of what still has to be downloaded."""
        details = sum(1 for path in self.missing if self.files.get(path) == "detail")
        indices = len(self.missing) - details
        wire = details * TYPICAL_DETAIL_BYTES[0] + indices * TYPICAL_INDEX_BYTES[0]
        raw = details * TYPICAL_DETAIL_BYTES[1] + indices * TYPICAL_INDEX_BYTES[1]
        return {
            "communities": len(self.communities),
            "files_total": len(self.files),
            "files_present": self.present,
            "files_known_absent": self.absent,
            "files_to_fetch": len(self.missing),
            "estimated_download_bytes": wire,
            "estimated_uncompressed_bytes": raw,
        }


def make_plan(
    catalog: Catalog,
    source: CommunitySource,
    cids: Iterable[str],
    *,
    include_indices: bool = True,
) -> MirrorPlan:
    """The detail files of the communities ``cids`` and which of them are missing locally."""
    communities = [cid for cid in dict.fromkeys(cids) if cid in catalog]
    plan = MirrorPlan(communities=communities)
    if include_indices:
        plan.files.update(dict.fromkeys(INDEX_FILES.values(), "index"))
    for cid in communities:
        plan.files[community_path(cid)] = "detail"
    statuses = source.store.statuses(plan.files)
    for path, status in statuses.items():
        if status == PRESENT:
            plan.present += 1
        elif status == ABSENT:
            plan.absent += 1
        else:
            plan.missing.append(path)
    return plan


@dataclass
class MirrorReport:
    requested: int = 0
    fetched: int = 0
    skipped: int = 0
    absent: int = 0
    failed: int = 0
    bytes_fetched: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False
    #: Files left out because the run stopped on its own (see ``stopped``).
    not_attempted: int = 0
    #: Why the run stopped early: upstream failed many times in a row, or the disk is full.
    stopped: str = ""

    @property
    def nothing_worked(self) -> bool:
        """Files were due but not one could be fetched (a run that stopped early may still have fetched some)."""
        return self.failed > 0 and self.fetched == 0 and self.absent == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "fetched": self.fetched,
            "skipped": self.skipped,
            "absent": self.absent,
            "failed": self.failed,
            "not_attempted": self.not_attempted,
            "bytes_fetched": self.bytes_fetched,
            "seconds": round(self.seconds, 2),
            "errors": self.errors[:20],
            "cancelled": self.cancelled,
            "stopped": self.stopped,
        }


def run_plan(
    plan: MirrorPlan,
    source: CommunitySource,
    *,
    on_progress: Callable[[MirrorReport, FetchResult], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    workers: int | None = None,
) -> MirrorReport:
    """Download the missing files of a plan.  Safe to interrupt (Ctrl-C stops at once) and to repeat.

    The run stops on its own when upstream keeps failing or the disk is full;
    ``report.stopped`` then says why and the rest counts as ``not_attempted``.
    """
    report = MirrorReport(requested=len(plan.missing))
    started = time.monotonic()
    lock = threading.Lock()

    def on_result(res: FetchResult) -> None:
        with lock:
            if res.status == PRESENT:
                if res.fetched:
                    report.fetched += 1
                    report.bytes_fetched += res.raw_bytes
                else:
                    report.skipped += 1
            elif res.status == ABSENT:
                report.absent += 1
            elif res.error == "cancelled":
                report.cancelled = True
            elif res.error.startswith("not attempted: "):
                report.not_attempted += 1
                report.stopped = report.stopped or res.error.removeprefix("not attempted: ")
            else:
                report.failed += 1
                if len(report.errors) < 200:
                    report.errors.append(f"{res.relpath}: {res.error}")
            report.seconds = time.monotonic() - started
        if on_progress:
            on_progress(report, res)

    source.fetch_many(plan.missing, on_result=on_result, should_stop=should_stop, workers=workers)
    report.seconds = time.monotonic() - started
    return report


def mirrored_ids(catalog: Catalog, source: CommunitySource, cids: Iterable[str] | None = None) -> set[str]:
    """Ids of the communities whose detail file is in the local store."""
    ids = [c.id for c in catalog] if cids is None else [cid for cid in cids if cid in catalog]
    paths = {community_path(cid): cid for cid in ids}
    return {paths[p] for p, status in source.store.statuses(paths).items() if status == PRESENT}


# --------------------------------------------------------------------------- background jobs


@dataclass
class MirrorJob:
    id: str
    label: str
    plan: MirrorPlan
    state: str = "queued"  # queued | running | done | failed | cancelled
    report: MirrorReport = field(default_factory=MirrorReport)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str = ""
    #: Follow-up for this job (e.g. indexing what was fetched); part of the job, so "done" means it ran too.
    after: Callable[[MirrorJob], None] | None = field(default=None, repr=False, compare=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)

    def as_dict(self) -> dict[str, Any]:
        done = self.report.fetched + self.report.skipped + self.report.absent + self.report.failed
        return {
            "id": self.id,
            "label": self.label,
            "state": self.state,
            "communities": len(self.plan.communities),
            "files_to_fetch": len(self.plan.missing),
            "files_done": done,
            "progress": round(done / len(self.plan.missing), 4) if self.plan.missing else 1.0,
            "report": self.report.as_dict(),
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class MirrorJobs:
    """Runs mirror plans one at a time in a background thread (used by the API server)."""

    def __init__(
        self,
        source: CommunitySource,
        *,
        after: Callable[[MirrorJob], None] | None = None,
        keep: int = 50,
        max_queued: int = 10,
    ):
        self.source = source
        self.after = after
        self.keep = keep
        self.max_queued = max_queued
        self._jobs: dict[str, MirrorJob] = {}
        self._queue: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._closing = False

    def shutdown(self, timeout: float = 30.0) -> None:
        """Stop accepting jobs, cancel what is queued or running and wait for the worker to finish."""
        with self._wake:
            self._closing = True
        self.cancel_all(timeout)

    def cancel_all(self, timeout: float = 30.0) -> None:
        """Cancel what is queued or running and wait for the worker; new jobs are still accepted afterwards."""
        with self._wake:
            for job in self._jobs.values():
                if job.state in ("queued", "running"):
                    job._stop.set()
                    if job.state == "queued":
                        job.state = "cancelled"
                        job.finished_at = time.time()
            self._queue.clear()
            thread = self._thread
            self._wake.notify_all()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)

    def submit(
        self, plan: MirrorPlan, label: str = "", *, after: Callable[[MirrorJob], None] | None = None
    ) -> MirrorJob:
        """Queue a plan, or hand back the queued or running job (its label, its plan) that already fetches
        every file the plan lacks.  ``after`` runs on the worker thread once this job has finished its
        downloads."""
        job = MirrorJob(uuid.uuid4().hex[:12], label, plan, after=after)
        with self._wake:
            if self._closing:
                job.state = "cancelled"
                job.error = "the server is shutting down"
                job.finished_at = time.time()
                return job
            waiting = [j for j in self._jobs.values() if j.state in ("queued", "running")]
            # The same files asked for again: hand back the job that already fetches them.  A plan with
            # nothing to fetch is its own (quick) job: every other job would "contain" its empty set.  A job
            # that is being cancelled, has given up a file or stopped early fetches none of them any more
            # (it stays "running" until its downloads and follow-up end): this plan gets a job of its own.
            for other in waiting:
                if other._stop.is_set() or other.report.failed or other.report.stopped:
                    continue
                if plan.missing and set(other.plan.missing) >= set(plan.missing):
                    return other
            if sum(1 for j in waiting if j.state == "queued") >= self.max_queued:
                raise QueueFull(
                    f"{self.max_queued} downloads are already waiting; try again when they are done"
                )
            self._jobs[job.id] = job
            self._queue.append(job.id)
            finished = [j for j in self._jobs.values() if j.state in ("done", "failed", "cancelled")]
            for old in sorted(finished, key=lambda j: j.created_at)[: max(0, len(finished) - self.keep)]:
                del self._jobs[old.id]
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name="nc-mirror", daemon=True)
                self._thread.start()
            self._wake.notify()
        return job

    def get(self, job_id: str) -> MirrorJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[MirrorJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: -j.created_at)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.state in ("done", "failed", "cancelled"):
            return False
        job._stop.set()
        with self._lock:
            if job.state == "queued":
                job.state = "cancelled"
                job.finished_at = time.time()
        return True

    def _work(self) -> None:
        while True:
            with self._wake:
                while not self._queue:
                    if self._closing:
                        self._thread = None
                        return
                    # Re-check the queue after a time-out: a job may have arrived just then.
                    if not self._wake.wait(timeout=30) and not self._queue:
                        self._thread = None
                        return
                job = self._jobs.get(self._queue.pop(0))
                if job is None or job.state != "queued":
                    continue
                if self._closing:
                    job.state = "cancelled"
                    job.finished_at = time.time()
                    continue
                job.state = "running"
            state, error = self._run(job)
            # However the job ended (done, stopped early, cancelled, failed), what it fetched is kept on
            # disk; the follow-up makes it searchable at once.  It is part of the job: the job only ends
            # after it ran.  A server that shuts down skips it; the next start indexes the files.
            after = job.after or self.after
            if after and not self._closing:
                try:
                    after(job)
                except Exception as exc:  # noqa: BLE001 - a job must never kill the worker
                    state, error = "failed", _error_text(exc)
            if state == "done" and job._stop.is_set():
                state = "cancelled"
            job.error = error
            job.finished_at = time.time()
            job.state = state  # last: whoever sees the final state also sees the error and the time

    def _run(self, job: MirrorJob) -> tuple[str, str]:
        """Download a job's files; the state it ends in and why."""
        try:
            job.report = run_plan(
                job.plan,
                self.source,
                on_progress=lambda report, _res, job=job: setattr(job, "report", report),
                should_stop=job._stop.is_set,
            )
        except Exception as exc:  # noqa: BLE001 - a job must never kill the worker
            return "failed", _error_text(exc)
        if job._stop.is_set():
            return "cancelled", ""
        if job.report.nothing_worked:  # not one file came through: no success to report
            return "failed", job.report.stopped or (
                job.report.errors[0] if job.report.errors else "no file could be fetched"
            )
        if job.report.stopped:
            return (
                "done",
                f"stopped early, {job.report.not_attempted:,} files not tried: {job.report.stopped}",
            )
        return "done", ""
