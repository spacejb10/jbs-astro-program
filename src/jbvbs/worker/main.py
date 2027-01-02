"""Runs a job inside the worker process. Heavy scientific imports stay inside the functions."""

from __future__ import annotations

import logging
import os
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ..core import paths, privacy, settings
from ..core.errors import Cancelled, InsufficientData, JbvbsError
from ..core.models import Category, Measurement, RunStatus
from ..core.parent import on_parent_exit
from .jobs import AnalysisJob, CatalogueJob, EventKind, ImportJob, Job, JobEvent, PlateSolveJob, ReportJob

log = logging.getLogger("jbvbs.worker")

ORPHAN_GRACE_S = 20.0  # time to stop properly and record it once the application is gone
ORPHAN_REASON = "The application stopped before this run finished."


class Reporter:
    """Sends events, limiting progress traffic to about ten a second."""

    def __init__(self, queue: Any, cancel: Any):
        self._queue, self._cancel = queue, cancel
        self._last: dict[str, float] = {}  # one limiter per kind, or module events would starve the overall bar
        self._last_mem = 0.0
        self.orphaned = False  # the application is gone: stop, but do not blame the user

    def cancelled(self) -> bool:
        return self.orphaned or self._cancel.is_set()

    def stopped_as(self) -> tuple[str, str | None]:
        """Status and message for a run that was told to stop."""
        return (RunStatus.INTERRUPTED, ORPHAN_REASON) if self.orphaned else (RunStatus.CANCELLED, None)

    def send(self, kind: str, fraction: float = 0.0, message: str = "", module: str | None = None, **payload: Any):
        self._queue.put(JobEvent(kind, fraction, message, module, payload))

    def progress(self, fraction: float, message: str = "", module: str | None = None, kind: str | None = None) -> None:
        if self.cancelled():
            raise Cancelled("Cancelled by the user.")
        t = time.monotonic()
        kind = kind or (EventKind.MODULE_PROGRESS if module else EventKind.PROGRESS)
        if t - self._last.get(kind, 0.0) >= 0.1 or fraction >= 1.0:
            self._last[kind] = t
            self.send(kind, fraction, message, module)
        if t - self._last_mem >= 2.0:
            self._last_mem = t
            self.memory()

    def memory(self) -> None:
        import psutil

        me = psutil.Process()
        rss = me.memory_info().rss
        for child in me.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                pass
        free = psutil.virtual_memory().available
        self.send(EventKind.MEMORY, rss_mb=round(rss / 1e6), free_mb=round(free / 1e6))


def limit_threads() -> None:
    """Keep numeric libraries single threaded: parallelism is per frame, and it keeps laptops cool."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def lower_priority() -> None:
    import psutil

    try:
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except psutil.Error:
        pass


def _stop_orphan(rep: Reporter, queue: Any) -> None:
    """The application crashed or was killed. Without this the process would work on, then wait for ever to be heard."""
    import psutil

    log.warning("the application is gone; stopping")
    rep.orphaned = True
    queue.cancel_join_thread()
    time.sleep(ORPHAN_GRACE_S)
    for child in psutil.Process().children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass
    os._exit(1)


def run_job(job: Job, queue: Any, cancel: Any) -> None:
    limit_threads()
    handler_ = logging.FileHandler(paths.logs_dir() / "worker.log")
    handler_.setFormatter(privacy.LogFormatter(privacy.LOG_FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[handler_])
    rep = Reporter(queue, cancel)
    on_parent_exit(lambda: _stop_orphan(rep, queue))
    try:
        cfg = settings.load()
        if cfg.low_priority:
            lower_priority()
        handler: dict[type, Callable[..., dict[str, Any]]] = {
            ImportJob: _import,
            AnalysisJob: _analyse,
            ReportJob: _report,
            CatalogueJob: _catalogue,
            PlateSolveJob: _plate_solve,
        }
        payload = handler[type(job)](job, rep, cfg)
        rep.send(EventKind.DONE, 1.0, "Finished", **payload)
    except Cancelled:
        rep.send(EventKind.CANCELLED, message="Cancelled. Results saved before this point are kept.")
    except JbvbsError as exc:
        log.warning("job failed: %s", exc)
        rep.send(EventKind.FAILED, message=str(exc))
    except MemoryError:
        rep.send(EventKind.FAILED, message="The computer ran out of memory. Reduce parallel workers in Settings.")
    except Exception as exc:  # last resort: report instead of dying silently
        log.exception("job crashed")
        rep.send(EventKind.FAILED, message=f"Unexpected error: {exc}. Details are in the log.")


def _import(job: ImportJob, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    from ..core.store import Store
    from ..ingest import calibration
    from ..ingest.scanner import import_paths

    store = Store()
    steps: list[tuple[str | None, list[str]]] = [*job.calibration.items()]  # first, so that their kind is known
    if job.paths or not steps:
        steps.append((None, job.paths))
    results, seen = [], set()
    parts = len(steps) + job.calibrate

    def part(i: int) -> Callable[[float, str], None]:
        return lambda f, m: rep.progress((i + f) / parts, m)

    for i, (kind, where) in enumerate(steps):
        r = import_paths(store, job.dataset_id, where, job.recursive, cfg, part(i), rep.cancelled, kind, seen)
        results.append(r)
        seen |= r.files
    payload: dict[str, Any] = {
        "added": sum(r.added for r in results),
        "duplicates": sum(r.duplicates for r in results),
        "relinked": sum(r.relinked for r in results),
        "failed": [f for r in results for f in r.failed],
        "warnings": [w for r in results for w in r.warnings],
    }
    if job.calibrate:
        done = calibration.prepare(store, job.dataset_id, part(len(steps)), rep.cancelled)
        payload["calibrated"] = {"used": done.used, "lights": done.lights, "kinds": done.kinds, "messages": done.messages}
        payload["warnings"] += done.messages
    return payload


def _report(job: ReportJob, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    from ..core.store import Store
    from ..reporting.build import write_report

    out = write_report(Store(), job, rep.progress)
    return {"path": str(out)}


def watched(rep: Any, cfg: settings.Settings) -> Callable[[float, str], None]:
    """Progress that also notices when the user switches online lookups off. It is called before every request."""

    def progress(done: float, message: str) -> None:
        cfg.online_enabled = cfg.online_enabled and settings.load().online_enabled
        rep.progress(done, message)

    return progress


def _catalogue(job: CatalogueJob, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    from ..catalogues.crossmatch import crossmatch_candidates
    from ..core.store import Store

    return crossmatch_candidates(Store(), job.candidate_ids, cfg, watched(rep, cfg))


def _plate_solve(job: PlateSolveJob, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    return _solve(job.dataset_id, rep, cfg, rep.progress)


def _solve(
    dataset_id: int, rep: Reporter, cfg: settings.Settings, progress: Callable[[float, str], None], session_id: int | None = None, quick: bool = False
) -> dict[str, Any]:
    from ..catalogues import skies, solver
    from ..catalogues.client import Client
    from ..core.store import Store
    from ..imaging.products import ProductStore

    store = Store()

    def check() -> None:
        if rep.cancelled():
            raise Cancelled
        cfg.online_enabled = cfg.online_enabled and settings.load().online_enabled

    client, memory = Client(store, cfg, check), solver.Memory()
    products = ProductStore(cfg, paths.cache_dir(), store, rep.cancelled)
    try:
        return skies.solve_dataset(
            store, dataset_id, cfg, products, progress, rep.cancelled, lambda e, at: solver.solve(e, at, client, check, memory), session_id, quick
        )
    finally:
        products.close()


IDENTIFIED = (Category.VARIABLE_STAR, Category.TRANSIT)


def _names_asteroids(job: AnalysisJob, cfg: settings.Settings) -> bool:
    """Whether the search for moving objects is part of this job and may find positions and names by itself."""
    from ..engines.registry import get_engine

    key = "moving_object"
    return key in job.engines and get_engine(key).resolve_params({**cfg.engine_params.get(key, {}), **job.params.get(key, {})})["identify"]


def _find_sky(job: AnalysisJob, exposures: list, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    """Sky positions for exposures without one, before the modules run. Failing to find them never stops the analysis."""
    from ..ingest.platesolve import plate_solution

    lost = sum(plate_solution(e) is None for e in exposures)
    if not lost:
        return {}
    say = "Finding sky positions"
    cfg = replace(cfg, online_enabled=cfg.online_enabled and cfg.auto_identify)  # small fields fetch stars: only if that may happen unasked
    rep.progress(0.0, say)
    why = ""
    try:
        out = _solve(job.dataset_id, rep, cfg, lambda f, m: rep.progress(0.0, f"{say}: {f:.0%}"), job.session_id, quick=True)
        why = str(out["failed"][0][1]) if out["failed"] else ""
        return {"solved": out["solved"], "missing": max(0, lost - out["solved"]), "why": why}
    except Cancelled:
        raise
    except JbvbsError as exc:
        why = str(exc)
    except Exception as exc:
        log.exception("finding sky positions failed")
        why = f"{type(exc).__name__}: {exc}"
    return {"solved": 0, "missing": lost, "why": why}


def _identify(
    store: Any, dataset_id: int, run_ids: list[int | None], rep: Reporter, cfg: settings.Settings, asteroids: bool = False
) -> dict[str, Any]:
    """Look the new variable stars, transits and, with ``asteroids``, moving objects up. A catalogue problem never spoils an analysis
    that succeeded."""
    from ..catalogues.crossmatch import crossmatch_candidates

    kinds = (*IDENTIFIED, Category.MOVING_OBJECT) if asteroids else IDENTIFIED
    found = {c.id: c for r in run_ids if r is not None for c in store.candidates(dataset_id, run_id=r) if c.category in kinds}
    if not (cfg.online_enabled and cfg.auto_identify):
        # Nothing is sent. Those identified before are compared again, because their measurements have changed.
        found = {i: c for i, c in found.items() if c.extra.get("identity")}
    if not found:
        return {}
    n = len(found)

    def progress(done: float, message: str) -> None:
        cfg.online_enabled = cfg.online_enabled and settings.load().online_enabled
        say = "Looking up names online" if cfg.online_enabled and cfg.auto_identify else "Comparing with stored catalogue answers"
        rep.progress(done, f"{say}, {min(n, round(done * n) + 1)} of {n}", None, EventKind.LOOKUP)

    try:
        return crossmatch_candidates(store, [i for i in found if i is not None], cfg, progress)
    except Cancelled:  # a kind of JbvbsError, so it must come first
        raise
    except JbvbsError as exc:
        return {"checked": 0, "errors": [str(exc)], "messages": []}
    except Exception as exc:
        log.exception("identification failed")
        return {"checked": 0, "errors": [f"The catalogue check stopped: {type(exc).__name__}: {exc}"], "messages": []}


def _analyse(job: AnalysisJob, rep: Reporter, cfg: settings.Settings) -> dict[str, Any]:
    from ..core.store import Store
    from ..engines.registry import ENGINES
    from ..imaging.products import ProductStore

    store = Store()
    dataset = store.dataset(job.dataset_id)
    if dataset is None:
        raise JbvbsError("That dataset no longer exists.")
    exposures = store.exposures(job.dataset_id, job.session_id, include_excluded=False, lights_only=True)
    if not exposures:
        raise JbvbsError("This dataset has no usable light frames. Import exposures first.")
    asteroids = _names_asteroids(job, cfg)
    sky = _find_sky(job, exposures, rep, cfg) if asteroids else {}
    if sky.get("solved"):
        exposures = store.exposures(job.dataset_id, job.session_id, include_excluded=False, lights_only=True)

    parent: int | None = None
    error: str | None = None
    if job.combined:
        parent = store.start_run(job.dataset_id, "combined", "1.0", {"modules": job.engines})
    order = [k for k in ENGINES if k in job.engines]
    results: dict[str, str] = {}
    run_ids: list[int | None] = []
    outcome = RunStatus.COMPLETED
    products = ProductStore(cfg, paths.cache_dir(), store, rep.cancelled)
    try:
        for i, key in enumerate(order):
            if rep.cancelled():
                raise Cancelled
            overall = lambda f, i=i: rep.progress((i + f) / len(order), f"Module {i + 1} of {len(order)}")  # noqa: E731
            overall(0.0)
            results[key], run_id = _run_engine(key, job, dataset, exposures, products, store, cfg, rep, parent, overall)
            run_ids.append(run_id)
        if job.combined:
            from ..engines.combine import merge_duplicates

            assert parent is not None
            merge_duplicates(store, job.dataset_id, parent)
    except Cancelled:
        outcome, error = rep.stopped_as()
        raise
    except BaseException:
        outcome = RunStatus.FAILED
        raise
    finally:
        products.close()
        if parent is not None:
            if outcome == RunStatus.COMPLETED and results and all(s == RunStatus.FAILED for s in results.values()):
                outcome = RunStatus.FAILED
            store.finish_run(
                parent,
                outcome,
                summary=[Measurement("Modules run", len(results))],
                notes=[f"{k}: {str(s).replace('_', ' ')}" for k, s in results.items()],
                error=error,
            )
    identified = _identify(store, job.dataset_id, run_ids, rep, cfg, asteroids)
    return {"run_id": parent, "modules": {k: str(v) for k, v in results.items()}, "identified": identified, "sky": sky}


def _run_engine(
    key: str,
    job: AnalysisJob,
    dataset: Any,
    exposures: list,
    products: Any,
    store: Any,
    cfg: settings.Settings,
    rep: Reporter,
    parent: int | None,
    overall: Callable[[float], None],
) -> tuple[str, int | None]:
    """Run one module and return its status and run. Any failure is recorded on its own run and never reaches the other modules."""
    from ..engines.base import AnalysisContext
    from ..engines.registry import get_engine

    rep.send(EventKind.MODULE_STARTED, module=key)
    run_id: int | None = None
    ctx: AnalysisContext | None = None
    status, error, n = RunStatus.FAILED, None, 0
    try:
        engine = get_engine(key)()
        params = engine.resolve_params({**cfg.engine_params.get(key, {}), **job.params.get(key, {})})
        run_id = store.start_run(job.dataset_id, key, engine.version, params, parent)
        folder = paths.runs_dir() / f"run{run_id:06d}"
        folder.mkdir(parents=True, exist_ok=True)

        def on_progress(f: float, message: str) -> None:
            rep.progress(f, message, key)
            overall(f)

        ctx = AnalysisContext(
            dataset, exposures, products, params, cfg, store, folder, on_progress, rep.cancelled
        )
        if len(exposures) < engine.min_exposures:
            raise InsufficientData(
                f"{engine.title} needs at least {engine.min_exposures} light frames; this selection has {len(exposures)}."
            )
        result = engine.run(ctx)
        # Light curves first: a stored candidate must never point at a missing curve.
        store.save_lightcurves(job.dataset_id, run_id, result.lightcurves)
        n = len(store.save_candidates(job.dataset_id, run_id, key, result.candidates))
        store.finish_run(
            run_id,
            RunStatus.COMPLETED,
            summary=result.summary,
            notes=result.notes,
            limitations=result.limitations,
            warnings=ctx.warnings,
            tables=result.tables,
        )
        status = RunStatus.COMPLETED
        if not any(folder.iterdir()):
            shutil.rmtree(folder, ignore_errors=True)
    except Cancelled:
        if run_id is not None:
            stopped, why = rep.stopped_as()
            store.finish_run(run_id, stopped, error=why, warnings=ctx.warnings if ctx else ())
        raise
    except InsufficientData as exc:
        status, error = RunStatus.INSUFFICIENT, str(exc)
    except JbvbsError as exc:
        error = str(exc)
    except MemoryError:
        error = "Ran out of memory. Reduce parallel workers in Settings and try again."
    except Exception as exc:
        log.exception("engine %s failed", key)
        error = f"{type(exc).__name__}: {exc}"
        if run_id is not None:
            (paths.logs_dir() / f"run{run_id:06d}-{key}.txt").write_text(privacy.clean(traceback.format_exc()), encoding="utf-8")
    if error is not None:
        if run_id is None:
            run_id = store.start_run(job.dataset_id, key, "?", {}, parent)
        store.finish_run(run_id, status, error=error, warnings=ctx.warnings if ctx else ())
    rep.send(EventKind.MODULE_FINISHED, 1.0, error or "", key, status=str(status), run_id=run_id, n_candidates=n, error=error)
    return status, run_id
