"""Write an investigation report as HTML, PDF or a zip of CSV tables."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.errors import JbvbsError
from ..core.store import Store
from . import content as ct
from .text import FITS_SUFFIXES, atomic, free_name

if TYPE_CHECKING:
    from ..worker.jobs import ReportJob

SUFFIXES = {"html": ".html", "pdf": ".pdf", "csv": ".zip"}
LOGGED = "report exported"  # history action; the detail is "<format>: <path>"


def write_report(store: Store, job: ReportJob, progress: Callable[[float, str], None]) -> Path:
    """Returns the path written. An existing file is never replaced: the report then gets a free name beside it."""
    if job.fmt not in SUFFIXES:
        raise JbvbsError(f"Reports cannot be written as {job.fmt!r}.")
    asked = Path(job.out_path)
    if not asked.is_absolute():
        raise JbvbsError("Choose a folder for the report.")
    if asked.suffix.lower() in FITS_SUFFIXES:
        raise JbvbsError("A report cannot be saved under the file name of an exposure.")
    if asked.suffix.lower() != SUFFIXES[job.fmt]:
        asked = asked.with_name(asked.name + SUFFIXES[job.fmt])
    path = free_name(asked)

    data = ct.gather(store, job, progress)
    progress(0.3, "Writing the report")
    with atomic(path) as tmp:
        if job.fmt == "csv":
            from . import csv_report

            csv_report.write(data, tmp)
        elif job.fmt == "html":
            from . import html_report

            tmp.write_text(html_report.render(data, ct.build(data, ct.HTML_LIMITS)), encoding="utf-8")
        else:
            from . import pdf_report

            blocks = ct.build(data, ct.PDF_LIMITS)
            pdf_report.write(data, blocks, tmp, lambda f: progress(0.3 + 0.6 * f, "Laying out the pages"))
        progress(0.98, "Saving")
    store.log(LOGGED, f"{job.fmt.upper()}: {path}", dataset_id=job.dataset_id)
    progress(1.0, "Report finished")
    return path
