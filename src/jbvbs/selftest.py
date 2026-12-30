"""Checks a packaged copy: does every library, page and analysis step work without the development environment?

Used as  "JBAP.exe" --self-test RESULT.json  with JBVBS_HOME pointing to a test folder. It never touches the
user's own data folder, and it uses no internet. With JBVBS_TEST_SUBS set to a folder of real exposures it also imports
the first few, runs two modules on them and writes all three kinds of report.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _job(job: Any) -> str:
    """Through a separate process, exactly as the interface does it."""
    from .worker.jobs import EventKind, JobHandle

    handle = JobHandle(job)
    handle.start()
    end = time.monotonic() + 600
    while time.monotonic() < end:
        for event in handle.poll():
            if event.kind == EventKind.DONE:
                return event.message
            if event.kind in (EventKind.FAILED, EventKind.CANCELLED):
                raise RuntimeError(event.message)
        time.sleep(0.05)
    handle.cancel()
    raise TimeoutError("the job did not finish")


def _libraries() -> str:
    from importlib import import_module

    names = (
        "numpy", "scipy.optimize", "scipy.signal", "scipy.ndimage", "astropy.io.fits", "astropy.wcs", "astropy.time",
        "astropy.coordinates", "sep", "matplotlib.figure", "reportlab.pdfgen.canvas", "plotly.offline", "requests",
        "psutil", "sqlite3", "ssl", "rawpy", "exifread",
    )  # fmt: skip
    for name in names:
        import_module(name)
    return f"{len(names)} libraries"


def _fast_loops() -> str:
    """Without its C library the application quietly does the same work slower, so nobody would notice that it is missing."""
    import numpy as np

    from . import native
    from .native import stars

    if native.lib is None:
        raise RuntimeError("the C library for the slow calculations is missing or does not start")
    noise = np.ones((64, 64), np.float32)
    if len(stars.extract(np.zeros_like(noise), 5.0, noise, None, 5)):
        raise RuntimeError("the C library finds stars in an empty array")
    return "present and working"


def _certificates() -> str:
    import certifi

    if not Path(certifi.where()).is_file():
        raise FileNotFoundError("the list of trusted internet certificates is missing")
    return "present"


def _modules() -> str:
    from .ui import engine_info

    infos = engine_info.load()
    broken = [f"{i.key}: {i.error}" for i in infos if i.error]
    if broken or len(infos) < 8:
        raise RuntimeError("; ".join(broken) or f"only {len(infos)} modules")
    return f"{len(infos)} modules"


def _sky() -> str:
    """The predictions need astropy's table of constellation borders, which is a separate file."""
    import numpy as np

    from .catalogues import events as ev

    found = ev.constellations(np.array([47.04221, 337.29279]), np.array([40.95567, 58.41519]))
    if found != ["Perseus", "Cepheus"]:
        raise RuntimeError(f"Algol and Delta Cephei were placed in {found}")
    entry = ev.Known(ev.ECLIPSE, "bet Per", "26202", "EA/SD", 47.04221, 40.95567, 2457675.72, 2.867343, 0.005, 5e-7)
    lists = ev.Lists([entry], "")
    ev.save(lists, target := Path(os.environ["JBVBS_HOME"]) / "self-test-lists.json")
    again = ev.load(target)
    if again is None or not np.isfinite(ev.predict(again, 2461401.5, 7).jd[0]):
        raise RuntimeError("no eclipse of Algol was predicted")
    return "constellations and a prediction"


def _maps() -> str:
    """The planets, the Moon and Radio bring files of their own, which the pages only open when they are looked at."""
    from .lunar import best, places, relief
    from .planetary import maps
    from .radio import examples, jupiter, meteors, recording

    jd, site = 2461401.5, (51.5, -0.1)  # a stand-in place, not the user's
    for body in ("jupiter", "mars", "mercury", "moon", "saturn", "venus"):
        maps.load(body)
    maps.rings()
    relief.get()
    if (area := relief.area_of(-15, -5, -25, -15)) is None or relief.patch(area) is None:
        raise RuntimeError("the fine heights of the Moon could not be opened")
    craters = len(places.places())
    if not best.picks(jd, None) or places.named("Copernicus") is None:
        raise RuntimeError("nothing was found on the Moon")
    if not meteors.coming(jd, site) or not jupiter.storms(jd, 60, site):
        raise RuntimeError("no meteor shower or storm of Jupiter was predicted")
    import wave

    sound = Path(os.environ["JBVBS_HOME"]) / "self-test.wav"
    with wave.open(str(sound), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes(32000))
    if recording.look(recording.open_file(sound)) is None:
        raise RuntimeError("a recording could not be shown")
    return f"6 planet maps, rings, {craters} places on the Moon, meteors, Jupiter, a recording, {len(examples.EXAMPLES)} examples listed"


def _raw_photo() -> str:
    """LibRaw is a file of its own beside the program. The photo written here is a plain number pattern in the DNG layout."""
    import numpy as np
    import tifffile

    from .ingest.reader import read_exposure, read_raw
    from .worker.jobs import ImportJob

    y, x = np.mgrid[:160, :240]
    data = (np.array([[1000, 2000], [2000, 3000]])[y % 2, x % 2] + x).astype(np.uint16)
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), True), (50708, "s", 0, "Self test", True), (271, "s", 0, "Self", True), (272, "s", 0, "Self test", True),
        (33421, "H", 2, (2, 2), True), (33422, "B", 4, (0, 1, 1, 2), True), (33434, "2I", 1, (30, 1), True),
        (50721, "2i", 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), True), (36867, "s", 0, "2024:01:02 22:30:00", True),
    ]  # fmt: skip
    path = Path(os.environ["JBVBS_HOME"]) / "self-test.dng"
    tifffile.imwrite(path, data, photometric=32803, extratags=tags, metadata=None)
    e = read_exposure(path)
    if e.bayer_pattern != "RGGB" or e.date_obs is None or e.exposure_s != 30 or not np.array_equal(read_raw(e), data):
        raise RuntimeError(f"a raw photo was not read correctly: {e.bayer_pattern}, {e.date_obs}, {e.exposure_s}")
    from .core.store import Store

    store = Store()
    ds = store.create_dataset("Self-test photo")
    _job(ImportJob(ds, [str(path)]))
    if len(store.exposures(ds)) != 1:
        raise RuntimeError("the raw photo was not imported")
    import rawpy

    return f"read and imported, LibRaw {'.'.join(map(str, rawpy.libraw_version))}"


def _xisf() -> str:
    """Pixels packed in each way PixInsight can use have to come back unchanged. The unpacking libraries are the part a package can lack."""
    import struct
    import zlib

    import lz4.block
    import numpy as np
    import zstandard

    from .ingest.reader import read_exposure, read_raw

    data = (np.arange(64 * 48) % 5000).astype("<u2").reshape(48, 64)
    ways = {"zlib": zlib.compress, "lz4": lambda b: lz4.block.compress(b, store_size=False), "zstd": zstandard.ZstdCompressor().compress}
    path = Path(os.environ["JBVBS_HOME"]) / "self-test.xisf"
    for codec, pack in ways.items():
        body = pack(data.tobytes())
        head = (
            '<?xml version="1.0"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf"><Image geometry="64:48:1" sampleFormat="UInt16" '
            f'compression="{codec}:{data.nbytes}" location="attachment:1024:{len(body)}"/></xisf>'
        ).encode()
        path.write_bytes(b"XISF0100" + struct.pack("<II", len(head), 0) + head.ljust(1008, b"\0") + body)
        if not np.array_equal(read_raw(read_exposure(path)), data):
            raise RuntimeError(f"an XISF file packed with {codec} was not read correctly")
    path.unlink()
    return "read with " + ", ".join(ways)


def _blink(w: Any, app: Any, store: Any) -> None:
    """Blink has to show the photo written by the check before, with its own picture."""
    photo = next((d for d in store.datasets() if d.name == "Self-test photo"), None)
    if photo is None:
        raise RuntimeError("the raw photo for Blink is missing")
    w.ctx.set_dataset(photo.id)
    w.navigate("blink")
    page, end = w.pages["blink"], time.monotonic() + 30
    while page.shown_id is None and not page.problems and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    if page.shown_id is None:
        raise RuntimeError(f"Blink showed no picture: {list(page.problems.values())}")


def _pages() -> str:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from .core import settings
    from .core.store import Store
    from .ui import registry, theme
    from .ui.window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.apply(app)  # type: ignore[arg-type]
    store = Store()
    w = MainWindow(store, settings.load())
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    try:
        for entry in registry.PAGES:
            w.navigate(entry.key)
            end = time.monotonic() + 0.4
            while time.monotonic() < end:
                app.processEvents()
            if entry.key not in w.pages:
                raise RuntimeError(f"{entry.title} could not be opened")
        _blink(w, app, store)
        from .ui import features

        for f in features.shown():  # every view the search leads to
            if "view" in f.args:
                w.navigate(f.page, **f.args)
                app.processEvents()
        return f"{len(w.pages)} pages, icon {'present' if not w.windowIcon().isNull() else 'missing'}"
    finally:
        w.ctx.jobs.shutdown()
        w.close()


def _real_data(folder: str) -> str:
    from .core.store import Store
    from .worker.jobs import AnalysisJob, ImportJob, ReportJob

    out = Path(os.environ["JBVBS_HOME"])
    files = sorted(str(p) for p in Path(folder).glob("*.fit*"))[:4]
    if not files:
        raise FileNotFoundError("no exposures in the test folder")
    store = Store()
    ds = store.create_dataset(f"Self-test {time.strftime('%H%M%S')}")
    _job(ImportJob(ds, files))
    _job(AnalysisJob(ds, ["forensics", "satellite"], combined=False))
    runs = [(r.engine, str(r.status)) for r in store.runs(ds)]
    if len(runs) != 2 or any(status != "completed" for _, status in runs):
        raise RuntimeError(f"the analysis did not complete: {[(r.engine, str(r.status), r.error) for r in store.runs(ds)]}")
    sizes = []
    for fmt, suffix in (("pdf", "pdf"), ("html", "html"), ("csv", "zip")):
        target = out / f"self-test.{suffix}"
        _job(ReportJob(ds, str(target), fmt))
        sizes.append(f"{fmt} {target.stat().st_size:,} bytes")
    return f"{len(store.exposures(ds))} exposures, runs {runs}, reports {', '.join(sizes)}"


def run_self_test(result_path: str) -> int:
    from . import __version__
    from .core import paths, privacy

    home = os.environ.get("JBVBS_HOME")
    if not home or Path(home).resolve() == paths.default_home().resolve():
        return 2
    results: dict[str, dict[str, Any]] = {}

    def check(name: str, work: Callable[[], str]) -> None:
        started = time.monotonic()
        try:
            text, ok = work(), True
        except Exception:
            text, ok = privacy.clean(traceback.format_exc()), False
        results[name] = {"ok": ok, "detail": text, "seconds": round(time.monotonic() - started, 2)}

    check("libraries", _libraries)
    check("fast calculations", _fast_loops)
    check("certificates", _certificates)
    check("analysis modules", _modules)
    check("sky events", _sky)
    check("maps and calculations", _maps)
    check("raw photo", _raw_photo)
    check("XISF", _xisf)
    check("pages", _pages)
    if folder := os.environ.get("JBVBS_TEST_SUBS"):
        check("import, analysis and reports", lambda: _real_data(folder))
    report = {
        "version": __version__, "packaged": bool(getattr(sys, "frozen", False)), "program": Path(sys.executable).name,
        "results": results,
    }  # fmt: skip
    Path(result_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if all(r["ok"] for r in results.values()) else 1


__all__ = ["run_self_test"]
