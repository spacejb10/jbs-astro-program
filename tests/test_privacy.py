"""No default export may hold an exact observing site or a full file path. The site is Greenwich, the user "secretuser" does not exist,
and nothing here is a measurement: every number is a label to look for."""

import base64
import json
import logging
import re
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
from test_radio import live, page  # noqa: F401  (page is a fixture)
from test_radio_mine import METEOR, ready
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs.core import privacy
from jbvbs.core.models import Candidate, Evidence, Exposure, LightCurve, Measurement, Sighting
from jbvbs.ingest import headers
from jbvbs.reporting import build
from jbvbs.reporting import lightcurves as lx
from jbvbs.reporting.candidates import export_candidates
from jbvbs.worker.jobs import ReportJob

LAT, LON, ELEV, AIR = 51.4769, -0.0005, 46.987, 1.2345678
BJD = 2451545.123456789
FOLDERS = ("C:\\Users\\secretuser\\My Pictures\\", "D:/astro/secretuser/", "\\\\nasbox\\secretuser\\", "/home/secretuser/night/")
PATHS = [f"{f}light {i}.fit" for i, f in enumerate(FOLDERS)]
SAID = " and ".join([*PATHS, repr(PATHS[0]), json.dumps(PATHS[2])])  # as messages and error texts write them
SITE = "Site latitude is unreadable (SITELAT = '51 28 36.84 north')."
SECRETS = ("secretuser", "nasbox", "Users", "My Pictures", "51.47", "0.0005", "46.98", "1.23456", ".123456789", ".1234568", "28 36.84")


def pdf_text(data: bytes) -> str:
    """Everything a PDF holds: its bytes outside the streams, every stream with text unpacked, and the drawn letters joined."""
    out = [re.sub(rb"stream\r?\n.*?endstream", b"", data, flags=re.S).decode("latin-1")]  # packed bytes are noise, unpacked below
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", data, re.S):
        raw = m[1]
        if raw.rstrip().endswith(b"~>"):
            raw = base64.a85decode(raw.strip()[:-2])
        try:
            text = zlib.decompressobj().decompress(raw).decode("latin-1")
        except zlib.error:
            continue  # a picture
        if "BT" in text:  # fonts and pictures hold no sentences
            text += "\n" + "".join(re.findall(r"\(((?:\\.|[^\\()])*)\)", text))
            out.append(text)
    return "\n".join(out)


def everything(path: Path) -> str:
    """All text of an exported file, unpacked, with its own name and the names inside it."""
    data = path.read_bytes()
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return "\n".join([z.comment.decode("latin-1"), *(f"{i.filename} {i.comment!r} {i.extra!r}\n{z.read(i).decode('utf-8-sig')}" for i in z.infolist())])
    if path.suffix == ".pdf":
        return pdf_text(data)
    if path.suffix == ".png":  # the parts of a PNG that hold text
        return "\n".join(m.decode("latin-1") for m in re.findall(rb"(?:tEXt|iTXt|zTXt|eXIf).{0,2000}", data, re.S))
    text = data.decode("utf-8-sig")
    # the graph library is the same in every file and full of numbers
    return re.sub(r"<script>(?!const).*?</script>", "", text, flags=re.S)


def leaks(text: str) -> list[str]:
    return [s for s in SECRETS if s.lower() in text.lower()]


def clean(path: Path) -> str:
    text = everything(path)
    assert leaks(text) == [], path.name
    assert not re.search(r"(?<![A-Za-z])[A-Z]:[\\/]{1,2}\w", text), "a drive and folder"
    return text


def curve(n=len(PATHS)):
    return LightCurve(
        "test:row", "Test row", list(range(1, n + 1)), [2451545.0 + i for i in range(n)], [1.0] * n, [None] * n, [0] * n,
        bjd_tdb=[BJD] * n, aux={"airmass": [AIR] * n}, time_note=f"Test note {SAID}",
    )  # fmt: skip


def candidate(**kw):
    return Candidate(
        "anomaly", f"Test record {SAID}", "none", "low", [SAID], [Sighting(i + 1, 1.0, 2.0, 2451545.0, {"note": SAID}) for i in range(len(PATHS))],
        "test:row", [Measurement("file", PATHS[0])], [Evidence(SAID)], [SAID], [SAID], extra={"note": SAID}, **kw,
    )  # fmt: skip


@pytest.fixture
def full(store):
    """A dataset with the site and the paths in every place that can hold them."""
    ds = store.create_dataset(f"Night of {PATHS[0]}")
    store.add_exposures(ds, [
        Exposure(path=p, content_id=f"r{i}", site_lat_deg=LAT, site_lon_deg=LON, site_elev_m=ELEV, jd_utc_mid=2451545.0 + i, issues=[SAID, SITE])
        for i, p in enumerate(PATHS)
    ])  # fmt: skip
    ids = [e.id for e in store.exposures(ds)]
    store.set_excluded(ids[:1], True, SAID)
    bad = store.start_run(ds, "satellite", "1.0", {"folder": PATHS[0]})
    store.finish_run(bad, "failed", error=SAID, warnings=[SAID])
    run = store.start_run(ds, "anomaly", "1.0", {"folder": PATHS[1]})
    store.save_lightcurves(ds, run, [curve()])
    ids = store.save_candidates(ds, run, "anomaly", [candidate(lightcurve_key="test:row")])
    store.finish_run(run, "completed", notes=[SAID], limitations=[SAID], warnings=[SAID], summary=[Measurement("file", PATHS[2], note=SAID)],
                     tables={"rows": [{"file": PATHS[0], "text": SAID, "mid_bjd_tdb": BJD}]})  # fmt: skip
    store.log("note", SAID, dataset_id=ds, candidate_id=ids[0])
    return ds


def report(store, ds, tmp_path, fmt, **kw):
    return build.write_report(store, ReportJob(ds, str(tmp_path / f"out{build.SUFFIXES[fmt]}"), fmt, **kw), lambda *_a: None)


# ---- the reader of this test must be able to see a leak --------------------------------------------------------
def test_the_check_itself_sees_a_leak(store, full, tmp_path, monkeypatch):
    monkeypatch.setattr(privacy, "clean", lambda t: t)
    for fmt in ("csv", "html", "pdf"):
        assert "secretuser" in leaks(everything(report(store, full, tmp_path, fmt))), fmt


# ---- every default export --------------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["csv", "html", "pdf"])
def test_reports(store, full, tmp_path, fmt):
    text = clean(report(store, full, tmp_path, fmt))
    if fmt != "pdf":  # the names stay, so nothing was simply emptied
        assert all(Path(p).name in text for p in PATHS)
    if fmt == "csv":
        assert "51.5,0.0," in text and "rounded for privacy" in text and "airmass [" not in text and "site_elevation" not in text


@pytest.mark.parametrize("fmt", ["html", "pdf"])
def test_only_the_tables_can_be_exact(store, full, tmp_path, fmt):
    clean(report(store, full, tmp_path, fmt, exact=True))


def test_the_tick_gives_everything(store, full, tmp_path):
    text = everything(report(store, full, tmp_path, "csv", exact=True))
    assert all(p in text for p in PATHS) and "51.4769" in text and "46.987" in text and str(AIR) in text and "DO NOT SHARE" in text


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_candidates(store, full, tmp_path, fmt):
    c = store.candidates(full)[0]
    out = export_candidates([c], tmp_path / ("c.zip" if fmt == "csv" else "c.json"), fmt,
                            files={e.id: e.path for e in store.exposures(full)}, history={c.id: store.history(candidate_id=c.id)})  # fmt: skip
    assert all(Path(p).name in clean(out) for p in PATHS)


@pytest.mark.parametrize("fmt", ["csv", "html", "png", "pdf"])
def test_light_curves(tmp_path, fmt):
    clean(lx.export_lightcurves([curve()], tmp_path / f"c.{fmt}", fmt, files=dict(enumerate(PATHS, 1))))


def test_radio(page, tmp_path, monkeypatch):  # noqa: F811
    from jbvbs.ui import exports

    live(page)
    page.go("mine")
    m = page.mine
    assert not m.with_place.isChecked()
    m.open(METEOR)
    page.settle(lambda: m.recording is not None)
    m.form.fields["place"].setText(f"{LAT}, {LON}")
    m.form.take(True)
    ready(page)
    m.tools["meteors"].click()
    page.settle(lambda: m.result is not None)
    monkeypatch.setattr(exports, "ask_path", lambda _p, _t, name, suffix, _k: tmp_path / (name + suffix))

    def save():
        m.save_result()
        for what in ("spectrum", "signal"):
            m.save_numbers(what)
            m.save_png(what)
        return [p.read_text(encoding="utf-8-sig") for p in tmp_path.glob("*.csv")]

    texts = save()
    assert len(texts) == 3 and all("51.47" not in t and str(METEOR.parent) not in t for t in texts)
    for p in tmp_path.glob("*.png"):
        assert everything(p) == ""
    m.with_place.setChecked(True)
    assert sum("51.4769" in t for t in save()) == 1  # one file for one tick
    assert not m.with_place.isChecked()
    m.with_place.setChecked(True)
    page.go("on")
    page.go("mine")
    assert not m.with_place.isChecked()


# ---- the tick box ---------------------------------------------------------------------------------------------
def test_the_tick_box_is_off_every_time(window, app, tmp_path, monkeypatch):  # noqa: F811
    from jbvbs.ui.reports import EXACT, EXACT_HINT

    assert EXACT == "Include my exact location and file paths" and EXACT_HINT == "Only tick this if you're not sharing the file."
    ds = window.ctx.store.create_dataset("Test without exposures")
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    window.navigate("reports")
    settle(app)
    p = window.pages["reports"]
    jobs = []
    monkeypatch.setattr(window.ctx.jobs, "submit", lambda job, title: jobs.append(job))
    p.set_folder(tmp_path)
    p.name.setText("test")
    assert not p.exact.isChecked() and p.exact_box.isHidden() == (p.fmt_key != "csv")
    p._cards.button(2).click()
    assert p.fmt_key == "csv" and p.exact_box.isVisible() and not p.exact.isChecked()
    p.exact.setChecked(True)
    p._write()
    p._write()
    assert [j.exact for j in jobs] == [True, False] and not p.exact.isChecked()
    p.exact.setChecked(True)
    p._cards.button(0).click()
    p._cards.button(2).click()
    assert not p.exact.isChecked()
    p.exact.setChecked(True)
    window.navigate("home")
    settle(app)
    window.navigate("reports")
    settle(app)
    assert not p.exact.isChecked()


# ---- logs -----------------------------------------------------------------------------------------------------
def test_logs_hold_no_folders(app_home, monkeypatch):
    import faulthandler

    from jbvbs.core import paths
    from jbvbs.ui import app as program

    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    monkeypatch.setattr(faulthandler, "enable", lambda *_a: None)
    program.start_logging()
    mine = [h for h in root.handlers if h not in before]
    try:
        try:
            raise OSError(2, "No such file", PATHS[0])
        except OSError:
            logging.getLogger("jbvbs.test").exception("import of %s failed", PATHS[1])
    finally:
        for h in mine:
            root.removeHandler(h)
            h.close()
        root.setLevel(level)
        logging.captureWarnings(False)
    text = (paths.logs_dir() / "interface.log").read_text(encoding="utf-8")
    assert "light 0.fit" in text and "light 1.fit" in text and "test_privacy.py" in text
    assert leaks(text) == [] and not re.search(r"[A-Z]:[\\/]", text)


# ---- the helper -----------------------------------------------------------------------------------------------
def test_an_unreadable_site_is_not_quoted():
    issues = " ".join(headers.parse_header({"SITELAT": "51 28 36.84 north", "SITELONG": -0.0005}, PATHS[0]).issues)
    assert "28 36.84" in issues and "28 36" not in privacy.clean(issues)
    assert privacy.clean(SITE) == "Site latitude is unreadable (SITELAT, value left out)."


@pytest.mark.parametrize("same", ["https://a.org/b/c/d", "1/2 and a/b", "12:30/13:00", "https://archive.org/home/x/y", "RA 12:34:56 / Dec +1"])
def test_other_text_is_left_alone(same):
    assert privacy.clean(same) == same


def test_the_users_own_folder_is_cut():
    assert str(Path.home()) not in privacy.clean(f"The log is in {Path.home()}") and Path.home().name not in privacy.clean(str(Path.home() / "x" / "a.fit"))


def test_the_site_cannot_be_worked_out_again():
    """Two sites on opposite sides of the Earth differ by at most 43 ms in BJD, less than one step of the exported number."""
    assert 86400 * 10**-privacy.BJD_DECIMALS > 2 * 6378.137 / 299792.458
    out = privacy.curve(curve())
    assert "airmass" not in out.aux and np.allclose(out.bjd_tdb, BJD, atol=1e-6) and curve().aux["airmass"][0] == AIR
