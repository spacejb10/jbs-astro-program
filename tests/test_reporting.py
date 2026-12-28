"""Reports and exports. No astronomical values are made up here.

Records are index entries or bookkeeping rows without any measurement. Numbers are hand-worked arithmetic that
checks a formula; they stand for nothing observed.
"""

import csv
import io
import json
import math
import re
import zipfile

import numpy as np
import pytest

from jbvbs.core.errors import JbvbsError
from jbvbs.core.models import Candidate, Exposure, LightCurve, Status
from jbvbs.reporting import build, content, tables
from jbvbs.reporting import curves as cv
from jbvbs.reporting import interactive as ia
from jbvbs.reporting import lightcurves as lx
from jbvbs.reporting import text as tx
from jbvbs.reporting.candidates import export_candidates
from jbvbs.worker.jobs import ReportJob

NASTY = '<script>alert(1)</script> & "x" $y_1$'


def quiet(_f, _m=""): ...


def job(store, tmp_path, fmt, name="Test bookkeeping rows", **kw):
    ds = store.create_dataset(name)
    return ds, ReportJob(ds, str(tmp_path / f"out{build.SUFFIXES[fmt]}"), fmt, **kw)


def bare_curve(n=3):
    """A curve in which no exposure was measured: every value is missing."""
    return LightCurve("test:none", f"Test row without measurements {NASTY}", list(range(1, n + 1)), [2440587.5 + i for i in range(n)],
                      [None] * n, [None] * n, [int(cv.PhotFlag.NOT_REGISTERED)] * n)  # fmt: skip


def bare_candidate(**kw):
    return Candidate("anomaly", f"test bookkeeping record {NASTY}", "none", "low", [], [], "test:row", **kw)


# ---- arithmetic --------------------------------------------------------------------------------
def test_magnitude_conversion():
    m, bright, faint = cv.to_magnitude(np.array([1.0, 100.0, 0.01]), np.array([0.0, 0.0, 0.0]))
    assert m == pytest.approx([0, -5, 5])
    assert bright == pytest.approx([0, 0, 0]) and faint == pytest.approx([0, 0, 0])
    # Ends of the interval 1 +- 0.5, worked by hand: 2.5 log10(1.5) and -2.5 log10(0.5).
    m, bright, faint = cv.to_magnitude(np.array([1.0]), np.array([0.5]))
    assert bright[0] == pytest.approx(0.440228) and faint[0] == pytest.approx(0.752575)
    # First order for small errors: 1.0857 x e / f on both sides.
    _, bright, faint = cv.to_magnitude(np.array([2.0]), np.array([2e-4]))
    assert bright[0] == pytest.approx(1.085736e-4, rel=1e-3) and faint[0] == pytest.approx(1.085736e-4, rel=1e-3)


def test_magnitude_limits_and_missing_values():
    m, bright, faint = cv.to_magnitude(np.array([1.0, -1.0, 0.0, np.nan, 1.0]), np.array([2.0, 1.0, 1.0, 1.0, np.nan]))
    assert math.isinf(faint[0]) and np.isfinite(bright[0])  # reaches zero light: no fainter limit
    assert np.isnan(m[1:4]).all() and np.isnan(faint[1:4]).all()
    assert m[4] == 0 and np.isnan(bright[4]) and np.isnan(faint[4])


def test_stretches_split_at_pauses_and_at_a_single_lost_step():
    t = np.array([0.0, 1, 2, 4, 5, 20, 21])  # arithmetic: spacing 1, one step lost, then a long pause
    assert [list(s) for s in cv.stretches(t)] == [[0, 1, 2], [3, 4], [5, 6]]
    assert [list(s) for s in cv.stretches(t, longest=3)] == [[0, 1, 2, 3, 4], [5, 6]]
    assert cv.stretches(np.empty(0)) == []


def test_lines_never_cross_a_missing_or_unused_row():
    n = 7
    zero = np.zeros(n)
    used = np.array([True, True, True, True, False, True, True])
    index = np.array([0, 1, 3, 4, 5, 6, 7])  # row 2 has no value although its neighbours are close in time
    p = cv.Points(index, np.array([0.0, 1, 2, 3, 4, 5, 6]), zero, zero, zero, zero.astype(int), used, used, 1)
    assert [list(r) for r in cv.joinable(p)] == [[0, 1], [2, 3], [5, 6]]


def test_bins_are_weighted_means_of_the_given_numbers():
    t = np.array([0.0, 1, 2, 10, 11, 12, 13])
    f = np.array([1.0, 2, 3, 5, 5, 5, 5])
    e = np.array([1.0, 1, 1, 2, 2, 2, 2])
    rows = cv.bin_means(t, f, e, 5.0)
    assert rows[:, 0] == pytest.approx([1.0, 11.5]) and rows[:, 1] == pytest.approx([2.0, 5.0])
    # Scatter of 1, 2, 3: sqrt(2 / (2 x 3)) = 0.577, equal to the propagated 1 / sqrt(3); the second is 2 / sqrt(4).
    assert rows[:, 2] == pytest.approx([0.57735, 1.0]) and rows[:, 3].tolist() == [3, 4]
    assert cv.bin_means(t[:2], f[:2], e[:2], 5.0).shape == (0, 4)  # too few to average
    assert cv.bin_means(t, f, e, 0.0).shape == (0, 4)


def test_time_conversion_uses_the_unix_epoch():
    assert tx.jd_to_iso(2440587.5) == "1970-01-01T00:00:00.000Z"
    assert tx.jd_to_iso(2451545.0) == "2000-01-01T12:00:00.000Z"
    assert tx.jd_to_iso(None) == tx.jd_to_iso(float("nan")) == tx.jd_to_iso(5.0) == ""


def test_flag_masks():
    f = cv.PhotFlag
    assert cv.main_flag(0) == 0 and cv.flag_text(0) == "None"
    both = int(f.LOW_SNR | f.SATURATED)
    assert cv.main_flag(both) == f.SATURATED
    assert cv.flag_text(both) == "Saturated; Low signal-to-noise"
    assert cv.is_blocking(f.CLOUDY) and not cv.is_blocking(f.LOW_SNR)
    assert "Unknown flag 1024" in cv.flag_text(1024)
    assert set(cv.FLAG_LABELS) == {x for x in f if x}


# ---- text --------------------------------------------------------------------------------------
def test_missing_values_are_empty_and_zero_stays_zero():
    assert tx.csv_value(None) == tx.csv_value(float("nan")) == tx.csv_value(np.float64("nan")) == ""
    assert tx.csv_value(0) == "0" and tx.csv_value(0.0) == "0.0" and tx.csv_value(-1.5) == "-1.5"
    assert tx.csv_value(True) == "yes" and tx.number(None) == "Not recorded"
    assert tx.csv_value(2460310.123456789) == "2460310.123456789" and tx.number(2460310.123456) == "2460310.123456"


def test_csv_cannot_carry_a_formula():
    for bad in ("=1+1", "+1", "-x", "@a", "\t=1"):
        assert tx.csv_value(bad).startswith("'")
    text = tx.csv_text(["a,b", '"q"'], [["x\ny", "=1"]], ["name, =cmd()\nnext"])
    lines = text.split("\r\n")
    assert lines[0].startswith("# The first 2 lines") and lines[1] == "# name, '=cmd() next"
    assert list(csv.reader(io.StringIO("\r\n".join(lines[2:])))) == [["a,b", '"q"'], ["x\ny", "'=1"]]


@pytest.mark.parametrize("text", ["../../x", "a/b\\c:d*?", "CON", "nul.txt", "", " . ", "é ü 星", "x" * 300, "a\nb"])
def test_file_names_are_safe(text):
    name = tx.safe_filename(text)
    assert name and len(name) <= 81 and not re.search(r'[<>:"/\\|?*\n]', name) and name[-1] not in " ."
    assert name.split(".")[0].lower() not in ("con", "nul")


def test_script_data_cannot_close_the_script():
    text = ia.script_json({"a": "</script><!--", "b": float("nan")})
    assert "<" not in text and json.loads(text) == {"a": "</script><!--", "b": None}


def test_a_failed_write_leaves_the_old_file(tmp_path):
    target = tmp_path / "x.csv"
    target.write_text("old")
    with pytest.raises(ValueError), tx.atomic(target) as tmp:
        tmp.write_text("half")
        raise ValueError
    assert target.read_text() == "old" and [p.name for p in tmp_path.iterdir() if p.is_file()] == ["x.csv"]
    with pytest.raises(JbvbsError), tx.atomic(tmp_path / "light.fit") as tmp:
        tmp.write_text("no")


# ---- light curve exports without measurements --------------------------------------------------
def test_unmeasured_exposures_are_empty_fields(tmp_path):
    out = lx.export_lightcurves([bare_curve()], tmp_path / "c.csv", "csv", files={1: "=evil.fit", 2: "b.fit"})
    text = out.read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert len(rows) == 3
    assert rows[0]["file"] == "'=evil.fit" and rows[2]["file"] == ""
    assert rows[0]["utc_mid_exposure [ISO 8601, UTC]"].startswith("1970-01-01")
    for r in rows:
        assert r["relative_flux [median of the star = 1]"] == r["differential_magnitude [mag, 0 = median of the star]"] == ""
        assert r["bjd_mid_exposure [d, BJD TDB]"] == "" and r["flag_meaning"] == "Frame not aligned"
        assert r["used_in_statistics"] == "no"
    assert tx.STAMP in text and "calculated" in text


@pytest.mark.parametrize("fmt,start", [("png", b"\x89PNG"), ("pdf", b"%PDF"), ("html", b"<!DOCTYPE")])
def test_graph_formats_build_without_measurements(tmp_path, fmt, start):
    out = lx.export_lightcurves([bare_curve(), bare_curve(0)], tmp_path / f"c.{fmt}", fmt)
    data = out.read_bytes()
    assert data.startswith(start) and [p.suffix for p in tmp_path.glob("*.*")] == [f".{fmt}"]
    if fmt == "html":
        text = data.decode("utf-8")
        assert "No measurements to draw" in text and "<script>alert" not in text
        assert "default-src 'none'" in text and not re.search(r'(src|href)="https?:', text.split("<script>")[0])


def test_exports_refuse_nonsense(tmp_path):
    with pytest.raises(JbvbsError):
        lx.export_lightcurves([], tmp_path / "a.csv", "csv")
    with pytest.raises(JbvbsError):
        lx.export_lightcurves([bare_curve()], tmp_path / "a.xyz", "xyz")
    with pytest.raises(JbvbsError):
        export_candidates([], tmp_path / "a.zip", "csv")


def test_candidate_export_of_a_bare_record(tmp_path):
    c = bare_candidate(id=1, uid="TEST")
    with zipfile.ZipFile(export_candidates([c], tmp_path / "a.zip", "csv")) as z:
        assert z.namelist() == ["candidates.csv"]
        assert "first_utc_mid_exposure" in z.read("candidates.csv").decode("utf-8-sig")
    body = json.loads(export_candidates([c], tmp_path / "a.json", "json").read_text(encoding="utf-8"))
    assert body["candidates"][0]["ra_deg"] is None and body["statements"][0] == tx.UNVERIFIED


# ---- reports -----------------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["html", "pdf", "csv"])
def test_a_report_on_an_empty_dataset_says_so(store, tmp_path, fmt):
    ds, j = job(store, tmp_path, fmt, name=NASTY)
    out = build.write_report(store, j, quiet)
    assert out.exists() and [p.name for p in tmp_path.glob("out*")] == [out.name]
    if fmt == "html":
        text = out.read_text(encoding="utf-8")
        assert "No observational data has been supplied" in text and "are not validated" in text
        assert "<script>alert" not in text and "&lt;script&gt;" in text and "No analysis has been run." in text
        assert "Plotly" not in text  # nothing to draw, so the library is not embedded
    elif fmt == "csv":
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None and "No observational data has been supplied" in z.read("README.txt").decode("utf-8-sig")
    else:
        assert out.read_bytes().startswith(b"%PDF") and out.read_bytes().rstrip().endswith(b"%%EOF")
    logged = store.history(ds)[0]
    assert logged.action == build.LOGGED and logged.detail == f"{fmt.upper()}: {out}"
    second = build.write_report(store, j, quiet)
    assert second != out and second.exists()  # never replaces


@pytest.mark.parametrize("fmt", ["html", "pdf", "csv"])
def test_a_report_on_index_records_and_outcomes(store, tmp_path, fmt):
    """Header-only exposures, one failed and one insufficient run, one empty completed run, one bare dismissed record."""
    ds, j = job(store, tmp_path, fmt)
    store.add_exposures(ds, [Exposure(path=f"C:/none/{NASTY[:8]}{i}.fit".replace("<", "="), content_id=f"r{i}") for i in range(4)])
    ids = [e.id for e in store.exposures(ds)]
    store.set_excluded(ids[:1], True, "test reason")
    for engine, status, error in (
        ("satellite", "failed", "test failure"), ("transit", "insufficient_data", "test shortage"), ("cosmic_ray", "completed", None),
    ):  # fmt: skip
        store.finish_run(store.start_run(ds, engine, "1.0", {"n": 1}), status, error=error, warnings=["test warning"])
    run = store.runs(ds)[0].id
    kept, gone = store.save_candidates(ds, run, "cosmic_ray", [bare_candidate(), Candidate("anomaly", "t", "m", "low", [], [], "b")])
    store.set_status(gone, Status.DISMISSED, "test dismissal")
    out = build.write_report(store, j, quiet)
    if fmt == "html":
        text = out.read_text(encoding="utf-8")
        for expected in ("test failure", "test shortage", "This is not a negative result", "test dismissal", "test reason",
                         "Not recorded", "test warning", "No measurements are stored.", "Modules that have not been run"):  # fmt: skip
            assert expected in text, expected
        assert "<script>alert" not in text
    elif fmt == "csv":
        with zipfile.ZipFile(out) as z:
            names = z.namelist()
            assert {"exposures.csv", "runs.csv", "candidates.csv", "history.csv", "run_messages.csv"} <= set(names)
            text = z.read("exposures.csv").decode("utf-8-sig")
            rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
            assert len(rows) == 4 and rows[0]["exposure [s]"] == "" and rows[0]["file"].startswith("'=")
    # The same with a scope.
    for kw in ({"run_id": run}, {"candidate_ids": [kept]}):
        assert build.write_report(store, ReportJob(ds, j.out_path, fmt, **kw), quiet).exists()


def test_report_targets_are_checked(store, tmp_path):
    ds = store.create_dataset("Test bookkeeping rows")
    for path, fmt in (("relative.html", "html"), (str(tmp_path / "a.fit"), "html"), (str(tmp_path / "a.doc"), "doc")):
        with pytest.raises(JbvbsError):
            build.write_report(store, ReportJob(ds, path, fmt), quiet)
    with pytest.raises(JbvbsError):
        build.write_report(store, ReportJob(999, str(tmp_path / "a.html"), "html"), quiet)
    assert build.write_report(store, ReportJob(ds, str(tmp_path / "name"), "html"), quiet).name == "name.html"


def test_long_tables_are_capped_with_a_pointer():
    t = content._table(["n"], [[i] for i in range(10)], 4, "numbers")
    assert len(t.rows) == 4 and t.total == 10 and t.right == {0}
    assert content.cap_note(t) == "Showing the first 4 of 10 rows. The CSV report holds all of them in numbers.csv."
    assert content.cap_note(content._table(["n"], [[1]], 4, "numbers")) == ""


def test_record_tables_keep_every_key():
    cols, rows = tables.records([{"a": 1}, {"b": [1, None], "a": None}])
    assert cols == ["a", "b"] and list(rows) == [[1, None], [None, "1 "]]


def test_every_category_is_described_when_space_is_short():
    from types import SimpleNamespace

    kept = [SimpleNamespace(category=c, n=n) for n, c in enumerate("aaaaabbc")]
    assert [c.n for c in content.described(kept, 5)] == [0, 1, 5, 6, 7]
    assert content.described(kept, 8) == kept


def test_pdf_columns_hold_their_longest_word():
    from reportlab.pdfbase.pdfmetrics import stringWidth

    from jbvbs.reporting import pdf_report as pr

    row = ["a_long_file_name_without_blanks_0001.fit", "2461357.357039", "120 s", "Not recorded"]
    t = content.Table(["File", "Time", "Exposure", "Filter"], [row] * 3, 3, "x", set())
    widths = pr._widths(t)
    style = pr.STYLES["cell"]
    assert sum(widths) == pytest.approx(pr.WIDTH)
    for text, width in zip(["a_long_file_name_without_blanks_0001.fit", "2461357.357039", "Exposure", "recorded"], widths, strict=True):
        assert stringWidth(text, style.fontName, style.fontSize) + pr.CELL_GAP <= width
