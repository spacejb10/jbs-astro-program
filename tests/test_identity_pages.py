# ruff: noqa: F811  (pytest fixtures are imported by name)
"""How a catalogue identity is shown on screen, in reports and in exports.

The star is a real one with its real catalogue entries (Gaia DR3 and AAVSO VSX, read 26 Dec 2026). The planet's
numbers are those published for HD 189733 b. Nothing here is a measurement: the records hold none, and the pages must
say so.
"""

import csv
import zipfile

import pytest
from PySide6.QtWidgets import QPushButton
from test_ui import app, filled, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs.core import settings
from jbvbs.core.models import Candidate
from jbvbs.reporting import build
from jbvbs.reporting import identity as idn
from jbvbs.reporting.candidates import export_candidates
from jbvbs.ui.candidates import passes
from jbvbs.ui.datasets import without_sky
from jbvbs.ui.jobs import JobInfo, outcome_text
from jbvbs.worker.jobs import AnalysisJob, PlateSolveJob, ReportJob

NSV_2175 = {
    "class": "possible_match", "headline": "test headline", "reasons": ["test reason one"], "checked": "2026-12-26T20:40:00Z",
    "star": "HD 244988", "names": ["BD+22 947", "TYC 1309-1579-1", "NSV 2175"], "gaia": "3403843877951805568",
    "position": {"ra": 83.67636, "dec": 22.17628, "error_arcsec": None, "n_solutions": 0, "note": ""},
    "answered": ["gaia_dr3", "vsx"], "missing": [{"service": "SIMBAD", "why": "busy"}],
    "matches": [{"service": "AAVSO VSX", "name": "NSV 2175", "identifier": "40799", "kind": "variable", "separation": 0.51,
                 "reliable": True, "doubts": [], "type": "", "type_text": "", "period_d": None,
                 "url": "https://vsx.aavso.org/index.php?view=detail.top&oid=40799", "fetched": "2026-12-26T20:38:00Z",
                 "facts": [["Status in VSX", "Suspected variable"]]}],
    "transits": [],
}  # fmt: skip
PUBLISHED = {
    "planet": "HD 189733 b", "verdict": "insufficient_coverage", "summary": "test summary", "reasons": ["test reason two"], "warnings": ["test warning"],
    "reference": "Published solution", "reference_url": "https://ui.adsabs.harvard.edu/", "source": "NASA Exoplanet Archive",
    "mid_bjd_tdb": None, "mid_jd_utc": None, "sigma_d": None, "duration_d": 1.8 / 24, "duration_err_d": None, "depth": 0.024, "depth_err": None,
    "period_d": 2.218575, "epochs": None, "timing_diff_d": None, "timing_diff_err_d": None, "observed": {}, "coverage": 0.0, "n_in": 0,
    "before_h": None, "after_h": None,
}  # fmt: skip
CHECKS = [
    {"cause": "Thin cloud", "result": "unlikely", "why": "test"},
    {"cause": "Eclipsing binary", "result": "not_tested", "why": "test"},
    {"cause": "Blended neighbour", "result": "possible", "why": "test"},
]


def record(category="variable_star", **extra):
    return Candidate(category, "test bookkeeping record", "none", "low", ["test label reason"], [], f"test {category} {len(extra)}",
                     ra_deg=83.67636, dec_deg=22.17628, extra=extra)  # fmt: skip


def words(widget):
    from PySide6.QtWidgets import QLabel

    return "\n".join(w.text() for w in widget.findChildren(QLabel))


def show(window, app, *items):
    ds = filled(window, app, 2)
    store = window.ctx.store
    ids = store.save_candidates(ds, store.start_run(ds, "variable", "0", {}), "variable", list(items))
    window.ctx.data_changed.emit()
    window.navigate("candidates", candidate_id=ids[0])
    settle(app)
    return ds, ids, window.pages["candidates"]


def test_the_page_keeps_identity_and_evidence_apart(window, app):
    _ds, _ids, page = show(window, app, record(identity=NSV_2175, checks=CHECKS))
    text = words(page.detail)
    for expected in ("What the catalogues say", "Not measured by your telescope", "What your own data show", "HD 244988",
                     "Suspected variable", "0.51 arcsec", "uncertainty not known", "SIMBAD: busy",
                     "Weak evidence", "test label reason", "Cannot tell"):  # fmt: skip
        assert expected in text, expected
    assert "Predicted transit" not in text
    assert any(b.text() == "NSV 2175, from AAVSO VSX" for b in page.detail.findChildren(QPushButton))


def test_a_transit_shows_the_prediction_and_admits_what_is_missing(window, app):
    _ds, _ids, page = show(window, app, record("transit", identity={**NSV_2175, "class": "known_host", "transits": [PUBLISHED]}))
    text = words(page.detail)
    for expected in ("Predicted transit of HD 189733 b", "Too little of the predicted transit was observed", "1.80 h, uncertainty not known",
                     "24.0 parts per thousand", "0 % of the predicted window"):  # fmt: skip
        assert expected in text, expected
    assert "Middle (UTC)" not in text  # no predicted time, so none is shown


def test_a_star_never_looked_up_says_so(window, app):
    _ds, _ids, page = show(window, app, record())
    text = words(page.detail)
    assert idn.NOT_ASKED in text and "switched off" in text
    assert idn.class_label(record()) == "Not looked up" and idn.class_label(record("cosmic_ray")) == ""


def test_every_class_has_words():
    from jbvbs.catalogues.identity import CLASSES, LABELS

    assert set(CLASSES) == set(LABELS)
    for k in CLASSES:
        assert idn.class_label(record(identity={**NSV_2175, "class": k})) == LABELS[k]
        assert not any(w in LABELS[k].lower() for w in ("confirmed new", "discover"))


def test_causes_that_could_explain_it_come_first():
    assert [r[0] for r in idn.checks(record(checks=CHECKS))] == ["Blended neighbour", "Eclipsing binary", "Thin cloud"]


def test_the_list_can_be_searched_by_star_name():
    c = record(identity=NSV_2175)
    assert passes(c, ["nsv", "2175"], "", "", "", "") and passes(c, ["244988"], "", "", "", "")


@pytest.mark.parametrize("fmt", ["html", "pdf", "csv"])
def test_reports_carry_the_identity(store, tmp_path, fmt):
    ds = store.create_dataset("Test bookkeeping rows")
    run = store.start_run(ds, "transit", "0", {})
    store.save_candidates(ds, run, "transit", [record("transit", identity={**NSV_2175, "transits": [PUBLISHED]}, checks=CHECKS)])
    out = build.write_report(store, ReportJob(ds, str(tmp_path / f"out{build.SUFFIXES[fmt]}"), fmt), lambda _f, _m="": None)
    if fmt == "html":
        text = out.read_text(encoding="utf-8")
        assert "NSV 2175" in text and "Predicted transit" in text and "Ordinary causes that were checked" in text
    elif fmt == "csv":
        with zipfile.ZipFile(out) as z:
            assert {"candidate_catalogue_matches.csv", "candidate_transit_predictions.csv", "candidate_ordinary_causes.csv"} <= set(z.namelist())


def test_the_export_of_candidates_carries_the_identity(tmp_path):
    out = export_candidates([record(identity=NSV_2175, checks=CHECKS)], tmp_path / "c.zip", "csv")
    with zipfile.ZipFile(out) as z:
        text = z.read("catalogue_matches.csv").decode("utf-8-sig")
    (row,) = csv.DictReader(line for line in text.splitlines() if not line.startswith("#"))
    assert row["name"] == "NSV 2175" and row["reliable_match"] == "yes" and row["separation [arcsec]"] == "0.51"


def test_a_new_run_keeps_the_identity(store):
    ds = store.create_dataset("Test bookkeeping rows")
    (cid,) = store.save_candidates(ds, store.start_run(ds, "variable", "0", {}), "variable", [record(identity=NSV_2175)])
    again = record()
    again.dedupe_key = store.candidate(cid).dedupe_key
    store.save_candidates(ds, store.start_run(ds, "variable", "0", {}), "variable", [again])
    assert store.candidate(cid).extra["identity"]["star"] == "HD 244988"


def test_sky_positions_are_offered_only_where_they_are_missing(window, app):
    ds = filled(window, app, 2)
    window.navigate("datasets")
    settle(app)
    page, store = window.pages["datasets"], window.ctx.store
    exposures = store.exposures(ds)
    lost = [e for e in exposures if without_sky(e)]
    assert page.messages.sky.isHidden() == (not lost)
    e = next(iter(exposures))
    e.image_type, e.excluded, e.header = "light", False, {}
    assert without_sky(e)
    e.solution = {"cards": {}, "source": "test"}
    assert not without_sky(e)


def test_results_of_solving_and_failed_lookups_are_told():
    done = JobInfo(1, PlateSolveJob(1), "Finding sky positions", outcome="done")
    done.payload = {"solved": 2, "already": 1, "failed": [["a.fit", "not enough stars"]]}
    assert outcome_text(done) == (
        "Sky positions worked out for 2 exposures, 1 already had one, 1 exposure could not be solved (not enough stars). "
        "Run the analysis again to use them."
    )
    run = JobInfo(2, AnalysisJob(1, ["variable"]), "Analysis", outcome="done", payload={"identified": {"errors": ["SIMBAD is busy."]}})
    assert "SIMBAD is busy." in outcome_text(run)


def test_the_new_settings_are_kept(window, app, tmp_path):
    window.navigate("settings")
    page = window.pages["settings"]
    assert not page.online.isChecked() and not page.auto.isEnabled() and page.auto.isChecked()
    page.astap.setText(str(tmp_path / "none.exe"))
    page.astap.editingFinished.emit()
    assert "no file" in page.rows["astap"].problem.text() and not settings.load().astap_path
    other = tmp_path / "other.exe"
    other.write_bytes(b"")
    page.astap.setText(str(other))
    page.astap.editingFinished.emit()
    assert "not ASTAP" in page.rows["astap"].problem.text() and not settings.load().astap_path
    program = tmp_path / "astap.exe"
    program.write_bytes(b"")
    page.astap.setText(f'"{program}"')
    page.astap.editingFinished.emit()
    page.auto.setChecked(False)
    assert settings.load().astap_path == str(program) and not settings.load().auto_identify and not settings.load().online_enabled
