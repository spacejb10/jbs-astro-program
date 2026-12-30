"""What the privacy check of 2026-12-28 found. All names, places and serial numbers are invented; nothing here is a measurement."""

import json
from types import SimpleNamespace

import pytest
from test_catalogues import client
from test_privacy import everything, report
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs.catalogues import services
from jbvbs.catalogues.client import OfflineMiss, Reply, TransportError
from jbvbs.core import forget, paths, privacy, settings
from jbvbs.core.models import Exposure, LightCurve
from jbvbs.radio import results
from jbvbs.worker import main as worker

EVIL = '<img src="//outside.invalid/share/x.png">'
CAMERA, SCOPE = "ZWO ASI999MC Pro (SN:ZQXCAM77123)", "S50_a1b2c3d4"


# ---- what leaves the computer ----------------------------------------------------------------------------
def test_switching_lookups_off_stops_the_requests_still_to_come(store):
    c, asked = client(store, [TransportError("no answer"), Reply(200, "[]")])
    c.sleep = lambda _s: setattr(c.settings, "online_enabled", False)
    with pytest.raises(OfflineMiss):
        services.skybot(c, 10.0, 20.0, 2461000.5)
    assert len(asked) == 1


def test_a_running_job_sees_the_switch(app_home):
    cfg = settings.Settings(online_enabled=True)
    cfg.save()
    told = []
    progress = worker.watched(SimpleNamespace(progress=lambda *a: told.append(a)), cfg)
    progress(0.1, "x")
    assert cfg.online_enabled and told == [(0.1, "x")]
    settings.Settings(online_enabled=False).save()
    progress(0.2, "x")
    assert not cfg.online_enabled


def test_the_asteroid_question_holds_no_exact_position(store):
    sent = []
    c, _ = client(store, [])
    c.transport = lambda _url, params: sent.append(params) or Reply(200, "[]")
    services.skybot(c, 83.6331, 22.0145, 2461000.5)
    assert (sent[0]["-ra"], sent[0]["-dec"]) == ("83.6", "22.0")
    # the wider circle still holds everything within the old one
    moved = services.separation_arcsec(83.6331, 22.0145, 83.6, 22.0)
    assert float(sent[0]["-rd"]) * 3600 >= services.SKYBOT_RADIUS + moved


def test_settings_name_every_service():
    from jbvbs.ui.settings_page import ONLINE_TEXT

    text = " ".join(ONLINE_TEXT)
    assert "projectpluto.com" in text and "SatChecker" in text and "cloud forecast" in text


# ---- what people share -----------------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "shared"), [
    (CAMERA, "ZWO ASI999MC Pro"), (SCOPE, "S50"), ("QHY268M-1a2b3c4d5e6f7a8b9", "QHY268M"), ("Mount serial no. 12345", "Mount"), ("Cam #0012345", "Cam"),
    ("ZWO ASI294MC Pro", "ZWO ASI294MC Pro"), ("Canon EOS 600D", "Canon EOS 600D"), ("ILCE-7M3", "ILCE-7M3"), ("Newton 200/1000", "Newton 200/1000"),
    ("Celestron C9.25", "Celestron C9.25"), ("Seestar S50", "Seestar S50"), ("ZWO CCD ASI2600MM", "ZWO CCD ASI2600MM"), (None, None),
])  # fmt: skip
def test_serial_numbers_are_cut_from_names(name, shared):
    assert privacy.model(name) == shared


@pytest.mark.parametrize("fmt", ["csv", "html", "pdf"])
def test_reports_hold_no_serial_number(store, tmp_path, fmt):
    ds = store.create_dataset("Label rows")
    store.add_exposures(ds, [Exposure(path="a.fit", content_id="r1", jd_utc_mid=2451545.0, camera=CAMERA, telescope=SCOPE)])
    text = everything(report(store, ds, tmp_path, fmt))
    assert "ZQXCAM77123" not in text and "a1b2c3d4" not in text


def test_radio_tables_run_nothing_in_a_spreadsheet():
    facts = SimpleNamespace(kind="", start=None, centre=None, rate=None, place=None)
    r = SimpleNamespace(facts=facts, name="a,=HYPERLINK(1).wav", form="WAV")
    text = results.table(r, "Title", ("What", "Value"), [("=1+1", -2.5)])
    assert ",=HYPERLINK" not in text and "\n=1+1" not in text and "'=1+1,-2.5" in text


def test_the_list_for_my_place_is_chosen_with_the_rounded_place(window, monkeypatch):  # noqa: F811
    from jbvbs.ui import sky_events

    assert sky_events.rough(SimpleNamespace(lat_deg=-48.8766, lon_deg=-123.3933)) == (-48.9, -123.4)
    assert sky_events.rough(None) is None


# ---- harmful files ---------------------------------------------------------------------------------------
def test_text_from_a_file_is_never_a_web_page_in_a_tooltip(app):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextDocument

    from jbvbs.ui.exposure_model import AT, ExposureModel
    from jbvbs.ui.widgets import ElidedLabel, plain_tip

    def shown(tip):
        d = QTextDocument()
        d.setHtml(tip)
        return d.toPlainText()

    assert plain_tip("ordinary text") == "ordinary text" and shown(plain_tip("a < b")) == "a < b"
    assert "<img" not in plain_tip(EVIL) and shown(plain_tip(EVIL)) == EVIL
    assert "<img" not in ElidedLabel(EVIL).toolTip()
    m = ExposureModel()
    m.set_exposures([Exposure(path=EVIL, content_id="r1", image_type="light", issues=[EVIL])])
    for column in ("file", "status"):
        assert "<img" not in m.data(m.index(0, AT[column]), Qt.ItemDataRole.ToolTipRole)


# ---- deleting what is private ----------------------------------------------------------------------------
def filled(store):
    cfg = settings.Settings(user_name="Zqxname", name_asked=True, site_lat_deg=-48.8766, site_lon_deg=-123.3933, site_elev_m=1234.5,
                            ui={"deepsky.recent": [r"C:\zqxfolder\a.fit"], "radio.recent": [r"C:\zqxfolder\a.wav"], "radio.page": "on"})  # fmt: skip
    cfg.save()
    ds = store.create_dataset("Label rows")
    header = {"SITELAT": -48.8766, "OBSGEO-X": 1.5, "OBSERVER": "Zqxname", "GAIN": 100}
    said = "Site latitude is unreadable (SITELAT = '-48.8766 x')."
    store.add_exposures(ds, [Exposure(path="a.fit", content_id="r1", jd_utc_mid=2451545.0, header=header, issues=[said],
                                      site_lat_deg=-48.8766, site_lon_deg=-123.3933, site_elev_m=1234.5)])  # fmt: skip
    run = store.start_run(ds, "anomaly", "1.0", {})
    store.save_lightcurves(ds, run, [LightCurve("k", "Test row", [1], [2451545.0], [1.0], [None], [0])])
    store.cache_put("simbad", "{}", ["zqxanswer"])
    for name in ("cache/x.bin", "solar/kp.json", "radio/callisto/x.fit.gz", "radio/pulsars.json", "deep sky/answers.sqlite3", "catalogues/predictions.json",
                 "exports/mine.csv", "deep sky/positions.json", "red spot.json", "backups/b.sqlite3"):  # fmt: skip
        p = paths.home() / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    (paths.home() / "radio" / "answers.json").write_text(json.dumps({"a.wav|1|2": {"place": [-48.8766, -123.3933], "kind": "iq"}}))
    return cfg, ds


def test_private_details_are_deleted_and_results_stay(store):
    cfg, ds = filled(store)
    assert forget.everything(store, cfg) == []
    home = paths.home()
    for name in ("cache/x.bin", "solar/kp.json", "radio/callisto/x.fit.gz", "radio/pulsars.json", "deep sky/answers.sqlite3", "catalogues/predictions.json"):
        assert not (home / name).exists(), name
    for name in ("exports/mine.csv", "deep sky/positions.json", "red spot.json", "backups/b.sqlite3"):
        assert (home / name).exists(), name
    assert json.loads((home / "radio" / "answers.json").read_text()) == {"a.wav|1|2": {"place": None, "kind": "iq"}}
    now = settings.load()
    assert (now.user_name, now.site_lat_deg, now.site_lon_deg, now.site_elev_m) == ("", None, None, None)
    assert now.ui == {"radio.page": "on"}
    (e,) = store.exposures(ds)
    assert (e.site_lat_deg, e.site_lon_deg, e.site_elev_m, e.header) == (None, None, None, {"GAIN": 100})
    assert len(store.lightcurves(ds)) == 1
    raw = b"".join(p.read_bytes() for p in home.glob("investigations.sqlite3*")) + (home / "settings.json").read_bytes()
    for word in (b"48.8766", b"Zqxname", b"zqxanswer", b"zqxfolder"):
        assert word not in raw, word


def test_the_button_asks_first(window, app, monkeypatch):  # noqa: F811
    from jbvbs.ui import settings_page

    s = window.ctx.settings
    s.user_name, s.site_lat_deg, s.site_lon_deg = "Zqxname", -48.8766, -123.3933
    s.save()
    window.navigate("settings", view="storage")
    page = window.pages["settings"]
    monkeypatch.setattr(settings_page, "confirm", lambda *_a, **_k: False)
    page.forget.click()
    assert s.user_name == "Zqxname"
    monkeypatch.setattr(settings_page, "confirm", lambda *_a, **_k: True)
    page.forget.click()
    settle(app, lambda: page.forget.isEnabled())
    assert s.user_name == "" and s.site_lat_deg is None and settings.load().site_lat_deg is None


def test_a_damaged_recording_is_refused_with_a_sentence(tmp_path, monkeypatch):
    from jbvbs.core.errors import JbvbsError
    from jbvbs.radio import recording

    (tmp_path / "a.sigmf-meta").write_bytes(b"[" * 200_000)
    (tmp_path / "a.sigmf-data").write_bytes(bytes(4096))
    with pytest.raises(JbvbsError):
        recording.open_file(tmp_path / "a.sigmf-meta")
    (tmp_path / "a.fit").write_bytes(b"x")
    monkeypatch.setattr(recording, "_fits", lambda _p: object().data)  # what astropy's damaged part does
    with pytest.raises(JbvbsError):
        recording.open_file(tmp_path / "a.fit")
