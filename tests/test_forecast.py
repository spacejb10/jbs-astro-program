"""The cloud forecast. The answer in tests/data is a real one of Open-Meteo for Greenwich, fetched 2026-12-30."""

import json
from pathlib import Path

import pytest
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues.client import CatalogueError, Client, OfflineMiss, Reply
from jbvbs.core import forget, settings
from jbvbs.core.settings import Settings
from jbvbs.planning import forecast as fc
from jbvbs.ui import tonight as page_module

ANSWER = (Path(__file__).parent / "data/forecast.json").read_text(encoding="utf-8")
GREENWICH = 51.4779, -0.0015
NOW = 2461405.25  # 2026-12-30 18:00 UTC


def hours(cloud, rain=None):
    return fc.Forecast((51.5, 0.0), NOW, tuple(NOW + i / 24 for i in range(len(cloud))), tuple(map(float, cloud)), tuple(rain or [0.0] * len(cloud)))


def clock(jd):
    return f"{round((jd - NOW) * 24, 1):g}h"


def test_only_a_rounded_place_is_sent(store):
    asked = []
    c = Client(store, Settings(online_enabled=True), transport=lambda u, p: asked.append((u, p)) or Reply(200, ANSWER), sleep=lambda _s: None)
    f = fc.fetch(store, Settings(), (51.4779, -0.0015), client=c)
    ((url, sent),) = asked
    assert url == "https://api.open-meteo.com/v1/forecast" and (sent["latitude"], sent["longitude"]) == ("51.5", "0.0")
    assert set(sent) == {"latitude", "longitude", "hourly", "forecast_days", "timeformat", "timezone"}
    assert len(f.jd) == 72 and f.covers(NOW, NOW + 0.5) and f.jd[1] - f.jd[0] == pytest.approx(1 / 24)
    assert fc.load(GREENWICH, f.fetched) == f and fc.load(GREENWICH, f.fetched + 0.6) is None and fc.load((40.0, 0.0), f.fetched) is None
    cfg = Settings()
    forget.everything(store, cfg)
    assert fc.load(GREENWICH, f.fetched) is None  # it told the place


def test_it_has_a_permission_of_its_own(store):
    with pytest.raises(OfflineMiss):
        fc.fetch(store, Settings(online_enabled=True, weather_enabled=False), GREENWICH)


def test_nonsense_is_refused(store):
    raw = json.loads(ANSWER)
    raw["hourly"]["cloud_cover"][5] = 400
    for text in ("<html>", "{}", json.dumps(raw)):
        c = Client(store, Settings(online_enabled=True), transport=lambda _u, _p, text=text: Reply(200, text), sleep=lambda _s: None)
        with pytest.raises(CatalogueError):
            fc.fetch(store, Settings(), GREENWICH, client=c)


def test_words():
    end = NOW + 8 / 24
    assert "stay clear all that time" in fc.words(hours([0] * 9), NOW, end, clock)
    assert "No clear hour" in fc.words(hours([90] * 9), NOW, end, clock)
    text = fc.words(hours([100, 100, 0, 0, 0, 0, 100, 100, 100], [0, 0, 0, 0, 0, 0, 0, 40, 0]), NOW, end, clock)
    assert "Clearest from 1.8h to 5.3h" in text and "reaches 40 %" in text
    assert hours([0, 100, 0]).mean(NOW, NOW + 2 / 24) == pytest.approx(50, abs=5)


def test_page(window, app, monkeypatch):  # noqa: F811
    cfg, asked = window.ctx.settings, []

    def fetch(_store, _cfg, site):
        asked.append(site)
        return fc.Forecast(fc.rounded(site), NOW, *(tuple(v) for v in fc.read(ANSWER).values()))

    monkeypatch.setattr(page_module, "now_jd", lambda: NOW)
    monkeypatch.setattr(fc, "fetch", fetch)
    cfg.site_lat_deg, cfg.site_lon_deg = GREENWICH
    window.navigate("tonight")
    page = window.pages["tonight"]
    settle(app, lambda: page.plan is not None)
    assert page.ask_row.isVisibleTo(page) and not page.strip.isVisibleTo(page) and not asked
    monkeypatch.setattr(page_module, "confirm", lambda *_a, **_k: False)
    page._ask()
    assert not cfg.weather_enabled and not asked
    texts = []
    monkeypatch.setattr(page_module, "confirm", lambda _p, _t, text, _b: texts.append(text) or True)
    order = [p.title for p in page.model.rows]
    page.ask.click()
    settle(app, lambda: page.forecast is not None and page.strip.isVisibleTo(page))
    assert "11 km" in texts[0] and settings.load().weather_enabled and len(asked) == 1
    assert "Forecast for the dark hours" in page.clouds.text() and "forecast" in page.foot.text() and "Open-Meteo" in page.credit.text()
    assert not page.ask_row.isVisibleTo(page) and len(page.strip.hours) > 8 and [p.title for p in page.model.rows] == order
    page.refresh()
    settle(app)
    assert len(asked) == 1  # not again within the hour
    cfg.weather_enabled = False
    window.ctx.settings_changed.emit()
    settle(app, lambda: page.ask_row.isVisibleTo(page))
    assert not page.strip.isVisibleTo(page) and "weather is not known" in page.foot.text()


def test_a_failure_is_said(window, app, monkeypatch):  # noqa: F811
    def broken(*_a):
        raise CatalogueError("The weather service gave no usable answer.")

    monkeypatch.setattr(page_module, "now_jd", lambda: NOW)
    monkeypatch.setattr(fc, "fetch", broken)
    cfg = window.ctx.settings
    (cfg.site_lat_deg, cfg.site_lon_deg), cfg.weather_enabled = GREENWICH, True
    window.navigate("tonight")
    page = window.pages["tonight"]
    settle(app, lambda: "could not be fetched" in page.clouds.text())
    assert page.model.rows and "weather is not known" in page.foot.text()
