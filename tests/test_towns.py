"""Typing where you are: towns without the internet, and the ways in which people write coordinates."""

from pathlib import Path

import pytest
from test_ui import app, modules, window  # noqa: F401

from jbvbs.core import settings
from jbvbs.planning import towns
from jbvbs.ui.place import TownField
from jbvbs.ui.settings_page import parse_number


def test_towns():
    london = towns.find("london")
    assert london is not None and (london.lat, london.lon) == pytest.approx((51.5, -0.1), abs=0.1)
    assert towns.find("New york, United States") == towns.find("NEW YORK") and towns.find("São Paulo") is not None
    assert towns.find("manchester").country == "United Kingdom" and len(towns.towns()) > 30_000
    assert len({t.title for t in towns.towns()}) == len(towns.towns())
    assert "GeoNames" in (Path(__file__).parents[1] / "docs/CREDITS.md").read_text("utf8")
    assert towns.find("") is None and towns.find("Nowhere at all") is None
    assert all(-90 <= t.lat <= 90 and -180 <= t.lon <= 180 and t.name and t.country for t in towns.towns())


@pytest.mark.parametrize("text", ["51.5, -0.1", "51.5N 0.1W", "51.5° N, 0.1° W", "51°30'N 0°6'W", "0.1W 51.5N", "51,5, -0,1", "51.5 −0.1"])
def test_coordinates(text):
    assert towns.coordinates(text) == pytest.approx((51.5, -0.1))


@pytest.mark.parametrize("text", ["51.5", "95, 0", "London", "51.5N 0.1N", "1, 2, 3", ""])
def test_not_coordinates(text):
    assert towns.coordinates(text) is None


def test_one_number_with_its_side():
    assert parse_number("51.5N", "Latitude", -90, 90) == (51.5, None) and parse_number("0.1° W", "Longitude", -180, 180) == (-0.1, None)
    assert parse_number("51.5E", "Latitude", -90, 90)[1] and parse_number("5N", "Elevation", -500, 9000)[1]


def test_home_asks_once_where_you_are(window, app):  # noqa: F811
    home = window.pages["home"]
    assert not home.setup.isVisible()  # one question at a time
    home.skip.click()
    assert home.setup.isVisible()
    home.town.setText("Nowhere at all")
    home.setup_save.click()
    assert home.setup.isVisible() and home.setup_problem.isVisible()
    home.town.setText("London")
    home.setup_save.click()
    s = settings.load()
    assert s.site_lat_deg == pytest.approx(51.5, abs=0.1) and s.setup_asked and not s.online_enabled and not home.setup.isVisible()


def test_suggestions_begin_with_what_was_typed(app):  # noqa: F811
    hints = TownField().completer()
    hints.setCompletionPrefix("manch")
    assert hints.currentCompletion() == "Manchester, United Kingdom"
    hints.setCompletionPrefix("man")
    assert hints.completionCount() > 10 and hints.currentCompletion().startswith("Man")
