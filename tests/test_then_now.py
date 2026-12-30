"""Then and now: dates and places of old plates, and the two pictures on top of each other. Number patterns only, no made-up sky."""

import io
from datetime import date

import numpy as np
import pytest
from astropy.io import fits
from test_deep_sky import CARDS, opened, picture_file
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import survey
from jbvbs.catalogues.client import CatalogueError
from jbvbs.imaging import thennow, visible
from jbvbs.ingest import pictures
from jbvbs.ui import then_now


def body(shape=(216, 384), **cards):
    """A file as the archive sends it, with a ramp of numbers instead of a sky."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    out = io.BytesIO()
    fits.PrimaryHDU((x + 2 * y).astype(np.int16), fits.Header({**CARDS, "DATE-OBS": "1951-11-07T09:60:00", "SURVEY": "POSSI-E"} | cards)).writeto(out)
    return out.getvalue()


class Archive:
    def __init__(self, **answers):
        self.answers, self.asked = answers, []

    def download(self, service, params, check):
        self.asked.append(params)
        return check(self.answers.get(params.get("v"), b"the image file was not created"))


def test_dates_of_the_plates():
    assert survey.day("1951-11-07T09:60:00") == date(1951, 11, 7)  # a minute that does not exist
    assert survey.day("07/11/51") == date(1951, 11, 7)
    assert survey.day("1954-02-29") == date(1954, 3, 1)
    with pytest.raises(ValueError):
        survey.day("")


def test_the_oldest_plate_is_taken_and_kept():
    a = Archive(poss1_blue=body())
    plate = survey.oldest(a, 83.6331, 22.0145, 20)
    assert plate.taken == date(1951, 11, 7) and [p["v"] for p in a.asked] == ["poss1_red", "poss1_blue"]
    assert a.asked[0]["r"] == "83.63" and set(a.asked[0]) == {"v", "r", "d", "e", "h", "w", "f", "c"}  # nothing but place and size
    survey.oldest(a, 83.6331, 22.0145, 20)
    assert len(a.asked) == 2  # both answers were kept
    with pytest.raises(CatalogueError, match="no old picture"):
        survey.oldest(Archive(), 200.0, -20.0, 20)


def test_other_answers_are_refused():
    with pytest.raises(ValueError):
        survey.oldest(Archive(poss1_red=b"<html>busy"), 83.0, 22.0, 20)
    with pytest.raises(ValueError):
        survey.colour(Archive(), 10.0, 41.0, 2.0)


def test_the_plate_is_drawn_at_the_right_place(tmp_path):
    p = pictures.open_picture(picture_file(tmp_path))
    none = visible.Lights(np.empty(0), np.empty(0), np.empty(0), float("nan"))
    part, _ = thennow.window(p.raw.shape[-2:], p.scale, 60)
    plate = survey.read_plate(body())
    pair = thennow.lay_over(p, none, part, plate.data, plate.wcs)
    assert pair.stars == 0 and pair.whole and pair.now.shape[:2] == pair.old.shape
    # The plate has the same framing as the picture, so its numbers must come out where they were.
    y, x = np.mgrid[: pair.old.shape[0], : pair.old.shape[1]]
    ok = np.isfinite(pair.old)
    assert ok.mean() > 0.95 and np.abs(pair.old - (x + 2 * y))[ok].max() < 0.3
    away = survey.read_plate(body(CRVAL1=120.0))
    with pytest.raises(thennow.NothingShared):
        thennow.lay_over(p, none, part, away.data, away.wcs)


def test_the_shift_most_pairs_agree_on():
    a = np.array([[17.0 * (i * 7 % 23), 13.0 * (i * 11 % 29)] for i in range(40)])
    b = np.vstack([a[:30] + (1.5, -0.7), a[30:] + 200])
    assert thennow._shift(a, b, 6.0) == pytest.approx((1.5, -0.7))


def test_the_window_stays_even_and_inside():
    w, side = thennow.window((3178, 4770), 5.0, 60)
    assert w.x0 % 2 == w.y0 % 2 == 0 and 0 < w.x0 < w.x1 < 4770 and 0 < w.y0 < w.y1 < 3178 and side == 60
    whole, side = thennow.window((200, 300), 1.0, 60)
    assert (whole.x0, whole.y0, whole.x1, whole.y1) == (0, 0, 300, 200) and side < 10


# ---- the window --------------------------------------------------------------------------------
def dialog(window, app, tmp_path, monkeypatch, answer):  # noqa: F811
    page = opened(window, app, picture_file(tmp_path))
    window.ctx.settings.online_enabled = True
    monkeypatch.setattr(survey, "oldest", answer)
    d = then_now.ThenNowDialog(page, page.state, lambda: None)
    d.show()
    return d


def test_compare(window, app, tmp_path, monkeypatch):  # noqa: F811
    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    settle(app, lambda: not d.view.then.isNull(), 30)
    assert d.view.names[0] == "1951" and d.view.isVisibleTo(d)
    d.view.flip()
    assert d.view.showing_then
    d.view.zoom_by(3)
    assert d.view.zoom == pytest.approx(3) and d.view.grab().width() > 100
    d.view.fit()
    assert d.view.zoom == 1
    d.done(0)
    d.deleteLater()


def test_no_plate_is_explained(window, app, tmp_path, monkeypatch):  # noqa: F811
    def none(*_a):
        raise CatalogueError(survey.NO_PLATE)

    d = dialog(window, app, tmp_path, monkeypatch, none)
    settle(app, lambda: d.message.isVisibleTo(d), 30)
    assert "no old picture" in d.message.text.text() and d.view.then.isNull()
    d.done(0)
    d.deleteLater()
