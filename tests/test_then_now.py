"""Then and now: dates and places of old plates, and the two pictures on top of each other. Number patterns only, no made-up sky."""

import io
from datetime import date

import numpy as np
import pytest
from astropy.io import fits
from PySide6.QtCore import QDate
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


def test_the_blue_plate_of_the_same_time():
    a = Archive(poss1_red=body(), poss1_blue=body(SURVEY="POSSI-O"))
    red = survey.oldest(a, 83.6331, 22.0145, 20)
    blue = survey.blue_of(a, red, 83.6331, 22.0145, 20)
    assert blue is not None and blue.version == "poss1_blue" and [p["v"] for p in a.asked] == ["poss1_red", "poss1_blue"]
    survey.blue_of(a, red, 83.6331, 22.0145, 20)
    assert len(a.asked) == 2  # kept


def test_no_colour_without_a_blue_plate_of_the_same_time():
    a = Archive(poss1_red=body())
    assert survey.blue_of(a, survey.oldest(a, 23.46, 30.66, 20), 23.46, 30.66, 20) is None
    a = Archive(poss2ukstu_red=body(**{"DATE-OBS": "1996-03-26T00:00:00"}), poss2ukstu_blue=body(**{"DATE-OBS": "1977-03-20T00:00:00"}))
    assert survey.blue_of(a, survey.oldest(a, 204.25, -29.87, 20), 204.25, -29.87, 20) is None  # stars move in 19 years
    a = Archive(poss1_blue=body())
    assert survey.blue_of(a, survey.oldest(a, 50.0, 10.0, 20), 50.0, 10.0, 20) is None  # there is no red one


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


def test_two_plates_become_a_colour_picture(tmp_path):
    p = pictures.open_picture(picture_file(tmp_path))
    none = visible.Lights(np.empty(0), np.empty(0), np.empty(0), float("nan"))
    part, _ = thennow.window(p.raw.shape[-2:], p.scale, 60)
    plate = survey.read_plate(body())
    grey = thennow.lay_over(p, none, part, plate.data, plate.wcs)
    assert grey.blue is None and thennow.plate_picture(grey, 0.35, colour=True).ndim == 2
    same = thennow.lay_over(p, none, part, plate.data, plate.wcs, (plate.data, plate.wcs))
    drawn = thennow.plate_picture(same, 0.35, colour=True)
    assert drawn.shape == (*same.old.shape, 3) and (drawn == drawn[..., :1]).all()  # equal plates give no colour
    assert thennow.plate_picture(same, 0.35, colour=False).ndim == 2
    other = thennow.lay_over(p, none, part, plate.data, plate.wcs, (plate.data[::-1, ::-1].copy(), plate.wcs))
    r, g, b = np.moveaxis(thennow.plate_picture(other, 0.35, colour=True).astype(int), 2, 0)
    assert np.abs(r - b).max() > 100 and np.abs(g - (r + b) / 2).max() <= 1


def test_colour_stays_out_where_the_blue_plate_ends(tmp_path):
    p = pictures.open_picture(picture_file(tmp_path))
    none = visible.Lights(np.empty(0), np.empty(0), np.empty(0), float("nan"))
    part, _ = thennow.window(p.raw.shape[-2:], p.scale, 60)
    plate = survey.read_plate(body())
    half = thennow.lay_over(p, none, part, plate.data, plate.wcs, (plate.data[:, :200], plate.wcs))
    beyond = np.isnan(half.blue)
    drawn = thennow.plate_picture(half, 0.35, colour=True)[beyond]
    assert beyond.mean() > 0.3 and (drawn == drawn[..., :1]).all()


def test_a_nebula_that_fills_the_plate_is_not_taken_for_noise():
    y, x = np.mgrid[:300, :300]
    ripple = np.where((x + y) % 4 < 2, 50.0, -50.0)
    wide = (4000 + 30.0 * x + ripple).astype(np.float32)
    _, high = thennow.levels(wide)
    assert high <= wide.max()  # else the brightest places come out grey
    flat = (4000 + ripple).astype(np.float32)
    low, _ = thennow.levels(flat)
    assert 3700 < low < 4000


def test_a_label_on_the_plate_does_not_set_the_white():
    y, x = np.mgrid[:300, :300]
    plate = (4000 + np.where((x + y) % 4 < 2, 50.0, -50.0)).astype(np.float32)
    at = np.arange(20, 280, 40)
    sx, sy = (g.ravel() for g in np.meshgrid(at, at))
    for i, j in zip(sx, sy, strict=True):
        plate[j - 1 : j + 2, i - 1 : i + 2] = 15000
    stars = visible.Lights(sx.astype(float), sy.astype(float), np.full(len(sx), 3.0), 3.0)
    clean = thennow.levels(plate, stars)[1]
    plate[:30, -30:] = 26000  # one percent, as on the blue plate of M 1
    assert thennow.levels(plate, stars)[1] == pytest.approx(15000) == clean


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
    monkeypatch.setattr(survey, "movers", lambda *a: [])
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


def test_colour_is_an_option(window, app, tmp_path, monkeypatch):  # noqa: F811
    asked = []

    def blue(*_a):
        asked.append(1)
        return survey.read_plate(body(SURVEY="POSSI-O"))

    monkeypatch.setattr(survey, "blue_of", blue)
    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    settle(app, lambda: not d.view.then.isNull(), 30)
    assert not asked and d._pair.blue is None and "red light" in d.about.text()  # nothing more is fetched unless wanted
    d.colour.pick(then_now.COLOUR)
    settle(app, lambda: d._pair.blue is not None and d.view.isVisibleTo(d), 30)
    assert asked == [1] and "blue" in d.about.text() and "Green" in d.about.text()
    d.colour.pick(then_now.GREY)
    d.colour.pick(then_now.COLOUR)
    assert asked == [1] and d.view.isVisibleTo(d)  # both are there: no second transfer
    d.colour.pick(then_now.GREY)
    d.done(0)
    d.deleteLater()


@pytest.mark.parametrize("problem", [None, CatalogueError("The archive does not answer.")])
def test_without_a_blue_plate_the_red_one_stays(window, app, tmp_path, monkeypatch, problem):  # noqa: F811
    def blue(*_a):
        if problem:
            raise problem

    monkeypatch.setattr(survey, "blue_of", blue)
    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    settle(app, lambda: not d.view.then.isNull(), 30)
    d.colour.pick(then_now.COLOUR)
    settle(app, lambda: d.message.isVisibleTo(d), 30)
    assert d.view.isVisibleTo(d) and not d.view.then.isNull() and "black and white" in d.message.text.text()
    assert ("does not answer" in d.message.text.text()) == bool(problem)
    d.colour.pick(then_now.GREY)
    assert not d.message.isVisibleTo(d)
    d.colour.pick(then_now.COLOUR)
    assert d.message.isVisibleTo(d)  # said again
    d.colour.pick(then_now.GREY)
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


def test_the_calendar_shows_whole_numbers(window, app, tmp_path, monkeypatch):  # noqa: F811
    """The room at the sides of table cells once turned every day from 10 on into dots."""
    from PySide6.QtWidgets import QStyle, QStyleOptionViewItem, QTableView

    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    sheet = d.taken.calendarWidget()
    popup = sheet.window()
    popup.show()
    app.processEvents()
    view = sheet.findChild(QTableView)
    o = QStyleOptionViewItem()
    view.initViewItemOption(o)
    o.rect.setRect(0, 0, view.columnWidth(3), view.rowHeight(3))
    o.text = "28"
    o.features |= QStyleOptionViewItem.ViewItemFeature.HasDisplay
    room = view.style().subElementRect(QStyle.SubElement.SE_ItemViewItemText, o, view).width()
    assert room >= view.columnWidth(3) - 2  # no room lost at the sides, whatever the font
    assert sum(view.rowHeight(r) for r in range(7)) <= view.viewport().height()  # the last week is not cut off
    popup.close()
    d.done(0)
    d.deleteLater()


# ---- saving the blinking -----------------------------------------------------------------------
def test_the_blinking_is_saved_with_the_dates(window, app, tmp_path, monkeypatch):  # noqa: F811
    from PIL import Image

    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    settle(app, lambda: not d.view.then.isNull(), 30)
    d.taken.setDate(QDate(2024, 2, 3))
    assert d.gif_names() == ("Then, 7 Nov 1951", "Now, 3 Feb 2024") and d.view.names[1] == "Yours, 2024"
    d.speed.setValue(20)
    path = tmp_path / "blink.gif"
    monkeypatch.setattr(then_now.exports, "ask_path", lambda *a: path)
    d._save(then_now.GIF)
    settle(app, lambda: d.save.isEnabled() and path.exists(), 30)
    with Image.open(path) as gif:
        assert gif.n_frames == 2 and gif.info["loop"] == 0 and gif.info["duration"] == 500
        assert max(gif.size) >= then_now.SIDES[then_now.GIF][0]
        assert gif.width / gif.height == pytest.approx(d.view.now.width() / d.view.now.height(), rel=0.01)
    monkeypatch.setattr(then_now.exports, "ask_path", lambda *a: tmp_path / "a.png")
    d._save(then_now.PNG)
    settle(app, lambda: d.save.isEnabled() and (tmp_path / "a - now.png").exists(), 30)
    assert (tmp_path / "a - then.png").exists()
    whole = d.view.in_view()
    d.view.zoom_by(4)
    assert d.view.in_view().width() < whole.width() / 2  # only what is seen is saved
    monkeypatch.setattr(then_now.exports, "ask_path", lambda *a: None)
    d._save(then_now.GIF)
    assert d.save.isEnabled()  # given up in the dialog
    d.done(0)
    d.deleteLater()


def test_names_fit_into_a_narrow_picture(app):  # noqa: F811
    a = np.zeros((480, 72), np.uint8)
    frames = then_now.labelled(a, a, ("Then, 7 Nov 1951", "Now, 3 Feb 2024"), then_now.SHORT_CREDIT)
    assert [f.shape for f in frames] == [(480, 72, 3)] * 2 and frames[0][:40].max() > 150


@pytest.mark.parametrize("seen", [None, (40.0, 30.0, 100.0, 70.0)])
def test_what_is_saved_comes_from_the_file_and_stays_in_place(tmp_path, monkeypatch, seen):
    """On the screen the picture is shrunk to 96 pixels here; a saved part must show the file's own pixels at the same place."""
    monkeypatch.setattr(thennow, "MAX_SIDE", 96)
    p = pictures.open_picture(picture_file(tmp_path))
    none = visible.Lights(np.empty(0), np.empty(0), np.empty(0), float("nan"))
    part, _ = thennow.window(p.raw.shape[-2:], p.scale, 60)
    plate = survey.read_plate(body())
    pair = thennow.lay_over(p, none, part, plate.data, plate.wcs)
    h, w = pair.now.shape[:2]
    k = pair.arcsec / p.scale
    x0, y0, x1, y1 = (v / 2 for v in seen) if seen else (0, 0, w, h)
    long = round(max(x1 - x0, y1 - y0) * k)
    sharp = thennow.detail(p, pair, (x0, y0, x1, y1), (long, long))
    assert max(sharp.now.shape[:2]) == long and sharp.now.shape[:2] == sharp.old.shape and sharp.arcsec == pytest.approx(p.scale, rel=0.02)
    y, x = np.mgrid[: sharp.old.shape[0], : sharp.old.shape[1]]
    ok = np.isfinite(sharp.old)
    assert ok.mean() > 0.95 and np.abs(sharp.old - (x + x0 * k + 2 * (y + y0 * k)))[ok].max() < 0.5
    if p.bayer is None:
        own = thennow.display.render(p.raw.astype(np.float32), pair.look[1], pair.look[0])[round(y0 * k) :, round(x0 * k) :]
        assert np.abs(own[: sharp.now.shape[0], : sharp.now.shape[1]].astype(int) - sharp.now).max() <= 1


def test_a_grey_picture_keeps_every_grey(tmp_path):
    from PIL import Image

    from jbvbs.reporting.gif import write_gif

    grey = np.dstack([np.arange(256, dtype=np.uint8).repeat(8).reshape(32, 64)] * 3)
    colour = grey.copy()
    colour[..., 2] //= 2
    with Image.open(write_gif([grey, colour], tmp_path / "a.gif", 500)) as gif:
        assert (np.asarray(gif.convert("RGB")) == grey).all()
        gif.seek(1)
        assert np.abs(np.asarray(gif.convert("RGB")).astype(int) - colour).mean() < 3
    with Image.open(write_gif([colour, grey], tmp_path / "b.gif", 500)) as gif:
        gif.seek(1)
        assert (np.asarray(gif.convert("RGB")) == grey).all()


def test_the_date_of_a_picture(tmp_path):
    import os
    from types import SimpleNamespace

    from PIL import Image

    def of(path, date_obs=None, **header):
        return then_now.date_taken(SimpleNamespace(path=path, exposure=SimpleNamespace(date_obs=date_obs, header=header)))

    plain = tmp_path / "a.fit"
    plain.write_bytes(b"0")
    os.utime(plain, (1_600_000_000, 1_600_000_000))  # 13 September 2020
    assert of(plain, "2019-05-06T21:00:00") == (date(2019, 5, 6), False)
    assert of(plain) == (date(2020, 9, 13), True)  # only the file's own date
    assert of(plain, DATE="2020-01-02T10:00:00") == (date(2020, 1, 2), True)
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9003] = "2018:07:08 23:10:00"
    photo = tmp_path / "b.jpg"
    Image.new("L", (8, 8)).save(photo, exif=exif)
    assert of(photo) == (date(2018, 7, 8), False)
    assert of(tmp_path / "gone.fit") == (None, True)


def test_a_typed_date_is_remembered(window, app, tmp_path, monkeypatch):  # noqa: F811
    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    d.taken.setDate(QDate(2021, 3, 4))
    assert d.taken_note.text() == ""
    again = then_now.ThenNowDialog(d, d.state, lambda: None)
    assert again._mine == date(2021, 3, 4) and again.taken.date() == QDate(2021, 3, 4)
    for x in (again, d):
        x.done(0)
        x.deleteLater()


def test_the_folder_is_the_users_choice_and_remembered(window, tmp_path, monkeypatch):  # noqa: F811
    from jbvbs.ui import exports

    asked, mine = [], tmp_path / "mine"
    mine.mkdir()

    def system_dialog(_parent, _title, start, _kinds):
        asked.append(start)
        return str(mine / "x.gif"), ""

    monkeypatch.setattr(exports.QFileDialog, "getSaveFileName", system_dialog)
    for _ in range(2):
        assert exports.ask_path(None, "t", "x", ".gif", "k", "test.folder", tmp_path) == mine / "x.gif"
    assert [then_now.Path(a).parent for a in asked] == [tmp_path, mine]
