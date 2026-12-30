"""A graph for each night. Plain number patterns that only exercise the drawing, not observations."""

import json

import numpy as np
import pytest
from test_ui import app  # noqa: F401

from jbvbs.core.models import LightCurve
from jbvbs.imaging.types import PhotFlag
from jbvbs.reporting import curves as cv
from jbvbs.reporting import figures as fg
from jbvbs.reporting import interactive as ia
from jbvbs.reporting.lightcurves import export_lightcurves

DAY = 2460000.5


def curve(starts=(0.0, 1.0, 400.0), n=6, key="k", **changes):
    t = [DAY + s + i / 100 for s in starts for i in range(n)]
    m = len(t)
    aux = {"sky": [float(i) for i in range(m)]}
    return LightCurve(key, "Star 1", list(range(m)), t, [1 + i / 1000 for i in range(m)], [0.001] * m, [0] * m, aux=aux, **changes)


def test_nights_are_parted_at_long_pauses():
    found = cv.nights([curve()])
    assert [(n.name, n.n) for n in found] == [("Night 1 of 3", 6), ("Night 2 of 3", 6), ("Night 3 of 3", 6)]
    assert found[2].start == pytest.approx(DAY + 400) and found[2].title == "Night 3 of 3, from 2024-03-31 00:00 UTC"
    assert cv.nearest_night(found, DAY + 0.9).number == 2
    assert cv.nights([curve((0.0, 0.2))]) == []  # five hours of cloud do not end a night


def test_one_axis_where_nights_would_be_nearly_empty_or_too_many():
    few, many = curve(range(10), n=2), curve(range(cv.MAX_NIGHTS + 1))
    assert cv.nights([few]) == cv.nights([many]) == []
    assert "too few" in cv.why_together([few]) and "30" in cv.why_together([many])
    assert "one night" in cv.why_together([curve((0,))]) and cv.why_together([curve()]) == ""


def test_no_point_is_lost_or_shown_twice():
    lc = curve()
    lc.rel_flux[3] = None
    whole = cv.points(lc)
    parts = [whole.of(n) for n in cv.nights([lc])]
    assert np.concatenate([p.index for p in parts]).tolist() == whole.index.tolist()


@pytest.fixture
def plot(app):  # noqa: F811
    from jbvbs.ui.curve_plot import CurvePlot

    return CurvePlot()


def test_every_night_has_its_graph_on_one_scale(plot):
    from jbvbs.ui.curve_plot import Options

    lc = curve()
    for unit in (cv.FLUX, cv.MAG):
        plot.set_data([lc], None, Options(unit=unit, aux=("sky",)))
        assert [p.size for s in plot._shown for _, p in s.rows] == [6, 6, 6] and len(plot.extras.plots) == 3
        ranges = [s.plot.vb.viewRange() for s in plot._shown]
        assert all(y == pytest.approx(ranges[0][1]) for _, y in ranges)
        for s, (x, _) in zip(plot._shown, ranges, strict=True):
            assert x[0] + s.t0 < s.night.start and s.night.end < x[1] + s.t0 and x[1] - x[0] < 0.1
    assert plot.legend.keys[0].text == "Measured (18)"  # of all nights
    plot.set_data([lc], None, Options(apart=False))
    assert len(plot._shown) == 1 and plot._shown[0].rows[0][1].size == 18


def test_zoom_in_one_night_keeps_the_common_scale(plot):
    plot.set_data([curve(), curve(key="b")])
    a, b, c = plot._shown
    before = b.plot.vb.viewRange()[0]
    a.plot.vb.setRange(xRange=(0.51, 0.52), yRange=(1.0, 1.005), padding=0)
    a.plot.vb.sigRangeChangedManually.emit([True, True])
    assert b.plot.vb.viewRange()[1] == pytest.approx([1.0, 1.005]) and c.plot.vb.viewRange()[1] == pytest.approx([1.0, 1.005])
    assert b.plot.vb.viewRange()[0] == pytest.approx(before) and plot._zoomed
    plot.set_data(plot.curves, None, plot.options, plot.names)  # for example after a change of the error bars
    assert plot._shown[0].plot.vb.viewRange()[0] == pytest.approx([0.51, 0.52])
    plot.fit()
    assert not plot._zoomed and plot._shown[0].plot.vb.viewRange()[1][1] > 1.01


def test_arrow_keys_go_on_into_the_next_night(plot):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    plot.set_data([curve()])
    plot.choose(0, 5)
    plot.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert plot.chosen == (0, 6)
    assert [len(r.getData()[0]) for r in plot._rings] == [0, 1, 0]


def test_the_small_graph_shows_a_few_nights(app):  # noqa: F811
    from jbvbs.ui.curve_plot import FEW_NIGHTS, CurvePlot

    plot = CurvePlot(compact=True)
    plot.set_data([curve(range(7))])
    assert len(plot._shown) == FEW_NIGHTS and plot.nights[0].total == 7


def test_exports_show_every_night(tmp_path):
    lc = curve()
    lc.flags[0] = int(PhotFlag.CLOUDY)  # only in the first night, but the legend stands below the last
    fig = fg.figure([(lc, None)])
    assert len(fig.axes) == 3 and len({ax.get_ylim() for ax in fig.axes}) == 1
    names = fig.axes[-1].get_legend_handles_labels()[1]
    assert "Measured (17)" in names and "Cloud or lost light (1)" in names
    assert [ax.get_legend() is not None for ax in fig.axes] == [False, False, True]
    assert [len(f.axes) for f in fg.sheets(curve(range(6)), None)] == [4, 2]
    charts = ia.charts_for(lc, {})
    assert len(charts) == 3 and len({tuple(c["layout"]["yaxis"]["range"]) for c in charts}) == 1
    assert sum(len(t["x"]) for c in charts for t in c["data"] if t["meta"] == cv.FLUX) == 18
    json.dumps(charts, allow_nan=False)
    for fmt in ("png", "pdf", "html"):
        assert export_lightcurves([lc, curve(key="b")], tmp_path / f"a.{fmt}", fmt).stat().st_size > 1000


def test_marks_years_apart_name_the_year(plot):
    from jbvbs.ui.curve_plot import DayAxis

    axis = DayAxis()
    axis.t0, axis.as_clock = DAY - 0.5, True
    assert axis.tickStrings([0.5, 400.5], 1, 100) == ["25 Feb 2023", "31 Mar 2024"]
    assert axis.tickStrings([0.5, 10.5], 1, 10) == ["25 Feb", "7 Mar"]
