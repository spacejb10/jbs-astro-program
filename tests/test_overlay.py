"""The catalogue prediction in the graphs. No light curve is made up here.

The curves are bookkeeping rows: evenly spaced exposure times without a single measured brightness. The prediction is
a published solution of HD 189733 b carried forward, and the "dip" is that time plus a stated offset (arithmetic).
"""

import json

import pytest
from test_ephemeris import DUR, HOST, MID, OFFSET, grid, measured

from jbvbs.catalogues.ephemeris import compare_host
from jbvbs.core.models import Candidate, LightCurve
from jbvbs.reporting import curves as cv
from jbvbs.reporting import figures as fg
from jbvbs.reporting import interactive as ia

pytest.importorskip("PySide6")
SIGMA = 5.91e-5  # days: hypot(3.4e-5, 1612 x 3e-8)


def unmeasured(times):
    n = len(times)
    return LightCurve("test:none", "Test row without measurements", list(range(1, n + 1)), list(times), [None] * n, [None] * n,
                      [0] * n, bjd_tdb=[t + OFFSET for t in times])  # fmt: skip


def finding(late_d=0.01, times=None, **changes):
    seen = measured(late_d)
    found = [c | changes for c in compare_host(HOST, seen, times or grid())]
    return Candidate("transit", "test bookkeeping record", "none", "low", [], [], "test:row",
                     extra={"transit": seen, "identity": {"class": "known_transit", "transits": found}})  # fmt: skip


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# ---- what may be drawn -------------------------------------------------------------------------
def test_prediction_near_the_exposures():
    lc, cand = unmeasured(grid()), finding()
    p = cv.prediction_of(lc, cand)
    assert p is not None and p.planet == "HD 189733 b" and p.reference == "Kokori et al. 2023"
    assert p.window() == pytest.approx((MID - OFFSET - DUR / 2, MID - OFFSET + DUR / 2), abs=1e-7)
    assert p.window(cv.BJD) == pytest.approx((MID - DUR / 2, MID + DUR / 2), abs=1e-7)
    a, b = p.spread() or (0, 0)
    assert (b - a) / 2 == pytest.approx(SIGMA, rel=0.02)
    window, _, error = p.labels
    assert "not measured" in window and "Kokori et al. 2023" in window and "1 sigma" in error
    assert "not a measurement" in cv.prediction_text(lc, cand)


def test_nothing_without_a_near_prediction():
    lc = unmeasured(grid())
    plain = Candidate(
        "transit", "test bookkeeping record", "none", "low", [], [], "test:row", extra={"transit": measured()}
    )
    far = finding(mid_jd_utc=MID - OFFSET + 1.0)
    for c in (None, plain, finding(mid_jd_utc=None), far):
        assert cv.prediction_of(lc, c) is None
    assert cv.prediction_text(lc, None) == cv.prediction_text(lc, plain) == ""
    # The last exposure is 3 h after the middle, the prediction 24 h: 21 h lie between.
    assert "21.0 h after the nearest exposure, so it is not drawn" in cv.prediction_text(lc, far)
    for bad in ({"transits": None}, {"transits": ["x"]}, "x"):
        plain.extra["identity"] = bad
        assert cv.predictions(plain) == []


def test_missing_uncertainty_is_said():
    p = cv.prediction_of(unmeasured(grid()), finding(sigma_d=None))
    assert p is not None and p.spread() is None and p.labels[2] == "" and "no uncertainty" in p.labels[1]


def test_view_is_widened_a_little_but_not_far():
    dip = cv.Dip(100.0, 2.0, None, False)
    assert cv.transit_view(dip, None) == (95.0, 105.0)

    def view(mid):
        return cv.transit_view(dip, cv.Prediction("b", mid, None, None, 2.0, "x"))

    assert view(101.0) == (95.0, 105.0)
    assert view(106.0) == (95.0, 107.5)  # ends at 107 plus a quarter of the dip
    assert view(112.0) == (95.0, 105.0)  # too far: left to the time view


# ---- the three graphs --------------------------------------------------------------------------
def test_figure_shows_prediction_and_dip(tmp_path):
    lc = unmeasured(grid())
    fig = fg.figure([(lc, finding())])
    assert len(fig.axes) == 2
    for ax in fig.axes:
        names = ax.get_legend_handles_labels()[1]
        assert sum("not measured" in n for n in names) == 1 and "Predicted middle" in names
        assert any(n.startswith("Possible transit window") for n in names)
    fg.save(fig, tmp_path / "a.png", "png")
    plain = fg.figure([(lc, None)])
    assert plain.axes[0].get_legend_handles_labels()[1] == []


@pytest.mark.parametrize("system", [cv.JD, cv.BJD])
def test_figure_follows_the_time_system(system):
    fig = fg.figure([(unmeasured(grid()), finding())], system=system)
    ax = fig.axes[0]
    line = next(x for x in ax.lines if x.get_label() == "Predicted middle")
    t0 = float(ax.get_xlabel().split("days after ")[1].split()[0])
    assert line.get_xdata()[0] + t0 == pytest.approx(MID - (OFFSET if system == cv.JD else 0), abs=1e-7)


def test_interactive_chart():
    lc, cand = unmeasured(grid()), finding()
    for view in ("time", "transit"):
        shapes = ia.chart(lc, {}, cand, view)["layout"]["shapes"]
        assert [s["type"] for s in shapes] == ["rect", "rect", "rect", "line"]
        assert all(s["showlegend"] and s["name"] for s in shapes) and "not measured" in shapes[1]["name"]
        json.dumps(shapes, allow_nan=False)
    assert ia.chart(lc, {}, None)["layout"]["shapes"] == []
    nasty = finding(reference="<script>alert(1)</script>")
    chart = json.dumps(ia.chart(lc, {}, nasty))
    assert "<script>" not in chart


def test_app_graph(app):
    from jbvbs.ui.curve_plot import PHASE, TIME, TRANSIT, CurvePlot, Options

    plot, lc, cand = CurvePlot(), unmeasured(grid()), finding()
    for view in (TIME, TRANSIT):
        for system in (cv.JD, cv.UTC_CLOCK, cv.BJD):
            plot.set_data([lc], cand, Options(view=view, system=system))
            kinds = [k.kind for k in plot.legend.keys if k.kind in ("band", "line")]
            assert kinds == ["band", "band", "band", "line"]
            lo, hi = plot._shown[0].plot.vb.viewRange()[0]
            middle = MID - (0 if system == cv.BJD else OFFSET) - plot._origin()
            assert lo < middle < hi and hi - lo <= 1
    plot.set_data([lc], cand, Options(view=PHASE))
    assert not [k for k in plot.legend.keys if k.kind == "band"]
    plot.set_data([lc], None, Options(view=TIME))
    assert not [k for k in plot.legend.keys if k.kind == "band"]


def test_app_graph_reaches_a_prediction_just_outside(app):
    from jbvbs.ui.curve_plot import CurvePlot, Options

    times = grid(-3.0, -1.0)  # ends 6 min before the predicted window begins
    plot = CurvePlot()
    plot.set_data([unmeasured(times)], finding(times=times), Options())
    lo, hi = plot._shown[0].plot.vb.viewRange()[0]
    end = MID - OFFSET + DUR / 2 - plot._origin()
    assert hi == pytest.approx(end, abs=0.02) and lo < times[0] - plot._origin() + 0.01


def test_uncorrected_brightness_has_its_own_graph():
    from jbvbs.ui.curve_extras import EXTRAS

    assert "raw_flux" in EXTRAS and cv.aux_label("raw_flux") == "Star brightness before correction, ADU"
