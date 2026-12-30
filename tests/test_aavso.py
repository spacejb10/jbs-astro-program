"""The AAVSO file. The numbers are hand-worked arithmetic, not observations."""

import math
from dataclasses import replace

import pytest

from jbvbs.core.errors import JbvbsError
from jbvbs.core.models import LightCurve
from jbvbs.reporting import aavso

D = aavso.Details("SS Cyg", "tst01", "V", "105", 10.5, "X16382L", "113")


def star(raw, flags=None, plane="mono", **changes):
    n = len(raw)
    return LightCurve("G1:star0", "Star", list(range(1, n + 1)), [2450702.1234 + i for i in range(n)], [1.0] * n, [0.01] * n, flags or [0] * n,
                    plane=plane, aux={"raw_flux": raw, "airmass": [1.234] * n}, **changes)  # fmt: skip


def table(out):
    names = aavso.COLUMNS[1:].split(",")
    return [dict(zip(names, line.split(","), strict=True)) for line in out if not line.startswith("#")]


def test_the_magnitude_is_that_of_the_aavso_formula():
    out = aavso.lines(star([1000.0, 100.0]), star([10000.0, 10000.0]), star([5000.0, None]), D)
    assert out[:6] == ["#TYPE=EXTENDED", "#OBSCODE=TST01", out[2], "#DELIM=,", "#DATE=JD", "#OBSTYPE=CCD"] and out[2].startswith("#SOFTWARE=JB")
    a, b = table(out)
    assert (a["NAME"], a["DATE"], a["MAG"], a["CNAME"], a["CMAG"], a["MTYPE"], a["TRANS"]) == ("SS Cyg", "2450702.123400", "13.000", "105", "15.000", "STD", "NO")
    assert b["MAG"] == "15.500" and float(a["MERR"]) == pytest.approx(1.0857 * 0.01 * math.sqrt(2), abs=1e-3)
    assert float(a["MAG"]) == pytest.approx(25 - 7.5 - float(a["CMAG"]) + 10.5)
    assert a["KNAME"] == "113" and (b["KNAME"], b["KMAG"]) == ("na", "na")
    assert a["AMASS"] == "na" and "1.234" not in "\n".join(out)  # the airmass would tell the place


def test_only_usable_measurements_are_reported():
    from jbvbs.imaging.types import PhotFlag

    bad = star([1000.0, 1000.0, None, -5.0], [int(PhotFlag.SATURATED), 0, 0, 0])
    assert len(table(aavso.lines(bad, star([1.0, 1.0, 1.0, 1.0]), None, D))) == 1
    with pytest.raises(JbvbsError, match="No exposure"):
        aavso.lines(star([None]), star([1.0]), None, D)


def test_a_colour_camera_is_named_as_the_aavso_wants_it():
    assert "#OBSTYPE=DSLR" in aavso.lines(star([10.0], plane="G"), star([10.0], plane="G"), None, D)
    assert aavso.likely_filter(star([1.0], plane="G")) == "TG" and aavso.likely_filter(star([1.0], filter="V")) == "V"
    assert aavso.likely_filter(star([1.0])) == "CV"


@pytest.mark.parametrize("wrong", [{"name": ""}, {"name": "x" * 31}, {"observer": " "}, {"magnitude": math.nan}, {"chart": ""}, {"comparison": "1,2"}, {"filter": "X"}])
def test_missing_or_impossible_details_are_refused(wrong):
    assert aavso.problem_with(D) is None and aavso.problem_with(replace(D, **wrong))


def test_the_form_asks_for_different_stars(tmp_path):
    from PySide6.QtWidgets import QApplication

    from jbvbs.ui.aavso_form import AavsoForm

    _app = QApplication.instance() or QApplication([])
    f = AavsoForm(None, [("Star 1", star([10.0])), ("Star 2", star([20.0]))])
    assert "name of the star" in f._problem()
    f.name.setText("SS Cyg"), f.observer.setText("tst01"), f.label.setText("105"), f.magnitude.setText("10,5"), f.chart.setText("X1")
    assert f._problem() is None and f.details().magnitude == 10.5
    text = aavso.export(*f.chosen(), f.details(), tmp_path / "a.txt").read_text()
    assert table(text.splitlines())[0]["MAG"] == "11.253"
    f.comparison.setCurrentIndex(0)
    assert "different" in f._problem()
