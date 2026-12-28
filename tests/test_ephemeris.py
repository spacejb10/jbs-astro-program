"""Ephemeris arithmetic with published solutions of real planets.

The rows are copied from the NASA Exoplanet Archive (tables ps and toi, December 2026). No observation is made up:
every `observed` below is arithmetic, a predicted time plus a stated offset, with stated errors, and every list of
times is a plain evenly spaced grid without any brightness.
"""

import json
import math

import pytest

from jbvbs.catalogues import ephemeris as ep


def ref(name, code):
    return f"<a refstr=X href=https://ui.adsabs.harvard.edu/abs/{code}/abstract target=ref>{name}</a>"


def solution(name, code, per, per_err, t0, t0_err, system, dur=None, dur_err=None, dep=None, dep_err=None):
    def pair(key, v, e):
        return {key: v, f"{key}err1": e, f"{key}err2": -e if e else None}

    return {
        "pl_name": "HD 189733 b", "tran_flag": 1, "pl_controv_flag": 0, "pl_tsystemref": system, "pl_refname": ref(name, code),
        **pair("pl_orbper", per, per_err), **pair("pl_tranmid", t0, t0_err), **pair("pl_trandur", dur, dur_err),
        **pair("pl_trandep", dep, dep_err),
    }  # fmt: skip


KOKORI = solution(
    "Kokori et al. 2023", "2023ApJS..265....4K", 2.218574944, 3e-8, 2456194.067619, 3.4e-5, "BJD-TDB"
)
BALUEV = solution(
    "Baluev et al. 2015",
    "2015MNRAS.450.3101B",
    2.2185752,
    7.7e-8,
    2453955.5255511,
    8.8e-6,
    "BJD-TDB",
    1.803648,
    0.002304,
)
ADDISON = solution(
    "Addison et al. 2019", "2019PASP..131k5003A", 2.218577, 1e-5, 2458334.990899, 7.81e-4, "BJD-TDB",
    1.8408, 0.0432, 2.26, 0.11,
)  # fmt: skip
AGOL = solution("Agol et al. 2010", "2010ApJ...721.1861A", 2.21857567, 1.5e-7, 2454279.436714, 1.5e-5, "BJD")
BOUCHY = solution("Bouchy et al. 2005", "2005A&A...444L..15B", 2.219, 5e-4, 2453629.389, 4e-4, "JD")
STASSUN = solution(
    "Stassun et al. 2017",
    "2017AJ....153..136S",
    2.21857567,
    1.5e-7,
    None,
    None,
    None,
    dep=2.4,
    dep_err=0.0058,
)
DI_GLORIA = solution("Di Gloria et al. 2015", "2015A&A...580A..84D", 2.218573, None, None, None, None)
HOST = [DI_GLORIA, BOUCHY, AGOL, STASSUN, BALUEV, ADDISON, KOKORI]

TOI_4470 = {
    "toi": "4470.01", "tid": "256364928", "tfopwg_disp": "KP", "pl_orbper": "2.2185748", "pl_orbpererr1": "0.0000002",
    "pl_orbpererr2": "-0.0000002", "pl_tranmid": "2459770.4104210", "pl_tranmiderr1": "0.000034",
    "pl_tranmiderr2": "-0.000034", "pl_trandurh": "1.8233621", "pl_trandurherr1": "0.0016359",
    "pl_trandurherr2": "-0.0016359", "pl_trandep": "25854.2144559", "pl_trandeperr1": "20.6506560",
    "pl_trandeperr2": "-20.6506560",
}  # fmt: skip

N = 1612  # cycles after the reference transit of Kokori et al. 2023: the epoch of the TESS entry, July 2022
MID = 2456194.067619 + N * 2.218574944
OFFSET = 0.004  # a stated BJD minus JD, for the arithmetic only
DUR = 1.803648 / 24


def measured(late_d=0.0, **changes):
    """Arithmetic: the predicted middle plus a stated offset, with stated errors."""
    mid = MID + late_d
    d = {"mid_jd_utc": mid - OFFSET, "mid_bjd_tdb": mid, "bjd_minus_jd_d": OFFSET, "duration_d": DUR, "depth": 0.024,
         "mid_err_d": 0.002, "duration_err_d": 0.004, "depth_err": 0.002}  # fmt: skip
    return d | changes


def grid(start_h=-3.0, end_h=3.0, step_min=2.0):
    """Evenly spaced times around the predicted middle, JD (UTC)."""
    n = round((end_h - start_h) * 60 / step_min)
    return [MID - OFFSET + start_h / 24 + i * step_min / 1440 for i in range(n + 1)]


def one(rows=HOST, observed=None, times=None):
    (c,) = ep.compare_host(rows, observed or measured(), grid() if times is None else times)
    json.dumps(c, allow_nan=False)  # must be storable
    return c


# ---- reading the tables ------------------------------------------------------------------------
def test_reference_is_reduced_to_text_and_a_safe_link():
    assert ep.reference(BOUCHY["pl_refname"]) == (
        "Bouchy et al. 2005", "https://ui.adsabs.harvard.edu/abs/2005A&A...444L..15B/abstract",
    )  # fmt: skip
    assert (
        ep.reference("<a href=https://x.org/y target=ref> Ivshina &amp; Winn 2022 </a>")[0]
        == "Ivshina & Winn 2022"
    )
    for bad in (
        "javascript:alert(1)",
        "http://x.org",
        "https://a@b.org",
        "https:///x",
        "file:///c:/x",
        "https://[x",
    ):
        assert ep.reference(f"<a href={bad}>Name</a>") == ("Name", "")
    assert ep.reference(None) == ("Reference not named", "")


def test_time_systems_add_what_they_leave_open():
    assert ep.time_system("BJD-TDB") == (0.0, "")
    for name in ("BJD", "BJD-UTC"):
        assert ep.time_system(name)[0] * 86400 == pytest.approx(69)
    for name in ("JD", None, ""):
        assert ep.time_system(name)[0] * 1440 == pytest.approx(
            568 / 60
        )  # 8.3 min of light time and the clocks


def test_units_and_larger_error():
    row = ADDISON | {"pl_tranmiderr1": 0.000726, "pl_tranmiderr2": -0.000781}
    s = ep._solution(row, ("pl_trandur", "pl_trandur", "pl_trandep"), (1 / 24, 0.01), ("", ""), "BJD-TDB")
    assert s.t0_err == 0.000781 and s.duration == pytest.approx(0.0767) and s.depth == pytest.approx(0.0226)
    assert ep._error({"xerr1": 0.0, "xerr2": None}, "x") is None  # zero is not an error


# ---- choosing a solution -----------------------------------------------------------------------
def test_smallest_propagated_error_wins():
    c = one()
    assert c["reference"] == "Kokori et al. 2023" and c["epochs"] == N
    assert c["mid_bjd_tdb"] == pytest.approx(MID, abs=1e-8) and c["mid_jd_utc"] == pytest.approx(
        MID - OFFSET, abs=1e-8
    )
    assert c["sigma_d"] == pytest.approx(math.hypot(3.4e-5, N * 3e-8), rel=1e-6)
    # Near its own reference transit the older solution is the better one.
    (early,) = ep.compare_host(HOST, measured(mid_bjd_tdb=2453955.5255511, mid_jd_utc=2453955.5215511), [])
    assert early["reference"] == "Baluev et al. 2015" and early["epochs"] == 0


def test_shape_is_borrowed_by_name():
    c = one()
    assert c["duration_d"] == pytest.approx(DUR) and c["depth"] == pytest.approx(0.024)
    assert any("duration" in w and "Baluev et al. 2015" in w for w in c["warnings"])
    assert any("depth" in w and "Stassun et al. 2017" in w for w in c["warnings"])
    own = one([ADDISON])
    assert own["depth"] == pytest.approx(0.0226) and not any(
        "another publication" in w for w in own["warnings"]
    )


def test_disagreeing_publications_and_age_are_mentioned():
    """Baluev 2015 puts this transit 62 s later than Kokori 2023, with a combined error of 18 s."""
    text = " ".join(one()["warnings"])
    assert "Baluev et al. 2015" in text and "62 s later" in text and "1,612 orbits (10 years)" in text
    assert "Addison" not in text.split("disagree")[1]


def test_incomplete_solutions_are_not_mixed():
    c = one([DI_GLORIA, STASSUN, KOKORI | {"pl_orbper": None}])
    assert (
        c["verdict"] == "no_ephemeris" and c["mid_jd_utc"] is None and "not mixed" in " ".join(c["reasons"])
    )


def test_missing_published_errors_never_count_as_agreement():
    bare = {k: None for k in ("pl_orbpererr1", "pl_orbpererr2", "pl_tranmiderr1", "pl_tranmiderr2")}
    c = one([KOKORI | bare, STASSUN])
    assert c["verdict"] == "uncertain_ephemeris" and c["sigma_d"] is None and c["timing_diff_err_d"] is None
    assert one([KOKORI | bare, ADDISON])["reference"] == "Addison et al. 2019"


# ---- verdicts ----------------------------------------------------------------------------------
def test_agreement_in_time_and_shape():
    c = one(observed=measured(0.001))
    assert c["verdict"] == "consistent" and "consistent with" in c["summary"]
    assert "confirm" not in json.dumps(c).lower()
    assert c["timing_diff_d"] == pytest.approx(0.001, abs=1e-8) and c["coverage"] == pytest.approx(1.0)
    assert c["timing_diff_err_d"] == pytest.approx(math.hypot(c["sigma_d"], 0.002))
    assert c["before_h"] == pytest.approx(3 - 24 * DUR / 2 + 1 / 60, abs=1e-3) == c["after_h"]
    assert c["n_in"] == 55  # 27 steps of 2 min fit into 54.1 min on each side


def test_time_beyond_three_errors_is_not_consistent():
    late = one(observed=measured(0.01))  # 14.4 min, five times the error of 2.9 min, yet the windows overlap
    assert late["verdict"] == "inconsistent" and "14.4 min later" in " ".join(late["reasons"])
    assert one(observed=measured(-0.01))["verdict"] == "inconsistent"
    # Half a duration is the limit even where three errors would allow more.
    assert one(observed=measured(0.04, mid_err_d=0.02))["verdict"] == "inconsistent"


def test_a_dip_elsewhere_in_the_night():
    c = one(observed=measured(0.12), times=grid(-3, 5))
    assert c["verdict"] == "inconsistent" and "does not fall into" in c["summary"]


def test_errors_larger_than_the_transit():
    assert one(observed=measured(mid_err_d=0.03))["verdict"] == "uncertain_ephemeris"
    c = one([BOUCHY])  # 0.0005 d per orbit over 2767 orbits is more than half a period
    assert c["verdict"] == "uncertain_ephemeris" and c["sigma_d"] == pytest.approx(1.38, abs=0.02)


def test_missing_errors_of_the_finding_are_admitted():
    old = measured()
    for k in ("mid_err_d", "duration_err_d", "depth_err"):
        del old[k]
    c = one(observed=old)
    assert c["verdict"] == "uncertain_ephemeris" and "not recorded" in c["summary"]
    c = one(observed=measured(duration_err_d=None, depth_err=None))
    assert c["verdict"] == "uncertain_ephemeris" and "no depth error" in " ".join(c["reasons"])
    assert one(observed=measured(depth_err=None))["verdict"] == "consistent"  # the duration alone carries it


def test_shape_that_contradicts():
    shallow = one(observed=measured(depth=0.004, depth_err=0.001))
    assert shallow["verdict"] == "inconsistent" and any("neighbouring star" in w for w in shallow["warnings"])
    assert one(observed=measured(duration_d=DUR / 3))["verdict"] == "inconsistent"
    # 1.9 % instead of 2.4 % is beyond the errors but not gross, and the duration agrees.
    assert one(observed=measured(depth=0.019, depth_err=0.0005))["verdict"] == "consistent"


def test_coverage_minds_the_gaps():
    half = 24 * DUR / 2
    c = one(times=grid(0.0, 3.0))  # begins at the predicted middle
    assert c["verdict"] == "insufficient_coverage" and c["coverage"] == pytest.approx(0.5, abs=0.02)
    assert c["before_h"] == 0
    holes = [t for t in grid() if abs(t - (MID - OFFSET)) * 24 > half * 0.6]
    c = one(times=holes)
    assert c["verdict"] == "insufficient_coverage" and c["coverage"] == pytest.approx(0.4, abs=0.04)
    assert one(times=[])["verdict"] == "insufficient_coverage"
    c = one(times=grid(-1.0, 3.0))  # the whole window, but only 6 min of normal light before it
    assert c["verdict"] == "insufficient_coverage" and c["coverage"] == pytest.approx(1.0)
    assert ep.measured_intervals([]) == ep.measured_intervals([5.0]) == []
    assert ep.measured_intervals([0, 1, 2, 10, 11]) == [(-0.5, 2.5), (9.5, 11.5)]


def test_no_transit_near_the_data():
    c = one(observed=measured(1.0), times=[t + 1.0 for t in grid()])
    assert c["verdict"] == "not_predicted" and c["n_in"] == 0 and c["timing_diff_d"] == pytest.approx(1.0)


def test_transit_on_another_night_than_the_dip():
    both = grid() + [
        t + 1.5 for t in grid()
    ]  # the dip's nearest transit, 0.72 d later, falls into no exposure
    c = one(observed=measured(1.5), times=both)
    assert c["verdict"] == "inconsistent" and c["epochs"] == N and c["coverage"] == pytest.approx(1.0)


def test_planet_that_does_not_transit():
    rows = [r | {"tran_flag": 0} for r in HOST]
    assert one(rows)["verdict"] == "not_transiting"


def test_order_and_empty_input():
    other = KOKORI | {"pl_name": "HD 189733 b (row without a period)", "pl_orbper": None}
    assert [c["verdict"] for c in ep.compare_host([other, *HOST], measured(), grid())] == [
        "consistent",
        "no_ephemeris",
    ]
    assert ep.compare_host([], measured(), grid()) == [] and ep.compare_host(HOST, {}, grid()) == []


def test_unknown_barycentric_correction_is_admitted():
    c = one(observed=measured(mid_bjd_tdb=None, bjd_minus_jd_d=None))
    assert "barycentric correction" in " ".join(c["warnings"]) and c["timing_diff_err_d"] > 568 / 86400


# ---- the TESS list -----------------------------------------------------------------------------
def test_tess_entry():
    (c,) = ep.compare_toi([TOI_4470], measured(), grid())
    assert c["planet"] == "TOI 4470.01" and c["verdict"] == "consistent"
    assert c["depth"] == pytest.approx(0.0258542, rel=1e-5) and c["duration_d"] * 24 == pytest.approx(
        1.8233621
    )
    assert c["sigma_d"] * 86400 == pytest.approx(69, abs=0.2) and any(
        "UTC or TDB" in w for w in c["warnings"]
    )
    assert c["reference_url"].endswith("id=256364928")
    (c,) = ep.compare_toi([TOI_4470 | {"tfopwg_disp": "FP", "tid": "1&x=2"}], measured(), grid())
    assert any("false positive" in w for w in c["warnings"]) and c["reference_url"] == ""


def test_clock_of_the_tess_entry():
    """Its middle agrees with a BJD_TDB ephemeris to seconds, so for this star the list is in TDB, not UTC."""
    assert abs(2459770.4104210 - MID) * 86400 < 5 < 69


def test_tess_entry_with_a_single_transit():
    (c,) = ep.compare_toi([TOI_4470 | {"pl_orbper": ""}], measured(), grid())
    assert c["verdict"] == "no_ephemeris"
