"""Matching arithmetic, address building, cache and offline rules, and readers. No test uses the network.

Catalogue rows below are real answers retrieved on 2026-12-26 for RR Lyrae and for one field near RA 180, Dec +0.5:
VSX (Watson et al., AAVSO) and Gaia DR3 (ESA/Gaia/DPAC) through the VizieR mirror at CfA (CDS), and SkyBoT (IMCCE).
"""

import json
import math

import pytest

from jbvbs.catalogues import crossmatch, services
from jbvbs.catalogues.client import (
    HURRY_TIMEOUT_S,
    READ_TIMEOUT_S,
    USER_AGENT,
    CatalogueError,
    Client,
    OfflineMiss,
    Reply,
    Service,
    TransportError,
)
from jbvbs.catalogues.crossmatch import crossmatch_candidates
from jbvbs.catalogues.links import entry_url, links_for
from jbvbs.catalogues.matching import (
    chance_probability,
    match_radius_arcsec,
    move,
    predict_events,
    separation_arcsec,
    sexagesimal_degrees,
)
from jbvbs.core.errors import JbvbsError
from jbvbs.core.models import Candidate, Category, Evidence, Provenance, Sighting
from jbvbs.core.settings import Settings
from jbvbs.ui.names import about_asteroid, asteroid_facts

VSX_TEXT = (
    "#Table\tB_vsx_vsx:\n"
    "OID\tName\tV\tRAJ2000\tDEJ2000\tType\tmax\tmin\tEpoch\tPeriod\n"
    " \t \t \tdeg\tdeg\t \tmag\tmag\td\td\n"
    "--------\t------\t-\t---------\t---------\t-----\t-------\t-------\t--------------\t-------------------\n"
    "   18050\tRR Lyr                        \t0\t291.36630\t+42.78436\tRRAB/BL     \t  7.170\t  8.140\t 2459422.52200\t     0.566775000000\n"
)
GAIA_TEXT = (
    "#Table\tI_355_gaiadr3:\n"
    "Source\tRA_ICRS\tDE_ICRS\tpmRA\tpmDE\tGmag\tBP-RP\tRUWE\tVarFlag\n"
    " \tdeg\tdeg\tmas/yr\tmas/yr\tmag\tmag\t \t\n"
    "-------------------\t---------------\t---------------\t---------\t---------\t---------\t---------\t-------\t-------------\n"
    "2125982599343482624\t291.36564029423\t+42.78348879262\t -109.599\t -195.851\t 7.618805\t 0.573767\t  1.036\tVARIABLE\n"
    "2125983870651553408\t291.36952846725\t+42.78416759479\t    3.144\t   -3.211\t20.181270\t 0.767824\t  1.044\tNOT_AVAILABLE\n"
)
GAIA_ESA_TEXT = (  # HD 189733
    '{"metadata":[{"name":"source_id"},{"name":"ra"},{"name":"dec"},{"name":"pmra"},{"name":"pmdec"},{"name":"phot_g_mean_mag"},'
    '{"name":"bp_rp"},{"name":"ruwe"},{"name":"phot_variable_flag"}],"data":[[1827242816201846144,300.1821218062407,'
    '22.709741105168273,-3.208339784864691,-250.32333085817578,7.428371,1.0959163,0.95120126,"VARIABLE"]]}'
)
BUSY_TEXT = (  # SIMBAD, shortened
    '<?xml version="1.0" encoding="utf-8"?>\n<VOTABLE version="1.3"><RESOURCE type="results"><INFO name="QUERY_STATUS" '
    'value="ERROR">TAP service too busy! No connection available for the moment.</INFO></RESOURCE></VOTABLE>'
)
SKYBOT_ROW = {
    "Num": 427201, "Name": "2014 VK28", "RA (hms)": "12 00 4.5532", "DEC (dms)": "+00 28 46.149", "Class": "MB>Inner",
    "VMag (mag)": 22.1, "Err (arcsec)": 0.068, "d (arcsec)": 100.59, "dRA (arcsec/h)": -29.5661,
    "dDEC (arcsec/h)": 11.7999, "dg (ua)": 1.60956655534,
}  # fmt: skip
SERVICE = Service("t", "Test service", ("https://a.example/q", "https://b.example/q"))


# ---- arithmetic
def test_separation():
    assert separation_arcsec(10, 0, 10, 1 / 3600) == pytest.approx(1.0)
    assert separation_arcsec(10, 60, 10 + 2 / 3600, 60) == pytest.approx(1.0, rel=1e-6)  # cos 60 = 1/2
    assert separation_arcsec(359.9999, 0, 0.0001, 0) == pytest.approx(0.72)
    assert separation_arcsec(0, 90, 123, -90) == pytest.approx(180 * 3600)


def test_proper_motion():
    ra, dec = move(100.0, 60.0, 1000.0, -500.0, 10.0)
    assert (ra - 100) * 3600 == pytest.approx(20.0) and (dec - 60) * 3600 == pytest.approx(-5.0)
    assert move(1.0, 2.0, None, 3.0, 10.0) == (1.0, 2.0)
    # Gaia's RR Lyr (epoch 2016), taken back to 2000, meets the J2000 place in VSX
    ra, dec = move(291.36564029423, 42.78348879262, -109.599, -195.851, -16.0)
    assert separation_arcsec(ra, dec, 291.36630, 42.78436) < 0.1


def test_match_radius():
    assert match_radius_arcsec(2.0) == pytest.approx(6.0)
    assert match_radius_arcsec(0.5) == 3.0 and match_radius_arcsec(30.0) == 20.0
    assert match_radius_arcsec(None) == 10.0 and match_radius_arcsec(1.0, 7.0) == 7.0


def test_chance_probability():
    assert chance_probability(4, 60.0, 6.0) == pytest.approx(1 - math.exp(-0.04))
    assert chance_probability(0, 60.0, 6.0) == 0.0


def test_sexagesimal():
    assert sexagesimal_degrees("12 00 4.5532", True) == pytest.approx(180 + 4.5532 / 240)
    assert sexagesimal_degrees("-00 30 00", False) == pytest.approx(-0.5)
    assert sexagesimal_degrees("n/a", False) is None


def test_predicted_events():
    # reference 100, period 10, observed 118..121: only cycle 2 at 120, error sqrt(0.03^2 + (2 x 0.02)^2) = 0.05
    (e,) = predict_events(100, 0.03, 10, 0.02, 1.0, 118, 121)
    assert e.epoch == 2 and e.mid == pytest.approx(120) and e.sigma == pytest.approx(0.05) and e.overlaps
    assert predict_events(100, 0.0, 10, 0.0, 1.0, 112, 118) == []
    (vague,) = predict_events(100, 0.0, 10, 0.1, 1.0, 1099, 1101)  # 100 cycles x 0.1 = a whole period
    assert vague.sigma == pytest.approx(10.0) and not vague.overlaps
    assert predict_events(100, 0, 0, 0, 1, 1, 2) == []


# ---- readers
def test_vizier_reader():
    (row,) = services.parse_vizier_tsv(VSX_TEXT)
    assert row["Name"] == "RR Lyr" and row["OID"] == "18050" and float(row["Period"]) == 0.566775
    assert services.parse_vizier_tsv("#Table\tx\n#Column\ty\n") == []
    with pytest.raises(ValueError):
        services.parse_vizier_tsv("<!doctype html><title>Page unavailable</title>")


def test_skybot_reader():
    assert services.parse_skybot("") == []
    (row,) = services.parse_skybot(json.dumps([SKYBOT_ROW]))
    assert row["name"] == "2014 VK28" and row["distance_au"] == pytest.approx(1.60956655534)
    assert separation_arcsec(180.0, 0.5, row["ra"], row["dec"]) == pytest.approx(100.59, abs=0.05)


# https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=1&phys-par=1, shortened, and the H of (162760) 2000 WZ108 there
CERES = {"phys_par": [{"name": "H", "value": "3.34", "sigma": None}, {"name": "diameter", "value": "939.4", "sigma": "0.2"}]}
SMALL = {"phys_par": [{"name": "H", "value": "16.45", "sigma": None}]}


def test_size_reader():
    assert services.parse_sbdb(json.dumps(CERES)) == {"H": 3.34, "diameter": 939.4, "diameter_error": 0.2}
    assert services.parse_sbdb('{"message":"specified object was not found"}') == {}
    low, high = services.size_from_brightness(services.parse_sbdb(json.dumps(SMALL))["H"])
    assert low == pytest.approx(1.363, abs=0.002) and high == pytest.approx(low * 5**0.5)
    low, high = services.size_from_brightness(3.34)
    assert low < 939.4 < high  # Ceres, which reflects 9 %


def test_a_match_tells_size_and_distance(store):
    c, asked = client(store, [Reply(200, '{"flag": -1}'), Reply(200, json.dumps([SKYBOT_ROW])), Reply(200, json.dumps(SMALL))])
    row = services.parse_skybot(json.dumps([SKYBOT_ROW]))[0]
    found = crossmatch.match_skybot(c, crossmatch.Target(row["ra"], row["dec"], [2461000.5], 2461000.5, 5.0, None))
    cand = Candidate(Category.MOVING_OBJECT, "t", "m", "medium", [], [], "k", measurements=found.measurements)
    assert len(asked) == 3 and found.matched  # the answer without a list was asked for again
    assert about_asteroid(cand) == (
        "If this is 2014 VK28, it is roughly 1.4 km to 3.0 km across and was 241 million km from the Earth when you photographed it "
        "(1.6 times as far as the Sun). Its size has not been measured; this is an estimate from its brightness."
    )


# The same question for 433 and 633277 on 2027-01-02, shortened
EROS = {
    "object": {"fullname": "433 Eros (A898 PA)", "orbit_class": {"code": "AMO", "name": "Amor"}, "neo": True, "pha": False},
    "phys_par": [{"name": "H", "value": "10.40"}, {"name": "diameter", "value": "16.84", "sigma": "0.06"}, {"name": "rot_per", "value": "5.27"}],
    "discovery": {"who": "Witt, G.", "location": "Berlin", "date": "1898-Aug-13"},
    "orbit": {"elements": [{"name": "per", "value": "643"}]},
}
KO42 = {
    "object": {"orbit_class": {"code": "MBA", "name": "Main-belt Asteroid"}, "neo": False, "pha": False},
    "phys_par": [{"name": "H", "value": "17.31", "sigma": ".30419"}],
    "discovery": {"who": "Mount Lemmon Survey", "location": "Mount Lemmon", "date": "2009-May-27"},
    "orbit": {"elements": [{"name": "per", "value": "1530"}]},
}


@pytest.mark.parametrize("known, size, day, year, near", [
    (EROS, "17 km across (measured)", "5.27 hours", "1.8 years", "yes"),
    (KO42, "920 m to 2.1 km across (estimated from its brightness)", "not known", "4.2 years", "no"),
])  # fmt: skip
def test_the_box_about_a_known_asteroid(store, known, size, day, year, near):
    c, _ = client(store, [Reply(200, json.dumps([{**SKYBOT_ROW, "dh (ua)": 2.0}])), Reply(200, json.dumps(known))])
    row = services.parse_skybot(json.dumps([SKYBOT_ROW]))[0]
    found = crossmatch.match_skybot(c, crossmatch.Target(row["ra"], row["dec"], [2461000.5], 2461000.5, 5.0, None))
    cand = Candidate(Category.MOVING_OBJECT, "t", "m", "medium", [], [], "k", measurements=found.measurements)
    facts = dict(asteroid_facts(cand))
    assert (facts["Size"], facts["Length of its day"], facts["Once round the Sun"], facts["Comes near the Earth's path"]) == (size, day, year, near)
    assert facts["Magnitude that night"] == "22.1 (calculated)" and facts["Distance from the Sun"] == "299 million km"
    assert facts["Listed as potentially hazardous"] == "no" and facts["Discovered"].startswith(known["discovery"]["date"])
    assert all(m.provenance == "catalogue" for m in found.measurements) and cand.quality == "medium"
    cand.category = Category.TRANSIENT
    assert asteroid_facts(cand) == []


def test_without_a_size_the_match_stays(store):
    c, _ = client(store, [Reply(200, json.dumps([SKYBOT_ROW])), Reply(404, "")])
    row = services.parse_skybot(json.dumps([SKYBOT_ROW]))[0]
    found = crossmatch.match_skybot(c, crossmatch.Target(row["ra"], row["dec"], [2461000.5], 2461000.5, 5.0, None))
    cand = Candidate(Category.MOVING_OBJECT, "t", "m", "medium", [], [], "k", measurements=found.measurements)
    assert found.matched and about_asteroid(cand).startswith("If this is 2014 VK28, it was 241 million km")


def test_tap_reader():
    text = '{"metadata":[{"name":"main_id"},{"name":"ra"}],"data":[["x",1.5]]}'
    assert services.parse_tap_json(text) == [{"main_id": "x", "ra": 1.5}]
    with pytest.raises(ValueError, match="instead of data"):
        services.parse_tap_json("<html><title>504 Gateway Time-out</title></html>")


def test_gaia_reader_keeps_every_digit():
    (row,) = services.parse_gaia_esa(GAIA_ESA_TEXT)
    assert row["Source"] == "1827242816201846144" and row["VarFlag"] == "VARIABLE" and row["Gmag"] == 7.428371


def test_list_reader_refuses_a_short_answer():
    head = "pl_name,hostname,ra,dec"
    line = '"HD 189733 b","HD 189733",300.1821223,22.7097759'
    with pytest.raises(ValueError, match="incomplete"):
        services.parse_listing("\n".join([head, line]))
    with pytest.raises(ValueError, match="expected"):
        services.parse_listing("ERROR<br>")
    got = services.parse_listing("\n".join([head] + [line] * services.MIN_LIST))
    listing = services.Listing(got["columns"], got["rows"][:1], None)  # type: ignore[arg-type]
    assert listing.near(300.1821, 22.7098, 5)[0]["hostname"] == "HD 189733"
    assert listing.near(300.1821, 22.7198, 5) == []


def test_rounded_position_never_reaches_360():
    assert services._rounded(359.99999) == "0.0000" and services._rounded(-0.5) == "359.5000"


# ---- client
def client(store, replies, online=True):
    """`replies`: what the stub answers in turn. Returns the client and the list of addresses asked."""
    asked = []

    def transport(url, params):
        asked.append(url)
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    c = Client(store, Settings(online_enabled=online), transport=transport, sleep=lambda s: None, clock=lambda: 0.0)
    return c, asked


def test_cache_then_offline(store):
    c, asked = client(store, [Reply(200, "[1]")])
    first = c.fetch(SERVICE, {"p": "1"}, json.loads)
    again = c.fetch(SERVICE, {"p": "1"}, json.loads)
    assert first.payload == again.payload == [1] and len(asked) == 1 and again.from_cache and not first.from_cache
    off, asked = client(store, [], online=False)
    assert off.fetch(SERVICE, {"p": "1"}, json.loads).payload == [1]
    with pytest.raises(OfflineMiss):
        off.fetch(SERVICE, {"p": "2"}, json.loads)
    assert asked == []


def test_stale_answer_is_used_and_named(store):
    c, _ = client(store, [Reply(200, "[1]")])
    c.fetch(SERVICE, {"p": "1"}, json.loads)
    store._con.execute("UPDATE catalogue_cache SET fetched='2020-01-01T00:00:00Z'")
    off, _ = client(store, [], online=False)
    a = off.fetch(SERVICE, {"p": "1"}, json.loads)
    assert a.stale and a.age_days() > 365
    down, _ = client(store, [TransportError("x")] * 4)
    assert down.fetch(SERVICE, {"p": "1"}, json.loads).stale


def test_retry_mirror_and_giving_up(store):
    c, asked = client(store, [Reply(503, ""), Reply(200, "[2]")])
    assert c.fetch(SERVICE, {"p": "1"}, json.loads).payload == [2]
    assert asked == ["https://a.example/q", "https://b.example/q"]  # no second try while another copy is left
    store._con.execute("DELETE FROM catalogue_cache")
    c, asked = client(store, [TransportError("t")] * 4)
    with pytest.raises(CatalogueError):
        c.fetch(SERVICE, {"p": "2"}, json.loads)
    with pytest.raises(CatalogueError):  # both hosts are known to be down now
        c.fetch(SERVICE, {"p": "3"}, json.loads)
    assert len(asked) == 4


def test_the_copy_that_answered_is_asked_first_for_a_day(store):
    c, _ = client(store, [Reply(404, ""), Reply(200, "[1]")])
    c.fetch(SERVICE, {"p": "1"}, json.loads)
    c, asked = client(store, [Reply(200, "[2]")])  # a new analysis
    c.fetch(SERVICE, {"p": "2"}, json.loads)
    assert asked == ["https://b.example/q"]
    store._con.execute("UPDATE catalogue_cache SET fetched='2020-01-01T00:00:00Z' WHERE service='copy'")
    c, asked = client(store, [Reply(200, "[3]")])
    c.fetch(SERVICE, {"p": "3"}, json.loads)
    assert asked == ["https://a.example/q"]


def test_a_passing_failure_is_asked_again_with_patience_when_no_other_answers(store):
    waits = []
    c, asked = client(store, [TransportError("t"), Reply(503, ""), Reply(200, "[1]")])
    inner = c.transport
    c.transport = lambda url, params: waits.append(c._patience) or inner(url, params)
    assert c.fetch(SERVICE, {"p": "1"}, json.loads).payload == [1]
    assert asked == ["https://a.example/q", "https://b.example/q", "https://a.example/q"]
    assert waits == [HURRY_TIMEOUT_S, HURRY_TIMEOUT_S, READ_TIMEOUT_S]


def test_a_refusal_is_final(store):
    c, asked = client(store, [Reply(403, "blocked")])
    with pytest.raises(CatalogueError, match="refused"):
        c.fetch(SERVICE, {"p": "1"}, json.loads)
    assert len(asked) == 1


def test_error_page_is_not_cached_as_nothing_found(store):
    c, _ = client(store, [Reply(200, "<html>"), Reply(200, "<html>")])
    with pytest.raises(CatalogueError, match="understood"):
        c.fetch(SERVICE, {"p": "1"}, services.parse_vizier_tsv)
    assert store.cache_get("t", '{"p":"1"}') is None


def test_a_busy_service_is_asked_again_and_then_its_mirror(store):
    c, asked = client(store, [Reply(200, BUSY_TEXT), Reply(200, '{"metadata":[],"data":[]}')])
    assert c.fetch(SERVICE, {"p": "1"}, services.parse_tap_json).payload == [] and len(asked) == 2
    c, asked = client(store, [Reply(200, BUSY_TEXT)] * 4)
    with pytest.raises(CatalogueError, match="too busy"):
        c.fetch(SERVICE, {"p": "2"}, services.parse_tap_json)


def test_program_name_is_generic():
    assert "jb" not in USER_AGENT.lower()


# ---- cross-match
def saved(store, category=Category.VARIABLE_STAR, ra=291.36530, dec=42.78290):
    ds = store.create_dataset("d")
    run = store.start_run(ds, "variable_star", "1", {})
    c = Candidate(
        category, "t", "m", "medium", [], [Sighting(1, jd_utc_mid=2461400.5)], "k", ra_deg=ra, dec_deg=dec,
        evidence=[Evidence("measured")],
    )  # fmt: skip
    return store.save_candidates(ds, run, "variable_star", [c])[0]


def no_progress(f, m=""):
    pass


def stub(store, online=True):
    """ESA and SIMBAD are down; VizieR answers."""

    def transport(url, params):
        assert set(params) <= {"-source", "-c", "-c.rs", "-out.add", "-sort", "-out", "-out.max", "REQUEST", "LANG", "FORMAT", "QUERY"}
        if "vizier" not in url:
            return Reply(404, "")
        return Reply(200, VSX_TEXT if "vsx" in params["-source"] else GAIA_TEXT)

    return Client(store, Settings(online_enabled=online), transport=transport, sleep=lambda s: None, clock=lambda: 0.0)


def test_crossmatch_is_repeatable_and_survives_a_failing_service(store):
    cid = saved(store)
    on = Settings(online_enabled=True)
    r = crossmatch_candidates(store, [cid], on, no_progress, stub(store))
    assert (r["checked"], r["matched"], r["skipped"]) == (1, 1, 0) and len(r["errors"]) == 1
    once = store.candidate(cid)
    texts = [e.text for e in once.evidence if e.provenance == Provenance.CATALOGUE]
    assert any("2125982599343482624" in t for t in texts) and any("RR Lyr" in t for t in texts)
    assert once.evidence[0].text == "measured" and once.quality == "medium"
    crossmatch_candidates(store, [cid], on, no_progress, stub(store))
    twice = store.candidate(cid)
    assert twice.evidence == once.evidence and twice.measurements == once.measurements


def test_switched_off_and_nothing_stored(store):
    cid = saved(store)
    with pytest.raises(JbvbsError, match="Allow online lookups"):
        crossmatch_candidates(store, [cid], Settings(), no_progress, stub(store, online=False))


def test_no_coordinates_and_unsuitable_kinds_are_explained(store):
    cid = saved(store, ra=None, dec=None)
    r = crossmatch_candidates(store, [cid], Settings(), no_progress, stub(store, online=False))
    assert r["skipped"] == 1 and "Plate-solve" in r["messages"][0]


def test_satellites_are_explained(store):
    cid = saved(store, Category.SATELLITE)
    r = crossmatch_candidates(store, [cid], Settings(), no_progress, stub(store, online=False))
    assert r["skipped"] == 1 and "cannot be compared with satellites" in r["messages"][0]


# ---- links
def test_links():
    links = links_for(291.3663, -2.5, 2461400.5)
    assert len(links) == 7 and all(u.startswith("https://") and " " not in u for _, u, _ in links)
    assert "Coord=291.36630%20-2.50000" in links[0][1]
    assert [enter for _, _, enter in links if enter] == ["291.36630 -2.50000", "291.36630 -2.50000, JD 2461400.5000"]
    assert "%2B42.78440" in links_for(291.3663, 42.7844, None)[0][1]
    assert links_for(None, None, None) == [] and links_for(float("nan"), 1.0, None) == []


def test_entry_links():
    assert entry_url("simbad", "BD+22   947").endswith("sim-id?Ident=BD%2B22%20%20%20947")
    assert entry_url("exoplanets", "HD 189733") == "https://exoplanetarchive.ipac.caltech.edu/overview/HD%20189733"
    assert entry_url("vsx", "40799").endswith("oid=40799") and entry_url("vsx", "") == "" and entry_url("other", "1") == ""
