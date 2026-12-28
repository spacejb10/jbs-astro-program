"""Rules for naming a star. No test uses the network.

The catalogue rows are short excerpts of real answers retrieved on 2026-12-26: Gaia DR3 (ESA/Gaia/DPAC), VSX (Watson et
al., AAVSO, through VizieR), SIMBAD (CDS) and the NASA Exoplanet Archive. "Measured" positions are those catalogue
positions, shifted by plain arithmetic where a test needs a distance.
"""

import json
import re
import sys
import types

import pytest

import jbvbs.catalogues as package
from jbvbs.catalogues import crossmatch, identity, services
from jbvbs.catalogues.client import Client, Reply, TransportError
from jbvbs.catalogues.crossmatch import crossmatch_candidates
from jbvbs.catalogues.identity import GAIA, HOSTS, SIMBAD, TESS, VSX, Area, Position, classify, compare
from jbvbs.catalogues.matching import separation_arcsec
from jbvbs.core.models import Candidate, Category, Exposure, Provenance, Sighting
from jbvbs.core.settings import Settings

DAY = "2026-12-26T20:36:00Z"
JD = 2461400.5  # 2026-12-26
ARCSEC = 1 / 3600


def gaia(source, ra, dec, pmra, pmdec, g, flag="NOT_AVAILABLE"):
    return {
        "Source": source,
        "RA_ICRS": ra,
        "DE_ICRS": dec,
        "pmRA": pmra,
        "pmDE": pmdec,
        "Gmag": g,
        "VarFlag": flag,
    }


def vsx(oid, name, v, ra, dec, kind, bright, faint=None, amplitude="", period=None):
    return {"OID": oid, "Name": name, "V": v, "RAJ2000": ra, "DEJ2000": dec, "Type": kind, "max": bright, "n_max": "V",
            "min": faint, "f_min": amplitude, "Period": period}  # fmt: skip


def simbad(main, kind, ra, dec, pmra, pmdec, ids, types_):
    return {"main_id": main, "otype_txt": kind, "ra": ra, "dec": dec, "pmra": pmra, "pmdec": pmdec, "sp_type": None,
            "ids": ids, "otypes": types_}  # fmt: skip


def table(text):
    head, *rows = [line.replace('"', "").split(",") for line in text.strip().splitlines()]
    return [dict(zip(head, r, strict=True)) for r in rows]


HD244988 = gaia(
    "3403843877951805568",
    83.67629422306781,
    22.176284359816457,
    0.657480495464726,
    -9.687389129839913,
    8.477966,
)
HD244988_FIELD = [
    HD244988,
    gaia("3403843877950018816", 83.67510999126513, 22.173904155370337, None, None, 20.81704),
    gaia(
        "3403843877951231744",
        83.67594877719593,
        22.1792365827357,
        -1.2672089013410068,
        1.3091214148172523,
        19.772985,
    ),
]
NSV2175 = vsx("40799", "NSV 2175", "1", "83.67625", "22.17631", None, "9.670")
S_HD244988 = simbad("HD 244988", "*", 83.6762910675, 22.1763274149, 0.657, -9.687,
                    "BD+22   947|HD 244988|Gaia DR3 3403843877951805568|TIC 437837236", "*|IR|NIR")  # fmt: skip
S_SPB = simbad("[SPB96]  900", "UV", 83.67649999999999, 22.17527777777778, None, None, "[SPB96]  900", "UV")

HD189733 = gaia(
    "1827242816201846144",
    300.1821218062407,
    22.709741105168273,
    -3.208339784864691,
    -250.32333085817578,
    7.428371,
    "VARIABLE",
)
HD189733_FIELD = [
    HD189733,
    gaia(
        "1827242816202126336",
        300.1826374162078,
        22.711972116905866,
        -4.99418640229647,
        -11.897592531714125,
        18.818985,
    ),
    gaia(
        "1827242816176111360",
        300.1790158599167,
        22.708365170697956,
        -12.193028920065139,
        -253.99335006117343,
        13.194603,
    ),
]
V452VUL = vsx(
    "137503", "V0452 Vul", "0", "300.18213", "22.71086", "EP+BY", "7.670", "0.030", "Y", "2.218573000000"
)
S_HD189733 = simbad("HD 189733", "BY*", 300.18213726402, 22.71085365096, -3.208, -250.323,
                    "Gaia DR3 1827242816201846144|HD 189733|TOI-4470|V* V452 Vul|HIP  98505", "*|**|BY*|MIR|NIR|PM*|Ro*|V*|X")  # fmt: skip
S_HD189733B = simbad("HD 189733B", "PM*", 300.17907460546, 22.70949403002, -12.193, -253.993,
                     "HD 189733B|Gaia DR3 1827242816176111360", "*|**|NIR|PM*")  # fmt: skip
S_PLANET = simbad(
    "HD 189733b", "Pl", 300.18213726402, 22.71085365096, -3.208, -250.323, "HD 189733b", "*|Pl|Pl?"
)

ALGOL = vsx("26202", "bet Per", "0", "47.04221", "40.95567", "EA/SD", "2.090", "3.300", "", "2.867343000000")
NSV1050 = vsx("39674", "NSV 1050", "2", "47.03558", "40.93364", None, "10.500")
KIC7199183 = vsx(
    "2199296", "KIC 7199183", "0", "291.42911", "42.78629", "EW", "15.623", "0.210", "Y", "0.324093200000"
)

HOST_ROWS = table("""
pl_name,hostname,hd_name,hip_name,tic_id,gaia_dr3_id,ra,dec,sy_pmra,sy_pmdec,sy_gaiamag,tran_flag,pl_controv_flag,disc_year,pl_orbper,pl_trandur,pl_trandep
"HD 189733 b","HD 189733","HD 189733","HIP 98505","TIC 256364928","Gaia DR3 1827242816201846144",300.1821223,22.7097759,-3.2944500,-250.2250000,7.4143200,1,0,2005,2.21857567000,1.8233621,2.40000000
"TOI-561 d","TOI-561",,,"TIC 377064495","Gaia DR3 3850421005290172416",148.1851516,6.2161030,-108.4320000,-61.5108000,10.0128000,1,1,2020,25.71268000000,4.7300000,0.11514547
""")  # fmt: skip
TOI_ROWS = table("""
toi,tid,tfopwg_disp,ra,dec,st_pmra,st_pmdec,st_tmag,pl_orbper,pl_trandurh,pl_trandep
"4470.01",256364928,"KP",300.1821220,22.7097760,-3.2940000,-250.2250000,6.8481000,2.2185748,1.8233621,25854.2144559
"1048.01",384549882,"FP",136.5277020,-54.9039220,-10.8630000,7.0630000,8.8020000,0.3041200,0.7480000,1330.0000000
"1051.01",259863352,"FA",40.3659390,-71.4627490,168.1700000,-56.0400000,7.1278000,21.7016690,8.2676424,211.6567325
"1056.01",421894914,"PC",339.2587030,-76.9176050,9.7160000,-20.1680000,9.6663000,5.3079507,3.2158594,391.3830934
""")  # fmt: skip

READERS = {
    GAIA: identity.gaia_entries, VSX: identity.vsx_entries, SIMBAD: identity.simbad_entries,
    HOSTS: identity.host_entries, TESS: identity.tess_entries,
}  # fmt: skip
RADII = {GAIA: 60.0, VSX: 600.0, SIMBAD: 60.0, HOSTS: 3600.0, TESS: 3600.0}
EMPTY = {GAIA: [], VSX: [], SIMBAD: [], HOSTS: [], TESS: []}


def compared(pos, **rows):
    return compare(pos, {k: Area(READERS[k](r, k, DAY), RADII[k]) for k, r in rows.items() if r is not None})


def named(category, pos, missing=(), known=(), candidates=(), false_alarms=(), **rows):
    """The identity record. A catalogue given as None did not answer."""
    c = compared(pos, **rows)
    lost = [
        {"key": k, "service": k, "why": "no answer"}
        for k in [*missing, *(k for k, r in rows.items() if r is None)]
    ]
    out = classify(category, c, lost, DAY, known, candidates, false_alarms)
    assert json.loads(json.dumps(out)) == out  # the store keeps it as JSON
    text = " ".join([out["headline"], *out["reasons"], *(d for m in out["matches"] for d in m["doubts"])])
    assert not re.search(r"\b(confirmed|discover\w*|new)\b", text, re.I), text
    return out


def variable(pos, **rows):
    return named(Category.VARIABLE_STAR, pos, **{GAIA: [], VSX: [], SIMBAD: [], **rows})


def transit(pos, known=(), candidates=(), false_alarms=(), **rows):
    return named(Category.TRANSIT, pos, (), known, candidates, false_alarms, **{**EMPTY, **rows})


def at_hd189733(**k):
    """Its Gaia place (epoch 2016) moved to the date of the observation: 11 years of -0.25 arcsec."""
    return Position(300.18211, 22.70898, JD, **{"scale": 1.5, **k})


def verdict(planet, value):
    return {"planet": planet, "verdict": value, "summary": "as compared elsewhere"}


# ---- variable stars
def test_the_users_star_is_only_a_suspected_variable():
    pos = Position(83.67636, 22.17628, JD, 1.5, 0.3, 20)
    out = variable(pos, gaia_dr3=HD244988_FIELD, vsx=[NSV2175], simbad=[S_SPB, S_HD244988])
    assert (
        out["class"] == "possible_match"
        and "only suspected" in out["headline"]
        and "NSV 2175" in out["headline"]
    )
    assert out["star"] == "HD 244988" and "NSV 2175" in out["names"] and out["gaia"] == "3403843877951805568"
    best = out["matches"][0]
    assert best["name"] == "NSV 2175" and best["reliable"] and best["separation"] < 0.6
    assert identity.NOT_PROOF in out["reasons"]


def test_known_variable_needs_a_reliable_entry():
    out = variable(
        at_hd189733(), gaia_dr3=HD189733_FIELD, vsx=[V452VUL], simbad=[S_HD189733, S_HD189733B, S_PLANET]
    )
    assert out["class"] == "known_variable" and out["star"] == "HD 189733"
    # Motion since 2000 is 6.7 arcsec: without it neither entry would fit.
    assert all(m["separation"] < 0.3 for m in out["matches"]) and all(
        m["name"] != "HD 189733b" for m in out["matches"]
    )
    alone = variable(at_hd189733(), gaia_dr3=HD189733_FIELD, simbad=[S_HD189733])
    assert alone["class"] == "known_variable"
    untrusted = variable(at_hd189733(error=8.0), gaia_dr3=HD189733_FIELD, vsx=[V452VUL], simbad=[S_HD189733])
    assert untrusted["class"] == "possible_match" and untrusted["star"] is None
    assert "itself uncertain" in untrusted["matches"][0]["doubts"][0]


def test_distance_between_two_and_three_pixels_is_only_possible():
    ra, dec = float(ALGOL["RAJ2000"]), float(ALGOL["DEJ2000"])
    near = Position(ra, dec + 1.9 * ARCSEC, JD, 1.0)
    far = Position(ra, dec + 2.9 * ARCSEC, JD, 1.0)
    gone = Position(ra, dec + 3.1 * ARCSEC, JD, 1.0)
    assert variable(near, gaia_dr3=None, vsx=[ALGOL])["class"] == "known_variable"
    assert variable(far, gaia_dr3=None, vsx=[ALGOL])["class"] == "possible_match"
    assert variable(gone, gaia_dr3=None, vsx=[ALGOL])["matches"] == []


def test_suspected_simbad_type_and_gaia_flag_alone():
    # A real row; only its type is changed, to the one SIMBAD uses for suspected variables
    doubtful = {**S_HD189733, "otype_txt": "V*?", "otypes": "*|V*?"}
    out = variable(at_hd189733(), gaia_dr3=HD189733_FIELD, simbad=[doubtful])
    assert out["class"] == "possible_match" and "suspected" in out["headline"]
    out = variable(at_hd189733(), gaia_dr3=HD189733_FIELD)
    assert out["class"] == "possible_match" and "Gaia" in out["headline"]


def test_vsx_constant_and_duplicate_entries_are_explained():
    pos = Position(47.03558, 40.93364, JD, 1.5)
    out = variable(pos, gaia_dr3=None, vsx=[NSV1050])
    assert out["class"] == "possible_match" and "constant" in out["headline"]
    # The same row with only its flag changed
    out = variable(pos, gaia_dr3=None, vsx=[{**NSV1050, "V": "3"}])
    assert out["class"] == "possible_match" and "duplicate" in out["headline"] and out["star"] is None


def test_nothing_listed_and_no_answer_are_different():
    pos = Position(83.67636, 22.17628, JD, 1.5)
    out = variable(pos, gaia_dr3=[HD244988], simbad=[S_HD244988])
    assert (
        out["class"] == "potential_variable"
        and out["star"] == "HD 244988"
        and identity.SEEN_BEFORE in out["reasons"]
    )
    for lost in (VSX, SIMBAD):
        out = variable(pos, **{GAIA: [HD244988], lost: None})
        assert (
            out["class"] == "incomplete" and lost in out["headline"] and out["missing"][0]["service"] == lost
        )
    # Gaia's own flag must not hide that VSX said nothing.
    out = variable(at_hd189733(), gaia_dr3=[HD189733], vsx=None)
    assert out["class"] == "incomplete"


def test_unreliable_or_empty_places_stay_unidentified():
    pos = Position(83.67636, 22.17628, JD, 1.5, 12.0, 9)
    assert variable(Position(83.69, 22.19, JD, 1.5, 12.0, 9))["class"] == "unidentified"
    assert (
        variable(Position(83.69, 22.19, JD, 1.5), gaia_dr3=[HD244988])["class"] == "unidentified"
    )  # no star there
    assert not pos.trusted and pos.possible == 20.0
    out = identity.without_position("No plate solution.", DAY)
    assert (
        out["class"] == "unidentified"
        and "No plate solution." in out["reasons"]
        and set(out) == set(variable(pos))
    )


def test_doubts_about_the_star():
    """Two faint Gaia stars 3.6 arcsec apart beside HD 189733, measured with 3 arcsec pixels."""
    faint = gaia("1827242816182176512", 300.18318127620523, 22.711090387243765, None, None, 19.175415)
    pos = Position(300.1826374162078, 22.711972116905866, JD, 3.0)
    c = compared(pos, gaia_dr3=[*HD189733_FIELD, faint], vsx=[V452VUL])
    assert c.star is not None and c.star.identifier == "1827242816202126336"
    assert any("which of them was measured" in d for d in c.star.doubts)
    # Moved to the date, the bright variable is 11 arcsec away; its old place alone would have been 4 arcsec away.
    assert c.near.get(VSX) is None
    c = compared(Position(pos.ra, pos.dec, JD, 5.0), gaia_dr3=[*HD189733_FIELD[1:], faint], vsx=[V452VUL])
    assert any("brightness does not fit" in d for d in c.near[VSX][0].doubts)


def test_doubts_about_the_entry():
    ra, dec = float(KIC7199183["RAJ2000"]), float(KIC7199183["DEJ2000"])
    (e,) = compared(Position(ra, dec, JD, 1.5), vsx=[KIC7199183]).near[VSX]
    assert e.reliable and e.eclipsing == "yes"
    e.separation = 5.0
    identity._chance(e, 200, 600.0, "entry")  # 1 - exp(-200 (5 / 600)^2) = 1.4 %
    assert e.chance == pytest.approx(0.0138, abs=1e-4) and "crowded" in e.doubts[0]
    # Halfway between two SIMBAD objects 3.8 arcsec apart, and no Gaia star to decide
    middle = Position((83.6762910675 + 83.6765) / 2, (22.1763274149 + 22.1752777778) / 2, JD, 1.5)
    assert any("also fits" in d for d in compared(middle, simbad=[S_SPB, S_HD244988]).near[SIMBAD][0].doubts)


def test_entry_of_a_neighbouring_star():
    """SIMBAD ties HD 189733 B to its own Gaia star, 11 arcsec from A."""
    c = compared(at_hd189733(scale=5.0), gaia_dr3=HD189733_FIELD, simbad=[S_HD189733B])
    (e,) = c.near[SIMBAD]
    assert c.star is not None and c.star.identifier == "1827242816201846144"
    assert any("another star, Gaia DR3 1827242816176111360" in d for d in e.doubts)


def test_vsx_types():
    assert identity.vsx_type("EA/SD") == ("eclipsing binary of Algol type, semi-detached", "yes")
    assert identity.vsx_type("EW:")[1] == "perhaps" and identity.vsx_type("EP+BY")[1] == ""
    assert identity.vsx_type("DSCT|GDOR|SXPHE")[0].count(" or ") == 2 and identity.vsx_type("") == ("", "")


# ---- transits
def test_transit_of_a_known_planet():
    place = {GAIA: HD189733_FIELD, HOSTS: HOST_ROWS, TESS: TOI_ROWS, VSX: [V452VUL], SIMBAD: [S_HD189733]}
    fits = transit(at_hd189733(), known=[verdict("HD 189733 b", "consistent")], **place)
    assert (
        fits["class"] == "known_transit" and "HD 189733 b" in fits["headline"] and len(fits["transits"]) == 1
    )
    assert "eclipsing" not in fits["headline"]  # EP+BY is a planet and spots, not a binary
    for other in (
        "inconsistent",
        "insufficient_coverage",
        "uncertain_ephemeris",
        "not_predicted",
        "no_ephemeris",
        "not_transiting",
    ):
        assert transit(at_hd189733(), known=[verdict("HD 189733 b", other)], **place)["class"] == "known_host"
    assert transit(at_hd189733(), **place)["class"] == "known_host"
    host = next(m for m in fits["matches"] if m["kind"] == "planet host")
    assert host["separation"] < 0.3 and host["reliable"] and "2015.5" in " ".join(fits["reasons"])
    assert "exoplanets" in fits["answered"]


def test_disputed_planet_is_a_warning():
    r = HOST_ROWS[1]
    out = transit(Position(float(r["ra"]), float(r["dec"]), None, 1.5), gaia_dr3=None, exoplanets=[r])
    assert out["class"] == "known_host" and any("TOI-561 d as controversial" in t for t in out["reasons"])


@pytest.mark.parametrize(
    ("row", "kind", "word"),
    [
        (0, "known_host", "known planets"),
        (1, "possible_match", "false alarm"),
        (2, "possible_match", "false alarm"),
        (3, "possible_match", "not proven"),
    ],
)
def test_tess_dispositions(row, kind, word):
    r = TOI_ROWS[row]
    out = transit(Position(float(r["ra"]), float(r["dec"]), None, 1.5), gaia_dr3=None, toi=[r])
    assert out["class"] == kind and word in out["headline"]


def test_eclipsing_binary_comes_first():
    out = transit(Position(47.04221, 40.95567, JD, 1.5), gaia_dr3=None, vsx=[ALGOL])
    assert (
        out["class"] == "known_variable"
        and "known eclipsing binary" in out["headline"]
        and "without any planet" in out["reasons"][0]
    )


def test_potential_transit_needs_every_list():
    pos = Position(83.67636, 22.17628, JD, 1.5)
    assert transit(pos, gaia_dr3=[HD244988])["class"] == "potential_transit"
    for lost in (HOSTS, TESS, VSX, SIMBAD):
        out = transit(pos, **{GAIA: [HD244988], lost: None})
        assert out["class"] == "incomplete" and lost in out["headline"]


def test_labels():
    assert set(identity.CLASSES) == set(identity.LABELS)
    assert identity.LABELS["known_host"] == "KNOWN EXOPLANET HOST — UNCONFIRMED EVENT"


# ---- position
def test_spread_of_plate_solutions():
    ra, dec, spread = crossmatch._spread([(0.0, 10.0), (0.0, 10.0 + 2 * ARCSEC)])
    assert (ra, dec) == (0.0, pytest.approx(10 + ARCSEC)) and spread == pytest.approx(
        2**0.5
    )  # 1 x sqrt(2 / 1)
    ra, _, spread = crossmatch._spread([(359.99999, 0.0), (0.00001, 0.0), (0.0, 0.0)])
    assert min(ra, 360 - ra) < 1e-9 and spread < 0.1
    # One wrong solution among ten does not count
    _, _, spread = crossmatch._spread([(50.0, 10.0)] * 9 + [(50.0, 11.0)])
    assert spread == 0.0


def wcs_header(ra, dec, scale=1.5):
    return {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": 51.0, "CRPIX2": 51.0,
            "CD1_1": -scale / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": scale / 3600}  # fmt: skip


def saved(store, category=Category.VARIABLE_STAR, centres=(), ra=83.67636, dec=22.17628, extra=None):
    """A candidate whose star sits on the central pixel of exposures with these plate solutions."""
    ds = store.create_dataset(f"d{len(centres)}")
    for n, (a, d) in enumerate(centres):
        e = Exposure(
            f"{n}.fits",
            content_id=str(n),
            width=101,
            height=101,
            has_wcs=True,
            header=wcs_header(a, d),
            jd_utc_mid=JD + n / 1000,
        )
        store.add_exposures(ds, [e])
    ids = [e.id for e in store.exposures(ds)]
    run = store.start_run(ds, category, "1", {})
    sightings = [Sighting(i, 50.0, 50.0, JD + n / 1000) for n, i in enumerate(ids)] or [
        Sighting(1, jd_utc_mid=JD)
    ]
    c = Candidate(
        category, "t", "m", "medium", ["r"], sightings, "k", ra_deg=ra, dec_deg=dec, extra=extra or {}
    )
    return store.save_candidates(ds, run, category, [c])[0]


def test_position_from_the_solutions_of_each_exposure(store):
    ra, dec = 83.67636, 22.17628
    cid = saved(store, centres=[(ra, dec), (ra, dec + 0.4 * ARCSEC), (ra, dec - 0.4 * ARCSEC)])
    t = crossmatch.locate(store, store.candidate(cid))
    assert t.n_solutions == 3 and t.scale == pytest.approx(1.5, rel=1e-3) and 0.3 < t.error < 0.6
    assert separation_arcsec(t.ra, t.dec, ra, dec) < 0.01


def test_a_large_spread_is_unreliable(store):
    ra, dec = 83.67636, 22.17628
    cid = saved(store, centres=[(ra, dec), (ra, dec + 9 * ARCSEC), (ra, dec - 9 * ARCSEC)])
    t = crossmatch.locate(store, store.candidate(cid))
    assert t.error > 5 and "too much" in t.note
    one = crossmatch.locate(store, store.candidate(saved(store, centres=[(ra, dec)])))
    assert one.n_solutions == 1 and one.error is None and "could not be checked" in one.note


# ---- the whole way, with stubbed services
def tap(rows):
    return json.dumps({"metadata": [{"name": k} for k in rows[0]], "data": [list(r.values()) for r in rows]})


def tsv(rows):
    names = list(rows[0])
    lines = [
        "#Table\tB_vsx_vsx:",
        "\t".join(names),
        "\t".join("deg" for _ in names),
        "\t".join("---" for _ in names),
    ]
    return "\n".join(lines + ["\t".join(str(r[k] or "") for k in names) for r in rows]) + "\n"


def listing(rows):
    head = ",".join(rows[0])
    body = [",".join(r.values()) for r in rows]
    return "\n".join(
        [head, *body, *[body[-1]] * services.MIN_LIST]
    )  # real rows, repeated: readers refuse short lists


GAIA_OLD = {new: old for old, new in services._GAIA_COLUMNS.items()}


def esa(rows):
    full = [{**{k: None for k in GAIA_OLD}, **r} for r in rows]
    return tap([{GAIA_OLD[k]: (int(v) if k == "Source" else v) for k, v in r.items()} for r in full])


def online(store, answers, allowed=True):
    """`answers`: a word in the address or the question -> text. Anything else is a service that does not answer."""
    asked = []

    def transport(url, params):
        asked.append((url, params))
        where = url + " " + " ".join(params.values())
        text = next((t for word, t in answers.items() if word in where), None)
        if text is None:
            raise TransportError("no answer in time")
        return Reply(200, text)

    c = Client(
        store, Settings(online_enabled=allowed), transport=transport, sleep=lambda s: None, clock=lambda: 0.0
    )
    return c, asked


def check(store, cid, client):
    return crossmatch_candidates(store, [cid], client.settings, lambda f, m="": None, client)


def test_users_star_end_to_end_then_offline(store):
    ra, dec = 83.67636, 22.17628
    cid = saved(store, centres=[(ra, dec)] * 3)
    c, asked = online(
        store, {"gea.esac": esa(HD244988_FIELD), "sim-tap": tap([S_SPB, S_HD244988]), "B/vsx": tsv([NSV2175])}
    )
    r = check(store, cid, c)
    assert (r["checked"], r["matched"], r["skipped"], r["errors"]) == (1, 1, 0, []) and len(asked) == 3
    first = store.candidate(cid)
    found = first.extra["identity"]
    assert (
        found["class"] == "possible_match"
        and found["star"] == "HD 244988"
        and found["position"]["n_solutions"] == 3
    )
    assert (
        found["answered"] == ["gaia_dr3", "vsx", "simbad"]
        and first.quality == "medium"
        and first.quality_reasons == ["r"]
    )
    assert any("NSV 2175" in e.text for e in first.evidence if e.provenance == Provenance.CATALOGUE)
    # Measured again 0.7 arcsec away with lookups off: the stored answers still serve, and nothing is sent.
    first.dec_deg += 0.7 * ARCSEC
    first.sightings = first.sightings[:1]
    store.update_candidate_body(first, "test")
    off, asked = online(store, {}, allowed=False)
    check(store, cid, off)
    again = store.candidate(cid).extra["identity"]
    assert (
        asked == [] and again["class"] == "possible_match" and 0.5 < again["matches"][0]["separation"] < 1.3
    )


def test_a_silent_catalogue_makes_it_incomplete(store):
    cid = saved(store)
    c, _ = online(store, {"gea.esac": esa(HD244988_FIELD), "sim-tap": tap([S_HD244988])})
    r = check(store, cid, c)
    found = store.candidate(cid).extra["identity"]
    assert (
        found["class"] == "incomplete"
        and "VSX" in found["headline"]
        and "VSX" in found["missing"][0]["service"]
        and r["errors"]
    )


def test_other_findings_get_evidence_but_no_identity(store):
    cid = saved(store, Category.TRANSIENT)
    c, _ = online(store, {"gea.esac": esa(HD244988_FIELD), "B/vsx": tsv([NSV2175]), "EQJ2000": "[]"})
    r = check(store, cid, c)
    found = store.candidate(cid)
    texts = " ".join(e.text for e in found.evidence)
    assert "identity" not in found.extra and r["checked"] == 1 and "SkyBoT" in texts and "NSV 2175" in texts


def test_without_coordinates(store):
    cid = saved(store, ra=None, dec=None)
    c, asked = online(store, {})
    assert check(store, cid, c)["skipped"] == 1 and asked == []
    assert store.candidate(cid).extra["identity"]["class"] == "unidentified"


@pytest.fixture
def ephemeris(monkeypatch):
    """Stands in for the module that compares times; returns what it was given and one verdict."""
    seen = {"verdict": "consistent"}

    def compare_with(name):
        def run(rows, observed, jd_utc):
            seen[name] = (list(rows), observed, list(jd_utc))
            return [
                {**verdict(str(r.get("pl_name") or r.get("toi")), seen["verdict"]), "source": "archive"}
                for r in rows[:1]
            ]

        return run

    fake = types.ModuleType("jbvbs.catalogues.ephemeris")
    fake.compare_host, fake.compare_toi = compare_with("host"), compare_with("toi")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jbvbs.catalogues.ephemeris", fake)
    monkeypatch.setattr(package, "ephemeris", fake, raising=False)
    return seen


HD189733_ANSWERS = {
    "gea.esac": esa(HD189733_FIELD), "sim-tap": tap([S_HD189733]), "B/vsx": tsv([V452VUL]), "from pscomppars": listing(HOST_ROWS),
    "from toi": listing(TOI_ROWS), "hostname='HD 189733'": json.dumps([{"pl_name": "HD 189733 b", "pl_tranmid": 2453955.5255511}]),
}  # fmt: skip


def test_transit_end_to_end(store, ephemeris):
    cid = saved(store, Category.TRANSIT, ra=300.18211, dec=22.70898, extra={"transit": {"mid_bjd_tdb": JD}})
    c, asked = online(store, HD189733_ANSWERS)
    check(store, cid, c)
    found = store.candidate(cid).extra["identity"]
    assert found["class"] == "known_transit" and found["transits"][0]["source"].startswith(
        "archive, looked up 20"
    )
    assert (
        ephemeris["host"][1] == {"mid_bjd_tdb": JD}
        and ephemeris["host"][2] == [JD]
        and "toi" not in ephemeris
    )
    sent = [p["query"] for u, p in asked if "caltech" in u]
    assert len(sent) == 3 and not any(
        "300.1" in q or "22.7" in q for q in sent
    )  # the archive never learns the place


def test_known_host_when_the_times_cannot_be_had(store, ephemeris):
    cid = saved(store, Category.TRANSIT, ra=300.18211, dec=22.70898, extra={"transit": {"mid_bjd_tdb": JD}})
    c, _ = online(store, {k: v for k, v in HD189733_ANSWERS.items() if "hostname" not in k})
    ephemeris["verdict"] = "inconsistent"
    check(store, cid, c)
    found = store.candidate(cid).extra["identity"]
    assert (
        found["class"] == "known_host" and "published transits of HD 189733" in found["missing"][0]["service"]
    )


def test_the_long_lists_are_read_once(store, ephemeris):
    c, asked = online(store, {"gea.esac": esa(HD244988_FIELD)})
    book = crossmatch.Book(c)
    for _ in range(3):
        with pytest.raises(services.CatalogueError):
            book.area(HOSTS, 10.0, 10.0, 5.0)
    assert len(asked) == 2  # one question, tried twice
