"""Plate solving with ASTAP. The text samples are real output of ASTAP CLI 2026.12.12, without paths and site.

The complete way is only tested on real exposures. Set JBVBS_TEST_ASTAP to the program and JBVBS_TEST_SUBS to a folder
with solved FITS exposures; the test is skipped otherwise. The exposures are copied and only the copies are opened.
"""

import hashlib
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_imaging import empty_products

from jbvbs.core import paths
from jbvbs.core.errors import Cancelled, JbvbsError
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging.products import ProductStore, celestial_wcs, sky_reference
from jbvbs.imaging.registration import apply_transform
from jbvbs.imaging.types import FrameGroup
from jbvbs.ingest import platesolve as ps

SOLVED = """PLTSOLVD=T
CRPIX1= 1.9205000000000000E+003
CRPIX2= 1.0805000000000000E+003
CRVAL1= 8.3628522902147537E+001
CRVAL2= 2.2025058910351031E+001
CDELT1= 1.6607587018682110E-004
CDELT2= 1.6609722721847698E-004
CROTA1= 1.5695052911613439E+002
CROTA2= 1.5704089812836912E+002
CD1_1=-1.5281755873663953E-004
CD1_2=-6.5022983629510445E-005
CD2_1= 6.4790204195318201E-005
CD2_2=-1.5293959045974766E-004
"""
WCS_TEXT = (
    "CTYPE1  = 'RA---TAN'           / first parameter RA,    projection TANgential   "
    "A_ORDER =                    2 / Polynomial order, axis 1                       "
    "A_0_2   =  -2.506657700335E-07 / no comment                                     "
    "IMAGEW  =                 3840 / Image width,  in pixels.                       "
    "IMAGEH  =                 2160 / Image height, in pixels.                       "
    "PLTSOLVD=                    T / Astrometric solved by ASTAP_CLI v2026.12.12.   "
)
NO_DATABASE = "\nPLTSOLVD=F\nERROR=No star database found.\n"
NOT_A_FITS = "\nPLTSOLVD=F\nERROR=Error reading image file.\n"
NOT_FOUND = "\nPLTSOLVD=F\n"


def solution():
    out = ps.solution_from(ps.parse_ini(SOLVED), WCS_TEXT, 3840, 2160)
    assert out is not None
    return out


def exposure(n=1, **kw):
    base = {
        "path": f"C:/x/{n}.fit",
        "id": n,
        "content_id": f"c{n}",
        "width": 3840,
        "height": 2160,
        "image_type": "light",
    }
    return Exposure(**{**base, **kw})


def header(**changes):
    return {**solution()["cards"], **changes}


# ---- reading ASTAP's answer ------------------------------------------------------------------------------
def test_only_the_linear_terms_are_kept():
    s = solution()
    assert s["source"] == "ASTAP 2026.12.12" and s["error_arcsec"] == pytest.approx(2.99, abs=0.01)
    assert not [k for k in s["cards"] if k.startswith(("A_", "B_", "AP_", "BP_"))]
    assert s["cards"]["CTYPE1"] == "RA---TAN" and s["cards"]["CD1_1"] == -1.5281755873663953e-4
    wcs = celestial_wcs(exposure(solution=s))
    assert wcs is not None and wcs.sip is None
    assert [float(v) for v in wcs.all_pix2world(1919.5, 1079.5, 0)] == pytest.approx([83.6285229, 22.0250589])


def test_an_answer_for_another_image_is_refused():
    ini = ps.parse_ini(SOLVED)
    assert ps.solution_from(ini, "", 6248, 4176) is None
    assert ps.solution_from(ini, WCS_TEXT.replace("3840", "1920"), 3840, 2160) is None
    assert ps.solution_from({**ini, "CD1_1": "nan"}, WCS_TEXT, 3840, 2160) is None
    assert ps.solution_from({k: v for k, v in ini.items() if k != "CRVAL1"}, WCS_TEXT, 3840, 2160) is None
    without = ps.solution_from(ini, "", 3840, 2160)
    assert without is not None and without["source"] == "ASTAP (version unknown)"


def test_failures_are_explained():
    def why(code, text):
        return ps.explain(code, ps.parse_ini(text).get("ERROR", ""))

    # the command-line program answers 1 in all three cases
    with pytest.raises(JbvbsError, match="D05"):
        why(1, NO_DATABASE)
    assert "could not read" in why(1, NOT_A_FITS) and "star pattern" in why(1, NOT_FOUND)
    with pytest.raises(JbvbsError, match="hnsky.org"):
        why(32, "")
    assert "too few stars" in why(2, "") and "120 seconds" in why(None, "")


# ---- which solution counts ---------------------------------------------------------------------------------
def test_header_goes_before_our_own_solution():
    ours = solution()
    e = exposure(has_wcs=True, header=header(CRVAL1=10.0), solution=ours)
    found = ps.plate_solution(e)
    assert found is not None and found[1] == "header" and float(found[0].wcs.crval[0]) == 10.0
    broken = replace(e, header=header(CD1_1=0.0, CD1_2=0.0))
    found = ps.plate_solution(broken)
    assert found is not None and found[1] == "ASTAP 2026.12.12"
    assert ps.plate_solution(replace(broken, solution=None)) is None
    assert ps.plate_solution(exposure(solution={"cards": None})) is None


def test_sky_reference_borrows_through_the_alignment(tmp_path):
    shift = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, -20.0], [0.0, 0.0, 1.0]])  # frame -> reference
    frames = {
        1: empty_products(1, transform=np.eye(3), reg_rms_px=0.0),
        2: empty_products(2, transform=shift, reg_rms_px=0.3),
        3: empty_products(3, transform=shift, reg_rms_px=0.1),
        4: empty_products(4, transform=None),
    }

    def group(*solved):
        members = [
            exposure(i, has_wcs=i in solved, header=header() if i in solved else {}) for i in (1, 2, 3, 4)
        ]
        return FrameGroup("G", "G", members, None, None, reference_id=1)

    def source(g):
        found = sky_reference(g, frames)
        return None if found is None else (found[0].id, found[2])

    assert source(group(1, 2, 3)) == (1, "header")
    assert source(group(2, 3)) == (3, "header")  # the better aligned one
    assert source(group(4)) is None and source(group()) is None  # an exposure that was not aligned is no help
    borrowed = sky_reference(group(2), frames)
    assert borrowed is not None and apply_transform(borrowed[3], 100.0, 100.0) == (70.0, 120.0)
    solved_here = group()
    solved_here.exposures[2].solution = solution()
    assert source(solved_here) == (3, "ASTAP 2026.12.12")
    # Stored star positions must be made again when their source changes, and only then.
    key = ProductStore(Settings(), tmp_path / "cache", None)._borrowed_sky
    assert key(group(1), frames) == [] == key(group(), frames)
    assert key(group(2), frames) != key(group(3), frames) != key(solved_here, frames)


# ---- the program -------------------------------------------------------------------------------------------
def test_find_astap(tmp_path, monkeypatch):
    for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "nothing"))
    monkeypatch.setattr(ps, "_install_folders", lambda: [tmp_path / "usual"])
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(tmp_path / "on path")]))
    monkeypatch.chdir(tmp_path)
    name = ps.PROGRAMS[-1]
    (tmp_path / name).touch()  # in the current folder: must not be picked up
    assert ps.find_astap(Settings()) is None
    for folder in ("on path", "usual", "chosen"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).touch()
        chosen = str(tmp_path / folder / name) if folder == "chosen" else ""
        assert ps.find_astap(Settings(astap_path=chosen)) == (tmp_path / folder / name).resolve()
    assert (
        ps.find_astap(Settings(astap_path=f'"{tmp_path / "chosen"}"'))
        == (tmp_path / "chosen" / name).resolve()
    )
    (tmp_path / "other.exe").touch()
    assert (
        ps.find_astap(Settings(astap_path=str(tmp_path / "other.exe")))
        == (tmp_path / "usual" / name).resolve()
    )
    exe = tmp_path / "chosen" / name
    assert ps.find_database(exe) is None
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "d05_0101.1476").touch()
    assert ps.find_database(exe) == tmp_path / "db"


def test_command():
    e = exposure(bayer_pattern="RGGB")
    near, wide = ps.attempts((83.6, 22.0))
    args = ps.command(Path("astap_cli.exe"), e, Path("out"), Path("db"), near)
    assert "-update" not in args and args[args.index("-sip") + 1] == "n" and args[args.index("-z") + 1] == "2"
    assert float(args[args.index("-ra") + 1]) == pytest.approx(83.6 / 15, abs=1e-5)  # hours
    assert float(args[args.index("-spd") + 1]) == pytest.approx(112.0)  # from the south pole
    assert "-fov" not in args and "-fov" in ps.command(Path("a"), e, Path("out"), None, wide)
    (blind,) = ps.attempts(None)
    assert blind.radius == 180 and "-ra" not in ps.command(Path("a"), e, Path("out"), None, blind)


def test_a_program_that_hangs_is_stopped(tmp_path):
    wait = [sys.executable, "-c", "import time; time.sleep(60)"]
    started = time.monotonic()
    assert ps.run_quietly(wait, tmp_path, lambda: False, 0.5) is None
    with pytest.raises(Cancelled):
        ps.run_quietly(wait, tmp_path, lambda: True, 30)
    assert time.monotonic() - started < 15
    assert ps.run_quietly([sys.executable, "-c", "raise SystemExit(3)"], tmp_path, lambda: False, 30) == 3


# ---- a whole dataset ---------------------------------------------------------------------------------------
def quiet(f, m):
    pass


@pytest.fixture
def dataset(store):
    made = store.create_dataset("d")
    return made if isinstance(made, int) else made.id


def test_dataset_without_astap(store, dataset, monkeypatch):
    store.add_exposures(dataset, [exposure(1, has_wcs=True, header=header())])
    monkeypatch.setattr(ps, "find_astap", lambda s: None)
    done = {"solved": 0, "already": 1, "failed": [], "messages": []}
    assert (
        ps.solve_dataset(store, dataset, Settings(), quiet, lambda: False) == done
    )  # nothing to do, so no complaint
    store.add_exposures(dataset, [exposure(2)])
    with pytest.raises(JbvbsError, match="D05 star database"):
        ps.solve_dataset(store, dataset, Settings(), quiet, lambda: False)


def test_dataset_bookkeeping(store, dataset, monkeypatch):
    """What is asked for and stored. ASTAP itself is replaced by its recorded answer."""
    asked = []

    def answer(e, exe, database, tries, cancelled):
        asked.append((e.name, tries[0].position, len(tries)))
        return (
            ({**solution(), "when": "2026-12-26T00:00:00+00:00"}, "")
            if e.name == "3.fit"
            else (None, "no match")
        )

    monkeypatch.setattr(ps, "find_astap", lambda s: Path("astap_cli.exe"))
    monkeypatch.setattr(ps, "solve_exposure", answer)
    placed = {"ra_deg": 80.0, "dec_deg": 20.0}
    store.add_exposures(
        dataset,
        [
            exposure(1), exposure(2, **placed), exposure(3, **placed), exposure(4),
            exposure(5, camera="B"), exposure(6, camera="B"), exposure(7, camera="B"),
            exposure(8, image_type="dark"), exposure(9, has_wcs=True, header=header()),
        ],
    )  # fmt: skip
    out = ps.solve_dataset(store, dataset, Settings(), quiet, lambda: False)
    assert (out["solved"], out["already"], len(out["failed"])) == (1, 1, 6)
    where = {name: position for name, position, _ in asked}
    assert where["1.fit"] is None and where["2.fit"] == (80.0, 20.0)
    assert where["4.fit"] == pytest.approx((83.6285229, 22.0250589))  # where its neighbour was found
    assert {name: n for name, _, n in asked} == {
        "1.fit": 1,
        "2.fit": 2,
        "3.fit": 1,
        "4.fit": 1,
        "5.fit": 1,
        "6.fit": 1,
    }
    assert "7.fit" not in where and out["failed"][-1][1].startswith(
        "Not tried"
    )  # the whole sky twice is enough
    stored = next(e for e in store.exposures(dataset) if e.name == "3.fit")
    assert (
        stored.solution["when"]
        and celestial_wcs(stored) is not None
        and stored.header == {}
        and not stored.has_wcs
    )
    with pytest.raises(Cancelled):
        ps.solve_dataset(store, dataset, Settings(), quiet, lambda: True)


def test_a_missing_file_is_reported(tmp_path):
    e = exposure(path=str(tmp_path / "gone.fit"))
    assert "could not be found" in ps.solve_exposure(e, Path("a"), None, ps.attempts(None), lambda: False)[1]


def test_a_changed_original_stops_everything(tmp_path, monkeypatch):
    original = tmp_path / "a.fit"
    original.write_bytes(b"1234")
    monkeypatch.setattr(ps, "run_quietly", lambda *a: original.write_bytes(b"12345") and 0)
    with pytest.raises(JbvbsError, match="changed on disk"):
        ps.solve_exposure(exposure(path=str(original)), Path("a"), None, ps.attempts(None), lambda: False)
    assert not list(paths.cache_dir().iterdir())


REAL = [os.environ.get(k, "") for k in ("JBVBS_TEST_ASTAP", "JBVBS_TEST_SUBS")]


@pytest.mark.skipif(
    not all(REAL) or not Path(REAL[0]).is_file(), reason="needs ASTAP and real solved exposures"
)
def test_real_exposures_agree_with_their_own_solution(store, dataset, tmp_path):
    from astropy.coordinates import SkyCoord
    from astropy.io import fits

    from jbvbs.ingest.reader import read_exposure

    subs = sorted(Path(REAL[1]).glob("*.fit"))
    subs = [subs[i] for i in sorted({0, len(subs) // 2, len(subs) - 1})]
    before = [(p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest()) for p in subs]
    theirs = {}
    for i, p in enumerate(subs):
        copy = tmp_path / f"{i}.fit"
        shutil.copyfile(p, copy)
        theirs[copy.name] = celestial_wcs(read_exposure(str(p)))
        with fits.open(copy, mode="update", do_not_scale_image_data=True) as h:  # the copy loses its solution
            cards: Any = h[0]
            for key in [k for k in cards.header if ps.WCS_KEY.match(k) or k in ("IMAGEW", "IMAGEH")]:
                del cards.header[key]
        store.add_exposures(dataset, [read_exposure(str(copy))])
    out = ps.solve_dataset(store, dataset, Settings(astap_path=REAL[0]), quiet, lambda: False)
    assert out["solved"] == len(subs) and out["already"] == 0 and out["failed"] == []
    for e in store.exposures(dataset):
        assert not e.has_wcs
        ours, wanted = celestial_wcs(e), theirs[e.name]
        assert ours is not None and wanted is not None
        x, y = np.meshgrid(np.linspace(0, e.width - 1, 9), np.linspace(0, e.height - 1, 7))
        a, b = (SkyCoord(*w.all_pix2world(x, y, 0), unit="deg") for w in (ours, wanted))
        assert np.asarray(a.separation(b).arcsec, float).max() < 1.5 * e.solution["error_arcsec"]
    assert [(p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest()) for p in subs] == before
    assert not list(paths.cache_dir().iterdir())
