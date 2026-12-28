"""Real brightness measurements by NASA's TESS space telescope, from the public light curves of the MIT Quick-Look Pipeline.

TESS watched most of the sky for about 27 days at a time (a "sector"). The archive's search by position took more than 50 s,
so the file is addressed directly: VizieR gives the star's TESS number, the archive the sectors that contain the
position, and the file names follow from both.
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np

from .client import Client, OfflineMiss, Service
from .services import GAIA_VIZIER, parse_vizier_tsv

TIC = Service("tic", "TESS Input Catalog (VizieR IV/39)", GAIA_VIZIER.urls)
SECTORS = Service("tess_sectors", "TESS sectors (MAST)", ("https://mast.stsci.edu/tesscut/api/v0.1/sector",))
CURVES = Service("tess_qlp", "TESS light curves (MAST, QLP)", ("https://mast.stsci.edu/api/v0.1/Download/file",), absent=(404,))
RADIUS_ARCSEC = 10  # one TESS pixel is 21 arcsec wide
JD0 = 2457000.0
FAINTEST = 13.5  # the pipeline measured nothing fainter
TRIES = 4  # sectors asked for one star
STEP_DAYS = 10 / 1440  # shorter exposures are averaged to this


def _number(text: str) -> list[int]:
    rows = [r for r in parse_vizier_tsv(text) if r["TIC"] and r["Tmag"]]
    if not rows:
        raise ValueError("the list of TESS stars has nothing at this position")  # it holds every star this bright
    best = min(rows, key=lambda r: float(r["Tmag"] or 99))
    return [int(best["TIC"] or 0)] if float(best["Tmag"] or 99) <= FAINTEST else []


def _sectors(text: str) -> list[int]:
    return sorted({int(r["sector"]) for r in json.loads(text)["results"]})


def preferred(sectors: list[int]) -> list[int]:
    """Exposures of 10 minutes first (sectors 27 to 55), then the shorter ones, then those of 30 minutes, which smear short dips."""
    usable = [s for s in sectors if 0 < s < 1000]  # higher numbers are special runs that this pipeline does not name so
    return sorted(usable, key=lambda s: (0 if 27 <= s <= 55 else 1 if s > 55 else 2, -s))


def file_uri(tic: int, sector: int) -> str:
    n = f"{tic:016d}"
    folders = "/".join(n[i : i + 4] for i in range(0, 16, 4))
    return f"mast:HLSP/qlp/s{sector:04d}/{folders}/hlsp_qlp_tess_ffi_s{sector:04d}-{n}_tess_v01_llc.fits"


def read_curve(body: bytes) -> list[list[float]]:
    """[JD (TDB, at the solar system's centre), brightness, brightness with slow drifts removed], 1 = the median.

    Only measurements the pipeline did not flag. An empty list: there is no such file, or nothing usable in it.
    """
    if not body:
        return []
    from astropy.io import fits

    try:
        with fits.open(io.BytesIO(body), memmap=False) as f:
            table = f[1].data  # type: ignore[union-attr]
            flat = "KSPSAP_FLUX" if "KSPSAP_FLUX" in table.names else "DET_FLUX"  # renamed in the later sectors
            t, raw, det = (np.asarray(table[n], float) for n in ("TIME", "SAP_FLUX", flat))
            good = np.isfinite(t) & np.isfinite(raw) & np.isfinite(det) & (np.asarray(table["QUALITY"]) == 0)
    except (OSError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f"not a TESS light curve: {exc}") from exc
    t, raw, det = t[good], raw[good], det[good]
    if len(t) < 50 or np.median(raw) <= 0 or np.median(det) <= 0:
        return []
    slot = np.floor((t - t[0]) / STEP_DAYS).astype(int)
    _, where, count = np.unique(slot, return_inverse=True, return_counts=True)
    t, raw, det = (np.bincount(where, v) / count for v in (t, raw / np.median(raw), det / np.median(det)))
    return [[round(JD0 + a, 5), round(b, 6), round(c, 6)] for a, b, c in zip(t, raw, det, strict=True)]


def curves(client: Client, ra: float, dec: float) -> Any:
    """Yields (sector, rows of read_curve), best sector first. Nothing when TESS did not measure the star."""
    params = {"-source": "IV/39/tic82", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": str(RADIUS_ARCSEC), "-out": "TIC,Tmag", "-out.max": "50"}
    number = client.fetch(TIC, params, _number).payload
    if not number:
        return
    where = {"ra": f"{ra:.5f}", "dec": f"{dec:.5f}"}
    # "No such file" was once answered for a file that exists, so an empty answer is never remembered.
    missed, any_rows = None, False
    for sector in preferred(client.fetch(SECTORS, where, _sectors, keep_empty=False).payload)[:TRIES]:
        try:
            rows = client.fetch(CURVES, {"uri": file_uri(number[0], sector)}, read_curve, keep_empty=False).payload
        except OfflineMiss as exc:  # another sector may be stored
            missed = exc
            continue
        if rows:
            any_rows = True
            yield sector, np.array(rows, float)
    if missed is not None and not any_rows:
        raise missed
