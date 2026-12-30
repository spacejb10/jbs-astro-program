"""Makes src/jbvbs/catalogues/data/stars.npz from Gaia DR3 (address and terms: docs/CREDITS.md).

    python tools/pack_stars.py slice.fits ...

Each slice is an answer of the ESA archive to  select ra, dec, pmra, pmdec, phot_g_mean_mag from gaiadr3.gaia_source_lite where ...
Used in December 2026: G below 12.6 everywhere, below 13.1 more than 25 degrees from the plane of the Milky Way, below 13.5 more than 40.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jbvbs.catalogues import starmap as sm

MOST = 130  # stars in a cell of about one square degree: enough for figures, and the Milky Way does not take all the room
YEARS = 2025.0 - 2016.0  # the places are those of 2025


def main(*files: str) -> None:
    parts = []
    for f in files:
        d = fits.getdata(f)
        parts.append(np.column_stack([np.asarray(d[c], float) for c in ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag")]))
    ra, dec, pa, pd, g = np.concatenate(parts).T
    dec = np.clip(dec + np.nan_to_num(pd) * YEARS / 3.6e6, -89.99999, 89.99999)
    ra = (ra + np.nan_to_num(pa) * YEARS / 3.6e6 / np.cos(np.radians(dec))) % 360
    across, start, _ = sm.cells()
    band = np.floor(dec + 90).astype(int)
    pos = ra / 360 * across[band]
    column = np.minimum(pos.astype(int), across[band] - 1)
    cell = start[band] + column
    order = np.lexsort([g, cell])
    ranked = cell[order]
    rank = np.arange(len(order)) - np.searchsorted(ranked, ranked)
    order = order[rank < MOST]
    first = np.searchsorted(cell[order], np.arange(start[-1] + 1)).astype(np.uint32)
    share = lambda v: np.round(np.clip(v, 0, 1) * sm.STEP).astype(np.uint16)  # noqa: E731
    sm.FILE.parent.mkdir(exist_ok=True)
    np.savez(sm.FILE, first=first, ra=share(pos[order] - column[order]), dec=share(dec[order] + 90 - band[order]),
             mag=np.clip(np.round((g[order] - sm.MAG0) * sm.MAG_STEP), 0, 255).astype(np.uint8))  # fmt: skip
    n = np.diff(first.astype(int))
    print(f"{len(order):,} stars, {sm.FILE.stat().st_size / 1e6:.1f} MB; per cell: least {n.min()}, 1 % below {np.percentile(n, 1):.0f}, middle {np.median(n):.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
