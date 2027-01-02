"""Web addresses for looking a position up by hand. Builds text only: nothing is contacted from here."""

from __future__ import annotations

import math
from urllib.parse import quote


def links_for(ra_deg: float | None, dec_deg: float | None, jd: float | None = None) -> list[tuple[str, str, str]]:
    """(label, address, what to enter there) for each site; the last is mostly empty. Opening one sends the coordinates to that site from the user's own browser.

    The Exoplanet Archive and the Minor Planet Center have no address that takes a position, so their search
    pages are given with the text to enter.
    """
    if ra_deg is None or dec_deg is None or not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        return []
    if abs(dec_deg) > 90:
        return []
    ra, dec = f"{ra_deg % 360:.5f}", f"{dec_deg:+.5f}"
    here = quote(f"{ra} {dec}", safe="")
    when = f", JD {jd:.4f}" if jd is not None and math.isfinite(jd) else ""
    cds = "https://vizier.cds.unistra.fr/viz-bin/VizieR-4"
    return [
        (
            "SIMBAD: known objects within 20 arcsec",
            f"https://simbad.cds.unistra.fr/simbad/sim-coo?Coord={here}&CooFrame=ICRS&Radius=20&Radius.unit=arcsec",
            "",
        ),
        (
            "VizieR: Gaia DR3 stars within 20 arcsec",
            f"{cds}?-source=I/355/gaiadr3&-c={here}&-c.rs=20&-out.add=_r&-sort=_r",
            "",
        ),
        (
            "VSX: known variable stars within 60 arcsec",
            f"https://vsx.aavso.org/index.php?view=results.get&coords={here}&format=d&size=60&unit=3",
            "",
        ),
        ("Aladin Lite: sky survey image", f"https://aladin.cds.unistra.fr/AladinLite/?target={here}&fov=0.2", ""),
        (
            "MAST: TESS and other archive data",
            f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery={here}",
            "",
        ),
        (
            "NASA Exoplanet Archive: known planets",
            "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PS",
            f"{ra} {dec}",
        ),
        (
            "Minor Planet Center checker",
            "https://minorplanetcenter.net/cgi-bin/checkmp.cgi",
            f"{ra} {dec}{when}",
        ),
    ]


def entry_url(service: str, identifier: str) -> str:
    """The page of one catalogue entry; "" when there is none. `service` is the key used in services.py, or "toi"."""
    if not identifier:
        return ""
    name = quote(identifier, safe="")
    return {
        "gaia_dr3": f"https://vizier.cds.unistra.fr/viz-bin/VizieR-5?-source=I/355/gaiadr3&Source={name}",
        "vsx": f"https://vsx.aavso.org/index.php?view=detail.top&oid={name}",
        "simbad": f"https://simbad.cfa.harvard.edu/simbad/sim-id?Ident={name}",
        "exoplanets": f"https://exoplanetarchive.ipac.caltech.edu/overview/{name}",
        "toi": f"https://exofop.ipac.caltech.edu/tess/target.php?id={name}",
    }.get(service, "")
