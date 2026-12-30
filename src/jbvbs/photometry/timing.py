"""Airmass and barycentric times, entirely offline.

astropy may otherwise try to download Earth-orientation tables. That is switched off here, before
astropy.time is imported. The tables bundled with astropy are used; beyond their range the error is a
fraction of a second of Earth rotation, which is negligible for airmass and below 1 ms for BJD.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from astropy.utils import iers

iers.conf.auto_download = False

import astropy.units as u  # noqa: E402
from astropy.coordinates import AltAz, EarthLocation, SkyCoord  # noqa: E402
from astropy.time import Time  # noqa: E402

from ..core.models import Exposure  # noqa: E402
from ..core.settings import Settings  # noqa: E402

GEOCENTRE_ERROR_S = 0.0213  # Earth's equatorial radius / speed of light = 6378.137 km / 299792.458 km/s
AU_LIGHT_TIME_S = 499.004784


@dataclass(slots=True, frozen=True)
class Site:
    lat_deg: float
    lon_deg: float  # east positive
    elev_m: float | None
    source: str  # "FITS header" | "application settings"


def _valid_site(lat: float | None, lon: float | None) -> bool:
    """0,0 is what software writes when it has no site, so it is treated as missing."""
    if lat is None or lon is None or not (np.isfinite(lat) and np.isfinite(lon)):
        return False
    return abs(lat) <= 90 and abs(lon) <= 360 and not (lat == 0 and lon == 0)


def resolve_site(exposures: list[Exposure], settings: Settings | None) -> Site | None:
    """The first valid site found in the headers, else the one typed into the settings, else None."""
    for e in exposures:
        if _valid_site(e.site_lat_deg, e.site_lon_deg):
            return Site(float(e.site_lat_deg), float(e.site_lon_deg), e.site_elev_m, "FITS header")  # type: ignore[arg-type]
    if settings is not None and _valid_site(settings.site_lat_deg, settings.site_lon_deg):
        return Site(
            float(settings.site_lat_deg),  # type: ignore[arg-type]
            float(settings.site_lon_deg),  # type: ignore[arg-type]
            settings.site_elev_m,
            "application settings",
        )
    return None


def observer_site(exposures: list[Exposure], settings: Settings | None) -> Site | None:
    """Where the user is, for planning. The place they typed comes first: the open exposures may be somebody else's."""
    return resolve_site([], settings) or resolve_site(exposures, settings)


@contextlib.contextmanager
def _offline() -> Iterator[None]:
    """Use bundled tables whatever their age, without warnings the user can do nothing about."""
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
        iers.conf.set_temp("iers_degraded_accuracy", "ignore"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        yield


def _location(site: Site | None) -> EarthLocation:
    if site is None:
        return EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m)
    return EarthLocation.from_geodetic(site.lon_deg * u.deg, site.lat_deg * u.deg, (site.elev_m or 0.0) * u.m)


def _position_ok(ra: float | None, dec: float | None) -> bool:
    return ra is not None and dec is not None and bool(np.isfinite(ra) and np.isfinite(dec)) and abs(dec) <= 90


def airmass_from_altitude(alt_deg: np.ndarray) -> np.ndarray:
    """Kasten & Young (1989). NaN at or below the horizon."""
    alt = np.asarray(alt_deg, dtype=float)
    out = np.full(alt.shape, np.nan)
    up = np.isfinite(alt) & (alt > 0)
    h = alt[up]
    out[up] = 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)
    return out


def airmass(jd_utc: np.ndarray, ra: float | None, dec: float | None, site: Site | None) -> np.ndarray | None:
    """Airmass of one position at each time; None without a site or a position."""
    if site is None or not _position_ok(ra, dec):
        return None
    jd = np.asarray(jd_utc, dtype=float)
    out = np.full(jd.shape, np.nan)
    ok = np.isfinite(jd)
    if not ok.any():
        return out
    with _offline():
        loc = _location(site)
        frame = AltAz(obstime=Time(jd[ok], format="jd", scale="utc", location=loc), location=loc)
        alt = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs").transform_to(frame).alt.deg
    out[ok] = airmass_from_altitude(np.asarray(alt))
    return out


def to_bjd_tdb(
    jd_utc_mid: np.ndarray, ra: float | None, dec: float | None, site: Site | None
) -> np.ndarray | None:
    """Mid-exposure JD(UTC) -> BJD(TDB): the UTC-to-TDB offset plus the light-travel time to the barycentre.

    Uses the ephemeris built into ERFA (good to some tens of microseconds here). None without a position.
    """
    if not _position_ok(ra, dec):
        return None
    jd = np.asarray(jd_utc_mid, dtype=float)
    out = np.full(jd.shape, np.nan)
    ok = np.isfinite(jd)
    if not ok.any():
        return out
    with _offline():
        t = Time(jd[ok], format="jd", scale="utc", location=_location(site))
        star = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
        out[ok] = (t.tdb + t.light_travel_time(star, kind="barycentric", ephemeris="builtin")).jd
    return out


def time_note(ra: float | None, dec: float | None, site: Site | None, position: str = "field centre") -> str:
    """Exactly what was done to the times, for display beside every light curve."""
    if not _position_ok(ra, dec):
        return (
            "JD (UTC), mid-exposure. No sky position is known, so no barycentric correction was possible: "
            "times are not corrected for the Earth's orbit (up to 8.3 min)."
        )
    base = f"JD (UTC) mid-exposure, and BJD (TDB) for the {position} (built-in ERFA ephemeris)"
    if site is None:
        return (
            f"{base}. Observing site unknown: the Earth's centre was used, so BJD may be wrong by up to "
            f"{GEOCENTRE_ERROR_S * 1000:.0f} ms."
        )
    height = "" if site.elev_m is not None else "; elevation unknown, sea level assumed"
    return f"{base}, using the site from the {site.source}{height}."


def field_offset_error_s(offset_deg: float) -> float:
    """Largest BJD error from using a position that is offset_deg away from the star."""
    return AU_LIGHT_TIME_S * 2 * float(np.sin(np.radians(abs(offset_deg)) / 2))
