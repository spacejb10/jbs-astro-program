"""Exact places and magnitudes of a moving object, measured against the stars of Gaia around it, for a report."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..core import paths
from ..core.errors import FitsReadError, JbvbsError
from ..core.models import Candidate, Category, Exposure, Sighting
from ..core.settings import Settings
from ..core.store import Store
from ..imaging.products import ProductStore
from ..imaging.registration import apply_transform
from ..imaging.residuals import SkyMap
from ..imaging.types import FrameProducts
from ..reporting.ades import Place
from . import deepsky as ds
from .client import CatalogueError, Client
from .matching import move
from .services import _GAIA_COLUMNS, GAIA, parse_gaia_esa, parse_vizier_tsv
from .survey import GAIA_EPOCH

PER_NIGHT = 5  # more are of no use for an orbit, and fewer than 3 are not wanted
FEWEST = 3
GAP_DAYS = 0.33  # a longer pause begins another night
RADIUS = 0.25  # degrees around the object: nearer stars share its distortion and its air
FIRST_REACH = 6.0  # arcsec by which the sky coordinates of an exposure may be off
REACH = 2.0
STAR_SNR = 20.0
MOST_STARS = 4000
FAINTEST = 20.0  # Gaia G
MIN_STARS = 8
WORST_FIT = 1.0  # arcsec: with a larger scatter of the stars, the place is not worth reporting
MIN_SNR = 5.0
MAG_PER_SNR = 2.5 / math.log(10)


@dataclass(slots=True)
class Result:
    places: list[Place]
    left_out: list[str]  # why an exposure was not used


def refusal(c: Candidate) -> str | None:
    """Why this finding cannot be reported, or None."""
    if c.category != Category.MOVING_OBJECT:
        return "Only moving objects are reported there."
    if "added_up" in c.extra:
        return "It is too faint to measure in single exposures, and calculated places must not be reported."
    if len([s for s in c.sightings if s.jd_utc_mid is not None and s.x is not None]) < FEWEST:
        return f"At least {FEWEST} exposures with a time are needed."
    return None


def to_plane(ra, dec, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    """Arcseconds east and north of a place, on the plane that touches the sky there."""
    a, d, d0 = np.radians(np.asarray(ra, float) - ra0), np.radians(np.asarray(dec, float)), math.radians(dec0)
    cos = np.sin(d) * math.sin(d0) + np.cos(d) * math.cos(d0) * np.cos(a)
    k = math.degrees(1) * 3600
    return k * np.cos(d) * np.sin(a) / cos, k * (np.sin(d) * math.cos(d0) - np.cos(d) * math.sin(d0) * np.cos(a)) / cos


def from_plane(x: float, y: float, ra0: float, dec0: float) -> tuple[float, float]:
    k = math.degrees(1) * 3600
    x, y, d0 = x / k, y / k, math.radians(dec0)
    below = math.cos(d0) - y * math.sin(d0)
    ra = ra0 + math.degrees(math.atan2(x, below))
    return ra % 360, math.degrees(math.atan2(math.sin(d0) + y * math.cos(d0), math.hypot(x, below)))


def fit_stars(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]] | None:
    """Places of stars as found [N] and from Gaia [M], arcsec: (a 2 x 3 correction, the stars used, their partners, scatter in x and y)."""
    if len(x) < MIN_STARS or len(gx) < MIN_STARS:
        return None
    gaia = cKDTree(np.column_stack([gx, gy]))
    distance, partner = gaia.query(np.column_stack([x, y]), distance_upper_bound=FIRST_REACH)
    near = np.isfinite(distance)
    if near.sum() < MIN_STARS:
        return None
    # The common shift first: the densest spot of the differences, as chance pairs are spread out.
    dx, dy = gx[partner[near]] - x[near], gy[partner[near]] - y[near]
    crowd = cKDTree(np.column_stack([dx, dy])).query_ball_point(np.column_stack([dx, dy]), 0.5, return_length=True)
    best = int(np.argmax(crowd))
    M = np.array([[1.0, 0.0, dx[best]], [0.0, 1.0, dy[best]]])
    one = np.ones_like(x)
    reach, used, partner = REACH, np.zeros(0, int), np.zeros(0, int)
    spread = (math.nan, math.nan)
    for _ in range(5):
        px, py = M @ np.array([x, y, one])
        distance, match = gaia.query(np.column_stack([px, py]), distance_upper_bound=reach)
        used = np.flatnonzero(np.isfinite(distance))
        if used.size < MIN_STARS:
            return None
        partner = match[used]
        A = np.column_stack([x[used], y[used], one[used]])
        M = np.array([np.linalg.lstsq(A, g, rcond=None)[0] for g in (gx[partner], gy[partner])])
        rest = np.array([gx[partner], gy[partner]]) - M @ A.T
        spread = tuple(1.4826 * float(np.median(np.abs(r))) * math.sqrt(used.size / (used.size - 3)) for r in rest)  # type: ignore[assignment]
        reach = min(REACH, max(0.15, 3.5 * math.hypot(*spread)))
    return M, used, partner, spread


def _evenly(items: list[Sighting]) -> list[list[Sighting]]:
    """PER_NIGHT stretches of every night, in each the clearest exposure first."""
    items = sorted(items, key=lambda s: s.jd_utc_mid or 0.0)
    nights: list[list[Sighting]] = [[]]
    for s in items:
        if nights[-1] and (s.jd_utc_mid or 0) - (nights[-1][-1].jd_utc_mid or 0) > GAP_DAYS:
            nights.append([])
        nights[-1].append(s)
    out = []
    for night in nights:
        for part in np.array_split(np.arange(len(night)), min(PER_NIGHT, len(night))):
            out.append(sorted((night[i] for i in part), key=lambda s: -(s.values.get("snr") or 0.0)))
    return out


def measure_one(p: FrameProducts, e: Exposure, s: Sighting, sky: SkyMap, stars: np.ndarray) -> Place | str:
    """The object in one exposure, or why not. ``stars``: RA, Dec (at the time of the exposure) and G of Gaia's stars, one row each."""
    src, k = p.sources, p.scale
    if s.x is None or s.y is None or s.jd_utc_mid is None or p.transform is None or len(src) == 0:
        return "it could not be aligned"
    away = np.hypot(src["x"] - (s.x - (k - 1) / 2) / k, src["y"] - (s.y - (k - 1) / 2) / k)
    i = int(np.argmin(away))
    if away[i] > 1.5 or src["saturated"][i] or not src["snr"][i] >= MIN_SNR:
        return "the object is not clear enough in it"
    ra, dec = sky.radec(*apply_transform(p.transform, src["x"], src["y"]))
    ra0, dec0 = float(ra[i]), float(dec[i])
    x, y = to_plane(ra, dec, ra0, dec0)
    gx, gy = to_plane(stars[:, 0], stars[:, 1], ra0, dec0)
    wanted = (src["snr"] >= STAR_SNR) & ~src["saturated"] & (src["flag"] == 0) & (np.hypot(x, y) <= 3600 * RADIUS) & (np.arange(len(src)) != i)
    rows = np.flatnonzero(wanted)
    found = fit_stars(x[rows], y[rows], gx, gy)
    if found is None:
        return "too few of its stars fit Gaia"
    M, used, partner, spread = found
    if max(spread) > WORST_FIT:
        return f"its stars scatter by {max(spread):.1f} arcsec around Gaia's places"
    at = M @ np.array([x[i], y[i], 1.0])
    ra1, dec1 = from_plane(float(at[0]), float(at[1]), ra0, dec0)
    seeing = p.fwhm_px * (sky.arcsec_per_px or math.nan)
    snr = float(src["snr"][i])
    centre = seeing / 2.355 / snr if math.isfinite(seeing) else 0.0
    # The brightness, next to the same stars
    zero = stars[partner, 2] + 2.5 * np.log10(src["flux"][rows[used]])
    zero = zero[np.isfinite(zero)]
    mag = rms_mag = None
    if zero.size >= MIN_STARS and src["flux"][i] > 0:
        middle = float(np.median(zero))
        mag = middle - 2.5 * math.log10(float(src["flux"][i]))
        rms_mag = max(0.01, math.hypot(1.4826 * float(np.median(np.abs(zero - middle))), MAG_PER_SNR / snr))
    return Place(
        s.jd_utc_mid, ra1, dec1, math.hypot(centre, spread[0]), math.hypot(centre, spread[1]), mag, rms_mag, snr,
        seeing if math.isfinite(seeing) else None, e.exposure_s, math.hypot(*spread) / math.sqrt(2), int(used.size),
    )  # fmt: skip


def _gaia(client: Client, ra: float, dec: float, jd: float) -> np.ndarray:
    """Gaia's stars around a place, where they were at that time."""
    a, d, r = ds.rounded_field(ra, dec, RADIUS)
    query = (
        f"SELECT TOP {MOST_STARS} {','.join(_GAIA_COLUMNS)} FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),"
        f"CIRCLE('ICRS',{a:.2f},{d:.2f},{r:.2f})) AND phot_g_mean_mag<{FAINTEST:g} ORDER BY phot_g_mean_mag"
    )
    try:  # the same catalogue from two archives
        rows = client.fetch(GAIA, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}, parse_gaia_esa).payload
    except CatalogueError:
        rows = client.fetch(ds.STARS.service, ds.star_question(ra, dec, RADIUS), parse_vizier_tsv).payload
    years, out = 2000 + (jd - 2_451_545) / 365.25 - GAIA_EPOCH, []
    for r in rows:
        try:
            place, mag = (float(r["RA_ICRS"]), float(r["DE_ICRS"])), float(r["Gmag"])
        except (KeyError, TypeError, ValueError):
            continue
        try:
            motion = float(r["pmRA"]), float(r["pmDE"])
        except (KeyError, TypeError, ValueError):
            continue  # a place without a motion is less exact
        out.append((*move(*place, *motion, years), mag))
    return np.array(out, dtype=float).reshape(-1, 3)


def measure(
    store: Store, settings: Settings, c: Candidate, dataset_id: int, client: Client, progress: Callable[[str], None] = lambda _t: None,
    products: ProductStore | None = None,
) -> Result:  # fmt: skip
    """The places to report, a few for every night. Raises JbvbsError with a reason if there are too few."""
    if why := refusal(c):
        raise JbvbsError(why)
    own = products or ProductStore(settings, paths.cache_dir(), None)
    try:
        exposures = store.exposures(dataset_id, include_excluded=False, lights_only=True)
        group = next((g for g in own.groups(exposures) if g.key == c.extra.get("group")), None)
        if group is None:
            raise JbvbsError("The exposures have changed since this was found. Run the search for moving objects again first.")
        progress("Reading the measurements")
        frames = own.register(group)
        sky = SkyMap(own, group.exposures, frames, group.reference_id)
        if sky.wcs is None:
            raise JbvbsError("The place of these exposures in the sky is not known.")
        by_id = {e.id: e for e in group.exposures}
        sightings = [s for s in c.sightings if s.jd_utc_mid is not None and s.values.get("ra_deg") is not None and s.exposure_id in frames]
        if any(not by_id[s.exposure_id].time_source for s in sightings):
            raise JbvbsError("The time of some exposures is not certain, and places without an exact time must not be reported.")
        if len(sightings) < FEWEST:
            raise JbvbsError("Too few exposures of this object have a place in the sky.")
        middle = sorted(sightings, key=lambda s: s.jd_utc_mid or 0.0)[len(sightings) // 2]
        progress("Asking Gaia for the stars around it")
        stars = _gaia(client, float(middle.values["ra_deg"]), float(middle.values["dec_deg"]), float(middle.jd_utc_mid or 0))
        places, left = [], []
        for part in _evenly(sightings):
            for s in part:
                e = by_id[s.exposure_id]
                try:
                    got = measure_one(frames[s.exposure_id], e, s, sky, stars)
                except (FitsReadError, OSError) as exc:
                    got = str(exc)
                if isinstance(got, Place):
                    places.append(got)
                    break
                left.append(f"{e.name}: {got}")
        if problem := too_few(places):
            raise JbvbsError(problem + (f" For example {left[0]}." if left else ""))
        return Result(places, left)
    finally:
        if products is None:
            own.close()


def too_few(places: Sequence[Place]) -> str | None:
    times = sorted(p.jd_utc for p in places)
    nights = np.split(np.array(times), np.flatnonzero(np.diff(times) > GAP_DAYS) + 1) if times else []
    if not times or min(len(n) for n in nights) < FEWEST:
        return f"Only {min((len(n) for n in nights), default=0)} exposures of a night could be measured well, and {FEWEST} are needed."
    return None
