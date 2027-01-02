"""What is left in single frames once everything belonging to the fixed sky has been taken out.

Shared by the satellite, moving-object and transient modules. Only the measured source lists are used, so nothing
here reads an image. "Reference px" are analysis pixels of the group's reference frame.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import sep
from scipy.spatial import cKDTree
from scipy.stats import poisson

from ..core.models import Exposure
from .registration import apply_transform, invert
from .sources import aperture_radius, star_like
from .types import FrameProducts, Master

if TYPE_CHECKING:
    from .products import ProductStore

ARCSEC_PER_RADIAN = 206264.806
MIN_POSITION_ERROR = 0.1  # px: pixel-to-pixel sensitivity and optics limit centroids whatever the signal
EDGE = 5  # px: apertures and centroids are cut off closer to the border than this
EXPLAINED_SHARE = 0.5  # a catalogue star with at least half the light explains a detection
FOLLOWED_FRAMES = 15  # with fewer, chance can make one path fit better than the other
FOLLOWED_BETTER = 1.5  # times: how much closer to a straight path in the sky than to one place on the sensor
MAX_ROWS = 400_000  # detections held for one group (about 40 MB)


# ---- brightness scale of each frame ---------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class Factor:
    """Multiply a frame's fluxes by ``value`` to bring them to the reference frame's level."""

    value: float
    rel_err: float  # NaN when only the exposure times were available
    n_stars: int


def flux_factor(p: FrameProducts, reference: FrameProducts, exposure_ratio: float) -> Factor:
    """Median flux ratio of the stars seen in both frames, else the ratio of exposure times."""
    a, b = p.sources, reference.sources
    a = a[star_like(a, 20.0) & ~a["saturated"]]
    b = b[star_like(b, 20.0) & ~b["saturated"]]
    if len(a) and len(b) and p.transform is not None:
        x, y = apply_transform(p.transform, a["x"], a["y"])
        distance, partner = cKDTree(np.column_stack([b["x"], b["y"]])).query(np.column_stack([x, y]))
        near = distance <= 2.0
        if near.sum() >= 5:
            ratio = b["flux"][partner[near]] / a["flux"][near]
            value = float(np.median(ratio))
            if np.isfinite(value) and value > 0:
                spread = 1.4826 * float(np.median(np.abs(ratio - value))) / value
                return Factor(value, 1.25 * spread / math.sqrt(int(near.sum())), int(near.sum()))
    return Factor(exposure_ratio, float("nan"), 0)


def flux_factors(
    exposures: Sequence[Exposure], frames: dict[int, FrameProducts], reference: Exposure
) -> dict[int, Factor]:
    base = frames[reference.id or -1]
    out = {}
    for e in exposures:
        p = frames.get(e.id or -1)
        if p is None or e.id is None:
            continue
        ratio = reference.exposure_s / e.exposure_s if reference.exposure_s and e.exposure_s else 1.0
        out[e.id] = Factor(1.0, 0.0, 0) if e.id == reference.id else flux_factor(p, base, ratio)
    return out


# ---- sky coordinates -------------------------------------------------------------------------------------
def optics_scale(e: Exposure) -> float | None:
    """Arcsec per RAW pixel from focal length and pixel size. The recorded pixel size is taken to include binning,
    as in ``imaging.grouping``."""
    if not e.focal_length_mm or not e.pixel_size_um:
        return None
    return ARCSEC_PER_RADIAN * e.pixel_size_um * 1e-3 / e.focal_length_mm


def bearing(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Position angle in degrees of point 2 seen from point 1: 0 = north, 90 = east."""
    a, d1, d2 = math.radians(ra2 - ra1), math.radians(dec1), math.radians(dec2)
    y = math.sin(a) * math.cos(d2)
    x = math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(a)
    return math.degrees(math.atan2(y, x)) % 360.0


class SkyMap:
    """Reference px -> right ascension and declination (ICRS), when any frame of the group holds a solution."""

    def __init__(
        self,
        store: ProductStore,
        exposures: Sequence[Exposure],
        frames: dict[int, FrameProducts],
        reference_id: int | None,
    ):
        self.wcs: Any = None
        self.source: str | None = None  # name of the file that holds the solution
        self.arcsec_per_px: float | None = None  # per analysis pixel
        self.scale_source = ""
        # The reference frame is best; any other aligned frame does equally well through its transform.
        for e in sorted(exposures, key=lambda e: e.id != reference_id):
            p = frames.get(e.id or -1)
            if p is None or (p.transform is None and len(exposures) > 1):
                continue
            wcs = store.sky(e)
            if wcs is None:
                continue
            self.wcs, self.source = wcs, e.name
            self._to_frame = np.eye(3) if p.transform is None else invert(p.transform)
            self._products = p
            area = abs(float(np.linalg.det(wcs.pixel_scale_matrix)))
            self.arcsec_per_px = 3600.0 * math.sqrt(area) * p.scale
            self.scale_source = f"sky coordinates in {e.name}"
            break
        if self.arcsec_per_px is None and exposures:
            raw = optics_scale(exposures[0])
            p = next(iter(frames.values()), None)
            if raw is not None and p is not None:
                self.arcsec_per_px = raw * p.scale
                self.scale_source = "focal length and pixel size in the header"

    def radec(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Degrees, NaN without a solution."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        if self.wcs is None:
            return np.full(x.shape, np.nan), np.full(x.shape, np.nan)
        xf, yf = apply_transform(self._to_frame, x, y)
        k = self._products.scale
        sky = self.wcs.pixel_to_world(xf * k + (k - 1) / 2, yf * k + (k - 1) / 2).icrs
        return np.atleast_1d(sky.ra.deg), np.atleast_1d(sky.dec.deg)

    def position_angle(self, x1: float, y1: float, x2: float, y2: float) -> float | None:
        """Direction on the sky from point 1 to point 2, degrees east of north."""
        if self.wcs is None:
            return None
        ra, dec = self.radec([x1, x2], [y1, y2])
        return bearing(float(ra[0]), float(dec[0]), float(ra[1]), float(dec[1]))


def optional(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


# ---- detections that the fixed sky does not explain ----------------------------------------------------------
@dataclass(slots=True)
class KnownSky:
    """The combined image reduced to what the comparison needs, so the large arrays can be released."""

    sources: np.ndarray  # SOURCE_DTYPE, reference px, fluxes at the reference frame's level
    covered: np.ndarray  # bool image: at least half of the frames contribute here
    n_frames: int
    image: np.ndarray | None = None  # the combined image itself, float32, 0 where nothing was observed

    @classmethod
    def of(cls, master: Master) -> KnownSky:
        image = np.ascontiguousarray(np.nan_to_num(master.mean, nan=0.0), dtype=np.float32)
        return cls(master.sources, master.count >= 0.5 * master.n_frames, master.n_frames, image)

    def shines(self, x: np.ndarray, y: np.ndarray, flux: np.ndarray, err: np.ndarray, fwhm: float) -> np.ndarray:
        """True where the combined image has the detection's light at that place, listed as a source or not.

        Knots and filaments of a nebula are detected at slightly different places in every frame and often are no
        separate source of the combined image, so the list alone cannot explain them. Same limits as ``explained``.
        ``fwhm`` is that of the detection's frame, because its flux was measured in an aperture of that size.
        """
        if self.image is None or len(x) == 0:
            return np.zeros(len(x), bool)
        light, _, _ = sep.sum_circle(self.image, x, y, aperture_radius(fwhm), subpix=5)
        return (light >= EXPLAINED_SHARE * flux) | (flux - light <= 4 * err)


@dataclass(slots=True)
class Leftovers:
    """Star-like detections of all aligned frames that no star of the fixed sky explains. Parallel arrays."""

    exposures: list[Exposure]  # frames compared, in the order given
    products: list[FrameProducts]
    factors: list[Factor]
    fwhm: float  # typical star width, px
    frame: np.ndarray  # index into exposures
    rows: np.ndarray  # SOURCE_DTYPE, px of the detection's own frame
    x: np.ndarray  # reference px
    y: np.ndarray
    err: np.ndarray  # 1 sigma per axis, px
    flux: np.ndarray  # at the reference frame's level
    flux_err: np.ndarray
    removed: dict[str, int] = field(default_factory=dict)  # why other detections were set aside

    def select(self, keep: np.ndarray) -> Leftovers:
        parts = {n: getattr(self, n)[keep] for n in ("frame", "rows", "x", "y", "err", "flux", "flux_err")}
        return Leftovers(
            self.exposures, self.products, self.factors, self.fwhm, removed=self.removed, **parts
        )


def typical_fwhm(products: Sequence[FrameProducts]) -> float:
    values = [p.fwhm_px for p in products if np.isfinite(p.fwhm_px)]
    return float(np.median(values)) if values else float("nan")


def match_radius(fwhm: float) -> float:
    """Detections closer than this are the same source: three quarters of the star width, at least 1.5 px."""
    return max(1.5, 0.75 * fwhm)


def explained(x: np.ndarray, y: np.ndarray, flux: np.ndarray, err: np.ndarray, known: np.ndarray, fwhm: float):
    """True where a star of the combined image accounts for the detection.

    Either a star at the same place has at least half of the light or a flux within 4 sigma, or a star three times
    brighter is close enough for the detection to be a piece of its image. A much fainter star does not count: it may
    be the smeared remains of the very object we are looking for.
    """
    if len(x) == 0 or len(known) == 0:
        return np.zeros(len(x), bool)
    k = min(5, len(known))
    tree = cKDTree(np.column_stack([known["x"], known["y"]]))
    distance, partner = tree.query(np.column_stack([x, y]), k=k)
    distance, partner = distance.reshape(len(x), k), partner.reshape(len(x), k)
    theirs = known["flux"][partner]
    enough = (theirs >= EXPLAINED_SHARE * flux[:, None]) | (flux[:, None] - theirs <= 4 * err[:, None])
    same = (distance <= match_radius(fwhm)) & enough
    fragment = (distance <= 2.0 * fwhm + 1.0) & (theirs >= 3 * flux[:, None])
    return (same | fragment).any(axis=1)


def near_bright(x: np.ndarray, y: np.ndarray, known: np.ndarray, fwhm: float) -> np.ndarray:
    """True in the halo of a saturated star, where rings, spikes and reflections produce false sources."""
    bright = known[known["saturated"]]
    if len(bright) == 0 or len(x) == 0:
        return np.zeros(len(x), bool)
    reach = np.maximum(10.0 * fwhm, 5.0 * bright["b"].astype(float))
    out = np.zeros(len(x), bool)
    for bx, by, r in zip(bright["x"], bright["y"], reach, strict=True):
        out |= np.hypot(x - bx, y - by) <= r
    return out


def chance_partners(n_total: int, area: float, radius: float, false_alarms: float = 0.5) -> int:
    """How many neighbours within ``radius`` make a random coincidence unlikely for all ``n_total`` detections."""
    mu = n_total * math.pi * radius**2 / max(area, 1.0)
    k = 2
    while k < 1000 and n_total * poisson.sf(k - 1, mu) > false_alarms:
        k += 1
    return k


def fixed_on_sensor(
    sensor: np.ndarray, sky: np.ndarray, everything_sensor: np.ndarray, everything_sky: np.ndarray, radius: float, area: float
) -> np.ndarray:
    """True for detections that recur at one sensor position while their sky position changes.

    The number of detections near the same sensor position is counted twice: all of them, and those that are close on
    the sky as well. Only the difference counts, so a star in a field that never moved is not called a defect.
    """
    if len(sensor) == 0:
        return np.zeros(0, bool)
    on_sensor = cKDTree(everything_sensor / radius)
    both = cKDTree(np.column_stack([everything_sensor / radius, everything_sky / (3 * radius)]))
    n_sensor = on_sensor.query_ball_point(sensor / radius, 1.0, p=np.inf, return_length=True)
    n_both = both.query_ball_point(
        np.column_stack([sensor / radius, sky / (3 * radius)]), 1.0, p=np.inf, return_length=True
    )
    return (n_sensor - n_both) >= chance_partners(len(everything_sensor), area, 2 * radius / math.sqrt(math.pi))


def _spread(points: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.hypot(*points.T)))


def was_followed(sensor: np.ndarray, sky: np.ndarray, t: np.ndarray, width: float) -> bool:
    """Whether something that keeps its place on the sensor is an object the telescope followed, and not a fault of the sensor.

    Guiding is never perfect. A fault keeps its pixel whatever the telescope does, so its place in the sky jitters. An object keeps to its
    straight path in the sky, so its place on the sensor jitters. ``width`` relative to the stars: an object is about as wide as they are.
    """
    if len(t) < FOLLOWED_FRAMES or np.ptp(t) <= 0 or not 0.6 <= width <= 1.7:
        return False
    a = np.column_stack([np.ones(len(t)), t - np.mean(t)])
    use = np.ones(len(t), bool)
    for _ in range(3):  # a few unrelated detections must not bend the path
        off = sky - a @ np.linalg.lstsq(a[use], sky[use], rcond=None)[0]
        use = np.hypot(*off.T) <= 4 * max(_spread(off[use]), 0.1)
        if use.sum() < FOLLOWED_FRAMES:
            return False
    return _spread(sensor[use] - np.median(sensor[use], axis=0)) >= FOLLOWED_BETTER * max(_spread(off[use]), 0.1)


def _followed(defect: np.ndarray, sensor: np.ndarray, sky: np.ndarray, t: np.ndarray, width: np.ndarray, reach: float) -> np.ndarray:
    """Which of the supposed faults are an object the telescope followed. One uninterrupted run of exposures at a time."""
    out = np.zeros(len(defect), bool)
    at = np.flatnonzero(defect & np.isfinite(t) & np.isfinite(width))
    times = np.unique(t[at])
    for run in np.split(times, np.flatnonzero(np.diff(times) > 0.25) + 1):
        if len(run) < FOLLOWED_FRAMES:
            continue
        here = at[(t[at] >= run[0]) & (t[at] <= run[-1])]
        near = cKDTree(sensor[here]).query_ball_point(sensor[here], reach)
        free = np.ones(len(here), bool)
        for j in sorted(range(len(here)), key=lambda j: -len(near[j])):
            members = [k for k in near[j] if free[k]]
            if len(members) < FOLLOWED_FRAMES:
                break
            free[members] = False
            m = here[members]
            if was_followed(sensor[m], sky[m], t[m], float(np.median(width[m]))):
                out[m] = True
    return out


def leftovers(
    exposures: Sequence[Exposure],
    frames: dict[int, FrameProducts],
    factors: dict[int, Factor],
    known: KnownSky | None,
    min_snr: float,
    spare_followed: bool = False,
) -> Leftovers | None:
    """Compare every aligned frame with the fixed sky. None if fewer than three frames are aligned.

    Without a combined image (``known`` None) a position counts as fixed sky when at least 30 % of the frames, and no
    fewer than four, have a detection there; that leaves more false detections from stars near the limit.
    ``spare_followed``: keep an object that stayed at one place on the sensor because the telescope followed it.
    """
    use = [e for e in exposures if e.id in frames and frames[e.id].transform is not None and e.id in factors]
    if len(use) < 3:
        return None
    products = [frames[e.id] for e in use if e.id is not None]
    scale = [factors[e.id] for e in use if e.id is not None]
    fwhm = typical_fwhm(products)
    if not np.isfinite(fwhm):
        return None
    shape = known.covered.shape if known is not None else products[0].shape
    removed = {"stars of the fixed sky": 0, "halo of a saturated star": 0, "border or poor coverage": 0}
    removed["nebula or other light of the fixed sky"] = 0
    parts: list[dict[str, np.ndarray]] = []
    for i, (p, f) in enumerate(zip(products, scale, strict=True)):
        s = p.sources[(p.sources["snr"] >= 5) & ~p.sources["saturated"]]
        x, y = apply_transform(p.transform, s["x"], s["y"])  # type: ignore[arg-type]
        ok = (x >= EDGE) & (y >= EDGE) & (x <= shape[1] - 1 - EDGE) & (y <= shape[0] - 1 - EDGE)
        ok &= (s["x"] >= EDGE) & (s["y"] >= EDGE)
        ok &= (s["x"] <= p.shape[1] - 1 - EDGE) & (s["y"] <= p.shape[0] - 1 - EDGE)
        if known is not None:
            ok[ok] = known.covered[np.rint(y[ok]).astype(int), np.rint(x[ok]).astype(int)]
        removed["border or poor coverage"] += int((~ok).sum())
        s, x, y = s[ok], x[ok], y[ok]
        flux, err = s["flux"] * f.value, s["flux_err"] * f.value
        if known is not None:
            star = explained(x, y, flux, err, known.sources, fwhm)
            halo = ~star & near_bright(x, y, known.sources, fwhm)
            width = p.fwhm_px if np.isfinite(p.fwhm_px) else fwhm
            diffuse = ~star & ~halo & known.shines(x, y, flux, err, width)
            removed["stars of the fixed sky"] += int(star.sum())
            removed["halo of a saturated star"] += int(halo.sum())
            removed["nebula or other light of the fixed sky"] += int(diffuse.sum())
            keep = ~star & ~halo & ~diffuse
            s, x, y, flux, err = s[keep], x[keep], y[keep], flux[keep], err[keep]
        rms = p.reg_rms_px if np.isfinite(p.reg_rms_px) else 1.0
        centroid = 0.6 * fwhm / np.maximum(s["snr"].astype(float), 1.0)
        parts.append(
            {
                "frame": np.full(len(s), i),
                "rows": s,
                "x": x,
                "y": y,
                "err": np.sqrt(centroid**2 + MIN_POSITION_ERROR**2 + rms**2 / 2),  # rms counts both axes
                "flux": flux,
                "flux_err": err,
            }
        )
    limit = MAX_ROWS // len(parts)  # sources are brightest first, so a cut keeps the bright ones
    cut = sum(max(0, len(d["x"]) - limit) for d in parts)
    if cut:
        removed["faintest, to limit memory"] = cut
    merged = {k: np.concatenate([d[k][:limit] for d in parts]) for k in parts[0]}
    sky = np.column_stack([merged["x"], merged["y"]])
    if known is None and len(sky):
        need = max(4, math.ceil(0.3 * len(use)))
        n = cKDTree(sky).query_ball_point(sky, match_radius(fwhm), return_length=True)
        fixed_sky = n >= need
        removed["stars of the fixed sky"] += int(fixed_sky.sum())
        merged = {k: v[~fixed_sky] for k, v in merged.items()}
        sky = sky[~fixed_sky]
    sensor = np.column_stack([merged["rows"]["x"], merged["rows"]["y"]])
    good = star_like(merged["rows"], min_snr)
    removed["not star-like or too faint"] = int((~good).sum())
    defect = np.zeros(len(good), bool)
    # Hot pixels that look like single pixels vote as well: the same defect may pass the shape test in one frame only.
    defect[good] = fixed_on_sensor(sensor[good], sky[good], sensor, sky, 1.0, float(shape[0] * shape[1]))
    if spare_followed and defect.any():
        t = np.array([np.nan if e.jd_utc_mid is None else e.jd_utc_mid for e in use], float)[merged["frame"]]
        star = np.array([p.fwhm_px for p in products], float)[merged["frame"]]
        defect &= ~_followed(defect, sensor, sky, t, merged["rows"]["fwhm"] / star, fwhm)
    removed["fixed to the sensor while the field moved"] = int(defect.sum())
    keep = good & ~defect
    return Leftovers(use, products, scale, fwhm, removed=removed, **{k: v[keep] for k, v in merged.items()})


def limiting_flux(p: FrameProducts, factor: float, snr: float) -> float:
    """Flux (reference level) that a star needs to be detected safely, with at least this signal-to-noise, in a frame.

    The noise comes from the errors of the fainter detections. The limit is never below the faintest tenth of the
    frame's own list, which matters where the list was cut at its maximum length or the threshold had to be raised.
    """
    s = p.sources
    s = s[(s["snr"] > 0) & (s["flux_err"] > 0) & ~s["saturated"]]
    if len(s) == 0:
        return float("nan")
    faint = float(np.percentile(s["flux"], 10))
    return max(float(np.percentile(s["flux_err"], 25)) * snr, faint) * factor


# ---- stars to hide from the line search ----------------------------------------------------------------------
def seen_elsewhere(p: FrameProducts, others: Sequence[FrameProducts]) -> np.ndarray:
    """Which sources of a frame have a counterpart in at least one other aligned frame of the same field."""
    out = np.zeros(len(p.sources), bool)
    if p.transform is None or len(out) == 0:
        return out
    x, y = apply_transform(p.transform, p.sources["x"], p.sources["y"])
    for q in others:
        if q.transform is None or len(q.sources) == 0:
            continue
        qx, qy = apply_transform(q.transform, q.sources["x"], q.sources["y"])
        width = np.nanmax([p.fwhm_px, q.fwhm_px, 2.0])
        distance, _ = cKDTree(np.column_stack([qx, qy])).query(np.column_stack([x, y]))
        out |= distance <= match_radius(float(width))
    return out


def star_discs(p: FrameProducts, chosen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, radius) covering the chosen sources: four times the rms half-width along the NARROW axis.

    For a uniformly bright disc the rms half-width is half the radius, so this reaches twice the detected outline.
    The narrow axis is used because a trail crossing a star stretches the other one.
    """
    s = p.sources[chosen]
    fwhm = p.fwhm_px if np.isfinite(p.fwhm_px) else 3.0
    return s["x"], s["y"], np.clip(4.0 * s["b"].astype(float), 2.0 * fwhm, 200.0)
