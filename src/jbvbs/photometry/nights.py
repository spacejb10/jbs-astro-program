"""One light curve from several nights or datasets.

Every measurement set gives a star's brightness relative to its own median, so two sets cannot simply be put side by
side: a star that faded between the nights would look the same in both. The comparison stars that both sets share tell
how the levels relate. Where too few are shared the nights are still shown, each on its own level, and the text says so.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.models import Candidate, LightCurve
from ..imaging.types import PhotometrySet
from .differential import usable

if TYPE_CHECKING:
    from ..core.settings import Settings
    from ..core.store import Store

SAME_STAR_ARCSEC = 4.0
MIN_SHARED = 3  # shared comparison stars: with fewer, one of them changing would go unnoticed
MAX_LEVEL_ERROR = 0.03  # a worse tie says nothing useful about a change between nights
NIGHT_GAP_D = 0.25  # as in the period search
MIN_COMPARE_POINTS = 5


@dataclass(slots=True)
class Tie:
    """How the level of one set relates to that of the first."""

    ratio: float  # the star's median there divided by its median here
    error: float
    n_stars: int


@dataclass(slots=True)
class NightDip:
    mid_jd: float  # BJD (TDB) when both dips have it, otherwise JD (UTC)
    error_d: float | None
    depth: float | None
    uid: str
    dataset: str


@dataclass(slots=True)
class Joined:
    curve: LightCurve
    sets: list[str]  # names of the datasets, the star's own first
    nights: int
    text: list[str]
    exposures: dict[int, Any] = field(default_factory=dict)
    dips: list[NightDip] = field(default_factory=list)


def offsets_arcsec(phot: PhotometrySet, ra: float, dec: float) -> np.ndarray:
    """Distance of every star of the set from a position. Good to a small fraction of an arcsecond at these distances."""
    d_ra = (phot.ra - ra + 180.0) % 360.0 - 180.0
    return 3600.0 * np.hypot(d_ra * math.cos(math.radians(dec)), phot.dec - dec)


def find_star(phot: PhotometrySet, ra: float, dec: float, reach: float = SAME_STAR_ARCSEC) -> int | None:
    """Row of the star at this position. None as well when a second star is about as close."""
    d = offsets_arcsec(phot, ra, dec)
    near = np.flatnonzero(d <= reach)
    if near.size == 0:
        return None
    near = near[np.argsort(d[near])]
    if near.size > 1 and d[near[1]] < 2 * d[near[0]]:
        return None
    return int(near[0])


def same_light(a: PhotometrySet, b: PhotometrySet) -> bool:
    """Only measurements through the same filter and in the same colour of pixels may be joined."""
    return a.plane == b.plane and (a.filter or "").casefold() == (b.filter or "").casefold()


def level(phot: PhotometrySet, row: int) -> float:
    """Median light of the star with the transparency of each exposure taken out, ADU."""
    good = usable(phot.flags[row], phot.flux[row]) & np.isfinite(phot.zero_point) & (phot.zero_point > 0)
    good &= np.isfinite(phot.rel_flux[row])
    if good.sum() < MIN_COMPARE_POINTS:
        return float("nan")
    # rel_flux is 1 at the star's median, so this is that median's level also when the median moved by a dip.
    return float(np.median(phot.flux[row][good] / phot.zero_point[good] / phot.rel_flux[row][good]))


def tie(a: PhotometrySet, row_a: int, b: PhotometrySet, row_b: int) -> Tie | None:
    """Compare the star with the comparison stars that both sets used. None without enough of them."""
    ratios = []
    for i in np.flatnonzero(a.comp_weight > 0):
        if i == row_a or not np.isfinite(a.ra[i]) or not np.isfinite(a.dec[i]):
            continue
        j = find_star(b, float(a.ra[i]), float(a.dec[i]))
        if j is None or j == row_b or not b.comp_weight[j] > 0:
            continue
        r = level(b, j) / level(a, int(i))
        if np.isfinite(r) and r > 0:
            ratios.append(r)
    if len(ratios) < MIN_SHARED:
        return None
    logs = np.log(ratios)
    middle = float(np.median(logs))
    spread = 1.4826 * float(np.median(np.abs(logs - middle)))
    error = 1.2533 * spread / math.sqrt(len(logs))
    own = level(b, row_b) / level(a, row_a)
    if not np.isfinite(own) or own <= 0 or error > MAX_LEVEL_ERROR:
        return None
    return Tie(own / math.exp(middle), error, len(logs))


def count_nights(jd: Sequence[float]) -> int:
    t = np.sort(np.asarray(jd, float))
    t = t[np.isfinite(t)]
    return int(1 + (np.diff(t) > NIGHT_GAP_D).sum()) if t.size else 0


def join(first: LightCurve, others: Sequence[tuple[LightCurve, Tie | None]]) -> LightCurve:
    """All points in order of time, on the level of the first curve. Nothing is averaged or left out."""
    curves = [(first, 1.0), *((lc, t.ratio if t else 1.0) for lc, t in others)]
    n_all = [len(lc.jd_utc_mid) for lc, _ in curves]
    order = np.argsort(np.concatenate([np.asarray(lc.jd_utc_mid, float) for lc, _ in curves]), kind="stable")

    def put(parts: list[list[Any]]) -> list[Any]:
        flat = [v for part in parts for v in part]
        return [flat[i] for i in order]

    def scaled(values: list[float | None], k: float) -> list[float | None]:
        return [None if v is None else v * k for v in values]

    have_bjd = all(len(lc.bjd_tdb) == n for (lc, _), n in zip(curves, n_all, strict=True))
    marks, start = set(), 0
    for (lc, _), n in zip(curves, n_all, strict=True):
        marks |= {start + i for i in lc.highlighted}
        start += n
    names = [k for k in first.aux if all(k in lc.aux for lc, _ in curves) and k not in ("x", "y", "raw_flux", "zero_point")]
    flux = put([scaled(lc.rel_flux, k) for lc, k in curves])
    flags = put([lc.flags for lc, _ in curves])
    values = np.array([np.nan if v is None else v for v in flux], float)
    good = values[usable(np.array(flags), values)]
    rms = 1.4826 * float(np.median(np.abs(good - np.median(good)))) if good.size else None
    return LightCurve(
        key=f"{first.key}:joined",
        label=first.label,
        exposure_ids=put([lc.exposure_ids for lc, _ in curves]),
        jd_utc_mid=put([lc.jd_utc_mid for lc, _ in curves]),
        rel_flux=flux,
        rel_flux_err=put([scaled(lc.rel_flux_err, k) for lc, k in curves]),
        flags=flags,
        bjd_tdb=put([lc.bjd_tdb for lc, _ in curves]) if have_bjd else [],
        time_note=first.time_note,
        filter=first.filter,
        plane=first.plane,
        x=first.x,
        y=first.y,
        ra_deg=first.ra_deg,
        dec_deg=first.dec_deg,
        reference_exposure_id=first.reference_exposure_id,
        highlighted=[n for n, i in enumerate(order) if int(i) in marks],
        aux={k: put([lc.aux[k] for lc, _ in curves]) for k in names},
        stats={"rms": rms, "n_points": int(np.isfinite(values).sum()), "n_used": int(good.size)},
        dataset_id=first.dataset_id,
    )


def possible_periods(dips: Sequence[NightDip]) -> str:
    """What two or more dips say about the time between transits. Never more than an upper value: any whole part fits."""
    mids = sorted(d.mid_jd for d in dips)
    gaps = [b - a for a, b in zip(mids, mids[1:], strict=False) if b - a > NIGHT_GAP_D]
    if not gaps:
        return ""
    shortest = min(gaps)
    text = (
        f"A dip was found in {len(gaps) + 1} nights. The shortest time between two of them is {shortest:.4f} days, so if one "
        "planet makes them all, it comes round in that time or in a whole fraction of it (a half, a third and so on)."
    )
    depths = [d.depth for d in dips if d.depth]
    if len(depths) > 1 and max(depths) > 1.5 * min(depths):
        text += " Their depths differ by more than half, which speaks against a single planet."
    return text


def _period(lc: LightCurve, scales: float) -> dict[str, Any] | None:
    from .period import as_lightcurve_period, search_period

    bjd = len(lc.bjd_tdb) == len(lc.jd_utc_mid) and all(v is not None for v in lc.bjd_tdb)
    t = np.array(lc.bjd_tdb if bjd else lc.jd_utc_mid, float)
    f = np.array([np.nan if v is None else v for v in lc.rel_flux], float)
    e = np.array([np.nan if v is None else v for v in lc.rel_flux_err], float) * scales
    good = usable(np.array(lc.flags), f) & np.isfinite(e)
    if not good.any():
        return None
    found = search_period(t[good], f[good], e[good], 0.001)
    return as_lightcurve_period(found, float(np.asarray(lc.jd_utc_mid)[good][0]), "BJD (TDB)" if bjd else "JD (UTC)")


def _dip(cands: Sequence[Candidate], key: str, dataset: str) -> NightDip | None:
    for c in cands:
        t = c.extra.get("transit")
        if c.lightcurve_key == key and isinstance(t, dict) and t.get("mid_jd_utc") and str(c.status) not in ("dismissed", "merged"):
            return NightDip(float(t["mid_jd_utc"]), None, t.get("depth"), c.uid, dataset)
    return None


def look_for_nights(
    store: Store, dataset_id: int, base: LightCurve, settings: Settings, still_wanted: Callable[[], Any] = lambda: True
) -> Joined | str:
    """The star's curve joined with every other measurement of it, or why there is none. For a background thread."""
    from ..reporting.curves import curve_from_set

    if base.ra_deg is None or base.dec_deg is None:
        return (
            "Other nights are found by the star's place in the sky, and these exposures do not say where they point exactly. "
            "\"Find sky positions\" on the Datasets page can work it out from the stars."
        )
    ra, dec = base.ra_deg, base.dec_deg
    names = {d.id: d.name for d in store.datasets()}
    group = base.key.rsplit(":star", 1)[0]
    own: PhotometrySet | None = None
    waiting: list[tuple[int, str, Path]] = []
    for ds in names:
        for key, path in store.photometry_sets(ds):
            if ds == dataset_id and key == group:
                own = PhotometrySet.load(path)
            else:
                waiting.append((ds, key, path))
    row = find_star(own, ra, dec) if own is not None else None
    if own is None or row is None:
        return "The measurement this star belongs to is no longer stored. Run the search again to join other nights."
    seen = set(base.exposure_ids)
    contents = {e.content_id for e in store.exposures(dataset_id) if e.id in seen}
    parts: list[tuple[LightCurve, Tie | None]] = []
    sets, exposures, other_light = [names[dataset_id]], {}, 0
    dips = [d for d in [_dip(store.candidates(dataset_id), base.key, names[dataset_id])] if d]
    for ds, _key, path in waiting:
        if not still_wanted():
            return ""
        try:
            phot = PhotometrySet.load(path)
        except (OSError, ValueError, KeyError):
            continue  # one damaged file does not spoil the other nights
        at = find_star(phot, ra, dec)
        if at is None:
            continue
        if not same_light(own, phot):
            other_light += 1
            continue
        members = {e.id: e for e in store.exposures(ds) if e.id is not None}
        mine = {i: members[i] for i in map(int, phot.exposure_ids) if i in members}
        ids = {e.content_id for e in mine.values()}
        if not mine or ids & contents:
            continue  # the same exposures imported twice are not another night
        contents |= ids
        lc = curve_from_set(phot, at, list(mine.values()), settings)
        parts.append((lc, tie(own, row, phot, at)))
        sets.append(names[ds])
        exposures.update(mine)
        if d := _dip(store.candidates(ds), lc.key, names[ds]):
            dips.append(d)
    if not parts:
        more = " It was measured through another filter, which cannot be joined." if other_light else ""
        return "No other night of this star has been measured yet." + more + (
            "" if other_light else " Import another night of the same field and run the same search on it."
        )
    curve = join(base, parts)
    nights = count_nights(curve.jd_utc_mid)
    loose = sum(t is None for _, t in parts)
    text = [f"{nights} night{'s' if nights != 1 else ''} from {len(parts) + 1} measurements: {', '.join(dict.fromkeys(sets))}."]
    if len(parts) > loose:
        errors = [t.error for _, t in parts if t]
        text.append(f"Levels set with shared comparison stars, good to about {100 * max(errors):.1g} %.")
    if loose:
        text.append(
            f"{loose} measurement{'s share' if loose != 1 else ' shares'} too few comparison stars, so each stands on its own level: "
            "a slow change from night to night cannot be seen there."
        )
    if other_light:
        text.append(f"{other_light} more through another filter left out.")
    if again := possible_periods(dips):
        text.append(again)
    scale = base.stats.get("error_scale")
    if not loose and (p := _period(curve, float(scale) if isinstance(scale, (int, float)) else 1.0)):
        curve.periods.append(p)
    curve.stats["correction"] = " ".join(text)
    return Joined(curve, sets, nights, text, exposures, dips)
