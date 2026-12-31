"""Sky coordinates for a whole dataset from as few exposures as possible.

Exposures of one field are lined up by their stars anyway. So two of each group are solved, the best one and the one furthest from it in
time, and if both agree the others take their place in the sky from how they lie on the solved one. Dithering, drift and a turned camera
are part of that. Exposures that cannot be lined up, and groups whose two solutions disagree, are solved one by one.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
from astropy.wcs import WCS

from ..core.errors import InsufficientData
from ..core.models import Exposure
from ..core.settings import Settings
from ..core.store import Store
from ..imaging import platematch as pm
from ..imaging.products import ProductStore, raw_transform
from ..imaging.registration import apply_transform, invert
from ..imaging.types import FrameGroup, FrameProducts
from ..ingest import platesolve as ps

log = logging.getLogger("jbvbs.platesolve")

SMALLEST = 4  # exposures without coordinates below which each is simply solved
PIXELS = 5.0  # error in raw pixels assumed for a solution that states none
CARRIED = ", from another exposure with the same stars"

Progress = Callable[[float, str], None]


def solve_dataset(
    store: Store, dataset_id: int, settings: Settings, products: ProductStore, progress: Progress, cancelled: Callable[[], bool], own: ps.Own,
    session_id: int | None = None, quick: bool = False,
) -> dict[str, Any]:
    """Like ``ingest.platesolve.solve_dataset``, which does the solving. ``carried`` counts those that took it from another exposure.

    ``quick``: at most two of each group are solved, so that a field which cannot be solved does not hold an analysis up."""

    def lights() -> list[Exposure]:
        return store.exposures(dataset_id, session_id, include_excluded=False, lights_only=True)

    def solve(only: set[int], low: float, high: float) -> None:
        got = ps.solve_dataset(store, dataset_id, settings, lambda f, m: progress(low + (high - low) * f, m), cancelled, own, only)
        out["solved"] += got["solved"]
        out["failed"] += got["failed"]
        out["messages"] += [m for m in got["messages"] if m not in out["messages"]]

    everything = lights()
    lost = {e.id for e in everything if e.id is not None and ps.plate_solution(e) is None}
    out: dict[str, Any] = {"solved": 0, "carried": 0, "already": len(everything) - len(lost), "failed": [], "messages": []}
    tried: set[int] = set()
    groups = [g for g in products.groups(everything) if sum(e.id in lost for e in g.exposures) >= SMALLEST]
    for i, g in enumerate(groups):
        low, step = 0.8 * i / len(groups), 0.8 / len(groups)
        try:
            frames = products.register(g, lambda f, m, low=low, step=step: progress(low + 0.8 * step * f, m))
        except InsufficientData as exc:
            log.info("not lined up: %s", exc)
            continue
        wanted = anchors(g, frames, lost)
        solve(wanted, low + 0.8 * step, low + 0.95 * step)
        tried |= wanted
        for e, solution in carry_over([e for e in lights() if e.id in frames], frames):
            assert e.id is not None
            store.set_plate_solution(e.id, solution)
            out["carried"] += 1
    rest = {e.id for e in lights() if e.id is not None and ps.plate_solution(e) is None} - tried
    # One that failed by itself may have got its place from its neighbours since.
    if not quick:
        solve(rest, 0.8 if groups else 0.0, 1.0)
    names = {e.name for e in lights() if ps.plate_solution(e) is None}
    out["failed"] = [f for f in out["failed"] if f[0] in names]
    if not out["failed"]:
        out["messages"] = [m for m in out["messages"] if m != ps.ASTAP_KNOWS_MORE]
    out["solved"] += out["carried"]
    if out["carried"]:
        out["messages"].append(
            f"{out['carried']} of them took their position from another exposure of the same field, by lining up the stars they share."
        )
    progress(1.0, "Sky coordinates finished")
    return out


def anchors(g: FrameGroup, frames: dict[int, FrameProducts], lost: set[int]) -> set[int]:
    """The exposures to solve so that two of the group have coordinates: the reference, and the one furthest from it in time."""
    aligned = [e for e in g.exposures if e.id in frames and frames[e.id].transform is not None]
    if len(aligned) < SMALLEST:
        return set()
    need = 2 - sum(e.id not in lost for e in aligned)
    at = {e.id: e.jd_utc_mid if e.jd_utc_mid is not None else i * 1e-6 for i, e in enumerate(aligned)}
    middle = at[g.reference_id]
    order = sorted(at, key=lambda i: (i != g.reference_id, -abs(at[i] - middle)))
    return {i for i in [i for i in order if i in lost][: max(0, need)] if i is not None}


def carry_over(exposures: list[Exposure], frames: dict[int, FrameProducts]) -> list[tuple[Exposure, dict[str, Any]]]:
    """Solutions for the exposures that have none, or nothing if two solved ones contradict each other."""
    lined = [(e, frames[e.id]) for e in exposures if e.id is not None and frames[e.id].transform is not None]
    solved = [(e, p, found) for e, p in lined if (found := ps.plate_solution(e)) is not None]
    if not solved:
        return []

    def stated(e: Exposure, found: tuple[WCS, str]) -> float:
        value = None if found[1] == "header" else (e.solution or {}).get("error_arcsec")
        return float(value) if value else PIXELS * _scale(found[0])

    solved.sort(key=lambda s: stated(s[0], s[2]))
    base, frame, found = solved[0]
    error, size = stated(base, found), _scale(found[0])
    inverse = invert(_raw(frame))

    def moved(e: Exposure, p: FrameProducts) -> tuple[dict[str, float | str], float]:
        cards, worst = carry(found[0], inverse @ _raw(p), e.width, e.height)
        return cards, worst + 3 * size * p.scale * float(np.hypot(p.reg_rms_px, frame.reg_rms_px))

    for e, p, other in (solved[1], solved[-1]) if len(solved) > 1 else ():
        cards, extra = moved(e, p)
        mine = ps.build_wcs(cards, e.width, e.height)
        off = np.inf if mine is None or other is None else apart(mine, other[0], e.width, e.height)
        if other is None or off > error + stated(e, other) + extra:
            log.info("solutions of %s and %s disagree, so none is carried over", base.name, e.name)
            return []
        error = max(error, off)
    out = []
    for e, p in lined:
        if ps.plate_solution(e) is None:
            cards, extra = moved(e, p)
            if ps.build_wcs(cards, e.width, e.height) is not None:
                source = found[1] if found[1] != "header" else "the position in a file header"
                out.append((e, {
                    "cards": cards, "source": source.removesuffix(CARRIED) + CARRIED, "error_arcsec": round(error + extra, 2),
                    "from": base.name, "when": datetime.now(UTC).isoformat(timespec="seconds"),
                }))  # fmt: skip
    return out


def _raw(p: FrameProducts) -> np.ndarray:
    assert p.transform is not None
    return raw_transform(p.transform, p.scale)


def _scale(wcs: WCS) -> float:
    return 3600 * float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))


def _grid(width: int, height: int, nx: int = 9, ny: int = 7) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(0, width - 1, nx), np.linspace(0, height - 1, ny))
    return np.column_stack([x.ravel(), y.ravel()])


def _places(wcs: WCS, xy: np.ndarray) -> np.ndarray:
    return pm.vector(*wcs.all_pix2world(xy[:, 0], xy[:, 1], 0))


def carry(wcs: WCS, T: np.ndarray, width: int, height: int) -> tuple[dict[str, float | str], float]:
    """(a flat solution for the picture whose raw pixels ``T`` maps to those of ``wcs``; how far it is off at worst, in arcsec)."""
    xy = _grid(width, height)
    place = _places(wcs, np.column_stack(apply_transform(T, xy[:, 0], xy[:, 1])))
    centre = place.mean(axis=0)
    centre /= np.linalg.norm(centre)
    design = np.column_stack([xy - [(width - 1) / 2, (height - 1) / 2], np.ones(len(xy))])
    fit, worst = np.zeros((3, 2)), 0.0
    for _ in range(3):  # the plane has to touch the sky at the middle of the picture
        plane = pm.project(place, centre)
        fit = np.linalg.lstsq(design, plane, rcond=None)[0]
        worst = 3600 * float(np.linalg.norm(design @ fit - plane, axis=1).max())
        centre = pm.unproject(fit[2], centre)
    ra, dec = np.degrees(np.arctan2(centre[1], centre[0])) % 360, np.degrees(np.arcsin(np.clip(centre[2], -1, 1)))
    return pm.Solution(float(ra), float(dec), fit[:2].T, 0, 0, 0.0, 0.0).cards(width, height), worst


def apart(a: WCS, b: WCS, width: int, height: int) -> float:
    """Arcsec between two solutions of one picture, where they differ most."""
    xy = _grid(width, height, 3, 3)
    return float(np.degrees(np.linalg.norm(_places(a, xy) - _places(b, xy), axis=1)).max()) * 3600
