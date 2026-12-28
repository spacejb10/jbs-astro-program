"""Helpers shared by several engines."""

from __future__ import annotations

import numpy as np

from ..core.models import EngineResult, Sighting
from ..imaging.types import FrameGroup, PhotometrySet
from ..photometry import lightcurve as lcmod
from .base import AnalysisContext


def report_frames(ctx: AnalysisContext, group: FrameGroup, result: EngineResult) -> None:
    """Pass on what the image layer found wrong or unusual, once per message rather than once per frame."""
    for kind, by_id in (("failed", ctx.products.failures), ("note", ctx.products.notes)):
        names: dict[str, list[str]] = {}
        for e in group.exposures:
            found = by_id.get(e.id, []) if e.id is not None else []
            for text in [found] if isinstance(found, str) else found:
                names.setdefault(text, []).append(e.name)
        for text, files in names.items():
            where = files[0] if len(files) == 1 else f"{len(files)} exposures (first: {files[0]})"
            if kind == "failed":
                ctx.warn(f"{where} could not be measured: {text}")
            else:
                result.notes.append(f"{group.label}: {where}: {text}")


def star_sightings(phot: PhotometrySet, s: int, xs: np.ndarray, ys: np.ndarray) -> list[Sighting]:
    """One for every exposure in which the star was measured, flagged ones included."""
    out = []
    for j in np.flatnonzero(np.isfinite(phot.flux[s])):
        rel, err = phot.rel_flux[s, j], phot.rel_flux_err[s, j]
        out.append(
            Sighting(
                exposure_id=int(phot.exposure_ids[j]),
                x=float(xs[j]) if np.isfinite(xs[j]) else None,
                y=float(ys[j]) if np.isfinite(ys[j]) else None,
                jd_utc_mid=float(phot.jd_utc_mid[j]),
                values={
                    "rel_flux": float(rel) if np.isfinite(rel) else None,
                    "rel_flux_err": float(err) if np.isfinite(err) else None,
                    "flags": lcmod.flag_names(int(phot.flags[s, j])),
                },
                shape={"type": "circle", "r": float(phot.aperture_px[j] * phot.scale)},
            )
        )
    return out
