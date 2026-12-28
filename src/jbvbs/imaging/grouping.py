"""Decide which exposures may be compared directly."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Sequence

from ..core.models import Exposure
from ..ingest.headers import separation_deg
from .types import FrameGroup

# Frames belong to one field when their centres are within this share of the short side of the field: dither and
# re-centring errors stay far below it, and any two members still overlap by at least ~60 % along each axis.
_SAME_FIELD = 0.3
_UNKNOWN_FIELD_DEG = 0.5  # short side assumed when focal length or pixel size is missing


def short_side_deg(e: Exposure) -> float:
    """Angular size of the short side of the frame, from the optics in the header."""
    if e.focal_length_mm and e.pixel_size_um and e.width and e.height:
        return math.degrees(min(e.width, e.height) * e.pixel_size_um * 1e-3 / e.focal_length_mm)
    return _UNKNOWN_FIELD_DEG


def _setup(e: Exposure) -> tuple:
    """Everything except pointing that must agree. Stacks never share a group with single exposures."""
    kind = "light" if e.is_light else e.image_type
    return (
        (e.camera or "").casefold(),
        e.width,
        e.height,
        e.channels,
        e.xbinning or 1,
        e.ybinning or 1,
        (e.filter or "").casefold(),
        e.bayer_pattern or "",
        kind,
        e.is_stack,
    )


def _by_pointing(exposures: Sequence[Exposure]) -> list[list[Exposure]]:
    """Fields among exposures of one set-up. Those without a position are split by target name only."""
    fields: list[list[Exposure]] = []
    unknown: dict[str, list[Exposure]] = {}
    for e in exposures:
        if e.ra_deg is None or e.dec_deg is None:
            unknown.setdefault((e.object_name or "").casefold(), []).append(e)
            continue
        reach = _SAME_FIELD * short_side_deg(e)
        for members in fields:
            first = members[0]
            assert first.ra_deg is not None and first.dec_deg is not None
            if separation_deg(e.ra_deg, e.dec_deg, first.ra_deg, first.dec_deg) <= reach:
                members.append(e)
                break
        else:
            fields.append([e])
    return fields + list(unknown.values())


def _pointing_cell(members: Sequence[Exposure]) -> tuple:
    """A coarse sky cell, so the key survives adding or removing frames of the same field."""
    known = [(e.ra_deg, e.dec_deg) for e in members if e.ra_deg is not None and e.dec_deg is not None]
    if not known:
        return ("unknown", (members[0].object_name or "").casefold())
    ra0 = known[0][0]
    ra = ra0 + statistics.median((r - ra0 + 180) % 360 - 180 for r, _ in known)  # safe across RA 0
    dec = statistics.median(d for _, d in known)
    # A power of two hides small changes of the recorded focal length.
    cell = 2.0 ** round(math.log2(short_side_deg(members[0]) / 2))
    row = round(dec / cell)
    return cell, row, round((ra % 360) * math.cos(math.radians(row * cell)) / cell)


def _label(members: Sequence[Exposure]) -> str:
    e = members[0]
    names = {m.object_name for m in members if m.object_name}
    parts = [
        names.pop() if len(names) == 1 else None,
        e.filter or ("colour" if e.bayer_pattern or e.channels == 3 else "no filter"),
    ]
    parts += [e.camera, f"{e.width}x{e.height}"]
    if (e.xbinning or 1) > 1:
        parts.append(f"bin {e.xbinning}")
    if e.ra_deg is not None and e.dec_deg is not None:
        parts.append(f"RA {e.ra_deg:.2f} Dec {e.dec_deg:+.2f}")
    else:
        parts.append("pointing unknown")
    if e.is_stack:
        parts.append("stacked images")
    if not e.is_light:
        parts.append(f"{e.image_type} frames")
    return ", ".join(p for p in parts if p)


def group_exposures(exposures: Sequence[Exposure]) -> list[FrameGroup]:
    """Largest group first. Keys depend on the set-up and field, not on how many frames there are."""
    setups: dict[tuple, list[Exposure]] = {}
    ordered = sorted(exposures, key=lambda e: (e.jd_utc_mid is None, e.jd_utc_mid or 0.0, e.path))
    for e in ordered:
        setups.setdefault(_setup(e), []).append(e)
    out: list[FrameGroup] = []
    used: set[str] = set()
    for setup, same in setups.items():
        for members in _by_pointing(same):
            first = members[0]
            digest = hashlib.blake2b(
                repr((setup, _pointing_cell(members))).encode(), digest_size=4
            ).hexdigest()
            band = "".join(c for c in first.filter or "" if c.isascii() and c.isalnum())[:8]
            key = f"G-{band or ('OSC' if first.bayer_pattern or first.channels == 3 else 'mono')}-{digest}"
            while key in used:  # neighbouring fields can fall in one cell
                key += "x"
            used.add(key)
            out.append(FrameGroup(key, _label(members), members, first.filter, first.camera))
    return sorted(out, key=lambda g: (-len(g.exposures), g.key))
