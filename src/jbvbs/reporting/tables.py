"""Stored results as flat tables for CSV. One function per table: (column names, rows)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..core import privacy
from ..core.models import Candidate, Exposure, HistoryEntry, LightCurve, Run, Session
from . import curves as cv
from .text import jd_to_iso

Rows = tuple[Sequence[str], Iterable[Sequence[Any]]]
Files = Mapping[int, str]  # exposure id -> full path


def _name(files: Files, eid: int | None) -> str | None:
    path = files.get(eid) if eid is not None else None
    return path.replace("\\", "/").rsplit("/", 1)[-1] if path else None


# ---- observations ------------------------------------------------------------------------------
_EXPOSURE: tuple[tuple[str, str], ...] = (
    ("id", "exposure_id"), ("name", "file"), ("path", "path"), ("content_id", "content_id"), ("image_type", "frame_type"),
    ("date_obs", "start [ISO 8601, UTC]"), ("jd_utc_mid", "jd_mid_exposure [d, JD UTC]"), ("time_source", "time_header_keyword"),
    ("exposure_s", "exposure [s]"), ("filter", "filter"), ("camera", "camera"), ("telescope", "telescope"), ("gain", "gain"),
    ("offset", "offset"), ("egain", "egain [e-/ADU as in the header]"), ("ccd_temp", "sensor_temperature [deg C]"),
    ("set_temp", "set_temperature [deg C]"), ("focal_length_mm", "focal_length [mm]"), ("pixel_size_um", "pixel_size [um]"),
    ("xbinning", "binning_x"), ("ybinning", "binning_y"), ("width", "width [px]"), ("height", "height [px]"),
    ("channels", "colour_planes"), ("bayer_pattern", "bayer_pattern"), ("is_stack", "stacked_image"), ("object_name", "object"),
    ("ra_deg", "ra [deg]"), ("dec_deg", "dec [deg]"), ("site_lat_deg", "site_latitude [deg]"),
    ("site_lon_deg", "site_longitude [deg, east positive]"), ("site_elev_m", "site_elevation [m]"), ("creator", "software"),
    ("excluded", "excluded_by_user"), ("exclude_reason", "exclusion_reason"),
)  # fmt: skip


_PRIVATE = ("path", "site_elev_m")  # left out unless the user asks for the exact site and paths
_ROUNDED = {"site_lat_deg": "site_latitude [deg, rounded for privacy]", "site_lon_deg": "site_longitude [deg, east positive, rounded for privacy]"}


def exposures(items: Iterable[Exposure], sessions: Mapping[int, str], exact: bool = False) -> Rows:
    shown = _EXPOSURE if exact else [(a, _ROUNDED.get(a, c)) for a, c in _EXPOSURE if a not in _PRIVATE]

    def value(e: Exposure, name: str) -> Any:
        v = getattr(e, name)
        if name in ("camera", "telescope") and not exact:
            return privacy.model(v)
        return privacy.coarse(v) if name in _ROUNDED and not exact else v

    return [c for _, c in shown] + ["session", "metadata_issues"], (
        [*(value(e, a) for a, _ in shown), sessions.get(e.session_id or -1), "; ".join(e.issues)] for e in items
    )


def session_rows(items: Iterable[Session]) -> Rows:
    return ("session_id", "name", "first_start [ISO 8601, UTC]", "last_start [ISO 8601, UTC]", "exposures"), (
        [s.id, s.name, s.start, s.end, s.n_exposures] for s in items
    )


# ---- runs --------------------------------------------------------------------------------------
def runs(items: Iterable[Run]) -> Rows:
    cols = ("run_id", "module", "module_version", "status", "started [UTC]", "finished [UTC]", "part_of_run", "candidates", "message")
    return cols, (
        [r.id, r.engine, r.engine_version, r.status, r.started, r.finished, r.parent_id, r.n_candidates, r.error] for r in items
    )


def run_parameters(items: Iterable[Run]) -> Rows:
    return ("run_id", "module", "parameter", "value"), (
        [r.id, r.engine, k, ", ".join(map(str, v)) if isinstance(v, list) else v] for r in items for k, v in r.params.items()
    )


def run_results(items: Iterable[Run]) -> Rows:
    cols = ("run_id", "module", "quantity", "value", "uncertainty [1 sigma]", "unit", "provenance", "note")
    return cols, (
        [r.id, r.engine, m.name, m.value, m.uncertainty, m.unit, m.provenance, m.note] for r in items for m in r.summary
    )


def run_messages(items: Iterable[Run]) -> Rows:
    return ("run_id", "module", "kind", "text"), (
        [r.id, r.engine, kind, text]
        for r in items
        for kind, texts in (("warning", r.warnings), ("note", r.notes), ("limitation", r.limitations))
        for text in texts
    )


def records(rows: Sequence[dict[str, Any]]) -> Rows:
    """A result table stored by a module: whatever keys it used, in order of first appearance."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return keys, ([_flat(r.get(k)) for k in keys] for r in rows)


def _flat(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return " ".join("" if x is None else str(x) for x in v)
    return "; ".join(f"{k}={x}" for k, x in v.items()) if isinstance(v, dict) else v


# ---- candidates --------------------------------------------------------------------------------
def candidates(items: Iterable[Candidate], files: Files) -> Rows:
    cols = (
        "candidate", "category", "title", "evidence_strength [not a probability]", "review_status", "review_reason", "module",
        "run_id", "exposures", "positions", "first_file", "first_utc_mid_exposure [ISO 8601, UTC]", "last_utc_mid_exposure [ISO 8601, UTC]",
        "x_first [raw px, 0-based]", "y_first [raw px, 0-based]", "ra [deg]", "dec [deg]", "method", "recorded [UTC]", "updated [UTC]",
    )  # fmt: skip

    def row(c: Candidate) -> list[Any]:
        times = [s.jd_utc_mid for s in c.sightings if s.jd_utc_mid is not None]
        first = c.sightings[0] if c.sightings else None
        return [
            c.uid, c.category, c.title, c.quality, c.status, c.status_reason, c.engine, c.run_id, len({s.exposure_id for s in c.sightings}), len(c.sightings),
            _name(files, first.exposure_id) if first else None, jd_to_iso(min(times)) if times else None,
            jd_to_iso(max(times)) if times else None, first.x if first else None, first.y if first else None,
            c.ra_deg, c.dec_deg, c.method, c.created, c.updated,
        ]  # fmt: skip

    return cols, map(row, items)


def measurements(items: Iterable[Candidate]) -> Rows:
    cols = ("candidate", "quantity", "value", "uncertainty [1 sigma, same unit]", "unit", "provenance", "note")
    return cols, ([c.uid, m.name, m.value, m.uncertainty, m.unit, m.provenance, m.note] for c in items for m in c.measurements)


def sightings(items: Sequence[Candidate], files: Files, exact: bool = False) -> Rows:
    """One row per candidate and exposure. The extra values of all candidates share one set of columns."""
    keys = list(dict.fromkeys(k for c in items for s in c.sightings for k in s.values))
    cols = [
        "candidate", "exposure_id", "file", *(["path"] if exact else []), "utc_mid_exposure [ISO 8601, UTC]", "jd_mid_exposure [d, JD UTC]",
        "x [raw px, 0-based]", "y [raw px, 0-based]", "outline", *keys,
    ]  # fmt: skip
    return cols, (
        [c.uid, s.exposure_id, _name(files, s.exposure_id), *([files.get(s.exposure_id)] if exact else []), jd_to_iso(s.jd_utc_mid), s.jd_utc_mid,
         s.x, s.y, _flat(s.shape), *(_flat(s.values.get(k)) for k in keys)]
        for c in items for s in c.sightings
    )  # fmt: skip


def statements(items: Iterable[Candidate]) -> Rows:
    def of(c: Candidate) -> Iterable[tuple[str, str, str]]:
        yield from (("evidence", e.provenance, e.text) for e in c.evidence)
        yield from (("reason for the evidence label", "calculated", t) for t in c.quality_reasons)
        yield from (("other explanation to rule out", "interpretation", t) for t in c.alternatives)
        yield from (("suggested follow-up", "interpretation", t) for t in c.follow_up)

    return ("candidate", "kind", "provenance", "text"), ([c.uid, *row] for c in items for row in of(c))


def history(items: Iterable[HistoryEntry], uids: Mapping[int, str]) -> Rows:
    return ("time [UTC]", "candidate", "action", "detail"), (
        [h.when, uids.get(h.candidate_id or -1, h.candidate_id), h.action, h.detail] for h in items
    )


# ---- fitted curves -----------------------------------------------------------------------------
def model_points(items: Iterable[LightCurve]) -> Rows:
    cols = ("light_curve", "model", "provenance", "time_system", "time [d]", "utc [ISO 8601]", "modelled_relative_flux")

    def rows() -> Iterable[list[Any]]:
        for lc in items:
            for m in lc.models:
                system = m.get("time_system", cv.JD)
                for t, f in zip(m.get("jd", []), m.get("rel_flux", []), strict=False):
                    yield [lc.key, m.get("label"), "modelled", system, t, jd_to_iso(t) if system == cv.JD else None, f]

    return cols, rows()


def periods(items: Iterable[LightCurve]) -> Rows:
    cols = ("light_curve", "period [d]", "period_error [d]", "zero_point [d, JD UTC]", "false_alarm_probability", "power", "reliable",
            "provenance", "method", "note")  # fmt: skip
    return cols, (
        [lc.key, p.get("period_d"), p.get("period_err_d"), p.get("t0_jd"), p.get("fap"), p.get("power"), p.get("reliable"), "modelled",
         p.get("method"), p.get("note")]
        for lc in items for p in lc.periods
    )  # fmt: skip


def paths_of(items: Iterable[Exposure]) -> dict[int, str]:
    return {e.id: e.path for e in items if e.id is not None}


def names_of(items: Iterable[Exposure]) -> dict[int, str]:
    return {e.id: e.name for e in items if e.id is not None}

