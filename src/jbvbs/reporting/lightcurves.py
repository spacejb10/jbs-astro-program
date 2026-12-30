"""Export measured light curves as CSV, PNG, interactive HTML or PDF."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ..core import privacy
from ..core.errors import JbvbsError
from ..core.models import Candidate, LightCurve
from ..core.store import now
from . import curves as cv
from .text import STAMP, UNVERIFIED, atomic, csv_text, jd_to_iso, number, write_csv

FORMATS = {"csv": ".csv", "png": ".png", "html": ".html", "pdf": ".pdf"}
MOST_IN_PICTURE = 40  # graphs, or the picture would be too tall for most programs

COLUMNS = (
    "light_curve", "label", "filter", "exposure_id", "file", "utc_mid_exposure [ISO 8601, UTC]", "jd_mid_exposure [d, JD UTC]",
    "bjd_mid_exposure [d, BJD TDB]", "relative_flux [median of the star = 1]", "relative_flux_error [1 sigma]",
    "differential_magnitude [mag, 0 = median of the star]", "error_towards_brighter [mag, 1 sigma]",
    "error_towards_fainter [mag, 1 sigma, inf = no limit]", "flags [bit mask]", "flag_meaning", "used_in_statistics", "unusual_point",
)  # fmt: skip


def _aux(exact: bool) -> list[str]:
    return [k for k in cv.AUX if exact or k not in privacy.TELLING]


def columns(exact: bool = False) -> tuple[str, ...]:
    return (*COLUMNS, *(f"{k} [{cv.AUX[k][1] or 'no unit'}]" for k in _aux(exact)))


def rows(lc: LightCurve, files: Mapping[int, str], exact: bool = False) -> list[list]:
    """Every exposure of the curve, unmeasured ones with empty fields. Airmass only if ``exact``."""
    if not exact:
        lc = privacy.curve(lc)
    n = len(lc.jd_utc_mid)
    mag, bright, faint = cv.to_magnitude(cv.array(lc.rel_flux, n), cv.array(lc.rel_flux_err, n))
    drawn = {int(i): bool(u) for i, u in zip(*(lambda p: (p.index, p.used))(cv.points(lc)), strict=True)}
    aux = {k: lc.aux[k] if len(lc.aux.get(k, ())) == n else [None] * n for k in _aux(exact)}
    odd = cv.odd_points(lc)
    out = []
    for i in range(n):
        eid = lc.exposure_ids[i]
        flags = lc.flags[i] if i < len(lc.flags) else 0
        open_ended = faint[i] == float("inf")
        out.append([
            lc.key, lc.label, lc.filter, eid, files.get(eid), jd_to_iso(lc.jd_utc_mid[i]), lc.jd_utc_mid[i],
            lc.bjd_tdb[i] if cv.has_bjd(lc) else None, lc.rel_flux[i], lc.rel_flux_err[i],
            float(mag[i]), float(bright[i]), "inf" if open_ended else float(faint[i]),
            flags, cv.flag_text(flags) if flags else "", drawn.get(i, False), i in odd, *(aux[k][i] for k in _aux(exact)),
        ])  # fmt: skip
    return out


def notes(curves: Sequence[LightCurve]) -> list[str]:
    """Provenance lines for the head of a CSV file."""
    out = [
        f"Light curves exported by {STAMP} at {now()}",
        "Provenance: file and times are observed (read from the file); relative flux, errors, magnitudes, flags and BJD are calculated "
        "from the pixels by ensemble differential photometry. Nothing is interpolated.",
        "Flagged measurements are kept. used_in_statistics = no marks those left out of statistics.",
        UNVERIFIED,
    ]
    for lc in curves:
        out.append(f"{lc.key}: {lc.label}. Time: {lc.time_note or cv.TIME_LABELS[cv.JD]}")
        if lc.comparison_stars:
            ids = " ".join(str(c.get("id")) for c in lc.comparison_stars)
            out.append(f"{lc.key}: {len(lc.comparison_stars)} heaviest comparison stars (id): {ids}")
        for p in lc.periods:
            if isinstance(p.get("period_d"), (int, float)):
                out.append(f"{lc.key}: {cv.period_text(p)}. {p.get('note', '')}")
        for m in lc.models:
            values = ", ".join(f"{k} = {number(v)}" for k, v in (m.get("params") or {}).items())
            out.append(f"{lc.key}: MODELLED, not measured, not in this table: {m.get('label', 'fitted curve')} ({values})")
    return out


def html_body(curves: Sequence[LightCurve], files: Mapping[int, str], candidate: Candidate | None) -> str:
    from . import interactive as ia

    charts = [c for lc in curves for c in ia.charts_for(lc, files, candidate if len(curves) == 1 else None)]
    parts = ["<h1>Light curves</h1>", f'<p class="dim">Exported by {ia.esc(STAMP)} at {ia.esc(now())}</p>',
             f'<p class="notice">{ia.esc(UNVERIFIED)}</p>']  # fmt: skip
    parts += [ia.chart_div(i) for i in range(len(charts))]
    parts.append("<h2>About these data</h2><ul>" + "".join(f"<li>{ia.esc(privacy.clean(n))}</li>" for n in notes(curves)[1:]) + "</ul>")
    return ia.page("Light curves", "\n".join(parts), charts)


def export_lightcurves(
    curves: Sequence[LightCurve],
    path: Path | str,
    fmt: str,
    *,
    files: Mapping[int, str] | None = None,
    candidate: Candidate | None = None,
    unit: str = cv.FLUX,
    system: str = cv.JD,
) -> Path:
    """Write one file and return its path. ``files`` maps exposure ids to file names.

    An existing file is replaced: whoever calls this has asked the user. ``candidate`` adds its transit window when a
    single curve is exported. ``unit`` and ``system`` apply to the picture formats; CSV and HTML hold all of them.
    """
    path, fmt = Path(path), fmt.lower()
    if fmt not in FORMATS:
        raise JbvbsError(f"Light curves cannot be exported as {fmt!r}.")
    if not curves:
        raise JbvbsError("There is no light curve to export.")
    files = {i: privacy.clean(name) for i, name in (files or {}).items()}
    curves = privacy.curves(curves)
    if fmt == "csv":
        held_back = "Airmass is left out and BJD is rounded to 6 decimals (0.09 s), because the observing site could be worked out from them."
        lines = [privacy.clean(n) for n in (*notes(curves), held_back)]
        text = csv_text(columns(), (privacy.clean_all(r) for lc in curves for r in rows(lc, files)), lines)
        with atomic(path) as tmp:
            write_csv(tmp, text)
    elif fmt == "html":
        with atomic(path) as tmp:
            tmp.write_text(html_body(curves, files, candidate), encoding="utf-8")
    else:
        from . import figures as fg

        if fmt == "png" and len(curves) > fg.MAX_PANELS:
            raise JbvbsError(f"One picture holds at most {fg.MAX_PANELS} light curves. Export as PDF or HTML instead.")
        one = candidate if len(curves) == 1 else None
        found = fg.panels([(lc, one) for lc in curves], system)
        if fmt == "png" and len(found) > MOST_IN_PICTURE:
            raise JbvbsError(f"One picture holds at most {MOST_IN_PICTURE} graphs, and here every star has one for each night. Export as PDF or HTML instead.")
        with atomic(path) as tmp:
            if fmt == "png":
                fg.save(fg.compose(found, unit, system), tmp, "png")
            else:
                # Pages for each star, with its transit and phase views.
                fg.save_pages((fig for lc in curves for fig in fg.sheets(lc, one, unit, system)), tmp, "Light curves")
    return path
