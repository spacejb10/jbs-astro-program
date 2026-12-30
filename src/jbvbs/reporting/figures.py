"""Still pictures of light curves (matplotlib, no screen needed). Two looks: for paper and for the application.

Rules for every figure: measurements are points with error bars, fitted curves are lines and say MODELLED, flagged
points are hollow and listed in the legend, points are never joined, and every night has a panel of its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import FigureCanvasPdf, PdfPages
from matplotlib.figure import Figure

from ..core.models import Candidate, LightCurve
from . import curves as cv
from .text import STAMP, jd_to_utc

MAX_PANELS = 12  # more would leave each panel too small to read
PER_SHEET = 4  # panels on one page
TALL, LOW = 3.3, 2.5  # inches, a panel with its legend and one night


@dataclass(frozen=True, slots=True)
class Look:
    surface: str
    ink: str
    dim: str
    grid: str
    point: str
    error: str
    flagged: str
    model: str
    window: str
    predicted: str  # what a catalogue predicts: neither measured nor fitted


# The default data palette of the application in its light and dark steps (see ui/theme.py for the dark one).
PRINT = Look("#ffffff", "#191919", "#5c5c5c", "#e4e4e4", "#257de0", "#9fc0e6", "#777777", "#d9560f", "#f47230", "#00806a")

MARKERS: dict[int, str] = dict(zip((int(b) for b in cv.FLAG_LABELS), "sXPvDd^<>", strict=True))
_RC = {
    "text.parse_math": False,  # a "$" in a file or filter name must stay a dollar sign
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "legend.frameon": False,
}


def _style(ax: Axes, look: Look) -> None:
    ax.set_facecolor(look.surface)
    ax.grid(True, color=look.grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=look.dim, labelsize=8)
    ax.ticklabel_format(useOffset=False)
    for s in ax.spines.values():
        s.set_color(look.grid)


def _offset(t: np.ndarray) -> float:
    """Whole days taken off the axis so that the digits that change can be read."""
    return float(np.floor(np.nanmin(t))) if t.size else 0.0


def _errors(p: cv.Points, rows: np.ndarray) -> np.ndarray:
    """[2, n] for matplotlib. An unlimited or unknown side is not drawn; the tables still say so."""
    e = np.vstack([p.down[rows], p.up[rows]])
    return np.where(np.isfinite(e), e, 0.0)


def draw_points(ax: Axes, p: cv.Points, t0: float, look: Look, night: cv.Night | None = None) -> None:
    """With a night only its points, but the legend still counts and names those of all nights."""
    whole, p = p, p.of(night)
    clean, n_clean = np.flatnonzero(p.flags == 0), int((whole.flags == 0).sum())
    sets: list[tuple[np.ndarray, dict[str, Any]]] = []
    if n_clean:
        sets.append((clean, {"marker": "o", "color": look.point, "mfc": look.point, "label": f"Measured ({n_clean})"}))
    main = np.array([cv.main_flag(int(f)) for f in p.flags], dtype=int)
    all_main = np.array([cv.main_flag(int(f)) for f in whole.flags], dtype=int)
    for bit, text in cv.FLAG_LABELS.items():
        rows = np.flatnonzero((p.flags != 0) & (main == int(bit)))
        if n := int(((whole.flags != 0) & (all_main == int(bit))).sum()):
            color = look.flagged if cv.is_blocking(int(bit)) else look.point
            sets.append((rows, {"marker": MARKERS[int(bit)], "color": color, "mfc": "none", "label": f"{text} ({n})"}))
    for rows, style in sets:
        ax.errorbar(p.t[rows] - t0, p.y[rows], yerr=_errors(p, rows), linestyle="none", markersize=4.5, mew=0.9,
                    ecolor=look.error, elinewidth=0.8, **style)  # fmt: skip
    odd = np.flatnonzero(p.unusual)
    if whole.unusual.any():
        ax.plot(p.t[odd] - t0, p.y[odd], linestyle="none", marker="o", markersize=10, mfc="none", mec=look.ink, mew=0.9,
                label=f"Unusual point ({int(whole.unusual.sum())})")  # fmt: skip


def draw_prediction(ax: Axes, pred: cv.Prediction | None, t0: float, look: Look, system: str = cv.JD) -> None:
    """The predicted window as an outlined band, its middle as a dashed line, and one sigma around that hatched."""
    if pred is None or (mid := pred.mid(system)) is None:
        return
    window, middle, error = pred.labels
    if w := pred.window(system):
        ax.axvspan(w[0] - t0, w[1] - t0, facecolor=(look.predicted, 0.14), edgecolor=look.predicted, lw=0.9, ls=":", zorder=0.4, label=window)
    if s := pred.spread(system):
        ax.axvspan(s[0] - t0, s[1] - t0, facecolor=(look.predicted, 0.12), edgecolor=(look.predicted, 0.7), lw=0, hatch="////",
                   zorder=0.5, label=error)  # fmt: skip
    ax.axvline(mid - t0, color=look.predicted, lw=1.4, ls="--", zorder=1.5, label=middle if w else f"{window}: {middle.lower()}")


def _dip_band(ax: Axes, dip: cv.Dip, t0: float, look: Look, shift: float = 0.0) -> None:
    how = "MODELLED" if dip.modelled else "calculated, box search"
    middle = dip.mid_jd + shift - t0
    ax.axvspan(middle - dip.duration_d / 2, middle + dip.duration_d / 2, color=look.window, alpha=0.12, lw=0,
               label=f"Possible transit window ({how})")  # fmt: skip


def _finish(ax: Axes, look: Look, unit: str, legend: bool = True) -> None:
    if unit == cv.MAG:
        ax.invert_yaxis()
    if not legend:
        return
    handles, names = ax.get_legend_handles_labels()
    if handles:
        wide = max(map(len, names)) > 60  # a named prediction needs the room of two columns
        ax.legend(fontsize=7.5, labelcolor=look.dim, loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2 if wide else 4, handletextpad=0.4)
    else:
        _empty(ax, look, "No measurements to draw")


def _empty(ax: Axes, look: Look, text: str) -> None:
    """Without data there is no scale, so no tick numbers either."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=look.dim)


def title_of(lc: LightCurve) -> str:
    return lc.label + (f", filter {lc.filter}" if lc.filter else "")


def draw_time(
    ax: Axes, lc: LightCurve, unit: str, system: str, look: Look, title: str | None = None, cand: Candidate | None = None,
    night: cv.Night | None = None,
) -> None:  # fmt: skip
    """All measurements, or those of one night on the scale of all. With a catalogue prediction nearby, that and the observed dip are marked as well."""
    p = cv.points(lc, unit, system)
    pred = cv.prediction_of(lc, cand)
    t0 = _offset(p.of(night).t)
    if night is not None:
        edge = 0.04 * (night.end - night.start) or 0.01
        ends = [night.start - edge, night.end + edge]
        if pred is not None and night == cv.nearest_night(cv.nights([lc], system), pred.mid(system)):
            ends = [min(ends[0], *(w := pred.window(system) or (pred.mid(system),))), max(ends[1], *w)]
        else:
            pred = None
        ax.set_xlim(ends[0] - t0, ends[1] - t0)
        if span := cv.span_of([p]):
            pad = 0.06 * (span[1] - span[0])
            ax.set_ylim(span[0] - pad, span[1] + pad)
    if pred is not None:
        t0 = t0 or float(np.floor(pred.mid(system) or 0.0))
        if (dip := cv.dip_of(lc, cand)) is not None:
            _dip_band(ax, dip, t0, look, cv.time_shift(lc, dip.mid_jd, system))
        draw_prediction(ax, pred, t0, look, system)
        if not p.size:
            ax.set_yticks([])
            ax.text(0.5, 0.5, "No measurements to draw", transform=ax.transAxes, ha="center", va="center", color=look.dim)
    draw_points(ax, p, t0, look, night)
    start = jd_to_utc(night.first_jd if night else float(np.nanmin(cv.times(lc)))) if p.size and np.isfinite(cv.times(lc)).any() else None
    note = f"   (starts {start:%Y-%m-%d %H:%M} UTC)" if start else ""
    ax.set_xlabel(f"{cv.TIME_LABELS[system]}, days after {t0:.0f}{note}" if p.size or t0 else cv.TIME_LABELS[system], color=look.dim)
    ax.set_ylabel(cv.Y_LABELS[unit].split(" (")[0], color=look.dim)
    title = title_of(lc) if title is None else title
    if night is not None:
        title = f"{title}\n{night.title}" if night.number == 1 else night.title
    ax.set_title(title, loc="left", color=look.ink, fontsize=10)


def draw_transit(ax: Axes, lc: LightCurve, cand: Candidate | None, unit: str, look: Look) -> bool:
    """Measurements, the possible transit window and the fitted line. False when no dip is described."""
    dip = cv.dip_of(lc, cand)
    if dip is None:
        return False
    p = cv.points(lc, unit, cv.JD)
    t0 = _offset(p.t) if p.size else float(np.floor(dip.mid_jd))
    pred = cv.prediction_of(lc, cand)
    _dip_band(ax, dip, t0, look)
    draw_prediction(ax, pred, t0, look)
    draw_points(ax, p, t0, look)
    for m in lc.models:
        t, y = cv.fitted(lc, m, unit)
        if t.size:
            ax.plot(t - t0, y, color=look.model, lw=1.8, label=f"{m.get('label', 'Fitted curve')} (MODELLED)")
    lo, hi = cv.transit_view(dip, pred)
    ax.set_xlim(lo - t0, hi - t0)
    ax.set_xlabel(f"{cv.TIME_LABELS[cv.JD]}, days after {t0:.0f}", color=look.dim)
    ax.set_ylabel(cv.Y_LABELS[unit].split(" (")[0], color=look.dim)
    ax.set_title("Possible transit: measurements and fitted model", loc="left", color=look.ink, fontsize=10)
    return True


def draw_phase(ax: Axes, lc: LightCurve, unit: str, look: Look) -> bool:
    period = cv.best_period(lc)
    if period is None:
        return False
    draw_points(ax, cv.points(lc, unit, t=cv.phases(lc, period)), 0.0, look)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Phase (each point drawn once)", color=look.dim)
    ax.set_ylabel(cv.Y_LABELS[unit].split(" (")[0], color=look.dim)
    ax.set_title(cv.period_text(period), loc="left", color=look.ink, fontsize=10)
    return True


@dataclass(frozen=True, slots=True)
class Panel:
    kind: str  # time | transit | phase
    curve: LightCurve
    candidate: Candidate | None
    night: cv.Night | None = None


def _known(lc: LightCurve, system: str) -> str:
    return system if system != cv.BJD or cv.has_bjd(lc) else cv.JD


def panels(items: Sequence[tuple[LightCurve, Candidate | None]], system: str = cv.JD, extras: bool = True) -> list[Panel]:
    """One panel per curve and night; for a single curve also its transit and phase views when they exist."""
    items = items[:MAX_PANELS]
    out = [Panel("time", lc, c, night) for lc, c in items for night in cv.nights([lc], _known(lc, system)) or [None]]
    if extras and len(items) == 1:
        lc, c = items[0]
        if cv.dip_of(lc, c):
            out.append(Panel("transit", lc, c))
        if cv.best_period(lc):
            out.append(Panel("phase", lc, c))
    return out


def figure(
    items: Sequence[tuple[LightCurve, Candidate | None]], unit: str = cv.FLUX, system: str = cv.JD, look: Look = PRINT,
    extras: bool = True,
) -> Figure:  # fmt: skip
    """Everything in one picture."""
    return compose(panels(items, system, extras), unit, system, look)


def sheets(lc: LightCurve, cand: Candidate | None, unit: str = cv.FLUX, system: str = cv.JD) -> Iterator[Figure]:
    """One curve in pictures that each fit on a page."""
    found = panels([(lc, cand)], system)
    for i in range(0, len(found), PER_SHEET):
        yield compose(found[i : i + PER_SHEET], unit, system)


def compose(found: Sequence[Panel], unit: str = cv.FLUX, system: str = cv.JD, look: Look = PRINT) -> Figure:
    # The nights of a curve share the legend below the last of them in this picture.
    named = [p.night is None or n + 1 == len(found) or found[n + 1].curve is not p.curve or found[n + 1].night is None
             for n, p in enumerate(found)] or [True]  # fmt: skip
    heights = [TALL if on else LOW for on in named]
    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=(8.2, 0.4 + sum(heights)), layout="constrained", facecolor=look.surface)
        axes = fig.subplots(len(heights), 1, squeeze=False, height_ratios=heights)[:, 0]
        for ax in axes:
            _style(ax, look)
        for ax, p, legend in zip(axes, found, named, strict=False):
            if p.kind == "time":
                draw_time(ax, p.curve, unit, _known(p.curve, system), look, cand=p.candidate, night=p.night)
            elif p.kind == "transit":
                draw_transit(ax, p.curve, p.candidate, unit, look)
            else:
                draw_phase(ax, p.curve, unit, look)
            _finish(ax, look, unit, legend)
        if not found:
            _empty(axes[0], look, "No light curves to draw")
        one = found and all(p.curve is found[0].curve for p in found)
        words = cv.prediction_text(found[0].curve, found[0].candidate) if one else ""
        fig.supxlabel(f"{STAMP}. Error bars are one sigma." + (f"\n{words}" if words else ""), fontsize=7, color=look.dim, x=0.01, ha="left")
    return fig


def save(fig: Figure, target: Path | IO[bytes], fmt: str, dpi: int = 150) -> None:
    """``fmt`` is given separately because the path may be a temporary one."""
    with matplotlib.rc_context(_RC):
        canvas = FigureCanvasPdf(fig) if fmt == "pdf" else FigureCanvasAgg(fig)
        meta = {"Creator" if fmt == "pdf" else "Software": STAMP}
        canvas.print_figure(str(target) if isinstance(target, Path) else target, format=fmt, dpi=dpi, metadata=meta, facecolor=fig.get_facecolor())


def save_pages(figures: Iterable[Figure], path: Path, title: str) -> None:
    """One PDF page per figure, drawn one at a time so that only one is in memory."""
    with matplotlib.rc_context(_RC), PdfPages(path, metadata={"Creator": STAMP, "Title": title}) as pdf:
        for fig in figures:
            pdf.savefig(fig)
