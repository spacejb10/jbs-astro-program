"""Interactive light curves in one HTML file that works without a network: plotly.js is embedded."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..core.models import Candidate, LightCurve
from ..core.store import json_safe
from . import curves as cv
from .text import STAMP, jd_to_iso, number

POINT, ERROR, FLAGGED, MODEL, INK, DIM, GRID = "#257de0", "#9fc0e6", "#777777", "#d9560f", "#191919", "#5c5c5c", "#e4e4e4"
PREDICTED = "#00806a"  # what a catalogue predicts: neither measured nor fitted
SYMBOLS = dict(
    zip(
        (int(b) for b in cv.FLAG_LABELS),
        ("square-open", "x-open", "cross-open", "triangle-down-open", "diamond-open", "diamond-tall-open",
         "triangle-up-open", "triangle-left-open", "triangle-right-open"),
        strict=True,
    )
)  # fmt: skip

# Everything is inline, so the page is forbidden to load or send anything.
POLICY = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:"

STYLE = """
:root{color-scheme:light}
body{font:15px/1.5 "Segoe UI",system-ui,Arial,sans-serif;color:#191919;background:#fff;margin:0 auto;padding:32px 24px 64px;max-width:1080px}
h1{font-size:26px;line-height:1.25;margin:0 0 4px} h2{font-size:20px;margin:44px 0 10px;padding-top:14px;border-top:1px solid #d5d5d5}
h3{font-size:16px;margin:28px 0 6px} h4{font-size:14px;margin:18px 0 4px}
p{margin:6px 0;max-width:78ch;overflow-wrap:anywhere} .dim{color:#5c5c5c} .small{font-size:13px}
.notice{border:1px solid #b9b9b9;border-radius:4px;padding:10px 14px;margin:14px 0;max-width:80ch}
.warn{color:#7a4b00} .error{color:#a32018}
ul{margin:4px 0 8px;padding-left:20px;max-width:80ch} li{margin:3px 0;overflow-wrap:anywhere}
.scroll{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:4px 14px 4px 0;border-bottom:1px solid #e4e4e4;vertical-align:top;max-width:52ch;overflow-wrap:anywhere}
th{color:#5c5c5c;font-weight:600;border-bottom-color:#b9b9b9} td.r,th.r{text-align:right}
table.facts th{border-bottom-color:#e4e4e4;font-weight:400;min-width:180px}
.chart{height:440px;margin:10px 0} nav a{margin-right:16px;white-space:nowrap} a{color:#1c62b0}
nav{position:sticky;top:0;background:#fff;padding:10px 0;margin:14px 0;border-bottom:1px solid #d5d5d5;z-index:5}
h2,h3{scroll-margin-top:72px} .mast{display:flex;align-items:center;gap:10px;font-weight:600;color:#12233c;margin:0 0 22px}
.scroll>table{min-width:100%} .scroll>table.facts{min-width:0}
@media print{nav{position:static} body{max-width:none;padding:0} h2{break-after:avoid} tr{break-inside:avoid}}
"""


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _list(a: np.ndarray) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in a]


def _hover(lc: LightCurve, i: int, files: Mapping[int, str]) -> str:
    """Plotly reads a few HTML tags in hover text, so every stored string is escaped."""
    eid = lc.exposure_ids[i] if i < len(lc.exposure_ids) else None
    f, e = lc.rel_flux[i], lc.rel_flux_err[i] if i < len(lc.rel_flux_err) else None
    flags = lc.flags[i] if i < len(lc.flags) else 0
    m, bright, faint = (float(v[0]) for v in cv.to_magnitude(cv.array([f]), cv.array([e])))
    side = "no limit" if np.isinf(faint) else f"{faint:.4f}"
    lines = [
        f"<b>{esc(files.get(eid, f'Exposure {eid}') if eid is not None else 'Unknown exposure')}</b>",
        f"{jd_to_iso(lc.jd_utc_mid[i])} UTC, JD {lc.jd_utc_mid[i]:.6f}",
        f"Relative flux {number(f)}" + (f" ± {number(e, 3)}" if e is not None else ", uncertainty not known"),
    ]
    if np.isfinite(m):
        lines.append(f"Differential magnitude {m:.4f}" + (f" (+{side} / -{bright:.4f})" if np.isfinite(bright) else ""))
    if cv.has_bjd(lc) and lc.bjd_tdb[i] is not None:
        lines.append(f"BJD (TDB) {lc.bjd_tdb[i]:.6f}")
    lines.append(f"Flags: {esc(cv.flag_text(flags))}")
    return "<br>".join(lines)


def _traces(
    lc: LightCurve, p: cv.Points, unit: str, files: Mapping[int, str], x: list[Any], shown: bool
) -> list[dict[str, Any]]:
    main = np.array([cv.main_flag(int(f)) for f in p.flags], dtype=int)
    sets = [("Measured", 0, np.flatnonzero(p.flags == 0))]
    sets += [(text, int(bit), np.flatnonzero((p.flags != 0) & (main == int(bit)))) for bit, text in cv.FLAG_LABELS.items()]
    out = []
    for name, bit, rows in sets:
        if not rows.size:
            continue
        color = FLAGGED if cv.is_blocking(bit) else POINT
        out.append({
            "type": "scatter", "mode": "markers", "name": f"{name} ({rows.size})", "visible": shown,
            "x": [x[i] for i in rows], "y": _list(p.y[rows]),
            "error_y": {"type": "data", "symmetric": False, "array": _list(p.up[rows]), "arrayminus": _list(p.down[rows]),
                        "color": ERROR, "thickness": 1, "width": 0},
            "marker": {"color": color, "size": 8, "symbol": SYMBOLS.get(bit, "circle")},
            "text": [_hover(lc, int(p.index[i]), files) for i in rows], "hovertemplate": "%{text}<extra></extra>",
            "meta": unit,
        })  # fmt: skip
    odd = np.flatnonzero(p.unusual)
    if odd.size:
        out.append({
            "type": "scatter", "mode": "markers", "name": f"Unusual point ({odd.size})", "visible": shown,
            "x": [x[i] for i in odd], "y": _list(p.y[odd]), "hoverinfo": "skip", "meta": unit,
            "marker": {"color": INK, "size": 15, "symbol": "circle-open", "line": {"width": 1}},
        })  # fmt: skip
    return out


def _axis(title: str, **more: Any) -> dict[str, Any]:
    return {"title": {"text": title}, "gridcolor": GRID, "linecolor": "#b9b9b9", "zeroline": False, "exponentformat": "none",
            "tickfont": {"color": DIM}, **more}  # fmt: skip


def _prediction_shapes(p: cv.Prediction) -> list[dict[str, Any]]:
    """The predicted window, its middle and one sigma around it, named in the legend."""
    window, middle, error = (esc(t) for t in p.labels)
    base = {"xref": "x", "yref": "paper", "y0": 0, "y1": 1, "layer": "below", "showlegend": True}
    out: list[dict[str, Any]] = []

    def band(ends: tuple[float, float], name: str, opacity: float, line: dict[str, Any]) -> None:
        a, b = (jd_to_iso(v)[:-1] for v in ends)
        out.append(base | {"type": "rect", "x0": a, "x1": b, "fillcolor": PREDICTED, "opacity": opacity, "line": line, "name": name})

    if w := p.window():
        band(w, window, 0.16, {"width": 1.5, "dash": "dot", "color": PREDICTED})
    if s := p.spread():
        band(s, error, 0.3, {"width": 0})
    at = jd_to_iso(p.mid_jd)[:-1]
    out.append(base | {"type": "line", "x0": at, "x1": at, "line": {"color": PREDICTED, "width": 2, "dash": "dash"},
                       "name": middle if w else f"{window}: {middle.lower()}"})  # fmt: skip
    return out


def chart(
    lc: LightCurve, files: Mapping[int, str], cand: Candidate | None = None, view: str = "time", night: cv.Night | None = None
) -> dict[str, Any]:
    """A plotly figure as plain data. ``view``: time | transit | phase. Buttons switch flux and magnitude.

    With a night only its points are drawn, on the brightness scale of all nights.
    """
    traces: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    period = cv.best_period(lc) if view == "phase" else None
    pred = cv.prediction_of(lc, cand) if view != "phase" else None
    words_here = night is None or night.number == 1
    if night is not None and pred is not None:
        words_here = night == cv.nearest_night(cv.nights([lc]), pred.mid_jd)
        pred = pred if words_here else None
    scales: dict[str, list[float]] = {}
    dip = cv.dip_of(lc, cand) if view == "transit" or pred else None  # beside a prediction the dip is needed too
    x_axis = _axis(cv.TIME_LABELS[cv.UTC_CLOCK], type="date")
    for unit in (cv.FLUX, cv.MAG):
        p = cv.points(lc, unit, t=cv.phases(lc, period)) if period else cv.points(lc, unit)
        if night is not None:
            if span := cv.span_of([p]):
                pad = 0.06 * (span[1] - span[0])
                scales[unit] = [span[0] - pad, span[1] + pad][:: -1 if unit == cv.MAG else 1]
            p = p.of(night)
        x = _list(p.t) if period else [jd_to_iso(v)[:-1] for v in p.t]
        traces += _traces(lc, p, unit, files, x, unit == cv.FLUX)
        for m in lc.models if dip and view == "transit" else ():
            t, y = cv.fitted(lc, m, unit)
            if t.size:
                traces.append({
                    "type": "scatter", "mode": "lines", "name": f"{esc(m.get('label', 'Fitted curve'))} (MODELLED)",
                    "x": [jd_to_iso(v)[:-1] for v in t], "y": _list(y), "line": {"color": MODEL, "width": 2},
                    "hoverinfo": "skip", "visible": unit == cv.FLUX, "meta": unit,
                })  # fmt: skip
    title = esc(lc.label) + (f", filter {esc(lc.filter)}" if lc.filter else "")
    if night is not None:
        title = f"{title}<br>{esc(night.title)}" if night.number == 1 else esc(night.title)
        edge = 0.04 * (night.end - night.start) or 0.01
        ends = [night.start - edge, night.end + edge]
        if pred:
            w = pred.window() or (pred.mid_jd, pred.mid_jd)
            ends = [min(ends[0], w[0]), max(ends[1], w[1])]
        x_axis["range"] = [jd_to_iso(v)[:-1] for v in ends]
    if period:
        x_axis = _axis("Phase (each point drawn once)", range=[0, 1])
        title = esc(cv.period_text(period))
    if dip:
        half, how = dip.duration_d / 2, "MODELLED" if dip.modelled else "calculated, box search"
        ends = [jd_to_iso(dip.mid_jd + s * half)[:-1] for s in (-1, 1)]
        shapes = [{"type": "rect", "xref": "x", "yref": "paper", "x0": ends[0], "x1": ends[1], "y0": 0, "y1": 1,
                   "fillcolor": MODEL, "opacity": 0.12, "line": {"width": 0}, "layer": "below",
                   "showlegend": True, "name": f"Possible transit window ({how})"}]  # fmt: skip
        if view == "transit":
            x_axis["range"] = [jd_to_iso(v)[:-1] for v in cv.transit_view(dip, pred)]
            title = f"Possible transit window shaded ({how})"
    if pred:
        shapes += _prediction_shapes(pred)
    if view != "phase" and words_here and (words := cv.prediction_text(lc, cand, cv.transit_view(dip, pred) if dip and view == "transit" else None)):
        title += f"<br><span style='font-size:12px;color:{DIM}'>{esc(words)}</span>"

    def button(unit: str, name: str) -> dict[str, Any]:
        axis = {"yaxis.title.text": cv.Y_LABELS[unit], "yaxis.autorange": "reversed" if unit == cv.MAG else True}
        if unit in scales:
            axis |= {"yaxis.autorange": False, "yaxis.range": scales[unit]}
        return {"label": name, "method": "update", "args": [{"visible": [t["meta"] == unit for t in traces]}, axis]}

    layout: dict[str, Any] = {
        "title": {"text": title, "x": 0, "xref": "paper", "font": {"size": 15}},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff", "font": {"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": INK},
        "margin": {"l": 70, "r": 20, "t": 64, "b": 60}, "hovermode": "closest", "dragmode": "zoom", "shapes": shapes,
        "xaxis": x_axis, "yaxis": _axis(cv.Y_LABELS[cv.FLUX]), "showlegend": True,
        "legend": {"orientation": "h", "y": -0.22, "x": 0, "font": {"color": DIM}},
        "hoverlabel": {"bgcolor": "#fff", "align": "left", "font": {"color": INK}},
        "updatemenus": [{"type": "buttons", "direction": "right", "x": 1, "xanchor": "right", "y": 1.16, "yanchor": "top",
                         "buttons": [button(cv.FLUX, "Relative flux"), button(cv.MAG, "Differential magnitude")]}],
    }  # fmt: skip
    if cv.FLUX in scales:
        layout["yaxis"]["range"] = scales[cv.FLUX]
    if not traces:
        layout["updatemenus"] = []
        for axis in ("xaxis", "yaxis"):  # without data there is no scale
            layout[axis] |= {"showticklabels": False, "showgrid": False}
        layout["annotations"] = [{"text": "No measurements to draw", "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5,
                                  "showarrow": False, "font": {"color": DIM}}]  # fmt: skip
    return {"data": traces, "layout": layout}


def charts_for(lc: LightCurve, files: Mapping[int, str], cand: Candidate | None = None) -> list[dict[str, Any]]:
    """The time view, one for each night, and the transit and phase views when the curve has them."""
    out = [chart(lc, files, cand, night=night) for night in cv.nights([lc]) or [None]]
    if cv.dip_of(lc, cand):
        out.append(chart(lc, files, cand, "transit"))
    if cv.best_period(lc):
        out.append(chart(lc, files, cand, "phase"))
    return out


def script_json(value: Any) -> str:
    """JSON that cannot close the script element or start a comment in it."""
    text = json.dumps(json_safe(value), separators=(",", ":"), allow_nan=False)
    for bad, good in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(bad, good)
    return text


def page(title: str, body: str, charts: Sequence[dict[str, Any]] = ()) -> str:
    """A complete document. ``body`` is trusted HTML holding <div class="chart" id="chart0">, chart1 and so on."""
    script = ""
    if charts:
        from plotly.offline import get_plotlyjs

        script = (
            f"<script>{get_plotlyjs()}</script>\n<script>const charts={script_json(list(charts))};\n"
            "charts.forEach((c,i)=>Plotly.newPlot('chart'+i,c.data,c.layout,"
            "{responsive:true,displaylogo:false,scrollZoom:true,modeBarButtonsToRemove:['lasso2d','select2d']}));</script>"
        )
    return (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">\n'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="generator" content="{esc(STAMP)}">\n'
        f"<title>{esc(title)}</title><style>{STYLE}</style></head>\n<body>\n{body}\n{script}\n</body></html>\n"
    )


def chart_div(n: int) -> str:
    return f'<div class="chart" id="chart{n}"></div>'
