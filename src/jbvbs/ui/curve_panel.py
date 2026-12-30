"""What the side panel of the light curves says: the selected point, the star, its period or dip, and the method."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from ..core.models import Candidate, Exposure, LightCurve, Measurement, Provenance
from ..reporting import curves as cv
from ..reporting.text import jd_to_iso
from . import format as fmt
from . import kit, theme
from .context import AppContext
from .curve_list import Entry
from .rows import RowColumn, RowsModel
from .widgets import ElidedLabel, KeyValues, NoteList, button, column, hline, label, make_table, set_prop

Pairs = list[tuple[Entry, LightCurve]]
NOTHING_CHOSEN = "None. Click a point in the graph, or use the left and right arrow keys."

STAR_COLUMNS = (
    RowColumn("Star", lambda s: str(s.get("id")), lambda s: s.get("id"), width=56,
              tip=lambda s: f"Pixel {fmt.number(s.get('x'), 5)}, {fmt.number(s.get('y'), 5)} of the reference exposure"),
    RowColumn("Share", lambda s: f"{100 * (s.get('weight') or 0):.1f} %", lambda s: s.get("weight"), right=True, width=70,
              tip=lambda _s: "How much this star counts in the average of the comparison stars"),
    RowColumn("Scatter", lambda s: "–" if fmt.missing(s.get("rms")) else f"{fmt.number(100 * s['rms'], 3)} %", lambda s: s.get("rms"),
              right=True, width=78, tip=lambda _s: "How much its own brightness scatters, calculated"),
)  # fmt: skip


def position_in(lc: LightCurve, i: int) -> tuple[float | None, float | None]:
    """Where the star lies in this exposure, when that is stored."""
    x, y = lc.aux.get("x", []), lc.aux.get("y", [])
    return (x[i], y[i]) if i < len(x) and i < len(y) and x[i] is not None and y[i] is not None else (None, None)


def magnitude_text(flux: float | None, err: float | None) -> str:
    m, bright, faint = (float(v[0]) for v in cv.to_magnitude(cv.array([flux]), cv.array([err])))
    if not math.isfinite(m):
        return "Not measured"
    if not math.isfinite(bright):
        return f"{m:.4f} mag"
    return f"{m:.4f} mag\n+{'no limit' if math.isinf(faint) else f'{faint:.4f}'} (fainter)\n-{bright:.4f} (brighter)"


class CurvePanel(QWidget):
    def __init__(self, ctx: AppContext, open_point: Callable[[], Any], open_candidate: Callable[[], Any]):
        super().__init__()
        self.ctx = ctx
        # the point
        self.point_title = ElidedLabel()
        self.point_none = label(NOTHING_CHOSEN, "dim", wrap=True)
        self.point_facts, self.point_more_facts = KeyValues(96), KeyValues(96)
        self.point_more = kit.Fold("More about this exposure", memory="curves.exposure")
        self.point_more.add(self.point_more_facts)
        self.point_open = button("Open in image viewer", open_point, icon="viewer")
        self.point_note = label(role="faint", wrap=True)
        # the star
        self.star_title = label(wrap=True, selectable=True)
        self.star_facts = KeyValues(96)
        self.star_candidate = button("Open candidate", open_candidate, "link")
        # what was found in it
        self.dip_box, self.dip_facts, self.dip_note = QWidget(), KeyValues(96), label(role="faint", wrap=True)
        self.dip_box.setLayout(column(hline(), label("Possible transit", "heading"), self.dip_facts, self.dip_note))
        self.period_box, self.period_facts, self.period_notes = QWidget(), KeyValues(96), NoteList()
        self.period_tag = kit.origin_tag(Provenance.MODELLED)
        self.period_box.setLayout(
            column(hline(), label("Period", "heading"), self.period_tag, self.period_facts, self.period_notes)
        )
        # how
        self.method = kit.Fold("How this was calculated", "", memory="curves.method")
        self.method_text = label(role="dim", wrap=True, selectable=True)
        self.method_facts = KeyValues(96)
        self.method_time = label(role="dim", wrap=True, selectable=True)
        self.comp_title = label(role="section", wrap=True)
        self.comp_model = RowsModel(STAR_COLUMNS)
        self.comp_table = make_table(self.comp_model)
        self.comp_table.setAccessibleName("Comparison stars")
        self.comp_table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for i, c in enumerate(STAR_COLUMNS):
            self.comp_table.setColumnWidth(i, c.width)
        for w in (self.method_text, self.method_time, self.method_facts, self.comp_title, self.comp_table):
            self.method.add(w)
        self.setLayout(
            column(
                label("Selected point", "heading"), self.point_none, self.point_title, self.point_facts, self.point_open, self.point_note,
                self.point_more, hline(), label("Star", "heading"), self.star_title, self.star_facts, self.star_candidate,
                self.dip_box, self.period_box, hline(), self.method, spacing=theme.S2,
            )
        )  # fmt: skip
        self.show_point(None, 0, None)
        self.show_star([])

    # ---- the point -----------------------------------------------------------------------------
    def show_point(self, lc: LightCurve | None, i: int, e: Exposure | None) -> None:
        on = lc is not None
        self.point_none.setVisible(not on)
        for w in (self.point_title, self.point_facts, self.point_more):
            w.setVisible(on)
        self.point_open.setVisible(on and self.ctx.has_page("viewer"))
        self.point_open.setEnabled(e is not None)
        self.point_note.setVisible(False)
        if lc is None:
            return
        self.point_title.setText(e.name if e else "The exposure is no longer in this dataset")
        f, err, flags = lc.rel_flux[i], lc.rel_flux_err[i], lc.flags[i]

        def aux(key: str, unit: str = "") -> str:
            v = lc.aux.get(key, [])
            value = v[i] if i < len(v) else None
            return f"{value:,.0f} {unit}" if value is not None and abs(value) >= 1000 else fmt.with_unit(value, unit, 4)

        self.point_facts.set_rows([
            ("Time", f"{fmt.date_time(jd_to_iso(lc.jd_utc_mid[i]))} UTC", "Observed: middle of the exposure, from its header"),
            ("Relative flux", fmt.measurement(Measurement("", f, "", err)), "Calculated. 1 is the star's own median brightness."),
            ("Statistics", ("Not used: " if cv.is_blocking(flags) else "Used" if not flags else "Used, but: ") + ("; ".join(cv.flag_list(flags)) if flags else ""),
             "Whether this point counts in scatter, periods and means"),
        ])  # fmt: skip
        self.point_more_facts.set_rows([
            ("Magnitude", magnitude_text(f, err), "Calculated, relative to the star's own median"),
            ("JD (UTC)", f"{lc.jd_utc_mid[i]:.6f}", "Middle of the exposure"),
            ("BJD (TDB)", f"{lc.bjd_tdb[i]:.6f}" if cv.has_bjd(lc) and lc.bjd_tdb[i] is not None else "Not available",
             "Calculated: the time at the centre of mass of the solar system"),
            ("Uncorrected", aux("raw_flux", "ADU"), "Light of the star before the comparison with other stars, in the camera's own units, calculated"),
            ("Airmass", aux("airmass"), "Calculated: how much air the light passed through, 1 is straight up"),
            ("Star size", aux("fwhm", "analysis px"), "Calculated: median width of the stars in this exposure (FWHM)"),
            ("Sky", aux("sky", "ADU"), "Calculated: brightness of the background, in the camera's own units"),
            ("Transparency", aux("zero_point"), "Calculated: comparison stars relative to their median, 1 = normal"),
        ])  # fmt: skip
        if position_in(lc, i) == (None, None):
            self.point_note.setText("The place of the star in this exposure is not stored, so the image opens without centring on it.")
            self.point_note.setVisible(True)

    # ---- the star ------------------------------------------------------------------------------
    def show_star(self, pairs: Pairs) -> None:
        one = pairs[0] if pairs else None
        cand = one[0].candidate if one else None
        self.star_facts.setVisible(one is not None)
        self.star_candidate.setVisible(cand is not None and self.ctx.has_page("candidates"))
        self.method.setVisible(one is not None)
        if one is None:
            self.star_title.setText("None chosen.")
            self.period_box.hide()
            self.dip_box.hide()
            return
        entry, lc = one
        extra = f"\nThe first of {len(pairs)} stars in the graph." if len(pairs) > 1 else ""
        self.star_title.setText((f"{entry.title}, {entry.name}" if entry.title != entry.name else entry.name) + extra)

        def percent(v: float | None) -> str:
            return "Not measured" if fmt.missing(v) else f"{100 * v:.2f} %"  # type: ignore[operator]

        # The variable-star module adjusts the noise model to stars of similar brightness. Its value is the better one.
        stored = next((m for m in cand.measurements if m.name == "Scatter expected from noise" and not fmt.missing(m.value)), None) if cand else None
        noise = percent(stored.value) if stored else percent(entry.expected)  # type: ignore[arg-type]
        noise_tip = "Modelled: the scatter to expect from the light itself and the camera" + (
            ", adjusted to stars of similar brightness" if stored else "")
        self.star_facts.set_rows([
            ("Sky position", f"RA {fmt.ra(lc.ra_deg)}\nDec {fmt.dec(lc.dec_deg)}" if lc.ra_deg is not None else fmt.NOT_RECORDED, "Calculated from the sky position of the exposures"),
            ("Measured in", f"{sum(f is not None for f in lc.rel_flux):,} of {fmt.count(len(lc.jd_utc_mid), 'exposure')}"),
            ("Scatter", percent(lc.stats.get("rms") if lc.key.endswith(":joined") else entry.rms), "Calculated: how much the brightness scatters, used points only"),
            ("From noise", noise, noise_tip),
        ])  # fmt: skip
        self._show_period(lc)
        self._show_dip(lc, cand)
        self._show_method(entry, lc)

    def _show_period(self, lc: LightCurve) -> None:
        p = cv.best_period(lc)
        self.period_box.setVisible(p is not None)
        if p is None:
            return
        self.period_facts.set_rows([
            ("Period", fmt.measurement(Measurement("", p["period_d"], "d", p.get("period_err_d")))),
            ("Rating", "Reliable" if p.get("reliable") else "Not reliable"),
            ("False alarm", fmt.number(p.get("fap"), 2), "Chance that noise alone gives a peak this high"),
            ("Method", str(p.get("method") or fmt.NOT_RECORDED)),
        ])  # fmt: skip
        self.period_notes.set_texts([str(p["note"])] if p.get("note") else [], "info" if p.get("reliable") else "warn")

    def _show_dip(self, lc: LightCurve, cand: Candidate | None) -> None:
        dip = cv.dip_of(lc, cand)
        self.dip_box.setVisible(dip is not None)
        if dip is None:
            return
        own = [m for m in cand.measurements if any(w in m.name.lower() for w in ("depth", "mid-time", "duration", "period"))] if cand else []
        rows = [(m.name, fmt.measurement(m), f"{fmt.PROVENANCE_LABELS.get(m.provenance, m.provenance)}. {m.note}") for m in own]
        origin = "Modelled" if dip.modelled else "Calculated"
        self.dip_facts.set_rows(rows or [
            ("Middle", f"{fmt.date_time(jd_to_iso(dip.mid_jd))} UTC", origin),
            ("Duration", fmt.with_unit(dip.duration_d * 24, "h", 4), origin),
            ("Depth", fmt.with_unit(None if dip.depth is None else dip.depth * 100, "%", 3), origin),
        ])  # fmt: skip
        self.dip_note.setText(
            ("The line is a fitted model, not a measurement. " if dip.modelled else "No model could be fitted. The window comes from the box search. ")
            + "A dip like this has many ordinary causes and needs to be seen again."
        )

    def _show_method(self, entry: Entry, lc: LightCurve) -> None:
        stars = lc.comparison_stars
        self.method.set_title("How this was calculated", fmt.count(len(stars), "comparison star") if stars else "")
        how = lc.stats.get("correction")
        self.method_text.setText(str(how or ""))
        self.method_text.setVisible(bool(how))
        self.method_time.setText(lc.time_note)
        self.method_time.setVisible(bool(lc.time_note))
        self.method_facts.set_rows([
            ("Result of", entry.note or fmt.NOT_RECORDED),
            ("Filter", lc.filter or fmt.NOT_RECORDED),
            ("Image plane", {"G": "Green pixels", "R": "Red pixels", "B": "Blue pixels", "mono": "All pixels"}.get(lc.plane, lc.plane)),
            ("Pixel", f"x {lc.x:.1f}, y {lc.y:.1f}" if lc.x is not None and lc.y is not None else fmt.NOT_RECORDED, "In the reference exposure"),
        ])  # fmt: skip
        self.comp_title.setText("Comparison stars with the largest share")
        self.comp_title.setVisible(bool(stars))
        self.comp_table.setVisible(bool(stars))
        self.comp_model.set_rows(stars)
        self.comp_table.setFixedHeight(theme.ROW_H * min(8, len(stars)) + 36)

    def busy(self) -> None:
        """Between two stars: nothing of the old one may stay readable as if it belonged to the new one."""
        self.show_point(None, 0, None)
        self.show_star([])
        set_prop(self.star_title, "role", None)
        self.star_title.setText("Being prepared")
