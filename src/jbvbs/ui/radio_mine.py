"""Radio, my data: opening the user's own recordings, looking at any stretch of them, and the tools. The files are only read."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QLineEdit, QWidget

from ..core.errors import JbvbsError
from ..radio import callisto, detect, examples, hydrogen, online, results
from ..radio import recording as rec
from ..radio.recording import AUDIO, CURVE, EPOCH, GRID, IQ
from . import exports, kit, theme
from .background import run
from .flare_graph import FlareGraph
from .planetary import padded, site_of
from .radio_on import simple_table
from .radio_public import PublicView, moving
from .rows import RowColumn
from .sky_events import LOCAL, UTC_TIME, when_text
from .waterfall import Waterfall, ZoomPlot
from .widgets import Columns, KeyValues, NoteList, button, clear_layout, column, label, row

if TYPE_CHECKING:
    from .radio import RadioPage

FILES = "Radio recordings (*.wav *.sigmf-meta *.sigmf-data *.sigmf *.csv *.txt *.fit *.fits *.fts *.fit.gz *.fits.gz);;All files (*)"
ASKS = {
    "kind": ("What the two channels are", "Stereo sound and IQ samples look alike in the file."),
    "axis": ("What the first column is", "The file does not say."),
    "scale": ("What the numbers are", "Decibels, or plain strength."),
    "rate": ("Samples a second", "For example 2400000"),
    "centre": ("Frequency (MHz)", "What the receiver was tuned to, for example 143.05"),
    "zone": ("The times in the file are in", "The file does not say."),
    "start": ("Beginning", "For example 2025-08-12 22:30:00"),
    "place": ("Place of the antenna", "Latitude, longitude, for example 51.5, -0.1"),
}
WITHOUT = {
    "kind": "nothing can be shown", "axis": "nothing can be shown", "scale": "nothing can be shown", "rate": "nothing can be shown", "centre": "frequencies cannot be named",
    "zone": "times cannot be trusted", "start": "it cannot be compared with public data", "place": "the hydrogen's speed cannot be corrected for the motion of the Earth",
}  # fmt: skip
NEEDED = ("kind", "axis", "scale", "rate")
OPTIONS = {
    "kind": [("", "Please choose"), (IQ, "Radio samples (IQ)"), (AUDIO, "Stereo sound")],
    "axis": [("", "Please choose"), ("time", "Time, in seconds"), ("mhz", "Frequency, in MHz"), ("speed", "Speed, in km/s")],
    "scale": [("", "Please choose"), ("db", "Decibels"), ("linear", "Plain strength")],
    "zone": [("", "Please choose"), ("utc", "UTC"), ("local", "Local time of this computer")],
}


def fill_table(table: Any, model: Any, rows: Sequence[Any]) -> None:
    """As high as its rows, up to ten of them."""
    model.set_rows(rows)
    table.setFixedHeight(theme.ROW_H * (min(len(rows), 10) + 1) + 8)


def size_text(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.1f} kB"


def length_text(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 120:
        return f"{s:.1f} s"
    m = round(s / 60)
    return f"{m} min" if m < 120 else f"{m // 60} h {m % 60} min"


def read_time(text: str, zone: str) -> float | None:
    """Julian date from "2025-08-12 22:30:00", in UTC or in the local time of this computer."""
    try:
        t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC) if zone == "utc" else t.astimezone()
    return rec.jd_of(t)


def read_pair(text: str) -> tuple[float, float] | None:
    part = text.replace("°", " ").replace(";", ",").split(",")
    try:
        a, b = (float(p) for p in part)
    except ValueError:
        return None
    return (a, b) if -90 <= a <= 90 and -360 <= b <= 360 else None


class FactsForm(QWidget):
    """Asks for what a file does not say. Nothing is filled in by itself, apart from what the name of the file seems to say, and that is marked."""

    def __init__(self, view: MyData):
        super().__init__()
        self.view = view
        self.fields: dict[str, Any] = {}
        self.start_zone = QComboBox()
        for k, t in OPTIONS["zone"][1:]:
            self.start_zone.addItem(t, k)
        self.start_zone.setAccessibleName("The beginning is given in")
        self.rows = QWidget()
        self.rows.setLayout(column(spacing=theme.S2))
        self.title = label("", "heading", wrap=True)
        self.why = label("", "dim", wrap=True)
        self.problem = label("", "error", wrap=True)
        self.problem.hide()
        self.setLayout(column(self.title, self.why, self.rows, self.problem, row(button("Use these answers", self.take, "primary"), button("I don't know the rest", lambda: self.take(True)), None), spacing=theme.S3))

    def ask(self, r: rec.Recording, everything: bool = False) -> None:
        self.start_zone.setParent(None)
        clear_layout(self.rows.layout())
        self.fields = {}
        self.problem.hide()
        missing = r.missing()
        f = r.facts
        asked = [k for k in ASKS if k in missing or (everything and k in ("centre", "start", "place") and f.kind != CURVE)]
        self.title.setText("What the file does not say" if not everything else "What is known about this recording")
        self.why.setText("Please fill in what you know. Without it, " + "; ".join(dict.fromkeys(WITHOUT[k] for k in missing)) + "." if missing else "Change what is wrong.")
        for k in asked:
            name, hint = ASKS[k]
            if k in OPTIONS:
                w: Any = QComboBox()
                for key, text in OPTIONS[k]:
                    w.addItem(text, key)
            else:
                w = QLineEdit()
                w.setPlaceholderText(hint)
                w.setMinimumWidth(230)
                w.returnPressed.connect(self.take)
            w.setAccessibleName(name)
            self.fields[k] = w
            extra: list[Any] = []
            note = "" if k not in OPTIONS else hint
            if k == "centre":
                w.setText(f"{f.centre / 1e6:.6f}".rstrip("0").rstrip(".") if f.centre is not None else "")
                if f.centre is None and "centre" in r.hints:
                    w.setText(f"{r.hints['centre'] / 1e6:.6f}".rstrip("0").rstrip("."))
                    note = "From the name of the file. Please check."
            if k == "start":
                jd = f.start if f.start is not None else r.hints.get("start")
                if jd is not None:
                    w.setText(results.utc(jd)[:19].replace("T", " "))
                    self.start_zone.setCurrentIndex(0)
                    note = "" if f.start is not None else "From the name of the file. Please check, also whether it is UTC."
                extra = [self.start_zone]
                self.start_zone.show()
            if k == "place":
                if f.place is not None:
                    w.setText(f"{f.place[0]:g}, {f.place[1]:g}")
                extra = [button("Use my place", self._mine)]
            text = label(name)
            text.setMinimumWidth(190)
            self.rows.layout().addLayout(row(text, w, *extra, label(note, "dim"), None))  # type: ignore[attr-defined]

    def _mine(self) -> None:
        site = site_of(self.view.page.ctx)()
        if site is None:
            self._say("No place is set in Settings yet.")
        else:
            self.fields["place"].setText(f"{site[0]:g}, {site[1]:g}")

    def _say(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.setVisible(bool(text))

    def take(self, unknown: bool = False) -> None:
        r = self.view.recording
        if r is None:
            return
        f = replace(r.facts)
        x = r.x
        for k, w in self.fields.items():
            if k in OPTIONS:
                v = w.currentData()
                if not v:
                    if k in NEEDED or not unknown:
                        return self._say(f"Please choose: {ASKS[k][0].lower()}.")
                    v = "utc" if k == "zone" else v
                if k == "zone":
                    if f.start is not None and v == "local":  # written as if it were UTC until now
                        naive = datetime.fromtimestamp((f.start - EPOCH) * 86400, UTC).replace(tzinfo=None)
                        f.start = rec.jd_of(naive.astimezone())
                    if unknown and not w.currentData():
                        f.start = None  # a time that may be hours off is worse than none
                setattr(f, k, v)
                continue
            text = w.text().strip()
            if not text:
                if k in NEEDED:
                    return self._say(f"Without this nothing can be shown: {ASKS[k][0].lower()}.")
                if not unknown and k in r.missing():
                    return self._say(f"Still empty: {ASKS[k][0].lower()}. If you don't know it, press \"I don't know the rest\".")
                setattr(f, k, None)
                continue
            if k in ("rate", "centre"):
                try:
                    v = float(text.replace(",", "."))
                except ValueError:
                    v = 0.0
                if not 0 < v < 1e12:
                    return self._say(f"This must be a number: {ASKS[k][0].lower()}.")
                setattr(f, k, v * 1e6 if k == "centre" else v)
            elif k == "start":
                jd = read_time(text, self.start_zone.currentData())
                if jd is None or jd > self.view.page.now() + 1:
                    return self._say("Enter the beginning as 2025-08-12 22:30:00.")
                f.start = jd
            else:
                pair = read_pair(text)
                if pair is None:
                    return self._say("Enter the place as latitude, longitude, for example 51.5, -0.1.")
                f.place = pair
        r.facts, r.x = f, x
        self._say("")
        self.view.answered()


class MyData(PublicView):
    def __init__(self, page: RadioPage):
        self.recording: rec.Recording | None = None
        self.look: rec.Look | None = None
        self.example: examples.Example | None = None
        self.settled = False  # the questions were answered, or the user does not know
        self.result: tuple[str, Sequence[str], list[Sequence[Any]], list[str]] | None = None  # (title, columns, rows, notes) for the CSV
        self._span: tuple[float, float] | None = None
        self._progress = [0.0]
        self._what = ""
        self._look_turn = 0

        self.intro = label("Open a recording you made, or try a real one that others made public. Your file is only read, never changed, and never leaves this computer.", wrap=True)
        self.open_button = button("Open a recording", self.choose, "primary")
        self.try_button = kit.menu_button("Try an example", [(f"{e.title} ({e.size})", lambda k=e.key: self.try_example(k)) for e in examples.EXAMPLES])
        self.export_button = kit.menu_button("Export")
        self._fill_export()
        self.kinds = KeyValues(190)
        self.kinds.set_rows([
            ("Sound", "WAV, from any receiver or program, for example with meteor echoes"), ("Radio samples (IQ)", "WAV from SDR programs, and SigMF"),
            ("Spectra over time", "CSV from rtl_power, CSV tables with a column for each frequency, and FITS as from e-CALLISTO"),
            ("One spectrum or curve", "CSV with two columns, and FITS"), ("Size", "Any. Files of many gigabytes are read in pieces"),
        ])  # fmt: skip
        self.recent = QWidget()
        self.recent.setLayout(column(spacing=theme.S1))
        self.empty = padded(label("What can be opened", "heading"), self.kinds, self.recent)

        self.title = label("", "heading", wrap=True)
        self.about = label("", "dim", wrap=True)
        self.shows = label("", "strong", wrap=True)
        self.change = button("Change these facts", lambda: self._ask_facts(True), "link")
        self.form = FactsForm(self)
        self.picture = Waterfall("Strength by frequency and time")
        self.picture.plot.setFixedHeight(320)
        self.picture.looked.connect(self._zoomed)
        self.changes = QCheckBox("Show only what changes")
        self.changes.setToolTip("Takes the usual level of each frequency away, so that short signals stand out and steady ones fade")
        self.changes.toggled.connect(lambda _on: self._draw(True))
        self.picture.controls.layout().insertWidget(6, self.changes)
        self.share = label("", "dim", wrap=True)
        self.spectrum, self.strength = ZoomPlot(False), ZoomPlot(True)
        self.spectrum.setAccessibleName("Average strength of each frequency in the stretch above")
        self.strength.setAccessibleName("Strength at each moment in the stretch above")
        for g in (self.spectrum, self.strength):
            g.setFixedHeight(210)
        self.curve = ZoomPlot(False)
        self.curve.setAccessibleName("The measurements in the file")
        self.curve.setFixedHeight(320)
        self.graphs = Columns(padded(label("Spectrum", "heading"), self.spectrum), padded(label("Signal over time", "heading"), self.strength))

        self.tools = {
            "meteors": button("Count meteor echoes", self.count_echoes, tip="Looks for short rises above the noise in the whole recording"),
            "hydrogen": button("Find the hydrogen line", self.find_hydrogen, tip="Averages the whole recording and turns frequency into speed"),
            "interference": button("Mark interference", self.mark_interference, tip="Marks steady lines and broad bursts in the stretch on screen"),
            "compare": button("Compare with public data", self.compare, tip="Shows what a station of e-CALLISTO recorded at the same time, and the Sun's X-rays"),
        }  # fmt: skip
        self.tool_note = label("", "dim", wrap=True)
        self.tool_box = padded(label("Tools", "heading"), row(*self.tools.values(), None), self.tool_note)
        self.found_title = label("", "heading", wrap=True)
        self.found_answer = label("", "strong", wrap=True)
        self.found = QWidget()
        self.found.setLayout(column(spacing=theme.S3))
        self.causes_title = label("What else looks like this", "heading")
        self.causes = NoteList()
        self.found_box = padded(self.found_title, self.found_answer, self.found, self.causes_title, self.causes)
        self.saved = exports.SavedNote()
        self.credit = label("", "dim", wrap=True)
        self.shown = QWidget()
        self.shown.setLayout(column(padded(self.title, self.about, row(self.change, None), self.shows, spacing=theme.S2), padded(self.form), padded(self.picture, self.share), padded(self.curve),
                                    self.graphs, self.tool_box, self.found_box, padded(self.credit), spacing=0))  # fmt: skip
        super().__init__(page, padded(self.intro, row(self.open_button, self.try_button, self.export_button, None), self.saved), self.empty, self.shown)
        self._tick = QTimer(self, interval=250)
        self._tick.timeout.connect(self._say_progress)
        self.shown.hide()
        self.export_button.hide()
        self._fill_recent()

    def foot(self) -> str:
        r = self.recording
        return "Your recordings stay on this computer." if r is None else f"{r.name}. Only read, never changed."

    # ---- opening ---------------------------------------------------------------------------------
    def _fill_recent(self) -> None:
        clear_layout(self.recent.layout())
        paths = [Path(p) for p in kit.recall("radio.recent", []) if isinstance(p, str)]
        if paths:
            self.recent.layout().addWidget(label("Opened before", "heading"))  # type: ignore[union-attr]
        for p in paths[:5]:
            self.recent.layout().addWidget(button(p.name, lambda q=p: self.open(q), "link", tip=str(p)))  # type: ignore[union-attr]

    def choose(self) -> None:
        old = kit.recall("radio.recent", [])
        start = str(Path(old[0]).parent) if old else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open a radio recording", start, FILES)
        if path:
            self.open(Path(path))

    def open(self, path: Path) -> None:
        def work(_client: Any) -> rec.Recording:
            r = rec.open_file(path)
            r.said.append(("answers", "1")) if results.recall(r) else None
            return r

        self.ask(f"Opening {path.name}.", work, lambda r: self._opened(r, None))

    def try_example(self, key: str = "sun") -> None:
        e = next(x for x in examples.EXAMPLES if x.key == key)

        def work(client: Any) -> rec.Recording:
            _, path = examples.fetch(client, key)
            r = rec.open_file(path)
            for k, v in e.facts.items():
                if hasattr(r.facts, k):
                    setattr(r.facts, k, v)
            if key == "meteor":  # the program that made it names each file after its beginning, in UTC
                r.facts.start = r.hints.get("start")
            return r

        self.ask(f"Fetching the example, {e.size}, once.", work, lambda r: self._opened(r, e), lambda: self.try_example(key))

    def _opened(self, r: rec.Recording, e: examples.Example | None) -> None:
        self.recording, self.example, self.look, self.result, self._span = r, e, None, None, None
        answered = ("answers", "1") in r.said
        r.said = [s for s in r.said if s[0] != "answers"]
        if e is None:
            old = [p for p in kit.recall("radio.recent", []) if p != str(r.path)]
            kit.remember("radio.recent", [str(r.path), *old][:5])
        self.changes.blockSignals(True)
        self.changes.setChecked(bool(e and e.facts.get("changes")))
        self.changes.blockSignals(False)
        self.settled = e is not None or answered or not r.missing()
        self.empty.hide()
        self.shown.show()
        self.export_button.show()
        self.found_box.hide()
        self.saved.hide()
        self.picture.mark([])
        self.shows.setText(e.shows if e else "")
        self.shows.setVisible(e is not None)
        self.credit.setText(f"Source: {e.credit}" if e else "")
        self.credit.setVisible(e is not None)
        self.page.say_foot()
        self._show_all()

    def _ask_facts(self, everything: bool = False) -> None:
        if self.recording is not None:
            self.form.ask(self.recording, everything)
            self.form.show()
            self.verticalScrollBar().setValue(0)

    def answered(self) -> None:
        r = self.recording
        assert r is not None
        self.settled = True
        try:
            results.remember(r)
        except OSError as exc:
            self.message.show_message("warn", f"Your answers could not be stored. {exc}")
        self.look, self._span = None, None
        self.found_box.hide()
        self.picture.mark([])
        self._show_all()

    def _show_all(self) -> None:
        r = self.recording
        assert r is not None
        blocked = [k for k in r.missing() if k in NEEDED]
        ready = not blocked and self.settled
        self.form.setVisible(not ready)
        if not ready:
            self.form.ask(r)
        self._describe()
        self.verticalScrollBar().setValue(0)
        for w in (self.picture, self.share, self.graphs):
            w.setVisible(ready and r.facts.kind != CURVE)
        self.curve.setVisible(ready and r.facts.kind == CURVE)
        self.tool_box.setVisible(ready)
        self.change.setVisible(ready)
        if ready:
            self._offer()
            if r.facts.kind == CURVE:
                self._draw_curve()
            else:
                self._read(None)

    def _describe(self) -> None:
        r = self.recording
        assert r is not None
        f = r.facts
        self.title.setText(self.example.title if self.example else r.name)
        parts = [rec.KINDS.get(f.kind, "Two channels"), r.form, size_text(r.size)]
        if r.seconds:
            parts.append(length_text(r.seconds))
        if f.rate:
            parts.append(f"{f.rate:,.0f} samples a second")
        if f.centre is not None:
            parts.append(f"{f.centre / 1e6:.9g} MHz")
        if f.start is not None:
            parts.append(f"{when_text(f.start, self.zone)} {self._zone_words()}")
        elif f.kind != CURVE or f.axis == "time":
            parts.append("Beginning not known")
        parts.append("Place known" if f.place else "Place not known")
        self.about.setText(". ".join(parts) + "." + "".join(f" {a}: {b}." for a, b in r.said if a in ("Station", "Description", "Time", "Steps of frequency")))

    def _zone_words(self) -> str:
        return "UTC" if self.zone == UTC_TIME else "local time"

    def _offer(self) -> None:
        r = self.recording
        assert r is not None
        f = r.facts
        why = {
            "meteors": "" if f.kind in (AUDIO, IQ) else "Counting echoes needs sound or IQ samples.",
            "hydrogen": self._no_hydrogen(),
            "interference": "" if f.kind != CURVE else "Marking interference needs spectra over time.",
            "compare": "" if f.start is not None else "Comparing needs the time of the beginning. Use Change these facts.",
        }
        for k, b in self.tools.items():
            b.setEnabled(not why[k])
        self.tool_note.setText(" ".join(w for w in why.values() if w))
        self.tool_note.setVisible(any(why.values()))

    def _no_hydrogen(self) -> str:
        r = self.recording
        assert r is not None
        f = r.facts
        if f.kind == CURVE:
            fine = f.axis == "speed" or (f.axis == "mhz" and r.x is not None and detect.covers_hydrogen(r.x * 1e6))
        elif f.kind == GRID:
            fine = detect.covers_hydrogen(r.grid[2] * 1e6)
        else:
            low, high = rec.span(r)
            fine = f.kind == IQ and f.centre is not None and detect.covers_hydrogen(np.array([low, high]))
        return "" if fine else "The hydrogen line needs a recording that covers 1420.4 MHz."

    # ---- looking ---------------------------------------------------------------------------------
    def _scale(self) -> tuple[float, str, str]:
        """(Hz in one step of the axis, its name, its unit)"""
        r = self.recording
        assert r is not None
        if r.facts.kind == AUDIO:
            return 1.0, "Tone (Hz)", "Hz"
        if r.facts.kind == IQ and r.facts.centre is None:
            return 1e3, "Away from the middle (kHz)", "kHz"
        return 1e6, "Frequency (MHz)", "MHz"

    def _zero(self) -> float:
        """What the time axis shows at the beginning of the recording."""
        r = self.recording
        assert r is not None
        return 0.0 if r.facts.start is None else (r.facts.start - EPOCH) * 86400

    def _read(self, span: tuple[float, float] | None) -> None:
        """A picture of a stretch, or of all of it."""
        r = self.recording
        assert r is not None
        self._look_turn += 1
        turn = self._look_turn
        wanted = lambda: turn == self._look_turn and self.recording is r  # noqa: E731
        if span is None:
            self.share.setText("Reading the recording.")

        def done(k: rec.Look | None) -> None:
            if not wanted():
                return
            if k is None:
                self.share.setText("This stretch holds nothing that can be shown.")
                return
            self.look, self._span = k, span
            self._draw(span is not None)

        def failed(exc: Exception) -> None:
            if wanted():
                self.say_plain("warn", f"The recording could not be read. {exc}")

        run(self, lambda: rec.look(r, *(span or (0.0, None)), wanted=wanted), done, failed)

    def say_plain(self, kind: str, text: str) -> None:
        self.message.show_message(kind, text)

    def _zoomed(self, a: float, b: float) -> None:
        r = self.recording
        if r is None or r.facts.kind == CURVE or r.seconds is None:
            return
        zero = self._zero()
        a, b = max(a - zero, 0.0), min(b - zero, r.seconds)
        now = self._span or (0.0, r.seconds)
        if b - a <= 0 or (abs(a - now[0]) + abs(b - now[1])) < 0.02 * (now[1] - now[0]):
            return
        self._read(None if b - a > 0.98 * r.seconds else (a, b))

    def _draw(self, keep: bool = False) -> None:
        k, r = self.look, self.recording
        if k is None or r is None:
            return
        unit, name, short = self._scale()
        zero, utc = self._zero(), self.zone == UTC_TIME
        plain = r.facts.start is None
        for axis in (self.picture.plot.dates, self.strength.dates):
            assert axis is not None
            axis.plain, axis.utcOffset = plain, 0 if utc else None
        when = "Seconds from the beginning" if plain else self._zone_words().capitalize().replace("Utc", "UTC")
        db = k.db
        if self.changes.isChecked():
            db = db - np.nanmedian(np.where(np.isfinite(db), db, np.nan), axis=1, keepdims=True) if np.isfinite(db).any(axis=1).all() else db - np.nan_to_num(np.nanmedian(db))
        self.picture.high_unit = short
        steps = r.form.startswith("FITS")
        self.picture.show_image(db, (zero + k.t0, zero + k.t1), (k.low / unit, k.high / unit), when, name, "steps" if steps else "dB", utc, keep)
        self.share.setText(
            ("Brighter is stronger. Everything in this stretch was read." if k.share > 0.97 else f"Brighter is stronger. This picture was made from {max(k.share * 100, 0.1):.2g} % of this stretch, evenly spread. Zoom in to see all of it.")
            + " Drag to move, Ctrl and the mouse wheel to zoom.")  # fmt: skip
        level = "Strength (receiver's steps)" if steps else "Strength (dB)"
        for g, x, y, xl in ((self.spectrum, k.hz / unit, k.spectrum(), name), (self.strength, zero + k.times, k.strength(), when)):
            g.clear()
            theme.style_plot(g, xl, level)
            g.plot(x, y, pen=theme.data_pen(theme.PLOT_SERIES[0], 1.5), connect="finite")
            g.getViewBox().setLimits(xMin=float(x[0]), xMax=float(x[-1]))
            good = y[np.isfinite(y)]
            if good.size:
                # an edge of the band or a single spike must not flatten everything else; zooming out still shows it
                a, b = float(np.percentile(good, 1)), float(good.max())
                if g is self.spectrum:
                    b = min(b, float(np.percentile(good, 99)) + 1.5 * (float(np.percentile(good, 99)) - a) + 0.5)
                g.getViewBox().setRange(xRange=(float(x[0]), float(x[-1])), yRange=(a - 0.05 * (b - a) - 0.01, b + 0.08 * (b - a) + 0.01), padding=0)

    def _draw_curve(self) -> None:
        r = self.recording
        assert r is not None and r.x is not None and r.y is not None
        self.curve.clear()
        name = {"time": "Seconds from the beginning", "mhz": "Frequency (MHz)", "speed": "Speed (km/s)"}[r.facts.axis]
        theme.style_plot(self.curve, name, r.labels[1] or "Strength")
        self.curve.plot(r.x, r.y, pen=theme.data_pen(theme.PLOT_SERIES[0], 1.5), connect="finite")
        self.curve.getViewBox().setLimits(xMin=float(r.x[0]), xMax=float(r.x[-1]))
        self.curve.getViewBox().autoRange(padding=0.03)

    def fill(self) -> None:
        if self.recording is not None and self.shown.isVisibleTo(self):
            self._describe()
            self._draw(True)

    # ---- tools -----------------------------------------------------------------------------------
    def _work(self, what: str, work: Callable[[Callable[[float], None], Callable[[], bool]], Any], done: Callable[[Any], None]) -> None:
        r = self.recording
        self._progress[0], self._what = 0.0, what
        turn = [0]

        def step(share: float) -> None:
            self._progress[0] = share

        def wanted() -> bool:
            return turn[0] == self._turn and self.recording is r

        def finish(value: Any) -> None:
            self._tick.stop()
            if value is None:
                self.say_plain("warn", "The recording is too short, or too little of it could be read, for this.")
            else:
                done(value)

        self.ask(what, lambda _client: work(step, wanted), finish)
        turn[0] = self._turn
        self._begun = time.monotonic()
        self._tick.start()

    def _say_progress(self) -> None:
        if not self.busy:
            self._tick.stop()
        elif self._progress[0] > 0 and time.monotonic() - self._begun > 1:
            self.message.show_message("info", f"{self._what} {self._progress[0] * 100:.0f} %", ("Stop", self._stop), closable=False)

    def _stop(self) -> None:
        self.give_up()
        self._tick.stop()
        self.message.hide()

    def _show_found(self, title: str, answer: str, causes: str, *parts: QWidget) -> None:
        self.found_title.setText(title)
        self.found_answer.setText(answer)
        clear_layout(self.found.layout())
        for w in parts:
            self.found.layout().addWidget(w)  # type: ignore[union-attr]
        self.found.setVisible(bool(parts))
        self.causes.set_texts(detect.CAUSES.get(causes, ()))
        self.causes_title.setVisible(bool(causes))
        self.causes.setVisible(bool(causes))
        self.found_box.show()
        QTimer.singleShot(50, lambda: self.verticalScrollBar().setValue(self.shown.y() + self.found_box.y() - 60))

    def _moment(self, seconds: float) -> str:
        r = self.recording
        assert r is not None
        if r.facts.start is None:
            return f"{seconds:.2f} s"
        t = datetime.fromtimestamp(self._zero() + seconds, UTC)
        return f"{(t.astimezone() if self.zone == LOCAL else t):%H:%M:%S}.{t.microsecond // 100000}"

    def count_echoes(self) -> None:
        r = self.recording
        assert r is not None
        self._work("Looking for echoes.", lambda step, wanted: detect.echoes(r, step=step, wanted=wanted), self._have_echoes)

    def _have_echoes(self, e: detect.Echoes) -> None:
        unit, name, short = self._scale()
        low, high = e.range()
        n = e.count
        others = len(e.found) - n
        answer = f"{n} possible meteor echo{'es' if n != 1 else ''} in {length_text(e.seconds)}."
        if e.seconds >= 600:
            answer += f" That is about {e.hourly:.0f} an hour. By the chance of counting alone it could be {low:.0f} to {high:.0f}."
        else:
            answer += f" For a rate, record at least ten minutes: from this little it could be anything from {low:.0f} to {high:,.0f} an hour."
        if others:
            answer += f" {others} other signal{'s were' if others != 1 else ' was'} left out of the count."
        table, model = simple_table("Signals found", (
            RowColumn("When", lambda x: self._moment(x.at), lambda x: x.at, width=130),
            RowColumn("Lasted", lambda x: f"{x.length:.2f} s", lambda x: x.length, right=True, width=90),
            RowColumn(name.split(" (")[0], lambda x: f"{x.hz / unit:.6g} {short}", lambda x: x.hz, right=True, width=130),
            RowColumn("Above the noise", lambda x: f"{x.db:.0f} dB", lambda x: x.db, right=True, width=130),
            RowColumn("Probably", lambda x: detect.WORDS[x.kind], width=430),
        ), 150)  # fmt: skip
        fill_table(table, model, e.found)
        zero = self._zero()

        def go(i: Any) -> None:
            x = model.rows[i.row()]
            self.picture.go_to(zero + max(x.at - 2, 0), zero + x.at + x.length + 2)
            self.verticalScrollBar().setValue(self.shown.y() + self.picture.y())

        table.clicked.connect(go)
        table.activated.connect(go)
        note = label("Click one to see it in the picture. Only signals clearly above the noise count, so faint echoes are missed. Signals that last longer than half a minute are never counted, and not always listed.", "dim", wrap=True)
        self._show_found("Possible meteor echoes", answer, "meteors", *((table, note) if e.found else (note,)))
        self.picture.mark([pg.InfiniteLine(zero + x.at, 90, pen=theme.data_pen(theme.PLOT_SERIES[1 if x.kind == detect.ECHO else 5], 1.5, True)) for x in e.found[:300]])
        self.result = ("Possible meteor echoes", ("seconds", "time_utc", "length_s", "frequency_hz", "above_noise_db", "probably"),
                       [(round(x.at, 3), self._utc(x.at), round(x.length, 3), round(x.hz, 1), round(x.db, 1), detect.WORDS[x.kind]) for x in e.found],
                       [answer, *(f"Looks alike: {c}" for c in detect.CAUSES["meteors"])])  # fmt: skip

    def _utc(self, seconds: float) -> str:
        r = self.recording
        assert r is not None
        return "" if r.facts.start is None else results.utc(r.facts.start + seconds / 86400)

    def find_hydrogen(self) -> None:
        r = self.recording
        assert r is not None

        def work(step: Any, wanted: Any) -> tuple[np.ndarray, np.ndarray, float] | None:
            if r.facts.kind == CURVE:
                assert r.x is not None and r.y is not None
                x = hydrogen.REST * 1e6 * (1 - r.x / hydrogen.LIGHT) if r.facts.axis == "speed" else r.x * 1e6
                order = np.argsort(x)
                y = r.y[order]
                return x[order], y + max(0.0, -float(y.min())) + (np.ptp(y) if y.min() <= 0 else 0), 0.0
            if r.facts.kind == GRID:
                k = rec.look(r, wanted=wanted)
                return None if k is None else (k.hz, 10 ** (k.spectrum() / 10), k.t1 - k.t0)
            a = detect.average(r, step=step, wanted=wanted)
            return None if a is None else (a.hz, a.power, a.seconds)

        self._work("Averaging the recording.", work, self._have_hydrogen)

    def _have_hydrogen(self, found: tuple[np.ndarray, np.ndarray, float]) -> None:
        self._average = found
        r = self.recording
        assert r is not None
        self.aim = QLineEdit(f"{r.facts.aim[0]:g}, {r.facts.aim[1]:g}" if r.facts.aim else "")
        self.aim.setPlaceholderText("Right ascension, declination in degrees")
        self.aim.setAccessibleName("Where the antenna pointed")
        self.aim.setMinimumWidth(270)
        self.aim.returnPressed.connect(self._aimed)
        self.line_note = label("", "dim", wrap=True)
        self.line_graph = ZoomPlot(False)
        self.line_graph.setFixedHeight(260)
        self.line_graph.setAccessibleName("Possible hydrogen signal against speed")
        box = QWidget()
        box.setLayout(column(self.line_graph, row(label("Where the antenna pointed", "dim"), self.aim, button("Correct the speed", self._aimed), None), self.line_note, spacing=theme.S2))
        self._show_found("Possible hydrogen line", "", "hydrogen", box)
        self._draw_line()

    def _aimed(self) -> None:
        r = self.recording
        assert r is not None
        part = self.aim.text().replace("°", "").split(",")
        try:
            ra, dec = (float(p) for p in part)
        except ValueError:
            ra, dec = 0.0, 99.0
        if not (0 <= ra <= 360 and -90 <= dec <= 90):
            self.line_note.setText("Enter two numbers in degrees, for example 308.0, 41.3 for Cygnus.")
            return
        r.facts.aim = (ra, dec)
        self._draw_line()

    def _draw_line(self) -> None:
        r = self.recording
        assert r is not None
        f = r.facts
        hz, power, seconds = self._average
        correct = detect.to_lsr(f.start, f.place, *f.aim) if f.start is not None and f.place and f.aim else None
        k = detect.line(hz, power, f.centre if f.kind == IQ else None, correct)
        g = self.line_graph
        g.clear()
        theme.style_plot(g, "Speed (km/s): towards us on the left, away on the right", "Above the receiver's level (%)")
        g.plot(k.speed, k.excess * 100, pen=theme.data_pen(theme.PLOT_SERIES[0]), connect="finite", antialias=True)
        g.addItem(pg.InfiniteLine(0, 90, pen=pg.mkPen(theme.PLOT_AXIS, width=1)))
        good = k.excess[np.isfinite(k.excess)] * 100
        if good.size:
            g.getViewBox().setRange(xRange=(max(float(k.speed[0]), -350.0), min(float(k.speed[-1]), 350.0)), yRange=(float(good.min()) * 1.1 - 1e-3, max(float(good.max()) * 1.3, 5 * k.noise * 100)), padding=0)
        for v, e in k.peaks:
            t = pg.TextItem(f"{v:+.0f}", color=theme.PLOT_TEXT, anchor=(0.5, 1))
            t.setPos(v, e * 100)
            g.addItem(t)
        if k.peaks:
            v, e = k.peaks[0]
            answer = f"Something rises {e * 100:.1f} % above the receiver's level, {e / k.noise:.0f} times the noise. If it is hydrogen, it {moving(v)}."
        else:
            answer = "No line stands out clearly from the noise. A longer recording, or the antenna on the Milky Way, may show it."
        self.found_answer.setText(answer)
        missing = [w for w, ok in (("the time", f.start is not None), ("the place", bool(f.place)), ("where the antenna pointed", bool(f.aim))) if not ok]
        self.line_note.setText(
            f"Corrected by {correct:+.1f} km/s for the motion of the Earth and the Sun, so it can be compared with the Hydrogen map." if correct is not None
            else f"Speeds are relative to your antenna. The motion of the Earth can shift them by up to about 50 km/s. To correct that, {' and '.join(missing)} must be known.")  # fmt: skip
        # The exact correction would tell where the antenna stood, so the saved speeds use it to 0.1 km/s, as shown above.
        shift = round(correct, 1) - correct if correct is not None else 0.0
        self.result = ("Possible hydrogen line", ("speed_km_s", "above_receiver_level"), [(round(float(a) + shift, 3), float(b)) for a, b in zip(k.speed, k.excess, strict=True) if np.isfinite(b)],
                       [answer, f"Averaged over {seconds:.1f} s" if seconds else "One spectrum", "Speed relative to the stars near the Sun (LSR)" if correct is not None else "Speed relative to the antenna",
                        *(f"Looks alike: {c}" for c in detect.CAUSES["hydrogen"])])  # fmt: skip

    def mark_interference(self) -> None:
        r, k = self.recording, self.look
        if r is None or k is None:
            return
        centre = r.facts.centre or 0.0
        marks = detect.interference(k, centre if r.facts.kind == IQ else None)
        unit, _name, short = self._scale()
        zero = self._zero()
        where = lambda m: self._moment(m.low) if m.kind == "broad" else f"{(m.low + m.high) / 2 / unit:.6g} {short}"  # noqa: E731
        items = []
        for m in marks:
            a, b, way = (zero + m.low, zero + m.high, "vertical") if m.kind == "broad" else (m.low / unit, m.high / unit, "horizontal")
            c = pg.mkColor(theme.PLOT_SERIES[1])
            c.setAlpha(70)
            items.append(pg.LinearRegionItem((a, b), way, brush=c, pen=theme.data_pen(theme.PLOT_SERIES[1], 1), movable=False))
        self.picture.mark(items)
        n = len(marks)
        answer = f"{n} place{'s look' if n != 1 else ' looks'} like interference in the stretch on screen, marked in the picture." if n else "Nothing in the stretch on screen looks like interference."
        parts: list[QWidget] = []
        if marks:
            table, model = simple_table("Possible interference", (
                RowColumn("Kind", lambda m: m.words, width=260), RowColumn("Where", where, lambda m: m.low, width=190),
                RowColumn("Stands out by", lambda m: f"{m.db:.1f} {'steps' if r.form.startswith('FITS') else 'dB'}", lambda m: m.db, right=True, width=120),
            ), 150)  # fmt: skip
            fill_table(table, model, marks)
            parts.append(table)
        self._show_found("Possible interference", answer, "interference", *parts)
        self.result = ("Possible interference", ("kind", "from_hz", "to_hz", "from_s", "to_s", "stands_out_db"),
                       [(m.words, *(("", "", round(m.low, 3), round(m.high, 3)) if m.kind == "broad" else (round(m.low, 1), round(m.high, 1), "", "")), round(m.db, 1)) for m in marks],
                       [answer, *(f"Looks alike: {c}" for c in detect.CAUSES["interference"])])  # fmt: skip

    # ---- public data of the same time --------------------------------------------------------------
    def compare(self) -> None:
        r = self.recording
        assert r is not None and r.facts.start is not None
        start = r.facts.start
        end = start + (r.seconds or 0.0) / 86400
        own = dict(r.said).get("Station", "").lower()
        now = self.page.now()

        def work(client: Any) -> dict[str, Any]:
            from ..solar import online as solar

            day = datetime.fromordinal(int(start - 1721424.5)).date()
            out: dict[str, Any] = {"bursts": [], "problems": []}
            try:
                for b in online.bursts(client, day.year, day.month).data:
                    d = datetime.strptime(b[0], "%Y%m%d").date().toordinal() + 1721424.5
                    if d + b[1] / 24 <= end + 1 / 1440 and d + b[2] / 24 + 1 / 1440 >= start:
                        out["bursts"].append(b)
            except JbvbsError as exc:
                out["problems"].append(str(exc))
            client.check()
            middle = min(start + (end - start) / 2, start + 7 / 1440)
            if out["bursts"]:  # the moment where there is something to see
                b = out["bursts"][0]
                middle = min(max(_begin(b) + 0.5 / 1440, start), end)
            try:
                days: list[date] = [datetime.fromordinal(int(middle - 1721424.5)).date()]
                names = [n for d in days for n in online.recordings(client, d).data if 0 <= middle - callisto.start_of(n) < 15.1 / 1440]
                saw = {s.lower() for b in out["bursts"] for s in b[4]} - {own}
                names = [n for n in names if callisto.NAME.match(n)["station"].lower() != own]  # type: ignore[index]
                names.sort(key=lambda n: (callisto.NAME.match(n)["station"].lower() not in saw, n))  # type: ignore[index]
                for n in names[:3]:
                    try:
                        out["recording"] = callisto.read(online.recording(client, n))
                        break
                    except JbvbsError as exc:
                        out["problems"].append(str(exc))
            except JbvbsError as exc:
                out["problems"].append(str(exc))
            client.check()
            if now - start < 7:  # NOAA keeps the flares of a week and the X-rays of three days
                problems = solar.fetch(client, ("xrays", "flares"))
                out["problems"] += list(problems.values())[:1]
                x, fl = solar.load("xrays"), solar.load("flares")
                out["xrays"] = [p for p in (x.data if x else []) if start - 0.05 <= p[0] <= end + 0.05]
                out["flares"] = [q for q in (fl.data if fl else []) if q["begin"] <= end and (q["end"] or now) >= start]
            return out

        self.ask("Looking for public data of the same time. Only the time is used, your recording is not sent.", work, self._have_public, self.compare)

    def _have_public(self, d: dict[str, Any]) -> None:
        r = self.recording
        assert r is not None and r.facts.start is not None
        parts: list[QWidget] = []
        words = []
        if d["bursts"]:
            b = max(d["bursts"], key=lambda q: len(q[4]))
            words.append(f"Yes: e-CALLISTO lists {'a burst' if len(d['bursts']) == 1 else str(len(d['bursts'])) + ' bursts'} of the Sun in this time. The one seen by most, {len(b[4])} station{'s' if len(b[4]) != 1 else ''}, "
                         f"began at {when_text(_begin(b), self.zone)} {self._zone_words()}, type {b[3]}.")  # fmt: skip
        elif not d["problems"]:
            words.append("No burst of the Sun is listed in this time. What you see is then more likely something else, though the list can miss weak ones.")
        c = d.get("recording")
        if c is not None:
            w = Waterfall("Public recording of the same time")
            w.plot.setFixedHeight(280)
            values, low, high = c.even()
            w.show_image(values, ((c.start - EPOCH) * 86400, (c.end - EPOCH) * 86400), (low, high), self._zone_words().capitalize().replace("Utc", "UTC"), "Frequency (MHz)", "steps", self.zone == UTC_TIME)
            parts += [label(f"Station {callisto.station_words(c.station)} at the same time", "heading"), w,
                      label("A burst of the Sun shows in both at the same moment. What shows only in yours probably came from near you. Source: e-CALLISTO network, FHNW, Switzerland.", "dim", wrap=True)]  # fmt: skip
        else:
            words.append("No other station has a recording of this time.")
        more = QWidget()
        more.setLayout(row(button("See all stations of this time", lambda: self.page.open_bursts(r.facts.start or 0.0)), None))
        parts.append(more)
        if d.get("xrays"):
            g = FlareGraph()
            g.setFixedHeight(200)
            g.show_flux(d["xrays"], d.get("flares", []), self.zone == UTC_TIME)
            parts += [label("X-rays from the Sun at that time", "heading"), g, label("As on the Solar page. A flare is a sudden rise. Source: NOAA, GOES satellites.", "dim", wrap=True)]
        elif self.page.now() - r.facts.start > 3:
            words.append("The graph of the Sun's X-rays on the Solar page reaches back three days only, so there is none for this time.")
        if d["problems"]:
            words.append(f"Not everything could be fetched. {d['problems'][0]}")
        self._show_found("Public data of the same time", " ".join(words), "", *parts)
        self.result = ("Public data of the same time", ("day", "begin_ut_hours", "end_ut_hours", "type", "stations"), [(b[0], round(b[1], 3), round(b[2], 3), b[3], " ".join(b[4])) for b in d["bursts"]],
                       ["Bursts listed by e-CALLISTO, FHNW, Switzerland"])  # fmt: skip

    # ---- export ----------------------------------------------------------------------------------
    def showEvent(self, event: Any) -> None:
        if hasattr(self, "with_place"):
            self.with_place.setChecked(False)
        super().showEvent(event)

    def _fill_export(self) -> None:
        menu = self.export_button.menu()
        kit.fill_menu(menu, [("Picture of the waterfall (PNG)", lambda: self.save_png("waterfall")), ("Picture of the spectrum (PNG)", lambda: self.save_png("spectrum")),
                             ("Picture of the signal over time (PNG)", lambda: self.save_png("signal")), None, ("Result of the last tool (CSV)", self.save_result),
                             ("Spectrum (CSV)", lambda: self.save_numbers("spectrum")), ("Signal over time (CSV)", lambda: self.save_numbers("signal")), None])  # fmt: skip
        self.with_place = menu.addAction("Include my exact location (only if you're not sharing the file)")
        self.with_place.setCheckable(True)
        self.with_place.setToolTip("Off every time. The place is then left out of the CSV.")

    def _stem(self) -> str:
        assert self.recording is not None
        return self.recording.name.split(".")[0]

    def save_png(self, what: str) -> None:
        r = self.recording
        if r is None:
            return
        g: Any = self.curve if r.facts.kind == CURVE else {"waterfall": self.picture.plot, "spectrum": self.spectrum, "signal": self.strength}[what]
        if not g.isVisibleTo(self):
            return self.saved.failed(JbvbsError("There is no such picture yet."))
        path = exports.ask_path(self, "Save the picture", f"{self._stem()} {what}", ".png", "Picture")
        if path is not None:
            if g.grab().save(str(path), "PNG"):
                self.saved.saved(path)
            else:
                self.saved.failed(JbvbsError(f"{path} could not be written."))

    def save_result(self) -> None:
        if self.result is None:
            return self.saved.failed(JbvbsError("Use one of the tools first."))
        self._save_csv(self.result[0], *self.result)

    def save_numbers(self, what: str) -> None:
        r, k = self.recording, self.look
        if r is not None and r.facts.kind == CURVE and r.x is not None and r.y is not None:
            return self._save_csv(what, "Measurements", (r.facts.axis, "value"), list(zip(r.x.tolist(), r.y.tolist(), strict=True)), [])
        if k is None:
            return self.saved.failed(JbvbsError("Nothing is shown yet."))
        if what == "spectrum":
            rows: list[Sequence[Any]] = [(round(float(a), 1), round(float(b), 3)) for a, b in zip(k.hz, k.spectrum(), strict=True)]
            return self._save_csv(what, "Average spectrum of the stretch on screen", ("frequency_hz", "strength"), rows, [f"Stretch: {k.t0:.3f} to {k.t1:.3f} s"])
        rows = [(round(float(a), 4), self._utc(float(a)), round(float(b), 3)) for a, b in zip(k.times, k.strength(), strict=True)]
        self._save_csv("signal", "Signal over time in the stretch on screen", ("seconds", "time_utc", "strength"), rows, [])

    def _save_csv(self, name: str, title: str, columns: Sequence[str], rows: Sequence[Sequence[Any]], notes: Sequence[str]) -> None:
        r = self.recording
        assert r is not None
        exact = self.with_place.isChecked()
        self.with_place.setChecked(False)  # asked for again every time
        path = exports.ask_path(self, "Save the numbers", f"{self._stem()} {name.lower()}", ".csv", "Table")
        if path is None:
            return
        if path.exists() and path.resolve() == r.path.resolve():
            return self.saved.failed(JbvbsError("That is the recording itself. Choose another name."))
        try:
            path.write_text(results.table(r, title, columns, rows, notes, exact), encoding="utf-8-sig")
        except OSError as exc:
            self.saved.failed(exc)
        else:
            self.saved.saved(path)


def _begin(b: list[Any]) -> float:
    return datetime.strptime(b[0], "%Y%m%d").date().toordinal() + 1721424.5 + b[1] / 24


__all__ = ["FactsForm", "MyData", "read_pair", "read_time"]
