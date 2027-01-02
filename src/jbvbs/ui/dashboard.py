"""Dashboard: what the chosen dataset is, what comes next, what was found, and how good the exposures are."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QWidget

from ..core.models import CATEGORY_LABELS, Candidate, Category, Exposure, Measurement, Run, Status
from ..engines.registry import ENGINES, REGULAR
from ..reporting.content import clearness
from ..worker.jobs import AnalysisJob
from . import format as fmt
from . import icons, run_facts, theme
from .candidates_table import swatch
from .context import AppContext
from .engine_info import default_title
from .figure_strip import FigureStrip, GroupedValues
from .flow import FlowRow
from .jobs import JobInfo
from .kit import EVIDENCE_WORDS, Fold, Tag, reading_column
from .names import display_title, kind_name
from .page import Page
from .registry import PageEntry
from .state_list import StateList
from .widgets import (
    Columns,
    ElidedLabel,
    KeyValues,
    NoteList,
    Section,
    button,
    clear_layout,
    column,
    label,
    row,
    set_prop,
)

# What an analysis can lose when a value is missing, in the order it matters.
METADATA: tuple[tuple[str, Callable[[Exposure], bool]], ...] = (
    ("Observation time", lambda e: e.jd_utc_mid is not None),
    ("Exposure time", lambda e: e.exposure_s is not None),
    ("Exposure type", lambda e: e.image_type != "unknown"),
    ("Filter", lambda e: bool(e.filter)),
    ("Camera", lambda e: bool(e.camera)),
    ("Telescope or mount", lambda e: bool(e.telescope)),
    ("Sensor temperature", lambda e: e.ccd_temp is not None),
    ("Pointing", lambda e: e.ra_deg is not None and e.dec_deg is not None),
    ("Observing site", lambda e: e.site_lat_deg is not None and e.site_lon_deg is not None),
)
VERDICTS = ("good", "check", "poor")

# Findings in the sky first; what the camera and its surroundings do next; cosmic rays, of which there are many, last.
IN_THE_SKY = (Category.VARIABLE_STAR, Category.TRANSIT, Category.MOVING_OBJECT, Category.TRANSIENT, Category.ANOMALY)
_TRACES = {
    Category.COSMIC_RAY: ("cosmic ray", "cosmic rays"), Category.SENSOR_DEFECT: ("sensor defect", "sensor defects"),
    Category.SATELLITE: ("satellite trail", "satellite trails"), Category.IMAGE_QUALITY: ("note on image quality", "notes on image quality"),
}  # fmt: skip
SEARCHES = frozenset(("variable_star", "transit", "moving_object", "transient"))  # the modules that look at the sky
NONE_FOUND = "No changing stars, planets, asteroids or flashes were found"
_STRENGTH = {"high": 0, "medium": 1, "low": 2}


def worth_a_look(candidates: Sequence[Candidate], limit: int = 5, per_category: int = 2) -> list[Candidate]:
    """A few candidates that still wait for the user: follow-up before new, unusual before common, strong before weak."""

    def rank(c: Candidate) -> tuple[bool, int, int, tuple[int, float]]:
        group = 0 if c.category in IN_THE_SKY else 2 if c.category == Category.COSMIC_RAY else 1
        return c.status != Status.FOLLOW_UP, group, _STRENGTH.get(c.quality, 3), clearness(c)

    out: list[Candidate] = []
    taken: Counter = Counter()
    for c in sorted((c for c in candidates if c.status in (Status.FOLLOW_UP, Status.NEW)), key=rank):
        if taken[c.category] < per_category and len(out) < limit:
            taken[c.category] += 1
            out.append(c)
    return out


@dataclass
class Overview:
    """Everything the dashboard shows, computed from stored index records only."""

    name: str = ""
    n: int = 0
    types: Counter = field(default_factory=Counter)
    usable: int = 0  # light exposures that are not excluded
    excluded: int = 0
    with_issues: int = 0
    light_seconds: float | None = None
    light_note: str = ""
    dates: list[str] = field(default_factory=list)
    cameras: Counter = field(default_factory=Counter)
    telescopes: Counter = field(default_factory=Counter)
    filters: Counter = field(default_factory=Counter)
    complete: list[tuple[str, int]] = field(default_factory=list)
    n_sessions: int = 0
    candidates: Counter = field(default_factory=Counter)  # (category, status) -> count
    first: list[Candidate] = field(default_factory=list)  # worth a look
    runs: list[Run] = field(default_factory=list)
    run_counts: dict[int, int] = field(default_factory=dict)
    forensics: Run | None = None  # the latest completed check of the exposures

    changed: tuple[int, int] = (0, 0)  # exposures excluded and restored since the last analysis

    @property
    def in_the_sky(self) -> int:
        """Findings that may be something in the sky, without those the user dismissed."""
        return sum(n for (c, s), n in self.candidates.items() if c in IN_THE_SKY and s != Status.DISMISSED)

    def traces(self) -> str:
        """ "50 cosmic rays and 5 sensor defects" """
        found = [(sum(n for (c, _), n in self.candidates.items() if c == kind), words) for kind, words in _TRACES.items()]
        texts = [f"{n:,} {words[n != 1]}" for n, words in found if n]
        return " and ".join([", ".join(texts[:-1]), texts[-1]] if len(texts) > 1 else texts)

    def of_status(self, status: str) -> int:
        return sum(n for (_, s), n in self.candidates.items() if s == status)


def summarise(exposures: Sequence[Exposure]) -> Overview:
    o = Overview(n=len(exposures))
    lights = [e for e in exposures if e.is_light and not e.excluded and not e.is_stack]
    timed = [e.exposure_s for e in lights if e.exposure_s is not None]
    o.usable = sum(e.is_light and not e.excluded for e in exposures)
    o.light_seconds = sum(timed) if timed else None
    left_out = []
    if len(timed) < len(lights):
        left_out.append(f"{len(lights) - len(timed):,} without a recorded exposure time")
    if any(e.excluded and e.is_light for e in exposures):
        left_out.append("excluded exposures")
    if any(e.is_stack for e in exposures):
        left_out.append("stacked images")
    o.light_note = f"Not counted: {', '.join(left_out)}" if left_out else "Light exposures"
    for e in exposures:
        o.types[e.image_type] += 1
        o.excluded += e.excluded
        o.with_issues += bool(e.issues)
        if e.date_obs and e.is_light:  # darks are often taken on another day
            o.dates.append(e.date_obs)
        for counter, value in ((o.cameras, e.camera), (o.telescopes, e.telescope), (o.filters, e.filter)):
            counter[value or ""] += 1
    o.complete = [(name, sum(map(known, exposures))) for name, known in METADATA]
    return o


def names(counter: Counter) -> str:
    """ "Ha (120), OIII (80)", most frequent first, with missing values counted honestly."""
    known = [(k, n) for k, n in counter.most_common() if k]
    if not known:
        return fmt.NOT_RECORDED
    text = ", ".join(f"{k} ({n:,})" for k, n in known) if len(known) > 1 or counter[""] else known[0][0]
    return text + (f", not recorded ({counter['']:,})" if counter[""] else "")


def verdict_counts(run: Run | None) -> dict[str, int] | None:
    """How many exposures the stored check rated good, check and poor. Read as stored, never worked out anew."""
    if run is None:
        return None
    stored = {m.name.casefold(): m.value for m in run.summary}
    out = {}
    for key in VERDICTS:
        value = next((v for name, v in stored.items() if name.endswith(f"rated {key}")), None)
        if not isinstance(value, int):
            return None
        out[key] = value
    return out


class VerdictBar(QWidget):
    """The three counts as lengths. The words and numbers below it say the same."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(8)
        self.counts: dict[str, int] = {}

    def paintEvent(self, _event: Any) -> None:
        total = sum(self.counts.values())
        if not total:
            return
        p = QPainter(self)
        x, gap = 0.0, 2
        shown = [(k, n) for k, n in self.counts.items() if n]
        room = self.width() - gap * (len(shown) - 1)
        for key, n in shown:
            width = max(4.0, room * n / total)
            color = {"good": theme.GOOD, "check": theme.WARN, "poor": theme.ERROR}[key]
            p.fillRect(round(x), 0, round(min(width, self.width() - x)), 8, color)
            x += width + gap


class DashboardPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self._data = Overview()
        self.name = ElidedLabel(mode=Qt.TextElideMode.ElideRight)
        self.name.setProperty("role", "hero")
        self.identity = label(role="dim", wrap=True, selectable=True)
        self.strip = FigureStrip("Exposures", "Total exposure time", "Rated good", "New candidates")
        self.scroll = reading_column(
            column(self.name, self.identity, spacing=2),
            self.strip,
            self._build_band(),
            Columns(self._build_first(), self._build_candidates()),
            Columns(self._build_quality(), self._build_runs()),
            self._build_folds(),
            spacing=20,
        )
        self.body.addWidget(self.scroll)
        ctx.jobs.progress.connect(self._show_band)
        ctx.jobs.queue_changed.connect(self._show_band)
        ctx.jobs.finished.connect(self._show_band)

    # ---- construction --------------------------------------------------------------------------
    def _build_band(self) -> QWidget:
        """The next step: run what is missing, watch what runs, or review what was found."""
        band = QFrame()
        band.setProperty("surface", "raised")
        self.band_title = label(role="heading", wrap=True)
        self.band_text = label(role="dim", wrap=True)
        self.watch = button("Show progress", self._watch, "link")
        self.cancel = button("Cancel", self._cancel)
        self.again = button("Run again", self._start, tip="Runs the analysis once more on this dataset")
        self.next = button("", self._next, "primary")
        set_prop(self.next, "large", True)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.bar.setAccessibleName("Analysis progress")
        self.modules = FlowRow(spacing=theme.S4)
        self._module_tags = {k: Tag(default_title(k)) for k in ENGINES}
        for tag in self._module_tags.values():
            tag.setParent(self.modules)
        self.modules.items = list(self._module_tags.values())
        line = row(column(self.band_title, self.band_text, spacing=2), self.watch, self.cancel, self.again, self.next,
                   spacing=theme.S3)  # fmt: skip
        line.setStretch(0, 1)
        band.setLayout(column(line, self.bar, self.modules, spacing=theme.S3,
                              margins=(theme.S4, theme.S3, theme.S4, theme.S3)))  # fmt: skip
        return band

    def _build_first(self) -> QWidget:
        self.first = StateList("What was found")
        self.first.opened.connect(self._open_candidate)
        self.no_first = label(role="dim", wrap=True)
        self.first_note = label("Possible findings for you to check. None is verified.", "faint", wrap=True)
        found = Section("What was found")
        for w in (self.no_first, self.first, self.first_note):
            found.add(w)
        return found

    def _build_candidates(self) -> QWidget:
        self.states = QHBoxLayout()
        self.states.setSpacing(theme.S4)
        self.categories = StateList("Candidates by category")
        self.categories.opened.connect(self._open_category)
        self.no_candidates = label("No candidates have been recorded.", "dim", wrap=True)
        candidates = Section("Candidates")
        candidates.add(self.no_candidates)
        candidates.box.addLayout(self.states)
        candidates.add(self.categories)
        return candidates

    def _build_quality(self) -> QWidget:
        self.verdict_bar = VerdictBar()
        self.verdicts = QHBoxLayout()
        self.verdicts.setSpacing(theme.S5)
        self.verdict_note = label(role="faint", wrap=True)
        self.quality_notes = NoteList()
        quality = Section("Data quality")
        quality.heading.setMinimumHeight(26)  # level with the heading beside it, which has a link
        quality.add(self.verdict_bar)
        quality.box.addLayout(self.verdicts)
        for w in (self.verdict_note, self.quality_notes):
            quality.add(w)
        return quality

    def _build_runs(self) -> QWidget:
        self.runs = StateList("Recent runs")
        self.runs.opened.connect(self._open_run)
        self.no_runs = label("No analysis has been run on this dataset.", "dim", wrap=True)
        recent = Section("Recent runs", button("All runs", self._all_runs, "link"))
        recent.add(self.no_runs)
        recent.add(self.runs)
        return recent

    def _build_folds(self) -> QWidget:
        self.header_fold = Fold("Recorded in the file headers", memory="dashboard.header")
        self.complete = KeyValues(180)
        self.header_fold.add(self.complete)
        self.sensor_fold = Fold("Sensor and focus measurements", memory="dashboard.sensor")
        self.sensor = GroupedValues(260)
        self.sensor_fold.add(self.sensor)
        self.equipment_fold = Fold("Equipment", memory="dashboard.equipment")
        self.equipment = KeyValues(180)
        self.equipment_fold.add(self.equipment)
        folds = QWidget()
        folds.setLayout(column(self.header_fold, self.sensor_fold, self.equipment_fold, spacing=0))
        return folds

    # ---- data ----------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        if dataset_id is not None:  # zeros or the previous dataset would be taken for this one
            self.show_loading("Reading the dataset")
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.latest.cancel()
            self.show_no_data()
            return

        def load(_wanted: Any) -> Overview:
            exposures = store.exposures(ds)
            o = summarise(exposures)
            dataset = store.dataset(ds)
            o.name = dataset.name if dataset else ""
            o.n_sessions = sum(s.n_exposures > 0 for s in store.sessions(ds))
            o.runs = store.runs(ds)
            o.run_counts = run_facts.run_counts(store, ds)
            o.forensics = next((r for r in o.runs if r.engine == "forensics" and r.status == "completed"), None)
            found = store.candidates(ds)
            for c in found:
                o.candidates[c.category, c.status] += 1
            o.first = worth_a_look(found)
            o.changed = run_facts.changed_since(exposures, store.history(ds, limit=20_000), o.runs)
            return o

        self.latest.run(load, self._show, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.show_empty(
            "The dataset could not be read",
            f"{exc}. The details are in the log.",
            ("Try again", self.refresh),
        )

    def _show(self, o: Overview) -> None:
        self._data = o
        if o.n == 0:
            self.show_no_data()
            return
        self.show_content()
        self._show_identity(o)
        self._show_figures(o)
        self._show_first(o)
        self._show_candidates(o)
        self._show_quality(o)
        self._show_runs(o)
        self._show_details(o)
        self._show_band()

    def _show_identity(self, o: Overview) -> None:
        self.name.setText(o.name)
        parts = [f"{fmt.date_range(o.dates)} (UTC)" if o.dates else "Date not recorded"]
        if o.n_sessions > 1:
            parts.append(fmt.count(o.n_sessions, "session"))
        parts.append(names(o.cameras) if +o.cameras != {"": o.n} else "Camera not recorded")
        parts.append(f"Telescope or mount (from the header): {names(o.telescopes)}")
        self.identity.setText("  ·  ".join(parts))

    def _show_figures(self, o: Overview) -> None:
        kinds = [f"{n:,} {fmt.IMAGE_TYPE_LABELS.get(t, t).lower()}" for t, n in o.types.most_common()]
        if o.excluded:
            kinds.append(f"{o.excluded:,} excluded by you")
        self.strip["Exposures"].show_value(f"{o.n:,}", ", ".join(kinds))
        self.strip["Total exposure time"].show_value(fmt.duration(o.light_seconds), o.light_note)
        rated = verdict_counts(o.forensics)
        if rated is None:
            self.strip["Rated good"].show_value("Not measured", "Camera and sharpness rates the exposures")
        else:
            rest = [f"{rated['check']:,} to check"] if rated["check"] else []
            rest += [f"{rated['poor']:,} poor"] if rated["poor"] else []
            self.strip["Rated good"].show_value(
                f"{rated['good']:,} of {sum(rated.values()):,}", ", ".join(rest) or "None to check, none poor"
            )
        total, new = sum(o.candidates.values()), o.of_status(Status.NEW)
        if not run_facts.done_modules(o.runs) and not total:
            self.strip["New candidates"].show_value("Not run", "Nothing has been searched for yet")
        else:
            self.strip["New candidates"].show_value(f"{new:,}", f"of {total:,} from all runs" if total else "None recorded")

    # ---- what was found ------------------------------------------------------------------------
    def _add_candidate(self, listing: StateList, c: Candidate) -> None:
        kind, title = kind_name(c.category), display_title(c)
        line = [c.uid or ""] + ([kind] if kind not in title else [])
        if c.status == Status.FOLLOW_UP:
            line.append("marked for follow-up")
        evidence = f"{EVIDENCE_WORDS.get(c.quality, c.quality)} evidence"
        tip = f"{c.title}\n{evidence}. This is not a probability."
        listing.add_row(title, ", ".join(line), c.id, evidence, swatch(c.category), tip=tip)

    def _show_first(self, o: Overview) -> None:
        self.first.clear()
        for c in o.first:
            self._add_candidate(self.first, c)
        self.first.fit_height()
        self.first.setVisible(bool(o.first))
        self.first_note.setVisible(bool(o.first))
        searched = run_facts.done_modules(o.runs) >= SEARCHES
        only_traces = bool(o.first) and not o.in_the_sky
        self.no_first.setVisible(not o.first or (only_traces and searched))
        self.first_note.setText("These look like traces of the camera or of something that flew past, not of the stars. You need not go through them." if only_traces
                                else "Possible findings for you to check. None is verified.")  # fmt: skip
        if only_traces:
            text = f"{NONE_FOUND}. That does not show that nothing is there: faint or slow changes can be missed."
        elif sum(o.candidates.values()):
            text = "Nothing is waiting for you. Every candidate has been reviewed or dismissed."
        elif run_facts.done_modules(o.runs):
            text = "Nothing met the detection thresholds. That does not show that nothing is there."
        else:
            text = "Nothing has been searched for yet. Run the combined analysis to look for candidates."
        self.no_first.setText(text)

    def _show_candidates(self, o: Overview) -> None:
        clear_layout(self.states)
        self.categories.clear()
        total = sum(o.candidates.values())
        self.no_candidates.setVisible(not total)
        self.categories.setVisible(total > 0)
        if not total:
            return
        order = (Status.NEW, Status.FOLLOW_UP, Status.REVIEWED, Status.DISMISSED)
        for s in order:
            n, word = o.of_status(s), fmt.STATUS_LABELS[s].lower()
            if n and self.ctx.has_page("candidates"):
                b = button(f"{n:,} {word}", lambda status=s: self._open_status(status), "link")
                b.setAccessibleName(f"Show the {n:,} candidates that are {word}")
                self.states.addWidget(b)
            else:
                self.states.addWidget(label(f"{n:,} {word}", "dim"))
        self.states.addStretch(1)
        for category in CATEGORY_LABELS:
            counts = [(o.candidates[category, s], fmt.STATUS_LABELS[s].lower()) for s in order]
            text = ", ".join(f"{n:,} {word}" for n, word in counts if n)
            if text:
                self.categories.add_row(kind_name(category), "", category, text, swatch(category))
        self.categories.fit_height()

    # ---- data quality --------------------------------------------------------------------------
    def _show_quality(self, o: Overview) -> None:
        clear_layout(self.verdicts)
        rated = verdict_counts(o.forensics)
        self.verdict_bar.setVisible(rated is not None)
        if rated is None or o.forensics is None:
            self.verdict_note.setText(
                "Not measured yet. The module Camera and sharpness measures star size and sky in every exposure."
            )
        else:
            self.verdict_bar.counts = rated
            self.verdict_bar.update()
            for key, icon, color, word in (
                ("good", "done", theme.GOOD, "good"),
                ("check", "warning", theme.WARN, "to check"),
                ("poor", "error", theme.ERROR, "poor"),
            ):
                n, mark = rated[key], QLabel()
                mark.setPixmap(icons.pixmap(icon, color if n else theme.TEXT_FAINT, 16))
                self.verdicts.addLayout(row(mark, label(f"{n:,} {word}", None if n else "dim"), spacing=6))
            self.verdicts.addStretch(1)
            self.verdict_note.setText(f"Rated by Camera and sharpness, {run_facts.when(o.forensics.started)}")
        notes = []
        if o.with_issues:
            notes.append(f"{fmt.count(o.with_issues, 'exposure has', 'exposures have')} header issues. See Datasets.")
        self.quality_notes.set_texts(notes, "warn")

    # ---- runs and details ----------------------------------------------------------------------
    def _show_runs(self, o: Overview) -> None:
        self.runs.clear()
        top = run_facts.top_runs(o.runs)[:4]
        for r in top:
            icon, color, _word = run_facts.look(r.status)
            wrong = run_facts.went_wrong(r.status)
            self.runs.add_row(
                default_title(r.engine), run_facts.when(r.started), r.id, run_facts.found_text(r, o.run_counts),
                icons.pixmap(icon, color, 16), color if wrong else "", run_facts.plain_error(r.error)[0],
            )  # fmt: skip
        self.runs.fit_height()
        self.runs.setVisible(bool(top))
        self.no_runs.setVisible(not top)

    def _show_details(self, o: Overview) -> None:
        missing = [name for name, n in o.complete if n < o.n]
        self.header_fold.set_title(
            "Recorded in the file headers",
            f"Missing in some or all exposures: {', '.join(missing).lower()}" if missing else "Nothing is missing",
        )
        self.complete.set_rows(
            [
                (name, "In every exposure" if n == o.n else f"In {n:,} of {o.n:,} exposures" if n else fmt.NOT_RECORDED)
                for name, n in o.complete
            ]
        )
        values: list[Measurement] = o.forensics.summary if o.forensics else []
        self.sensor_fold.setVisible(bool(values))
        self.sensor.set_measurements(values)
        if o.forensics:
            self.sensor_fold.set_title(
                "Sensor and focus measurements", f"From Camera and sharpness, {run_facts.when(o.forensics.started)}"
            )
        self.equipment_fold.set_title("Equipment", "As written in the headers")
        self.equipment.set_rows(
            [("Camera", names(o.cameras)), ("Telescope or mount", names(o.telescopes)), ("Filter", names(o.filters))]
        )

    # ---- the next step -------------------------------------------------------------------------
    def _job(self) -> JobInfo | None:
        """The analysis of this dataset that runs or waits, the combined one before a single module."""
        jobs = self.ctx.jobs.active(AnalysisJob, self.ctx.dataset_id)
        return next((j for j in jobs if isinstance(j.job, AnalysisJob) and j.job.combined), jobs[0] if jobs else None)

    def _show_band(self, *_: Any) -> None:
        o, job = self._data, self._job()
        done = run_facts.done_modules(o.runs) & set(REGULAR)
        new = o.of_status(Status.NEW)
        complete = len(done) == len(REGULAR)
        for w in (self.bar, self.watch, self.cancel):
            w.setVisible(job is not None)
        self.next.setVisible(job is None)
        self.again.setVisible(job is None and complete and o.usable > 0)
        self._show_modules(o, job)
        if job:
            waiting = job is not self.ctx.jobs.current
            self.band_title.setText(job.label)
            self.band_text.setText("Waiting for another job to end" if waiting else f"{job.fraction:.0%}. {job.message}")
            self.bar.setValue(round(job.fraction * 1000))
            self.cancel.setEnabled(not job.cancelling)
            return
        last = next((r for r in o.runs if r.engine == run_facts.COMBINED), None)
        history = ""
        if last:
            how = {"completed": "", "running": ""}.get(last.status, f" It ended as: {run_facts.look(last.status)[2].lower()}.")
            time = f", took {run_facts.took(last)}" if run_facts.took(last) else ""
            history = f"Last combined analysis: {run_facts.when(last.started)}{time}.{how}"
        if o.usable == 0:
            title, action = "There is nothing to analyse", "Import exposures"
            history = "This dataset has no usable light exposures. Import some, or restore excluded ones."
        elif not complete:
            title, action = "Analyse this dataset", "Run combined analysis"
            state = f"{len(done)} of {len(REGULAR)} modules have been run." if done else "No module has been run yet."
            history = f"{state} {history}" if history else f"{state} You can cancel at any time and keep what is finished."
        elif any(o.changed):
            out, back = o.changed
            said = [f"{fmt.count(out, 'exposure')} excluded"] * bool(out) + [f"{fmt.count(back, 'exposure')} restored"] * bool(back)
            title, action = "The results are out of date", "Run again"
            history = f"{' and '.join(said)} since the last analysis. What you see here still comes from before. {history}"
            self.again.hide()
        elif new and not o.in_the_sky and done >= SEARCHES:
            title, action = NONE_FOUND, "Make a report" if self.ctx.has_page("reports") else ""
            history = f"Only traces of other things: {o.traces()}. They are kept under Candidates. {history}"
        elif new and self.ctx.has_page("candidates"):
            title, action = "The analysis is complete", f"Review {fmt.count(new, 'new candidate')}"
        else:
            title = "The analysis is complete, and nothing new is waiting"
            action = "Make a report" if self.ctx.has_page("reports") else ""
        self.band_title.setText(title)
        self.band_text.setText(history)
        self.next.setText(action)
        self.next.setVisible(bool(action))

    def _show_modules(self, o: Overview, job: JobInfo | None) -> None:
        latest = run_facts.latest_by_module(o.runs)
        done = run_facts.done_modules(o.runs)
        for key, tag in self._module_tags.items():
            live = job.modules.get(key) if job else None
            stored = latest[key].status if key in latest else "not_run"
            status = live.status if live else "completed" if key in done and stored != "running" else stored
            icon, color, word = run_facts.look(status)
            title = default_title(key)
            if status == "running" and live:
                text = f"{title}, {live.fraction:.0%}"
            else:
                text = title if status == "completed" else f"{title}, {word.lower()}"
            when = f"\n{run_facts.when(latest[key].started)}" if key in latest and not live else ""
            tag.set(text, icon, color, f"{title}: {word.lower()}{when}")
        self.modules.setFixedHeight(max(1, self.modules._arrange(max(self.modules.width(), 200))))

    def _next(self) -> None:
        o = self._data
        if o.usable == 0:
            self.ctx.navigate("datasets", import_now=True)
        elif len(run_facts.done_modules(o.runs) & set(REGULAR)) < len(REGULAR) or any(o.changed):
            self._start()
        elif o.of_status(Status.NEW) and (o.in_the_sky or not run_facts.done_modules(o.runs) >= SEARCHES):
            self._open_status(Status.NEW)
        else:
            self.ctx.navigate("reports")

    def _start(self) -> None:
        self.ctx.navigate("analysis", combined=True, start=True)

    def _watch(self) -> None:
        self.ctx.navigate("analysis", combined=True)

    def _cancel(self) -> None:
        if job := self._job():
            self.ctx.jobs.cancel(job)

    # ---- links ---------------------------------------------------------------------------------
    def _open_candidate(self, candidate_id: int) -> None:
        if self.ctx.has_page("candidates"):
            self.ctx.navigate("candidates", candidate_id=candidate_id)

    def _open_category(self, category: str) -> None:
        if self.ctx.has_page("candidates"):
            self.ctx.navigate("candidates", category=category)

    def _open_status(self, status: str) -> None:
        self.ctx.navigate("candidates", status=status)

    def _open_run(self, run_id: int) -> None:
        self.ctx.navigate("analysis", run_id=run_id)

    def _all_runs(self) -> None:
        self.ctx.navigate("analysis", view="runs")
