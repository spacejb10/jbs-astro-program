"""What a report says, independent of how it is laid out. The HTML and PDF writers render the same blocks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..core import privacy
from ..core.errors import JbvbsError
from ..core.models import (
    Candidate,
    Category,
    Dataset,
    Exposure,
    HistoryEntry,
    LightCurve,
    Provenance,
    Run,
    RunStatus,
    Session,
    Status,
)
from ..core.store import Store, now
from . import curves as cv
from . import identity as idn
from . import tables as tb
from . import text as tx

if TYPE_CHECKING:
    from ..worker.jobs import ReportJob

Progress = Callable[[float, str], None]
COMBINED = "combined"
SHOWN_CELL = 300  # characters; longer cells are cut in html and pdf and complete in the CSV report


# ---- blocks ------------------------------------------------------------------------------------
@dataclass(slots=True)
class Heading:
    level: int  # 1 = section, 2 = item, 3 = part of an item
    text: str


@dataclass(slots=True)
class Para:
    text: str
    tone: str = "normal"  # normal | dim | warn | error | notice


@dataclass(slots=True)
class Facts:
    rows: list[tuple[str, str]]


@dataclass(slots=True)
class Items:
    texts: list[str]
    tone: str = "normal"


@dataclass(slots=True)
class Table:
    columns: list[str]
    rows: list[list[str]]
    total: int  # rows before the cap
    csv: str  # the table of the CSV report that holds everything
    right: set[int] = field(default_factory=set)  # columns of numbers


@dataclass(slots=True)
class Chart:
    curve: LightCurve
    candidate: Candidate | None = None


Block = Heading | Para | Facts | Items | Table | Chart


@dataclass(frozen=True, slots=True)
class Limits:
    """How much of a long result is printed. The CSV report has no limits."""

    rows: int
    details: int  # candidates described in full
    charts: int
    texts: int = 60


HTML_LIMITS = Limits(rows=500, details=200, charts=60)
PDF_LIMITS = Limits(rows=40, details=24, charts=24)


# ---- data --------------------------------------------------------------------------------------
@dataclass(slots=True)
class Module:
    title: str
    description: str = ""
    version: str = ""
    params: dict[str, str] = field(default_factory=dict)  # parameter -> label


@dataclass(slots=True)
class Data:
    dataset: Dataset
    scope: str
    created: str
    exposures: list[Exposure]
    sessions: list[Session]
    runs: list[Run]  # those whose results are reported
    older_runs: int
    candidates: list[Candidate]
    curves: list[LightCurve]
    curve_of: dict[int, LightCurve]  # candidate id -> its curve
    history: list[HistoryEntry]
    modules: dict[str, Module]
    names: dict[int, str]
    paths: dict[int, str]
    exact: bool = False  # the user asked for the exact site and full paths, which only the CSV tables can hold

    @property
    def kept(self) -> list[Candidate]:
        return [c for c in self.candidates if c.status != Status.DISMISSED]

    @property
    def dismissed(self) -> list[Candidate]:
        return [c for c in self.candidates if c.status == Status.DISMISSED]


def describe_modules(keys: Iterable[str]) -> dict[str, Module]:
    """Names and method descriptions from the installed modules. One that cannot be loaded keeps its key as name."""
    from ..engines.registry import ENGINES, get_engine

    out = {COMBINED: Module("Combined analysis", "Runs several modules on the same exposures and links duplicates.")}
    for k in dict.fromkeys(keys):
        fallback = Module(k.replace("_", " ").capitalize())
        try:
            e = get_engine(k) if k in ENGINES else None
        except Exception:  # a broken module must not prevent a report about the others
            e = None
        if k != COMBINED:
            out[k] = Module(e.title, e.description, e.version, {p.name: p.label for p in e.params}) if e else fallback
    return out


@dataclass(slots=True)
class Chosen:
    """What one report is about."""

    scope: str
    runs: list[Run]
    candidates: list[Candidate]
    n_runs: int  # of the dataset, reported or not


def choose(store: Store, job: ReportJob) -> Chosen:
    everything = store.runs(job.dataset_id, limit=100_000)
    if job.candidate_ids is not None:
        wanted = [store.candidate(i) for i in dict.fromkeys(job.candidate_ids)]
        candidates = [c for c in wanted if c is not None and c.dataset_id == job.dataset_id]
        if not candidates:
            raise JbvbsError("None of the selected candidates is stored in this dataset any more.")
        ids = {c.run_id for c in candidates}
        runs = [r for r in everything if r.id in ids]
        scope = f"{tx.count(len(candidates), 'selected candidate')}"
    elif job.run_id is not None:
        runs = [r for r in everything if job.run_id in (r.id, r.parent_id)]
        if not runs:
            raise JbvbsError("That analysis run is no longer stored in this dataset.")
        candidates = store.candidates(job.dataset_id, run_id=job.run_id)
        scope = f"Analysis run {job.run_id}"
    else:
        newest: dict[str, Run] = {}
        for r in everything:  # newest first
            if r.engine == COMBINED or r.status == RunStatus.RUNNING:
                continue
            chosen = newest.setdefault(r.engine, r)
            if chosen.status != RunStatus.COMPLETED and r.status == RunStatus.COMPLETED:
                newest[r.engine] = r  # a later attempt that did not finish must not hide this result
        runs = list(newest.values())
        candidates = store.candidates(job.dataset_id)
        scope = "Whole dataset: the latest completed run of every module (or its last attempt) and all recorded candidates"
    runs.sort(key=lambda r: r.id)
    return Chosen(scope, runs, by_interest(candidates), len(everything))


@dataclass(frozen=True, slots=True)
class Preview:
    """What a report would hold, without writing it."""

    runs: list[str]  # module keys
    kept: dict[str, int]  # category -> candidates not dismissed, in the order of the report
    dismissed: int
    described: int  # candidates described in full
    curves: int
    stars: int  # a star measured by two modules has two curves
    exposures: int


def preview(store: Store, job: ReportJob, n_exposures: int) -> Preview:
    c = choose(store, job)
    kept = [x for x in c.candidates if x.status != Status.DISMISSED]
    details = {"html": HTML_LIMITS.details, "pdf": PDF_LIMITS.details}.get(job.fmt, len(kept))
    run_ids = {r.id for r in c.runs} | {x.run_id for x in c.candidates}
    stored = {(lc.run_id, lc.key) for lc in store.lightcurves(job.dataset_id) if lc.run_id in run_ids}
    if job.candidate_ids is not None:
        stored &= {(x.run_id, x.lightcurve_key) for x in c.candidates}
    return Preview(
        [r.engine for r in c.runs if r.engine != COMBINED], dict(Counter(x.category for x in kept)), len(c.candidates) - len(kept),
        min(details, len(kept)), len(stored), len({key for _, key in stored}), n_exposures,
    )  # fmt: skip


def gather(store: Store, job: ReportJob, progress: Progress) -> Data:
    dataset = store.dataset(job.dataset_id)
    if dataset is None:
        raise JbvbsError("That dataset no longer exists.")
    progress(0.02, "Reading stored results")
    exact = job.exact and job.fmt == "csv"
    if not exact:
        dataset.name = privacy.clean(dataset.name)
    exposures = store.exposures(job.dataset_id)
    for e in exposures:
        e.header = {}  # not reported, and thousands of headers take real memory
    chosen = choose(store, job)
    runs, candidates = chosen.runs, chosen.candidates
    progress(0.1, "Reading light curves")
    run_ids = {r.id for r in runs} | {c.run_id for c in candidates}
    curves = [lc for lc in store.lightcurves(job.dataset_id) if lc.run_id in run_ids]
    if not exact:
        curves = privacy.curves(curves)
    by_key = {(lc.run_id, lc.key): lc for lc in curves}
    curve_of = {
        c.id: by_key[c.run_id, c.lightcurve_key]
        for c in candidates
        if c.id is not None and (c.run_id, c.lightcurve_key) in by_key
    }
    if job.candidate_ids is not None:  # only what was asked for
        curves = list({id(lc): lc for lc in curve_of.values()}.values())
    history = store.history(job.dataset_id, limit=1_000_000)
    if job.candidate_ids is not None:
        ids = {c.id for c in candidates}
        history = [h for h in history if h.candidate_id in ids]
    progress(0.2, "Describing the methods")
    from ..engines.registry import ENGINES

    modules = describe_modules([*ENGINES, *(r.engine for r in runs), *(c.engine or COMBINED for c in candidates)])
    return Data(
        dataset, chosen.scope, now(), exposures, store.sessions(job.dataset_id), runs, chosen.n_runs - len(runs), candidates, curves,
        curve_of, history, modules, tb.names_of(exposures), tb.paths_of(exposures), exact,
    )  # fmt: skip


# ---- helpers -----------------------------------------------------------------------------------
def _cut(value: Any) -> str:
    text = "" if tx.missing(value) else tx.number(value)
    return text if len(text) <= SHOWN_CELL else text[: SHOWN_CELL - 1] + "…"


def _table(cols: Sequence[str], rows: Sequence[Sequence[Any]], limit: int, csv: str) -> Table:
    shown = rows[:limit]
    right = {
        i for i in range(len(cols))
        if any(isinstance(r[i], (int, float)) for r in shown)
        and all(isinstance(r[i], (int, float, type(None))) and not isinstance(r[i], bool) for r in shown)
    }  # fmt: skip
    return Table(list(cols), [[_cut(v) for v in r] for r in shown], len(rows), csv, right)


def _tally(values: Iterable[str | None]) -> str:
    c = Counter(v or tx.NOT_RECORDED for v in values)
    if not c:
        return tx.NOT_RECORDED
    return next(iter(c)) if len(c) == 1 else ", ".join(f"{k} ({n:,})" for k, n in c.most_common())


def _moment(jd: float | None) -> str:
    return tx.date_time(tx.jd_to_iso(jd) or None)


def _span(values: Iterable[float | None], unit: str) -> str:
    v = sorted(x for x in values if x is not None)
    if not v:
        return tx.NOT_RECORDED
    return tx.with_unit(v[0], unit) if v[0] == v[-1] else f"{tx.number(v[0])} to {tx.with_unit(v[-1], unit)}"


def _hours(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.1f} min" if seconds < 3600 else f"{seconds / 3600:.2f} h"


def _capped(texts: Sequence[str], limit: int, csv: str) -> list[str]:
    extra = len(texts) - limit
    return [*texts[:limit], f"{extra:,} more in {csv}.csv of the CSV report."] if extra > 0 else list(texts)


# ---- sections ----------------------------------------------------------------------------------
def build(d: Data, lim: Limits) -> list[Block]:
    """Every section is always present, so an absent result is stated instead of being silently missing."""
    out: list[Block] = [Para(tx.UNVERIFIED, "notice"), Para(tx.NOT_VALIDATED, "notice")]
    out += _overview(d)
    if not d.exposures:
        out.append(Para(f"{tx.NO_DATA} There is nothing to analyse and nothing has been measured.", "notice"))
    out += _candidates(d, lim)
    out += _dismissed(d, lim)
    out += _curves(d, lim)
    out += _observations(d, lim)
    out += _methods(d)
    out += _results(d, lim)
    out += _cautions(d, lim)
    out += _history(d, lim)
    return [_without_folders(b) for b in out]


def _without_folders(b: Block) -> Block:
    """A report may be passed on, so it names files but not the folders they are in, which contain the user's name."""
    if isinstance(b, Heading):
        return Heading(b.level, privacy.clean(b.text))
    if isinstance(b, Para):
        return Para(privacy.clean(b.text), b.tone)
    if isinstance(b, Items):
        return Items([privacy.clean(t) for t in b.texts], b.tone)
    if isinstance(b, Facts):
        return Facts([(k, privacy.clean(v)) for k, v in b.rows])
    if isinstance(b, Table):
        return Table(b.columns, [[privacy.clean(v) for v in r] for r in b.rows], b.total, b.csv, b.right)
    return replace(b, curve=privacy.texts(b.curve), candidate=None if b.candidate is None else privacy.texts(b.candidate))


# What a reader wants to see first. Many hits of one everyday kind must not bury the only finding of a rare one.
INTEREST = (
    Category.TRANSIT, Category.VARIABLE_STAR, Category.MOVING_OBJECT, Category.TRANSIENT, Category.ANOMALY, Category.SATELLITE,
    Category.COSMIC_RAY, Category.IMAGE_QUALITY, Category.SENSOR_DEFECT,
)  # fmt: skip


def by_interest(items: Iterable[Candidate]) -> list[Candidate]:
    """Rare and astronomical categories first; the given order is kept inside each."""
    rank = {c: n for n, c in enumerate(INTEREST)}
    return sorted(items, key=lambda c: rank.get(c.category, len(rank)))


def clearness(c: Candidate) -> tuple[int, float]:
    """Sorts moving objects of one rating: where a known object fits first, then by signal-to-noise. The same for all others."""
    if c.category != Category.MOVING_OBJECT:
        return 0, 0.0
    known = any(m.name.startswith("Separation from ") for m in c.measurements)
    total = next((m.value for m in c.measurements if m.name == "Signal-to-noise of the sum"), None)
    # One seen in single exposures has no such sum, and is clearer than any that needs one.
    return 0 if known else 1, -float(total) if isinstance(total, (int, float)) else float("-inf")


def surest_first(items: Iterable[Candidate]) -> list[Candidate]:
    """The strongest evidence first, whatever kind it is. Among equals the rare and astronomical kinds come first."""
    strength = {"high": 0, "medium": 1, "low": 2}
    return sorted(by_interest(items), key=lambda c: (strength.get(c.quality, 3), INTEREST.index(c.category) if c.category in INTEREST else 99, *clearness(c)))


def seen_in(c: Candidate) -> str:
    """Exposures, not positions: a defect map holds many positions in one exposure."""
    if c.extra.get("added_up"):
        return f"the sum of {c.extra['added_up']} exposures, not in a single one"
    n, places = len({s.exposure_id for s in c.sightings}), len(c.sightings)
    text = tx.count(n, "exposure")
    return text if places == n else f"{text}, {places:,} positions"


def _overview(d: Data) -> list[Block]:
    rows = [
        ("Dataset", d.dataset.name),
        ("Scope of this report", d.scope),
        ("Report created", f"{tx.date_time(d.created)} UTC by {tx.STAMP}"),
        ("Exposures", f"{len(d.exposures):,}"),
        ("Candidates", f"{len(d.kept):,}, and {len(d.dismissed):,} dismissed"),
    ]
    if d.dataset.notes:
        rows.append(("Dataset notes", d.dataset.notes))
    meaning = "; ".join(f"{tx.PROVENANCE_LABELS[k]}: {v[0].lower()}{v[1:]}" for k, v in tx.PROVENANCE_MEANING.items())
    out: list[Block] = [Heading(1, "Overview"), Facts(rows)]
    if d.candidates:
        groups = {c.category: [x for x in d.candidates if x.category == c.category] for c in by_interest(d.candidates)}
        counted = []
        for key, items in groups.items():
            kept = [c for c in items if c.status != Status.DISMISSED]
            strength = Counter(c.quality for c in kept)
            counted.append([tx.category(key), len(kept), strength["high"], strength["medium"], strength["low"], len(items) - len(kept)])
        cols = ["Candidates by category", "Not dismissed", "Strong evidence", "Moderate evidence", "Weak evidence", "Dismissed"]
        out += [_table(cols, counted, len(counted), "candidates"), Para(tx.STRENGTH_MEANING, "dim")]
    return [*out, Para(f"Labels used for the origin of values. {meaning}.", "dim")]


def _observations(d: Data, lim: Limits) -> list[Block]:
    ex = d.exposures
    out: list[Block] = [Heading(1, "Observations")]
    if not ex:
        return [*out, Para(tx.NO_DATA)]
    lights = [e for e in ex if e.is_light and not e.excluded and not e.is_stack]
    timed = [e.exposure_s for e in lights if e.exposure_s is not None]
    starts = sorted(e.date_obs for e in ex if e.date_obs and e.is_light)  # darks are often taken on another day
    dateless = sum(not e.date_obs for e in ex)
    pointing = [(e.ra_deg, e.dec_deg) for e in ex if e.ra_deg is not None and e.dec_deg is not None]
    site = next(((e.site_lat_deg, e.site_lon_deg) for e in ex if e.site_lat_deg is not None and e.site_lon_deg is not None), None)
    total = _hours(sum(timed)) if timed else tx.NOT_RECORDED
    if timed and len(timed) < len(lights):
        total += f" ({len(lights) - len(timed):,} light frames have no recorded exposure time)"
    out += [
        Para("Read from the files (observed) unless a line says otherwise.", "dim"),
        Heading(2, "Camera and telescope"),
        Facts([
            ("Camera", _tally(privacy.model(e.camera) for e in ex)),
            ("Telescope", _tally(privacy.model(e.telescope) for e in ex)),
            ("Focal length", _span((e.focal_length_mm for e in ex), "mm")),
            ("Pixel size", _span((e.pixel_size_um for e in ex), "µm")),
            ("Image size", _tally(f"{e.width} x {e.height} px" if e.width and e.height else None for e in ex)),
            ("Colour pattern", _tally(e.bayer_pattern or "None (mono or already in colour)" for e in ex)),
            ("Gain setting", _tally(tx.number(e.gain) if e.gain is not None else None for e in ex)),
            ("Offset setting", _tally(tx.number(e.offset) if e.offset is not None else None for e in ex)),
            ("Sensor temperature", _span((e.ccd_temp for e in ex), "°C")),
            ("Observing site", f"latitude {privacy.coarse(site[0]):.1f}°, longitude {privacy.coarse(site[1]):.1f}° (east positive, rounded for privacy)" if site else tx.NOT_RECORDED),
            ("Capture software", _tally(e.creator for e in ex)),
        ]),
        Heading(2, "Sequence"),
        Facts([
            ("First exposure started", f"{tx.date_time(starts[0])} UTC" if starts else tx.NOT_RECORDED),
            ("Last exposure started", f"{tx.date_time(starts[-1])} UTC" if starts else tx.NOT_RECORDED),
            ("Exposures without a time", f"{dateless:,}"),
            ("Frame types", _tally(e.image_type for e in ex)),
            ("Filters", _tally(e.filter for e in ex)),
            ("Object", _tally(e.object_name for e in ex)),
            ("Pointing of the first exposure", f"RA {pointing[0][0]:.5f}°, Dec {pointing[0][1]:+.5f}°" if pointing else tx.NOT_RECORDED),
            ("Light exposure time (calculated)", total),
            ("Calibration frames", _calibration(lights)),
        ]),
    ]  # fmt: skip
    named = [s for s in d.sessions if s.n_exposures]
    if named:
        rows = [[s.name, tx.date_time(s.start), tx.date_time(s.end), s.n_exposures] for s in named]
        out += [Heading(2, "Observing sessions"),
                _table(["Session", "First start (UTC)", "Last start (UTC)", "Exposures"], rows, lim.rows, "sessions")]  # fmt: skip
    out += _exposure_tables(ex, lim)
    return out


def _calibration(lights: list[Exposure]) -> str:
    cleaned = [e.calibration["text"] for e in lights if e.calibration]
    if not cleaned:
        return "None used by this application"
    return f"Used for {len(cleaned):,} of {len(lights):,} light exposures at the time of this report ({_tally(cleaned)})"


def _exposure_tables(ex: list[Exposure], lim: Limits) -> list[Block]:
    gone = [e for e in ex if e.excluded]
    out: list[Block] = [Heading(2, "Excluded exposures")]
    if gone:
        rows = [[e.name, tx.date_time(e.date_obs), e.exclude_reason or "No reason recorded"] for e in gone]
        out.append(_table(["File", "Start (UTC)", "Reason"], rows, lim.rows, "exposures"))
    else:
        out.append(Para("No exposure was excluded by the user."))
    odd = [[e.name, "; ".join(e.issues)] for e in ex if e.issues]
    if odd:
        out += [Heading(2, "Metadata problems"), _table(["File", "Problem"], odd, lim.rows, "exposures")]
    known = [
        [e.name, tx.date_time(e.date_obs), tx.with_unit(e.exposure_s, "s"), e.filter or tx.NOT_RECORDED, e.image_type,
         tx.with_unit(e.ccd_temp, "°C"), "yes" if e.excluded else "no"]
        for e in ex
    ]  # fmt: skip
    cols = ["File", "Start (UTC)", "Exposure", "Filter", "Type", "Temperature", "Excluded"]
    return [*out, Heading(2, "All exposures"), _table(cols, known, lim.rows, "exposures")]


def _title(d: Data, engine: str) -> str:
    return d.modules[engine].title if engine in d.modules else engine.replace("_", " ").capitalize()


def _methods(d: Data) -> list[Block]:
    out: list[Block] = [Heading(1, "Analysis methods")]
    if not d.runs:
        return [*out, Para("No analysis has been run.")]
    for r in d.runs:
        m = d.modules.get(r.engine)
        out += [Heading(2, _title(d, r.engine))]
        if m and m.description:
            out.append(Para(m.description))
        rows = [("Module version", r.engine_version), ("Run", f"{r.id}, started {tx.date_time(r.started)} UTC")]
        if r.engine != COMBINED:
            rows += [((m.params.get(k) if m else None) or k, tx.number(v)) for k, v in r.params.items()]
        out.append(Facts(rows))
        if m and m.version and r.engine_version not in (m.version, "?"):
            out.append(Para(f"The description belongs to version {m.version}, which is installed now.", "dim"))
    return out


_NOTHING = "Nothing found. No signal met this run's detection thresholds. That does not show that nothing is there."


def _results(d: Data, lim: Limits) -> list[Block]:
    out: list[Block] = [Heading(1, "Results by module")]
    for r in d.runs:
        if r.engine == COMBINED:
            continue
        out.append(Heading(2, _title(d, r.engine)))
        if r.status == RunStatus.COMPLETED:
            out.append(Para(f"Completed. {tx.count(r.n_candidates, 'candidate')} recorded." if r.n_candidates else f"Completed. {_NOTHING}"))
        elif r.status == RunStatus.INSUFFICIENT:
            out.append(Para(f"Not enough data. {r.error or ''} This is not a negative result.", "warn"))
        elif r.status == RunStatus.FAILED:
            out.append(Para(f"Failed. {r.error or 'No message was recorded.'} This module has no result.", "error"))
        elif r.status == RunStatus.CANCELLED:
            out.append(Para("Cancelled by the user. This module has no complete result.", "warn"))
        elif r.status == RunStatus.INTERRUPTED:
            out.append(Para(f"Interrupted. {r.error or ''} This module has no complete result.", "warn"))
        else:
            out.append(Para("Still running when this report was written.", "warn"))
        if r.summary:
            rows = [[m.name, tx.measured(m), tx.PROVENANCE_LABELS.get(m.provenance, m.provenance), m.note] for m in r.summary]
            out.append(_table(["Quantity", "Value", "Origin", "Note"], rows, lim.rows, "run_results"))
        if r.notes:
            out += [Heading(3, "Notes"), Items(_capped(r.notes, lim.texts, "run_messages"), "dim")]
        for name, records in r.tables.items():
            if records:
                cols, rows = tb.records(records)
                titles = [tx.column_title(c) for c in cols]
                out += [Heading(3, f"Table: {tx.column_title(name).lower()}"),
                        _table(titles, list(rows), lim.rows, tx.safe_filename(f"table_run{r.id}_{r.engine}_{name}"))]  # fmt: skip
    from ..engines.registry import ENGINES

    if d.scope.startswith("Whole"):
        idle = [_title(d, k) for k in ENGINES if k not in {r.engine for r in d.runs}]
        if idle:
            out += [Heading(2, "Modules that have not been run"), Para(", ".join(idle) + ".")]
    elif not d.runs:
        out.append(Para("The runs behind these candidates are no longer stored."))
    return out


def described(kept: list[Candidate], limit: int) -> list[Candidate]:
    """The candidates to describe in full: the first of every category in turn, so that many findings of one kind
    do not push out the only one of another. The order of ``kept`` is preserved."""
    if len(kept) <= limit:
        return list(kept)
    place: dict[str, int] = {}
    ranked = []
    for n, c in enumerate(kept):
        place[c.category] = place.get(c.category, 0) + 1
        ranked.append((place[c.category], n))
    return [kept[n] for n in sorted(n for _, n in sorted(ranked)[:limit])]


def _candidates(d: Data, lim: Limits) -> list[Block]:
    out: list[Block] = [Heading(1, "Candidates")]
    if not d.kept:
        searched = any(r.status == RunStatus.COMPLETED for r in d.runs)
        return [*out, Para("No candidates are recorded." + ("" if searched else " No module has completed a search."))]
    rows = [
        [c.uid, c.title, tx.category(c.category), tx.QUALITY_LABELS.get(c.quality, c.quality),
         tx.STATUS_LABELS.get(c.status, c.status), len({s.exposure_id for s in c.sightings})]
        for c in d.kept
    ]  # fmt: skip
    cols = ["Candidate", "Finding", "Category", "Evidence", "Review", "Exposures"]
    out += [Para(tx.UNVERIFIED), _table(cols, rows, lim.rows, "candidates")]
    if len(d.kept) > lim.details:
        out.append(Para(
            f"{lim.details} candidates are described below: the first of each category in the list above. All {len(d.kept):,} are in the CSV report.",
            "dim"))  # fmt: skip
    charts = 0
    for c in described(d.kept, lim.details):
        with_chart = c.id in d.curve_of and charts < lim.charts
        charts += with_chart
        out += describe(d, c, lim, with_chart)
    return out


def describe(d: Data, c: Candidate, lim: Limits, chart: bool) -> list[Block]:
    """One candidate, with every statement under the heading of its origin."""
    times = [s.jd_utc_mid for s in c.sightings if s.jd_utc_mid is not None]
    first = next((s for s in c.sightings if s.x is not None and s.y is not None), None)
    where = "Not tied to one position"
    if first is not None:
        name = d.names.get(first.exposure_id, f"exposure {first.exposure_id}")
        where = f"x {first.x:.1f}, y {first.y:.1f} (raw pixels, 0-based) in {name}"
    seen = "Not recorded"
    if times:
        seen = f"{_moment(min(times))} to {_moment(max(times))} UTC" if min(times) != max(times) else f"{_moment(times[0])} UTC"
    status = tx.STATUS_LABELS.get(c.status, c.status) + (f". {c.status_reason}" if c.status_reason else "")
    sky = f"RA {c.ra_deg:.5f}°, Dec {c.dec_deg:+.5f}°" if c.ra_deg is not None and c.dec_deg is not None else tx.NOT_RECORDED
    out: list[Block] = [
        Heading(2, f"{c.uid}: {c.title}"),
        Facts([
            ("Category", tx.category(c.category)),
            ("Strength of evidence", tx.QUALITY_LABELS.get(c.quality, c.quality)),
            ("Review", status),
            ("Seen in", f"{seen_in(c)}, {seen}" if c.sightings else "No exposure is linked to it"),
            ("First position", where),
            ("Sky position (calculated)", sky),
            ("Found by", f"{_title(d, c.engine or '')}, run {c.run_id}" if c.run_id else _title(d, c.engine or "")),
        ]),
    ]  # fmt: skip
    out += _identity(c, lim)
    out += [Heading(3, "Method"), Para(c.method or tx.NOT_RECORDED)]
    if c.quality_reasons:
        out += [Heading(3, "Why the evidence has this label"), Items(c.quality_reasons)]
    own = [m for m in c.measurements if m.provenance != Provenance.CATALOGUE]
    cols = ["Quantity", "Value (± one sigma)", "Origin", "Note"]

    def rows(items: Iterable[Any]) -> list[list[Any]]:
        return [[m.name, tx.measured(m), tx.PROVENANCE_LABELS.get(m.provenance, m.provenance), m.note] for m in items]

    out.append(Heading(3, "Measurements"))
    out.append(_table(cols, rows(own), lim.rows, "candidate_measurements") if own else Para("No measurements are stored."))
    if own and all(m.uncertainty is None for m in own):
        out.append(Para("No uncertainty is known for these values.", "dim"))
    for p in Provenance:
        texts = [e.text for e in c.evidence if e.provenance == p]
        listed = [m for m in c.measurements if m.provenance == p] if p == Provenance.CATALOGUE else []
        if texts or listed:
            out.append(Heading(3, f"Evidence: {tx.PROVENANCE_LABELS[p].lower()}"))
            out.append(Para(tx.PROVENANCE_MEANING[p] + ".", "dim"))
            if listed:
                out.append(_table(cols, rows(listed), lim.rows, "candidate_measurements"))
            out.append(Items(texts))
    for title, texts in (("Other explanations to rule out", c.alternatives), ("Suggested follow-up", c.follow_up)):
        if texts:
            out += [Heading(3, title), Items(texts)]
    if c.id is not None and c.id in d.curve_of:
        out.append(Heading(3, "Light curve"))
        out.append(Chart(d.curve_of[c.id], c) if chart else Para("The graph is left out for length. The values are in the CSV report."))
    if c.sightings:
        extra = list(dict.fromkeys(k for s in c.sightings for k in s.values))[:4]
        listed_rows = [
            [d.names.get(s.exposure_id, f"exposure {s.exposure_id}"), _moment(s.jd_utc_mid), s.x, s.y,
             *(s.values.get(k) for k in extra)]
            for s in c.sightings
        ]  # fmt: skip
        titles = ["File", "Mid-exposure (UTC)", "x (raw px)", "y (raw px)", *(tx.column_title(k) for k in extra)]
        out += [Heading(3, "Exposures"), _table(titles, listed_rows, min(lim.rows, 40), "candidate_sightings")]
    notes = [f"{tx.date_time(h.when)} UTC: {h.detail}" for h in d.history if h.candidate_id == c.id and h.action == "note"]
    if notes:
        out += [Heading(3, "Notes by the user"), Items(notes[::-1])]
    return out


def _identity(c: Candidate, lim: Limits) -> list[Block]:
    """Which known object this is, apart from how good the user's own evidence is."""
    out: list[Block] = []
    if c.category in idn.IDENTIFIED:
        i = idn.identity(c)
        out += [Heading(3, "What the catalogues say (not measured by your telescope)"), Para(idn.SEPARATE, "dim")]
        if i is None:
            out.append(Para(idn.NOT_ASKED))
        else:
            out += [Para(f"{idn.class_label(c)}. {i.get('headline') or ''}".strip()), Items(list(i.get("reasons") or [])), Facts(idn.overview(i))]
            for m in i.get("matches") or []:
                out += [Heading(3, idn.match_title(m)), Facts([*idn.match_facts(m), ("Link", m.get("url") or tx.NOT_RECORDED)])]
            for t in i.get("transits") or []:
                out += [Heading(3, f"Predicted transit. {idn.transit_title(t)}"), Para(t.get("summary") or "")]
                if rows := idn.transit_facts(t):
                    out.append(_table(["Quantity", "Published", "Your data"], rows, lim.rows, "candidate_transit_predictions"))
                out += [Facts(idn.transit_notes(t)), Items(list(t.get("reasons") or [])), Items(list(t.get("warnings") or []), "warn")]
    if rows := idn.checks(c):
        out += [Heading(3, "Ordinary causes that were checked"),
                _table(["Cause", "Result", "Why"], rows, lim.rows, "candidate_ordinary_causes")]  # fmt: skip
    return [b for b in out if not (isinstance(b, Items) and not b.texts) and not (isinstance(b, Facts) and not b.rows)]


def _dismissed(d: Data, lim: Limits) -> list[Block]:
    out: list[Block] = [Heading(1, "Dismissed candidates")]
    if not d.dismissed:
        return [*out, Para("No candidate was dismissed.")]
    rows = [[c.uid, c.title, tx.category(c.category), c.status_reason or "No reason recorded", len({s.exposure_id for s in c.sightings})] for c in d.dismissed]
    return [*out, _table(["Candidate", "Finding", "Category", "Reason", "Exposures"], rows, lim.rows, "candidates")]


def _curves(d: Data, lim: Limits) -> list[Block]:
    """Curves already shown with a candidate are listed; the others, such as comparison stars, are drawn."""
    out: list[Block] = [Heading(1, "Light curves")]
    if not d.curves:
        return [*out, Para("No light curves are stored for this report.")]
    owner = {id(lc): c.uid for c in d.candidates if c.id in d.curve_of for lc in [d.curve_of[c.id or -1]]}
    rows = []
    for lc in d.curves:
        p = cv.points(lc)
        rows.append([lc.label, lc.filter, owner.get(id(lc)), p.size, int((p.flags != 0).sum()), p.n_missing, _number(lc.stats.get("rms"))])
    cols = ["Star", "Filter", "Candidate", "Measured", "Flagged", "Missing", "Scatter (relative flux, calculated)"]
    out.append(_table(cols, rows, lim.rows, "lightcurves"))
    systems = list(dict.fromkeys(lc.time_note for lc in d.curves if lc.time_note))
    out.append(Items(_capped(systems, 5, "lightcurves"), "dim"))
    how = list(dict.fromkeys(str(v) for lc in d.curves if (v := lc.stats.get("correction"))))
    if how:
        out += [Heading(3, "How the brightness was corrected"), Items(_capped(how, 5, "lightcurves"), "dim")]
    free = [lc for lc in d.curves if id(lc) not in owner]
    used = min(lim.charts, sum(c.id in d.curve_of for c in described(d.kept, lim.details)))
    room = max(0, lim.charts - used)
    for lc in free[:room]:
        out += [Heading(3, lc.label), Chart(lc)]
    if len(free) > room:
        out.append(Para(f"{len(free) - room:,} more graphs are left out for length. Their values are in the CSV report.", "dim"))
    return out


def _number(v: Any) -> Any:
    return v if isinstance(v, (int, float)) else None


GENERAL = (
    tx.NOT_VALIDATED,
    "Brightness is measured relative to comparison stars in the camera's own colour response. It is not a standard magnitude.",
    "Times are only as accurate as the clock of the capture computer. The header time is used as written.",
    "Suggested explanations are readings of the evidence by software. They have not been verified by an observer.",
)


def _cautions(d: Data, lim: Limits) -> list[Block]:
    out: list[Block] = [Heading(1, "Warnings")]
    warned = [r for r in d.runs if r.warnings]
    for r in warned:
        out += [Heading(2, _title(d, r.engine)), Items(_capped(r.warnings, lim.texts, "run_messages"), "warn")]
    if not warned:
        out.append(Para("No warnings were recorded."))
    out += [Heading(1, "Limitations"), Items(list(GENERAL))]
    for r in d.runs:
        if r.limitations:
            out += [Heading(2, _title(d, r.engine)), Items(_capped(r.limitations, lim.texts, "run_messages"))]
    return out


def _history(d: Data, lim: Limits) -> list[Block]:
    uids = {c.id: c.uid for c in d.candidates}
    rows = [[tx.date_time(h.when), uids.get(h.candidate_id) or "", h.action, h.detail] for h in d.history]
    out: list[Block] = [Heading(1, "History")]
    if not rows:
        return [*out, Para("No history is recorded.")]
    if d.older_runs:
        out.append(Para(f"{tx.count(d.older_runs, 'other run')} of this dataset {'is' if d.older_runs == 1 else 'are'} not part of this report.", "dim"))
    return [*out, _table(["Time (UTC)", "Candidate", "Action", "Detail"], rows, lim.rows, "history")]


def cap_note(t: Table) -> str:
    if t.total <= len(t.rows):
        return ""
    return f"Showing the first {len(t.rows):,} of {t.total:,} rows. The CSV report holds all of them in {t.csv}.csv."
