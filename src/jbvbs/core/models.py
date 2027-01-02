"""Shared data structures. Plain Python only: no numpy, no Qt, so every layer can import this.

Conventions used everywhere
---------------------------
* Pixel coordinates are 0-based (x = column, y = row) with integer values at pixel centres.
* Coordinates stored on candidates are RAW pixels of the original FITS array, never of a
  binned or registered product. Row 0 is the first row stored in the file.
* Times are UTC unless the name says otherwise. ``jd_utc_mid`` is mid-exposure.
* A missing value is ``None`` (or NaN inside arrays). It is never replaced by a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

PART_OF = "part_of"  # key in Candidate.extra: the known object, or the combined image, that explains a finding


class Provenance(StrEnum):
    """Where a number or statement came from. Shown to the user beside every value."""

    OBSERVED = "observed"  # read directly from the FITS pixels or header
    CALCULATED = "calculated"  # derived from observed values
    MODELLED = "modelled"  # a fitted or predicted value
    CATALOGUE = "catalogue"  # external information, not measured by the user's telescope
    INTERPRETATION = "interpretation"  # an unverified reading of the evidence


class Category(StrEnum):
    VARIABLE_STAR = "variable_star"
    TRANSIT = "transit"
    COSMIC_RAY = "cosmic_ray"
    SATELLITE = "satellite"
    MOVING_OBJECT = "moving_object"
    TRANSIENT = "transient"
    SENSOR_DEFECT = "sensor_defect"
    IMAGE_QUALITY = "image_quality"
    ANOMALY = "anomaly"


CATEGORY_LABELS: dict[str, str] = {
    Category.VARIABLE_STAR: "Possible variable star",
    Category.TRANSIT: "Transit-like dip",
    Category.COSMIC_RAY: "Possible cosmic-ray event",
    Category.SATELLITE: "Possible satellite trail",
    Category.MOVING_OBJECT: "Possible moving object",
    Category.TRANSIENT: "Possible transient source",
    Category.SENSOR_DEFECT: "Possible sensor defect",
    Category.IMAGE_QUALITY: "Image-quality issue",
    Category.ANOMALY: "Unexplained anomaly",
}

UID_PREFIX: dict[str, str] = {
    Category.VARIABLE_STAR: "VAR",
    Category.TRANSIT: "TRN",
    Category.COSMIC_RAY: "CRY",
    Category.SATELLITE: "SAT",
    Category.MOVING_OBJECT: "MOV",
    Category.TRANSIENT: "TSN",
    Category.SENSOR_DEFECT: "DEF",
    Category.IMAGE_QUALITY: "IMQ",
    Category.ANOMALY: "ANO",
}


class Quality(StrEnum):
    """Strength of the evidence. NOT a probability that the interpretation is right."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Status(StrEnum):
    NEW = "new"
    REVIEWED = "reviewed"
    FOLLOW_UP = "follow_up"
    DISMISSED = "dismissed"  # requires a recorded reason


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    INSUFFICIENT = "insufficient_data"
    FAILED = "failed"
    CANCELLED = "cancelled"  # the user stopped it
    INTERRUPTED = "interrupted"  # the process, the application or the computer stopped before it could finish


CUT_BORDER = "JB_CUT"  # in the stored copy of the header: the part of the file that is used, if its border was left out


@dataclass(slots=True)
class Exposure:
    """One FITS image or raw photo plus the metadata that could be read from it. All header values optional."""

    path: str
    file_size: int = 0
    mtime_ns: int = 0
    content_id: str = ""  # content hash: identifies the file for traceability and duplicates
    hdu_index: int = 0
    id: int | None = None
    dataset_id: int | None = None
    session_id: int | None = None
    # Image
    width: int = 0
    height: int = 0
    channels: int = 1  # 1 = mono or raw Bayer mosaic, 3 = already-colour cube
    bitpix: int = 16
    bayer_pattern: str | None = None  # e.g. "RGGB" as stored from row 0, column 0
    image_type: str = "unknown"  # light | dark | flat | bias | unknown
    is_stack: bool = False
    # Time
    date_obs: str | None = None  # ISO UTC start of exposure
    time_source: str | None = None  # header keyword(s) or clock the time came from
    jd_utc_mid: float | None = None
    exposure_s: float | None = None
    # Instrument
    camera: str | None = None
    telescope: str | None = None
    filter: str | None = None
    gain: float | None = None
    offset: float | None = None
    egain: float | None = None  # EGAIN as written; usually per NATIVE ADC unit, see imaging.sources
    ccd_temp: float | None = None
    set_temp: float | None = None
    focal_length_mm: float | None = None
    pixel_size_um: float | None = None  # as in the header; see binning
    xbinning: int | None = None
    ybinning: int | None = None
    creator: str | None = None
    # Pointing and site
    object_name: str | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    has_wcs: bool = False
    site_lat_deg: float | None = None
    site_lon_deg: float | None = None  # east positive
    site_elev_m: float | None = None
    # Bookkeeping
    header: dict[str, Any] = field(default_factory=dict)  # full original header, JSON-safe
    # A plate solution made by this application, kept apart from the header and never written to the file:
    # {"cards": {WCS keyword: value}, "source": "ASTAP 2026.12.12", "when": iso, "error_arcsec": float}
    solution: dict[str, Any] | None = None
    # Which prepared calibration frames are applied whenever this exposure is measured, see ingest/calibration.py:
    # {"id": key, "dark": name, "level": ADU, "flat": name or None, "text": "20 darks, 15 flats"}. None: none are used
    calibration: dict[str, Any] | None = None
    issues: list[str] = field(default_factory=list)  # human-readable metadata problems
    excluded: bool = False  # user removed it from analysis
    exclude_reason: str | None = None

    @property
    def name(self) -> str:
        return self.path.replace("\\", "/").rsplit("/", 1)[-1]

    @property
    def pixels_id(self) -> str:
        """Names the pixels that are measured: the content id, the cut border and the calibration if there are any. For stored results."""
        if not self.content_id:
            return self.content_id
        cut = f"-cut{self.width}x{self.height}" if self.header.get(CUT_BORDER) else ""  # imported earlier, the same file has its border
        return f"{self.content_id}{cut}" + (f"-{self.calibration['id']}" if self.calibration else "")

    @property
    def is_light(self) -> bool:
        """Usable for sky analysis. Unknown types are kept: many files have no IMAGETYP."""
        return self.image_type in ("light", "unknown")


@dataclass(slots=True)
class Dataset:
    id: int
    name: str
    created: str
    notes: str = ""
    n_exposures: int = 0


@dataclass(slots=True)
class Session:
    id: int
    dataset_id: int
    name: str
    start: str | None = None
    end: str | None = None
    n_exposures: int = 0


@dataclass(slots=True)
class Measurement:
    name: str
    value: float | int | str | None
    unit: str = ""
    uncertainty: float | None = None  # 1 sigma, same unit
    provenance: str = Provenance.CALCULATED
    note: str = ""


@dataclass(slots=True)
class Evidence:
    text: str
    provenance: str = Provenance.CALCULATED


@dataclass(slots=True)
class Sighting:
    """A candidate in one exposure. This is what makes every finding traceable to a file."""

    exposure_id: int
    x: float | None = None  # RAW pixel
    y: float | None = None
    jd_utc_mid: float | None = None
    values: dict[str, float | int | str | None] = field(default_factory=dict)
    # optional overlay geometry in RAW pixels:
    # {"type": "line", "x1","y1","x2","y2","width"} | {"type": "circle","r"} | {"type": "box","w","h"}
    # circles and boxes are centred on x, y
    shape: dict[str, Any] | None = None


@dataclass(slots=True)
class Candidate:
    category: str
    title: str
    method: str  # how it was detected, in words, including key thresholds
    quality: str
    quality_reasons: list[str]
    sightings: list[Sighting]
    dedupe_key: str  # stable across re-runs, e.g. "star:G3:1024:887"
    measurements: list[Measurement] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)  # other explanations to rule out
    follow_up: list[str] = field(default_factory=list)
    ra_deg: float | None = None
    dec_deg: float | None = None
    lightcurve_key: str | None = None  # LightCurve.key saved in the same EngineResult
    suggested_engine: str | None = None  # discovery mode: specialist module to run next
    extra: dict[str, Any] = field(default_factory=dict)  # JSON-safe engine-specific detail
    # Filled in by the store
    id: int | None = None
    uid: str | None = None
    dataset_id: int | None = None
    run_id: int | None = None
    engine: str | None = None
    status: str = Status.NEW
    status_reason: str | None = None
    created: str | None = None
    updated: str | None = None
    merged_into: int | None = None  # id of the candidate this one duplicates

    @property
    def exposure_ids(self) -> list[int]:
        return [s.exposure_id for s in self.sightings]


@dataclass(slots=True)
class LightCurve:
    """One star's measured light curve. Lists are parallel; a gap stays a gap."""

    key: str  # unique within a run, e.g. "G3:star12"
    label: str
    exposure_ids: list[int]
    jd_utc_mid: list[float]
    rel_flux: list[float | None]
    rel_flux_err: list[float | None]
    flags: list[int]  # bitmask, see imaging.types.PhotFlag
    bjd_tdb: list[float | None] = field(default_factory=list)  # empty if not computable
    time_note: str = ""  # which time system is plotted and which corrections were applied
    filter: str | None = None
    plane: str = "mono"  # mono | G | R | B
    x: float | None = None  # RAW pixel in the reference exposure
    y: float | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    reference_exposure_id: int | None = None
    comparison_stars: list[dict[str, Any]] = field(default_factory=list)  # id,x,y,weight,rms
    highlighted: list[int] = field(default_factory=list)  # indices of unusual points
    aux: dict[str, list[float | None]] = field(default_factory=dict)  # airmass, fwhm, sky, raw_flux ...
    # Fitted curves are kept apart from the measurements:
    # {"kind","label","jd":[...],"rel_flux":[...],"params":{},"time_system":"jd_utc"}
    models: list[dict[str, Any]] = field(default_factory=list)
    # {"period_d","t0_jd","power","fap","method","reliable":bool,"note"}
    periods: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, float | int | str | None] = field(default_factory=dict)
    id: int | None = None
    run_id: int | None = None
    dataset_id: int | None = None


@dataclass(slots=True)
class EngineResult:
    candidates: list[Candidate] = field(default_factory=list)
    lightcurves: list[LightCurve] = field(default_factory=list)
    summary: list[Measurement] = field(default_factory=list)  # headline numbers of the run
    notes: list[str] = field(default_factory=list)  # what was and was not analysed
    limitations: list[str] = field(default_factory=list)
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # JSON-safe rows


@dataclass(slots=True)
class Run:
    id: int
    dataset_id: int
    engine: str
    engine_version: str
    status: str
    started: str
    finished: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    summary: list[Measurement] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    error: str | None = None
    parent_id: int | None = None  # the combined-analysis run it belongs to
    n_candidates: int = 0


@dataclass(slots=True)
class HistoryEntry:
    id: int
    when: str
    dataset_id: int | None
    candidate_id: int | None
    action: str
    detail: str = ""
