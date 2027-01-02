"""The side panel of the Datasets page: everything known about the selected exposure, interpreted and as written."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QSizePolicy, QWidget

from ..core.models import Exposure
from ..ingest.raw import is_raw_name
from . import background, theme
from . import exposure_model as em
from . import format as fmt
from .context import AppContext
from .kit import Fold
from .widgets import ElidedLabel, KeyValues, NoteList, RecordsModel, button, column, label, make_table

GONE = "The file is not at this location any more. Import it again from its new folder and it will be found again."


def solution_text(e: Exposure) -> str:
    if e.has_wcs:
        return "In the header"
    if not e.solution:
        return fmt.NOT_RECORDED
    error = e.solution.get("error_arcsec")
    margin = f", good to about {error:.0f} arcsec" if isinstance(error, (int, float)) else ""
    return f"Calculated with {e.solution.get('source') or 'ASTAP'}{margin}. The file was not changed."


def header_text(value: Any) -> str:
    """A header value exactly as stored, on one line."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, (list, tuple)):
        return " | ".join(header_text(v) for v in value)
    return str(value)


class ExposurePanel(QWidget):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self._id: int | None = None
        self._header: list[dict[str, str]] = []
        self.hint = label("Select an exposure to see its details.", "dim", wrap=True)
        self.name = ElidedLabel()
        self.name.setFont(theme.mono_font(13))
        self.folder = ElidedLabel(mode=Qt.TextElideMode.ElideLeft)
        self.folder.setProperty("role", "faint")
        self.open = button("Open in image viewer", self._open, icon="viewer")
        self.open.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.open.setVisible(ctx.has_page("viewer"))
        self.missing_file = NoteList()
        self.issues = NoteList()
        self.key = KeyValues(104)
        self.groups = {n: KeyValues(104) for n in ("Time", "Camera and optics", "Pointing and site", "File")}
        self.find = QLineEdit()
        self.find.setPlaceholderText("Find keyword or value")
        self.find.setAccessibleName("Find in header")
        self.find.setClearButtonEnabled(True)
        self.find.textChanged.connect(self._show_header)
        self.header_table = make_table(sortable=False)
        self.header_table.setAccessibleName("Original header")
        self.header_table.setFont(theme.mono_font())
        self.header_table.verticalHeader().setDefaultSectionSize(26)
        self.header_table.setFixedHeight(360)
        self.header_count = label(role="faint")

        folds = []
        for title, kv in self.groups.items():
            fold = Fold(title, memory=f"exposure.{title}")
            fold.box.setContentsMargins(theme.S1, theme.S1, 0, theme.S3)
            fold.add(kv)
            folds.append(fold)
        self.header_fold = Fold("Original header", memory="exposure.header")
        self.header_fold.box.setContentsMargins(0, theme.S1, 0, theme.S3)
        for w in (self.find, self.header_table, self.header_count):
            self.header_fold.add(w)
        self.single = QWidget()
        self.single.setLayout(
            column(
                column(self.name, self.folder, spacing=2),
                self.open,
                self.missing_file,
                self.issues,
                self.key,
                column(*folds, self.header_fold, spacing=0),
                spacing=theme.S3,
            )
        )
        self.setLayout(column(self.hint, self.single, spacing=0))
        self.single.hide()

    def show_selection(self, chosen: list[Exposure], extra: em.Extra) -> None:
        self.single.setVisible(len(chosen) == 1)
        self.hint.setVisible(len(chosen) != 1)
        if len(chosen) != 1:
            self._id = None
            self.hint.setText(
                f"{fmt.count(len(chosen), 'exposure')} selected. Select a single one to see its details."
                if chosen
                else "Select an exposure to see its details."
            )
            return
        e = chosen[0]
        same, self._id = e.id == self._id, e.id
        self._show_details(e, extra)
        if not same:
            self._header = []
            self._show_header()
        exposure_id = e.id
        if exposure_id is None:
            return

        def load() -> tuple[Exposure | None, bool]:
            full = self.ctx.store.exposure(exposure_id)
            return full, bool(full) and Path(full.path).exists()

        background.run(self, load, lambda r: self._loaded(exposure_id, *r))

    def _loaded(self, exposure_id: int, full: Exposure | None, exists: bool) -> None:
        if exposure_id != self._id or full is None:
            return
        self._header = [{"Keyword": str(k), "Value": header_text(v)} for k, v in full.header.items()]
        self._show_header()
        self.missing_file.set_texts([] if exists else [GONE], "warn")

    def _show_details(self, e: Exposure, extra: em.Extra) -> None:
        path = Path(e.path)
        self.name.setText(e.name)
        self.folder.setText(str(path.parent))
        issues = list(e.issues)
        if e.excluded:
            issues.insert(0, f"Excluded from analysis: {e.exclude_reason or 'no reason recorded'}")
        self.issues.set_texts(issues, "warn")
        w = fmt.with_unit
        source = f"Read from {e.time_source}" if e.time_source else ""
        size, rating = extra.star_size.get(e.id or 0), extra.rating.get(e.id or 0, "")
        self.key.set_rows([
            ("Start (UTC)", fmt.date_time(e.date_obs), source),
            ("Exposure time", w(e.exposure_s, "s")),
            ("Type", fmt.IMAGE_TYPE_LABELS.get(e.image_type, e.image_type) + (", stacked image" if e.is_stack else "")),
            ("Object", e.object_name or fmt.NOT_RECORDED),
            ("Filter", e.filter or fmt.NOT_RECORDED),
            ("Calibration", f"Cleaned with {e.calibration['text']}" if e.calibration else "None",
             "Darks, flats or bias frames that are applied to a copy in memory whenever this exposure is measured"),
            ("Star size", "Not measured" if size is None else f"{size:.1f} px",
             "Typical width of the stars (FWHM), measured by Camera and sharpness"),
            ("Rating", em.RATINGS.get(rating, "Not measured"), "As rated by Camera and sharpness"),
        ])  # fmt: skip
        self.groups["Time"].set_rows([
            ("Mid-exposure", f"JD {e.jd_utc_mid:.6f}" if e.jd_utc_mid is not None else fmt.NOT_RECORDED,
             "Julian Date (UTC) of the middle of the exposure, calculated from start and exposure time"),
            ("Time source", e.time_source or fmt.NOT_RECORDED, "The header entry or clock the time was read from"),
        ])  # fmt: skip
        self.groups["Camera and optics"].set_rows([
            ("Camera", e.camera or fmt.NOT_RECORDED),
            ("Telescope or mount", e.telescope or fmt.NOT_RECORDED, "As written in the header"),
            ("ISO" if is_raw_name(e.path) else "Gain", fmt.number(e.gain)),
            ("Offset", fmt.number(e.offset)),
            ("Electrons per count", fmt.number(e.egain, 4), "Electrons per ADU, the unit of the stored pixel values"),
            ("Sensor temp.", w(e.ccd_temp, "°C", 3)),
            ("Set temp.", w(e.set_temp, "°C", 3)),
            ("Focal length", w(e.focal_length_mm, "mm")),
            ("Pixel size", w(e.pixel_size_um, "µm", 4), "As written in the header; see binning"),
            ("Binning", fmt.binning(e)),
            ("Bayer pattern", e.bayer_pattern or fmt.NOT_RECORDED, "Order of the colour filters on the sensor"),
            ("Software", e.creator or fmt.NOT_RECORDED),
        ])  # fmt: skip
        self.groups["Pointing and site"].set_rows([
            ("RA", fmt.ra(e.ra_deg), "Right ascension"),
            ("Dec", fmt.dec(e.dec_deg), "Declination"),
            ("Plate solution", solution_text(e), "Where in the sky every pixel lies"),
            ("Site latitude", w(e.site_lat_deg, "°")),
            ("Site longitude", w(e.site_lon_deg, "° (east positive)")),
            ("Site elevation", w(e.site_elev_m, "m")),
        ])  # fmt: skip
        self.groups["File"].set_rows([
            ("Image size", fmt.size(e)),
            ("Bits per value", str(e.bitpix)),
            ("File size", fmt.file_size(e.file_size) if e.file_size else fmt.NOT_RECORDED),
            ("Content id", e.content_id or fmt.NOT_RECORDED, "Identifies the file by its content, wherever it is stored"),
        ])  # fmt: skip

    def _show_header(self, _text: str = "") -> None:
        words = self.find.text().casefold().split()
        rows = [r for r in self._header if all(w in f"{r['Keyword']} {r['Value']}".casefold() for w in words)]
        self.header_table.setModel(RecordsModel(rows))
        if rows:
            self.header_table.setColumnWidth(0, 92)
        self.header_table.horizontalHeader().setStretchLastSection(True)
        total = len(self._header)
        self.header_count.setText(
            f"{len(rows)} of {fmt.count(total, 'keyword')}" if total else "No header stored"
        )

    def _open(self) -> None:
        if self._id is not None:
            self.ctx.navigate("viewer", exposure_id=self._id)
