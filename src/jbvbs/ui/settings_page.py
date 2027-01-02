"""Settings page: categories at the left, one of them at a time at the right.

Every change is checked and applied at once; there is nothing to save and nothing to lose. A value that cannot be used
is explained under its field, and the previous one stays in force.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QSpinBox,
    QStackedWidget,
    QWidget,
)

from .. import APP_NAME, __version__
from ..core import forget, hardware, paths
from ..core.settings import Settings
from . import background, clouds, dataset_manager, greeting, palettes, theme
from . import format as fmt
from .context import AppContext
from .dataset_manager import DatasetManager
from .flow import FlowRow
from .kit import Banner, Fold, reading_column, recall, remember
from .lists import TwoLineList
from .page import Page
from .params import guard_wheel
from .place import UNKNOWN, TownField
from .registry import PageEntry
from .widgets import (
    ElidedLabel,
    KeyValues,
    NoteList,
    button,
    column,
    confirm,
    hline,
    label,
    row,
    set_prop,
    vline,
)

FIELD_W = 150
SOLVERS = (("own", "Built-in star matching"), ("astap", "ASTAP"))
FORM_W = 680

ONLINE_SHORT = (
    "Fetches the Sun of today, lists of variable stars and planets, orbits and names, and checks candidates against star catalogues. For a candidate, only its sky position is sent and, for moving objects, flashes and "
    "unexplained findings, the time of observation. For satellite trails only the date. "
    "To find the sky position of a small field, roughly where the telescope pointed. Never your images, file names, observing site or results."
)
ONLINE_TEXT = (
    "Off: the application makes no network connections, except to look for a new version if you allow that under Application, and "
    "for the cloud forecast if you allow that below.",
    "On: when you ask to check a candidate, and after an analysis for new variable stars, transits and moving objects if you allow that below, "
    "its sky coordinates (right ascension and declination) and the search radius are sent to public astronomy services: the "
    "Gaia archive (ESA), SIMBAD and VizieR (CDS, Strasbourg, or its mirrors at Harvard in the USA and IDIA in South Africa when "
    "Strasbourg does not answer) and, for moving objects, flashes and unexplained findings and with the observation times, "
    "SkyBoT (IMCCE, Paris), which gets the coordinates rounded to 0.1 degrees. If a known asteroid fits, its name or number is sent to the "
    "Small-Body Database of NASA/JPL (USA) to get its size.",
    "For a satellite trail, the known orbits of all satellites on that day are fetched from SatChecker (International Astronomical Union). "
    "Only the date is sent, to the nearest noon or midnight. The trail is compared with them on this computer.",
    "When you ask for the sky position of a picture that shows only a small part of the sky, or a search for moving objects needs it and "
    "you allow lookups after an analysis below, the place the telescope was told to point at, "
    "rounded to 0.1 degrees, is sent to VizieR to get the faint stars there. The picture is compared with them on this computer.",
    "The NASA Exoplanet Archive is only asked for its complete lists of planets, which are searched on this computer, and for "
    "the published details of a star by its name. The Sky events page fetches complete lists too, of planets from there and of "
    "variable stars from VizieR, only when you ask for it. What you look for in them stays on this computer. Only if you agree there, the positions of the stars you click are sent to "
    "VizieR and to MAST (Space Telescope Science Institute, USA), to get their measurements by the space telescopes Gaia and TESS.",
    "The Solar page fetches general files while it is open: pictures of the Sun from NASA, solar activity from NOAA (USA), and the orbit of the "
    "space station from CelesTrak. They are the same for everybody. What they mean for your place is worked out on this computer, and your place is not sent. "
    "For a photo of the Sun that you open there, lists of sunspot groups are fetched from solarcyclescience.com by the year and from NOAA by the day it was taken. The photo is never sent.",
    "The Radio page fetches what you open there: recordings of the Sun from the e-CALLISTO network (FHNW, Switzerland), the list of pulsars from ATNF (CSIRO, Australia), "
    "pulse shapes from Jodrell Bank (UK) by the pulsar's name, and the map and hydrogen of the sky from CDS (Strasbourg) by the spot you click. The examples come from Zenodo (CERN, Switzerland) and e-CALLISTO. Your place and your own recordings are never sent.",
    "The Planets page fetches one general list, the place of Jupiter's Red Spot, from projectpluto.com when you ask for it there.",
    "The Deep Sky page sends the centre of the picture you open there, rounded to a hundredth of a degree, and the radius of its field to "
    "VizieR, SIMBAD and the Sloan Digital Sky Survey (SDSS, USA), and the place of a star or empty spot you click in it to VizieR. For Then and now, the same centre and the width go to VizieR, for the stars that moved, and to the Digitized Sky Survey (Space "
    "Telescope Science Institute, USA). When you pick a target there, the place of that object goes to CDS for a picture of the sky. Your picture itself is never sent.",
    "Like any website, these services also see your internet address. Images, file names, your site location and your results "
    "are never sent. The only exception is the cloud forecast, which has its own switch and gets the rounded place.",
)
SHORTCUTS = (
    ("Ctrl+K", "Search everything the application can do"),
    ("Alt+Home", "Home"),
    ("Ctrl and a number or letter", "Open a page. Rest the mouse on its name in the menu to see which"),
    ("Alt+Left", "Back to the previous page"),
    ("F5", "Read the stored data of this page again"),
    ("Page Up, Page Down", "Previous and next exposure in the image viewer"),
    ("F11, Esc", "Picture only, and back, in the image viewer"),
    ("M", "Show or hide the marks in the image viewer"),
    ("Space, X", "Play or pause, and exclude or restore, in Blink. Its Keys button lists the rest"),
    ("Left, Right", "Previous and next measurement or exposure in a graph"),
    ("0", "Show the whole graph again"),
)
WORDS = (
    ("Exposure, sub", "One single photo of a series, before stacking."),
    ("Stack", "Many exposures added up into one picture."),
    ("Magnitude", "How bright something looks. Smaller is brighter: the naked eye sees to about 6, and 5 steps are 100 times less light."),
    ("Arcminute ′, arcsecond ″", "Sizes in the sky. 60″ are 1′, and 60′ are 1°. The full Moon is about 30′ across."),
    ("Transit", "A planet passes in front of its star and dims it a little, mostly by less than 2 %."),
    ("Variable star", "A star whose brightness really changes."),
    ("Light curve", "A graph of the brightness of one star over time."),
    ("Comparison star", "An ordinary star that the others are measured against, so that clouds cancel out."),
    ("Check star", "An ordinary star measured like the others, to see how good the measurements are."),
    ("Scatter", "How much the points of a light curve jump about. Less is better."),
    ("FWHM, star size", "How wide the stars are in the picture. Smaller is sharper."),
    ("Airmass", "How much air you look through: 1 straight up, 2 at 30° height."),
    ("Cosmic ray", "A particle that hit the camera sensor. It leaves a dot or a short line in one exposure."),
    ("Darks, flats, bias", "Photos taken without the sky that show the faults of the camera and telescope, so that these can be taken out."),
    ("Candidate", "Something the program noticed and you may want to check. It is not a discovery yet."),
    ("RA and Dec", "Right ascension and declination: longitude and latitude of the sky."),
)
# Kept by "Restore defaults": what the user is looking at, and the parameters set on the Analysis page.
NOT_A_DEFAULT = {"last_dataset_id", "user_name", "name_asked", "setup_asked", "update_asked", "window", "ui", "engine_params"}


def parse_number(text: str, name: str, low: float, high: float) -> tuple[float | None, str | None]:
    """(value, problem). Empty text is allowed and means "unknown"."""
    text = text.strip().replace("−", "-").replace(",", ".").removesuffix("°").strip()
    sides = {"Latitude": "NS", "Longitude": "EW"}.get(name, "")
    if sides and text[-1:].upper() in tuple(sides):  # 51.5N, 0.1° W
        text, side = text[:-1].strip().removesuffix("°").strip(), text[-1].upper()
        if side in "SW" and not text.startswith("-"):
            text = "-" + text
    if not text:
        return None, None
    try:
        value = float(text)
    except ValueError:
        return (
            None,
            f"{name} must be a number, without a unit.",
        )
    if not math.isfinite(value) or not low <= value <= high:
        return None, f"{name} must be between {low:g} and {high:g}."
    return value, None


def parse_site(
    lat: str, lon: str, elev: str
) -> tuple[tuple[float | None, float | None, float | None], str | None]:
    a, problem = parse_number(lat, "Latitude", -90, 90)
    b, problem = (None, problem) if problem else parse_number(lon, "Longitude", -180, 180)
    c, problem = (None, problem) if problem else parse_number(elev, "Elevation", -500, 9000)
    if problem is None and (a is None) != (b is None):
        problem = "Enter both latitude and longitude, or leave both empty."
    if problem is None and c is not None and a is None:
        problem = "An elevation needs a latitude and longitude."
    return ((None, None, None) if problem else (a, b, c)), problem


def folder_size(folder: Path) -> int:
    total = 0
    for f in folder.rglob("*"):
        try:
            total += f.stat().st_size if f.is_file() else 0
        except OSError:
            continue
    return total


def clear_folder(folder: Path) -> list[str]:
    """Delete what is inside the application's cache folder, and nothing else. Returns what stayed."""
    if folder.resolve() != paths.cache_dir().resolve():
        raise ValueError("Only the application's own cache may be cleared.")
    kept = []
    for item in folder.iterdir():
        try:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
        except OSError as exc:
            kept.append(f"{item.name}: {exc.strerror}")
    return kept


class ThemeCard(QAbstractButton):
    """A small picture of the application in one theme, drawn from that theme's own colours."""

    def __init__(self, p: palettes.Palette):
        super().__init__()
        self.p = p
        self.setCheckable(True)
        self.setAccessibleName(f"{p.title} theme")
        self.setToolTip(p.about)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def sizeHint(self) -> QSize:
        return QSize(204, 172)

    def paintEvent(self, _event: Any) -> None:
        q, c = QPainter(self), self.p
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(3.5, 3.5, self.width() - 7, 112)
        round_, small = theme.corner(6), min(3, c.RADIUS)
        clip = QPainterPath()
        clip.addRoundedRect(box, round_, round_)
        q.save()
        q.setClipPath(clip)
        q.translate(box.topLeft())
        q.fillRect(QRectF(0, 0, box.width(), box.height()), QColor(c.BG))
        q.fillRect(QRectF(0, 0, 44, box.height()), QColor(c.SURFACE))
        q.fillRect(QRectF(44, 0, 1, box.height()), QColor(c.LINE))
        for i in range(5):  # navigation
            if i == 1:
                q.fillRect(QRectF(5, 11 + i * 14, 34, 11), QColor(c.ACCENT_SOFT))
            q.fillRect(QRectF(9, 15 + i * 14, (24, 26, 20, 23, 18)[i], 3), QColor(c.TEXT if i == 1 else c.TEXT_FAINT))
        q.setFont(theme.ui_font(12, QFont.Weight.DemiBold, families=c.UI_FAMILIES))
        q.setPen(QColor(c.TEXT))
        q.drawText(QPointF(53, 17), "M 31")  # in the theme's own font
        q.fillRect(QRectF(54, 22, 84, 3), QColor(c.TEXT_DIM))
        plot = QRectF(54, 34, box.width() - 64, 48)
        q.fillRect(plot, QColor(c.PLOT_BG))
        q.setPen(QPen(QColor(c.PLOT_GRID), 1))
        q.drawRect(plot)
        for color, base, bend in ((c.SERIES[0], 14, 9), (c.SERIES[1], 34, -7)):
            curve = QPainterPath()
            curve.moveTo(plot.left() + 5, plot.top() + base)
            third = (plot.width() - 10) / 3
            curve.cubicTo(plot.left() + 5 + third, plot.top() + base - bend, plot.left() + 5 + 2 * third, plot.top() + base + bend,
                          plot.right() - 5, plot.top() + base - bend / 2)  # fmt: skip
            q.setPen(QPen(QColor(color), 1.8))
            q.drawPath(curve)
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor(c.ACCENT))
        q.drawRoundedRect(QRectF(54, 90, 38, 13), small, small)
        q.setBrush(QColor(c.RAISED))
        q.setPen(QPen(QColor(c.LINE_STRONG), 1))
        q.drawRoundedRect(QRectF(97, 90, 34, 13), small, small)
        q.restore()
        if self.hasFocus():
            edge = QPen(QColor(theme.FOCUS), 3)
        elif self.isChecked():
            edge = QPen(QColor(theme.ACCENT), 2.4)
        else:
            edge = QPen(QColor(theme.LINE_STRONG if self.underMouse() else theme.LINE), 1.2)
        q.setPen(edge)
        q.setBrush(Qt.BrushStyle.NoBrush)
        q.drawRoundedRect(box, round_, round_)
        q.setPen(QColor(theme.TEXT))
        q.setFont(theme.ui_font(13, QFont.Weight.DemiBold if self.isChecked() else QFont.Weight.Normal))
        title = c.title + (" (in use)" if self.isChecked() else "")
        q.drawText(QRectF(5, 120, self.width() - 8, 20), int(Qt.AlignmentFlag.AlignVCenter), title)
        q.setPen(QColor(theme.TEXT_FAINT))
        q.setFont(theme.ui_font(12))
        q.drawText(QRectF(5, 139, self.width() - 8, 32), int(Qt.TextFlag.TextWordWrap), c.about)


class SettingRow(QWidget):
    """Name and explanation at the left, the control at the right, and what is wrong with it underneath."""

    def __init__(self, name: str, help_text: str, field: QWidget):
        super().__init__()
        self.field = field
        if not field.accessibleName():
            field.setAccessibleName(name)
        field.setAccessibleDescription(help_text)
        self.problem = label(role="error", wrap=True)
        self.problem.hide()
        self.help = label(help_text, "faint", wrap=True)
        texts = column(label(name), self.help, self.problem, spacing=2)
        line = row(texts, field, spacing=theme.S5, margins=(0, theme.S1, 0, theme.S1))
        line.setStretch(0, 1)
        line.setAlignment(field, Qt.AlignmentFlag.AlignTop)
        self.setLayout(line)

    def show_problem(self, text: str | None) -> None:
        self.problem.setText(text or "")
        self.problem.setVisible(bool(text))
        set_prop(self.field, "invalid", bool(text))


class SettingsPage(Page):
    CATEGORIES = (
        ("appearance", "Appearance"),
        ("performance", "Performance"),
        ("analysis", "Place and analysis"),
        ("catalogues", "Online lookups"),
        ("storage", "Data storage"),
        ("application", "Application"),
    )

    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self._loading = True
        self.rows: dict[str, SettingRow] = {}
        self.saved = label(role="good")
        self._saved_timer = QTimer(self, interval=2500, singleShot=True)
        self._saved_timer.timeout.connect(self.saved.clear)
        self.tool_row.addStretch(1)
        self.tool_row.addWidget(self.saved)

        self.list = TwoLineList("Categories")
        self.box = QComboBox()
        self.box.setAccessibleName("Category")
        self.stack = QStackedWidget()
        for key, title in self.CATEGORIES:
            self.list.add(title, data=key)
            self.box.addItem(title, key)
            self.stack.addWidget(getattr(self, f"_build_{key}")())
        self.list.currentRowChanged.connect(self._show_category)
        self.box.activated.connect(self._show_category)
        self._side = QWidget()
        self._side.setLayout(column(self.list, margins=(theme.S3, theme.S4, theme.S3, theme.S3)))
        self._side.setFixedWidth(184)
        self._line = vline()
        self._top = QWidget()
        self._top.setLayout(row(self.box, None, margins=(theme.S5, theme.S3, theme.S5, 0)))
        self.banner = Banner()
        self.body.addWidget(self.banner)
        self.body.addWidget(self._top)
        self.body.addLayout(row(self._side, self._line, self.stack, spacing=0), 1)
        self._arrange()

        ctx.hardware_ready.connect(self._show_hardware)
        ctx.updates.changed.connect(self._show_updates)
        self._show_updates()
        ctx.jobs.queue_changed.connect(self._show_cache_state)
        ctx.jobs.finished.connect(self._show_cache_state)
        self._loading = False
        keys = [k for k, _ in self.CATEGORIES]
        last = recall("settings.category", keys[0])
        self._show_category(keys.index(last) if last in keys else 0)

    # ---- construction --------------------------------------------------------------------------
    def _form(self, *items: Any) -> QWidget:
        return reading_column(*items, max_width=FORM_W, spacing=theme.S4)

    def _row(self, key: str, name: str, help_text: str, field: QWidget) -> SettingRow:
        r = SettingRow(name, help_text, field)
        self.rows[key] = r
        return r

    def _switch(self, key: str, name: str, help_text: str, apply: Callable[[bool], None]) -> tuple[QCheckBox, SettingRow]:
        w = QCheckBox()
        w.toggled.connect(lambda on: None if self._loading else apply(on))
        return w, self._row(key, name, help_text, w)

    def _number(self, w: QSpinBox | QDoubleSpinBox, low: float, high: float, suffix: str, setting: str, step: float = 1) -> None:
        w.setRange(low, high)  # type: ignore[arg-type]
        w.setSingleStep(step)  # type: ignore[arg-type]
        if isinstance(w, QDoubleSpinBox):
            w.setDecimals(1)
        w.setSuffix(suffix)
        w.setFixedWidth(FIELD_W)
        w.setKeyboardTracking(False)  # typing 15 must not apply 1 first
        guard_wheel(w, self)
        w.valueChanged.connect(lambda v: self._apply(**{setting: round(v, 1)}))

    def _build_appearance(self) -> QWidget:
        self.cards = QButtonGroup(self)
        self.theme_cards = {}
        for p in palettes.ALL.values():
            card = ThemeCard(p)
            card.clicked.connect(lambda _checked=False, k=p.key: self._choose_theme(k))
            self.cards.addButton(card)
            self.theme_cards[p.key] = card
        self.color, line = self._switch(
            "color",
            "Colour in enlarged pictures",
            "Fills in the two colours each pixel of the camera did not record, from its neighbours. Only for looking: every "
            "measurement uses the stored pixels.",
            self.ctx.set_color,
        )
        self.name = QLineEdit()
        self.name.setMaxLength(greeting.MAX_NAME)
        self.name.setFixedWidth(FIELD_W)
        self.name.editingFinished.connect(self._apply_name)
        return self._form(
            column(
                label("Theme", "heading"),
                label("Changes everything at once, graphs included. Exported reports always use dark text on white.", "faint", wrap=True),
            ),
            FlowRow(*(c for c in self.theme_cards.values() if not c.p.shape), spacing=theme.S3),
            column(
                label("With a character of their own", "heading"),
                label("These also change the corners and the buttons, and most of them the font.", "faint", wrap=True),
            ),
            FlowRow(*(c for c in self.theme_cards.values() if c.p.shape), spacing=theme.S3),
            hline(),
            line,
            hline(),
            self._row("name", "Your name", "For the greeting on the home screen. Kept only on this computer. Leave it empty for no name.", self.name),
        )

    def _build_performance(self) -> QWidget:
        self.workers, self.reserve = QSpinBox(), QDoubleSpinBox()
        self.workers.setSpecialValueText("Automatic")
        self._number(self.workers, 0, 64, "", "workers")
        self._number(self.reserve, 0.2, 64, " GB", "min_free_ram_gb", 0.1)
        self.low, low = self._switch(
            "low",
            "Keep the computer responsive during an analysis",
            "Other programs go first. An analysis takes a little longer while you use them.",
            lambda on: self._apply(low_priority=on),
        )
        self.hardware = KeyValues(150)
        computer = Fold("This computer", memory="settings.computer")
        computer.add(self.hardware)
        return self._form(
            label("Changes apply from the next job on.", "faint"),
            self._row(
                "workers",
                "Images processed at once",
                "More is faster, but uses more memory and makes more heat.",
                self.workers,
            ),
            self._row(
                "reserve", "Pause when free memory falls below", "New images wait until other programs need less.", self.reserve
            ),
            low,
            hline(),
            computer,
        )

    def _build_analysis(self) -> QWidget:
        self.gap = QDoubleSpinBox()
        self._number(self.gap, 0.5, 48, " hours", "session_gap_hours", 0.5)
        self.lat, self.lon, self.elev, self.aperture, self.astap = (QLineEdit() for _ in range(5))
        for w in (self.lat, self.lon, self.elev):
            w.editingFinished.connect(self._apply_site)
        self.town = TownField()
        self.town.setFixedWidth(260)
        self.town.found.connect(self._town_found)
        self.town.editingFinished.connect(self._apply_town)
        self.aperture.editingFinished.connect(self._apply_aperture)
        self.astap.editingFinished.connect(self._apply_astap)
        for w in (self.lat, self.lon, self.elev, self.aperture):
            w.setFixedWidth(FIELD_W)
            w.setPlaceholderText("Not set")
        self.solver = QComboBox()
        for key, name in SOLVERS:
            self.solver.addItem(name, key)
        self.solver.setFixedWidth(260)
        guard_wheel(self.solver, self)
        self.solver.activated.connect(lambda _i: self._apply(solver=self.solver.currentData()))
        self.astap.setFixedWidth(260)
        self.astap.setPlaceholderText("Look in the usual places")
        choose = button("Choose file", self._choose_astap)
        self.astap_state = label(role="faint", wrap=True)
        links = [button("Settings of the analysis modules", lambda: self.ctx.navigate("analysis"), "link")]
        return self._form(
            self._row(
                "gap",
                "Start a new session after a gap of",
                "For exposures imported from now on. Existing sessions are not changed.",
                self.gap,
            ),
            hline(),
            column(
                label("Your place and telescope", "heading"),
                label(
                    "Used for corrections that depend on your place on Earth, when an exposure does not record it. Leave a field "
                    "empty if you do not know it. It stays on this computer.",
                    "faint",
                    wrap=True,
                ),
            ),
            self._row("town", "Town", "Choose one near you, and it fills in the two numbers below. Towns: GeoNames, CC BY 4.0", self.town),
            self._row("lat", "Latitude", "Decimal degrees, south is negative", self.lat),
            self._row("lon", "Longitude", "Decimal degrees, west is negative", self.lon),
            self._row("elev", "Elevation", "Metres above sea level", self.elev),
            self._row(
                "aperture",
                "Telescope aperture in mm",
                "For the twinkling of stars in the error bars of brightness, when an exposure does not record it.",
                self.aperture,
            ),
            hline(),
            column(
                label("Finding sky positions", "heading"),
                label(
                    "Some exposures do not say exactly where they point. It can be worked out from the stars, in two ways, and each stands "
                    "in when the other finds nothing. The built-in way needs no other program, but the file must say roughly where the "
                    "telescope pointed. The free program ASTAP may be more accurate, knows many more stars and can search the whole sky. "
                    "Your files are only read.",
                    "faint",
                    wrap=True,
                ),
            ),
            self._row("solver", "Try first", "The other way is the backup", self.solver),
            self._row("astap", "ASTAP program", "Full path of astap.exe or astap_cli.exe", self.astap),
            row(choose, self.astap_state, None),
            *(links if self.ctx.has_page("analysis") else []),
        )

    def _build_catalogues(self) -> QWidget:
        self.online, online = self._switch("online", "Allow online lookups", ONLINE_SHORT, self._set_online)
        self.auto, auto = self._switch(
            "auto",
            "Look up new findings after every analysis",
            "For possible variable stars, transits and moving objects. Otherwise only when you ask.",
            lambda on: self._apply(auto_identify=on),
        )
        self.weather, weather = self._switch(
            "weather",
            "Cloud forecast on the Tonight page",
            "Separate from the lookups above. While that page is open, the place it uses is sent to the weather service Open-Meteo, "
            "rounded to 0.1 degrees (about 11 km).",
            lambda on: self._apply(weather_enabled=on),
        )
        self.cache_days = QSpinBox()
        self._number(self.cache_days, 1, 3650, " days", "catalogue_cache_days")
        more = Fold("What is sent, and to whom", memory="settings.privacy")
        for text in ONLINE_TEXT:
            more.add(label(text, "dim", wrap=True, selectable=True))
        return self._form(
            online,
            more,
            hline(),
            auto,
            self._row(
                "cache_days",
                "Keep catalogue answers for",
                "Within this time a repeated question is answered from this computer.",
                self.cache_days,
            ),
            hline(),
            weather,
        )

    def _build_storage(self) -> QWidget:
        self.limit = QDoubleSpinBox()
        self._number(self.limit, 0.5, 500, " GB", "cache_limit_gb", 0.5)
        self.cache_text = label("Measuring", "dim")
        self.clear = button("Clear stored measurements", self._clear_cache)
        self.cache_result = NoteList()
        self.manage = button("Manage datasets", lambda: DatasetManager(self, self.ctx).exec())
        self.clear_all = button("Clear all datasets", lambda: dataset_manager.remove(self, self.ctx, self.ctx.store.datasets()), "danger")
        self.ctx.data_changed.connect(self._show_datasets)
        self._show_datasets()
        self.forget = button("Delete my name, place and saved copies", self._forget)
        self.forget_result = NoteList()
        self.folder = ElidedLabel()
        self.folder.setFont(theme.mono_font())
        line = row(self.folder, button("Open folder", self._open_folder), spacing=theme.S3)
        line.setStretch(0, 1)
        return self._form(
            column(
                label("Your data", "heading"),
                label(
                    "The investigation database, results, reports, backups and logs. The folder is separate from the application: "
                    "updating or removing the application does not touch it. Your exposures stay where they are.",
                    "faint",
                    wrap=True,
                ),
            ),
            line,
            hline(),
            column(
                label("Datasets", "heading"),
                label(
                    "Clearing removes every dataset with its analyses, candidates, light curves and notes, for example after trying things out. "
                    f"{dataset_manager.NOT_TOUCHED} Manage datasets lets you rename them or remove only some.",
                    "faint",
                    wrap=True,
                ),
            ),
            row(self.manage, self.clear_all, None),
            hline(),
            self._row(
                "limit",
                "Space for stored measurements",
                "Kept so that images need not be read again. The oldest are dropped first.",
                self.limit,
            ),
            row(self.cache_text, None, self.clear),
            self.cache_result,
            hline(),
            column(
                label("Name, place and saved copies", "heading"),
                label(
                    "Deletes your name, your observing place (also the one stored with your exposures), the list of recently opened files, and "
                    "everything that can be fetched or calculated again. Datasets, results, reports and your own files are kept.",
                    "faint",
                    wrap=True,
                ),
            ),
            row(self.forget, None),
            self.forget_result,
        )

    def _build_application(self) -> QWidget:
        keys = KeyValues(170)
        keys.set_rows(SHORTCUTS)
        words = Fold("Words explained", "Magnitude, comparison star, FWHM and others", memory="settings.words")
        meant = KeyValues(170)
        meant.set_rows(WORDS)
        words.add(meant)
        facts = KeyValues(170)
        facts.set_rows([("Version", __version__), ("Licence", "GNU GPL version 3. Free software, without any warranty"), ("Log files", str(paths.logs_dir()))])
        logs = button("Open the log folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.logs_dir()))))
        self.update_checks, checks = self._switch(
            "update_checks",
            "Look for a new version at every start",
            "Asks GitHub for the newest version. Nothing about you, your exposures or this copy is sent; like any website, GitHub sees "
            "your internet address. Nothing is downloaded or installed until you say so.",
            lambda on: self._apply(update_checks=on, update_asked=True),
        )
        self.look = button("Look now", lambda: self.ctx.updates.check())
        self.update_state = label(role="dim", wrap=True)
        found = row(self.look, self.update_state, spacing=theme.S3)
        found.setStretch(1, 1)
        self.cloudy, cloud_row = self._switch(clouds.KEY, "minstfarlig mode", "Only for fun. Your pictures and results stay as they are.", self._set_cloudy)
        cloud_row.setObjectName(clouds.SWITCH)
        return self._form(
            label(APP_NAME, "heading"),
            facts,
            row(logs, None),
            hline(),
            label("Updates", "heading"),
            checks,
            found,
            hline(),
            label("Keyboard shortcuts", "heading"),
            keys,
            hline(),
            words,
            hline(),
            column(
                label("Restore defaults", "heading"),
                label(
                    "Sets everything on these pages back, including the theme, your observing site and online lookups. Datasets, "
                    "results and the settings of the analysis modules are kept.",
                    "faint",
                    wrap=True,
                ),
            ),
            row(button("Restore defaults", self._restore_defaults), None),
            hline(),
            cloud_row,
        )

    # ---- layout --------------------------------------------------------------------------------
    def activate(self, view: str | None = None, **_: Any) -> None:
        """``view`` is a key of CATEGORIES."""
        keys = [k for k, _ in self.CATEGORIES]
        if view in keys:
            self._show_category(keys.index(view))

    def _show_category(self, i: int) -> None:
        if i < 0:
            return
        self.stack.setCurrentIndex(i)
        for w in (self.list, self.box):
            w.blockSignals(True)
        self.list.setCurrentRow(i)
        self.box.setCurrentIndex(i)
        for w in (self.list, self.box):
            w.blockSignals(False)
        remember("settings.category", self.CATEGORIES[i][0])

    def _arrange(self) -> None:
        wide = self.width() >= 860
        self._side.setVisible(wide)
        self._line.setVisible(wide)
        self._top.setVisible(not wide)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._arrange()

    # ---- values --------------------------------------------------------------------------------
    def refresh(self) -> None:
        self._load()
        self._show_hardware()
        self._measure_cache()
        self._find_astap()
        self.folder.setText(str(paths.home()))

    def _set_cloudy(self, on: bool) -> None:
        remember(clouds.KEY, on)
        clouds.set_cloudy(self.window(), on)

    def _load(self) -> None:
        cfg = self.ctx.settings
        self._loading = True
        self.cloudy.setChecked(bool(recall(clouds.KEY, False)))
        self.theme_cards[palettes.get(cfg.theme).key].setChecked(True)
        self.color.setChecked(cfg.color_close_ups)
        if not self.name.hasFocus():
            self.name.setText(cfg.user_name)
        self.workers.setValue(cfg.workers)
        self.reserve.setValue(cfg.min_free_ram_gb)
        self.low.setChecked(cfg.low_priority)
        self.gap.setValue(cfg.session_gap_hours)
        for key, v in (
            ("lat", cfg.site_lat_deg),
            ("lon", cfg.site_lon_deg),
            ("elev", cfg.site_elev_m),
            ("aperture", cfg.telescope_aperture_mm),
            ("astap", cfg.astap_path or None),
        ):
            field = getattr(self, key)
            if self.rows[key].problem.isHidden() and not field.hasFocus():  # keep what is still being corrected
                field.setText("" if v is None else v if isinstance(v, str) else repr(v).removesuffix(".0"))
        self.solver.setCurrentIndex(max(0, self.solver.findData(cfg.solver)))
        self.online.setChecked(cfg.online_enabled)
        self.update_checks.setChecked(cfg.update_checks)
        self.auto.setChecked(cfg.auto_identify)
        self.weather.setChecked(cfg.weather_enabled)
        self._show_online(cfg.online_enabled)
        self.cache_days.setValue(cfg.catalogue_cache_days)
        self.limit.setValue(cfg.cache_limit_gb)
        self._loading = False

    def _apply(self, **changes: Any) -> bool:
        """Store changed values. False when they could not be written."""
        cfg = self.ctx.settings
        before = {k: getattr(cfg, k) for k in changes}
        if self._loading or before == changes:
            return True
        for k, v in changes.items():
            setattr(cfg, k, v)
        try:
            cfg.save()
        except OSError as exc:
            for k, v in before.items():
                setattr(cfg, k, v)
            self.banner.show_message(
                "error", f"The settings could not be saved: {exc.strerror}. Check that the data folder is writable."
            )
            self._load()
            return False
        self.banner.hide()
        self.saved.setText("Saved")
        self._saved_timer.start()
        self.ctx.settings_changed.emit()
        return True

    def _choose_theme(self, key: str) -> None:
        if key != self.ctx.settings.theme and self._apply(theme=key):
            self.ctx.theme_requested.emit(key)

    def _apply_name(self) -> None:
        name = greeting.clean_name(self.name.text())
        self.name.setText(name)
        if name != self.ctx.settings.user_name:
            self._apply(user_name=name, name_asked=True)

    def _set_online(self, on: bool) -> None:
        self._apply(online_enabled=on)
        self._show_online(self.ctx.settings.online_enabled)

    def _show_online(self, on: bool) -> None:
        for key in ("auto", "cache_days"):
            self.rows[key].setEnabled(on)

    def _town_found(self, lat: float, lon: float) -> None:
        self.rows["town"].show_problem(None)
        self.lat.setText(f"{lat:g}")
        self.lon.setText(f"{lon:g}")
        self._apply_site()

    def _apply_town(self) -> None:
        if self.town.text().strip() and self.town.place() is None:
            self.rows["town"].show_problem(UNKNOWN)
        else:
            self.rows["town"].show_problem(None)
            self.town.tell()

    def _apply_site(self) -> None:
        """Latitude and longitude only mean something together, so they are stored together."""
        fields = {"lat": ("Latitude", -90, 90), "lon": ("Longitude", -180, 180), "elev": ("Elevation", -500, 9000)}
        bad = False
        for key, (name, low, high) in fields.items():
            _value, problem = parse_number(getattr(self, key).text(), name, low, high)
            self.rows[key].show_problem(problem)
            bad |= problem is not None
        if bad:
            return
        site, problem = parse_site(self.lat.text(), self.lon.text(), self.elev.text())
        if problem:
            missing = "elev" if not self.lat.text().strip() and not self.lon.text().strip() else "lon" if self.lat.text().strip() else "lat"
            self.rows[missing].show_problem(problem)
            return
        self._apply(site_lat_deg=site[0], site_lon_deg=site[1], site_elev_m=site[2])

    def _apply_aperture(self) -> None:
        value, problem = parse_number(self.aperture.text(), "Telescope aperture", 10, 5000)
        self.rows["aperture"].show_problem(problem)
        if problem is None:
            self._apply(telescope_aperture_mm=value)

    def _apply_astap(self) -> None:
        text = self.astap.text().strip().strip('"')
        problem = None
        if text and not Path(text).is_file():
            problem = "There is no file at that path."
        elif text and Path(text).name.lower() not in ("astap.exe", "astap_cli.exe", "astap", "astap_cli"):
            problem = "That is not ASTAP. The program is called astap.exe or astap_cli.exe."
        self.rows["astap"].show_problem(problem)
        if problem is None and self._apply(astap_path=text):
            self._find_astap()

    def _choose_astap(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose the ASTAP program", self.astap.text(), "ASTAP (astap*.exe);;All files (*)")
        if path:
            self.astap.setText(str(Path(path)))
            self._apply_astap()

    def _find_astap(self) -> None:
        cfg = Settings(astap_path=self.ctx.settings.astap_path)

        def find() -> Path | None:
            from ..ingest.platesolve import find_astap

            return find_astap(cfg)

        def show(found: Path | None) -> None:
            self.astap_state.setText(
                f"Found: {found}" if found else "ASTAP is not installed. You only need it if the built-in way cannot find a position."
            )

        background.run(self, find, show)

    def _restore_defaults(self) -> None:
        if not confirm(
            self,
            "Restore all defaults?",
            "The theme, limits, observing site, ASTAP path and catalogue choices go back to how they were when the application was "
            "new. Datasets, results and the settings of the analysis modules are kept.",
            "Restore defaults",
            danger=True,
        ):
            return
        fresh = Settings()
        for r in self.rows.values():
            r.show_problem(None)
        old = theme.current.key
        color = self.ctx.settings.color_close_ups
        self._apply(**{k: getattr(fresh, k) for k in Settings.__dataclass_fields__ if k not in NOT_A_DEFAULT})
        self._load()
        if color != self.ctx.settings.color_close_ups:
            self.ctx.color_changed.emit(self.ctx.settings.color_close_ups)
        if old != self.ctx.settings.theme:
            self.ctx.theme_requested.emit(self.ctx.settings.theme)

    def _show_updates(self) -> None:
        self.update_state.setText(self.ctx.updates.status)
        self.look.setEnabled(not self.ctx.updates.busy)

    # ---- facts ---------------------------------------------------------------------------------
    def _show_hardware(self) -> None:
        hw = self.ctx.hardware
        if hw is None:
            self.hardware.set_rows([("Processor", "Detecting")])
            return
        self.hardware.set_rows([
            ("Processor", hw.cpu),
            ("Cores", f"{hw.physical_cores} physical, {hw.logical_cores} logical"),
            ("Memory", f"{hw.ram_gb:g} GB installed, {hardware.available_ram_gb():.1f} GB free now"),
            ("Graphics", f"{hw.gpu} (not used: nothing here has been measured to run faster on it)" if hw.gpu else "Not needed"),
        ])  # fmt: skip
        self.workers.setSpecialValueText(f"Automatic ({hardware.default_workers(hw)})")
        self.workers.setMaximum(max(1, hw.logical_cores))

    def _measure_cache(self) -> None:
        self._show_cache_state()
        background.run(
            self,
            lambda: folder_size(paths.cache_dir()),
            lambda n: self.cache_text.setText(f"{fmt.file_size(n)} in use now"),
            lambda exc: self.cache_text.setText(f"The size could not be read: {exc}"),
        )

    def _show_datasets(self) -> None:
        some = bool(self.ctx.store.datasets())
        for b in (self.manage, self.clear_all):
            b.setEnabled(some)
            b.setToolTip("" if some else "There are no datasets")

    def _show_cache_state(self, _info: Any = None) -> None:
        busy = self.ctx.jobs.busy
        self.clear.setEnabled(not busy)
        self.clear.setToolTip("Not available while a job is running" if busy else "")
        self.forget.setEnabled(not busy)
        self.forget.setToolTip(self.clear.toolTip())

    def _clear_cache(self) -> None:
        if not confirm(
            self,
            "Clear the stored measurements?",
            "They are calculated again when needed, so the next analysis takes longer. Datasets, results, reports and your FITS "
            "files are kept.",
            "Clear",
            danger=True,
        ):
            return
        self.clear.setEnabled(False)
        self.cache_text.setText("Clearing")

        def done(kept: list[str]) -> None:
            text = [f"{fmt.count(len(kept), 'item')} could not be deleted, probably because a file is in use."] if kept else []
            self.cache_result.set_texts(text, "warn")
            self._measure_cache()

        def failed(exc: Exception) -> None:
            self.cache_result.set_texts([f"The stored measurements could not be cleared: {exc}"], "error")
            self._measure_cache()

        background.run(self, lambda: clear_folder(paths.cache_dir()), done, failed)

    def _forget(self) -> None:
        if not confirm(
            self,
            "Delete your name, place and saved copies?",
            "This cannot be undone. Your results stay, but a new analysis cannot use your place until you enter it again or import the "
            "exposures again. Backups, reports and logs you already have are not changed, and airmass values in stored light curves stay. "
            "Your FITS files may hold your place as well; they are never changed.",
            "Delete",
            danger=True,
        ):
            return
        self.forget.setEnabled(False)

        def finish(notes: list[str], role: str) -> None:
            self.forget_result.set_texts(notes, role)
            self._load()
            self.ctx.settings_changed.emit()
            self._measure_cache()

        def done(kept: list[str]) -> None:
            stayed = f"{fmt.count(len(kept), 'item')} could not be deleted, probably because a file is in use."
            finish([stayed] if kept else ["Deleted."], "warn" if kept else "info")

        store, cfg = self.ctx.store, self.ctx.settings
        background.run(self, lambda: forget.everything(store, cfg), done, lambda exc: finish([f"Not everything could be deleted: {exc}"], "error"))

    def _open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.home())))
