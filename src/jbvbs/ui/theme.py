"""Every colour, size and font of the interface, one style sheet, and the plot helpers.

The colours come from palettes.py: ``use(key)`` makes one theme current and ``apply(app)`` restyles the application.
The accent means "you can use this" and FOCUS "the keyboard is here". Amber and red are only used for real warnings and
errors. Data colours are separate (CATEGORY_COLORS, PLOT_SERIES) and never carry a status.
"""

from __future__ import annotations

from pathlib import Path
from string import Template
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette

from ..core.models import Category
from . import palettes

if TYPE_CHECKING:
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication, QWidget

ASSET_ROOT = Path(__file__).with_name("assets")

# ---- colours ---------------------------------------------------------------------------------
# Set by use() from the chosen palette. Always read them as theme.NAME when something is drawn or built, never
# "from .theme import NAME", a default argument or a module constant: those would keep the first theme's colour.
current: palettes.Palette = palettes.get(palettes.DEFAULT)
BG = SURFACE = RAISED = RAISED_HOVER = ROW_HOVER = LINE = LINE_STRONG = ""
TEXT = TEXT_DIM = TEXT_FAINT = DISABLED = ""
ACCENT = ACCENT_HOVER = ACCENT_PRESSED = ACCENT_SOFT = LINK = FOCUS = ON_ACCENT = ""
GOOD = WARN = ERROR = DANGER = ON_DANGER = ""
PLOT_BG = PLOT_GRID = PLOT_AXIS = PLOT_ERRORBAR = PLOT_FLAGGED = PLOT_NEUTRAL = ""
QUIET_SERIES = VIEW_BG = ASSETS = ""
FOCUS_WIDTH = 1
STRONG = False
RADIUS = 5  # of corners
EDGE = ""

# ---- sizes (device independent pixels; Qt scales them on high-DPI displays) -------------------
S1, S2, S3, S4, S5, S6 = 4, 8, 12, 16, 24, 32
ROW_H = 30
CONTROL_H = 32
NAV_WIDE, NAV_NARROW = 192, 56
NAV_COLLAPSE_BELOW = 1080  # window width under which the navigation shows icons only
NAV_COLLAPSE_LOW = 690  # and window height: with headings and names it needs about 655
HEADER_H = 52
PANEL_W = 320  # side panels
MAX_CONTENT = 1360  # reading pages stop growing here; tables, pictures and graphs use everything
MIN_WINDOW = (860, 480)  # fits 1366x768 at 150 % scaling

# ---- fonts -----------------------------------------------------------------------------------
UI_FAMILIES: tuple[str, ...] = ()  # set by use()
MONO_FAMILIES = ["Cascadia Mono", "Consolas", "Courier New"]


def ui_font(
    px: int = 13, weight: QFont.Weight = QFont.Weight.Normal, tabular: bool = False, families: tuple[str, ...] = ()
) -> QFont:
    f = QFont()
    f.setFamilies(list(families or UI_FAMILIES))
    f.setPixelSize(px)
    f.setWeight(weight)
    if tabular:
        f.setFeature(QFont.Tag("tnum"), 1)
    return f


def mono_font(px: int = 12) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(px)
    return f


# ---- data colours ----------------------------------------------------------------------------
# Fixed per category so a finding keeps its colour on every page. Always pair with CATEGORY_SYMBOLS
# or a label: colour alone must never carry the meaning.
_CATEGORY_ORDER = (  # position in Palette.SERIES
    Category.VARIABLE_STAR, Category.TRANSIT, Category.COSMIC_RAY, Category.SATELLITE, Category.MOVING_OBJECT,
    Category.TRANSIENT, Category.SENSOR_DEFECT, Category.ANOMALY,
)  # fmt: skip
CATEGORY_COLORS: dict[str, str] = {}
CATEGORY_SYMBOLS: dict[str, str] = {  # pyqtgraph symbol names
    Category.VARIABLE_STAR: "o",
    Category.TRANSIT: "t",
    Category.COSMIC_RAY: "s",
    Category.SATELLITE: "d",
    Category.MOVING_OBJECT: "t1",
    Category.TRANSIENT: "star",
    Category.SENSOR_DEFECT: "p",
    Category.ANOMALY: "h",
    Category.IMAGE_QUALITY: "+",
}

PLOT_TEXT = ""
PLOT_POINT = ""  # measured points
PLOT_MODEL = ""  # fitted curves, drawn as lines, never as points
PLOT_PREDICTED = ""  # what a catalogue predicts
PLOT_SERIES: list[str] = []


def use(key: str) -> palettes.Palette:
    """Make a theme current. Call apply() afterwards, and rebuild what was built with the old colours."""
    global current, ASSETS, PLOT_TEXT, PLOT_POINT, PLOT_MODEL, PLOT_PREDICTED
    current = p = palettes.get(key)
    globals().update(palettes.values(p))
    ASSETS = (ASSET_ROOT / p.key).as_posix()
    CATEGORY_COLORS.update(zip(_CATEGORY_ORDER, p.SERIES, strict=True))
    CATEGORY_COLORS[Category.IMAGE_QUALITY] = p.QUIET_SERIES
    PLOT_SERIES[:] = p.SERIES
    PLOT_TEXT, PLOT_POINT, PLOT_MODEL, PLOT_PREDICTED = p.TEXT_DIM, p.SERIES[0], p.SERIES[1], p.SERIES[2]
    return p


def corner(px: float) -> float:
    """The radius of a drawn corner that is ``px`` in the plain themes: never rounder than the theme itself."""
    return px if current.RADIUS >= 5 else min(px, current.RADIUS)


GRID_ALPHA = 0.22


def style_plot(
    plot: pg.PlotWidget | pg.PlotItem, x_label: str = "", y_label: str = "", grid: bool = True
) -> None:
    """Apply the house style to a pyqtgraph plot. Pass axis labels including their unit."""
    import pyqtgraph as pg

    item = plot.getPlotItem() if isinstance(plot, pg.PlotWidget) else plot
    if isinstance(plot, pg.PlotWidget):
        plot.setBackground(PLOT_BG)
    for side in ("left", "bottom"):
        axis = item.getAxis(side)
        axis.setPen(pg.mkPen(PLOT_GRID))
        axis.setTextPen(pg.mkPen(PLOT_TEXT))
        axis.setStyle(tickFont=ui_font(11, tabular=True), tickLength=-4)
        axis.enableAutoSIPrefix(False)
    for side, text in (("left", y_label), ("bottom", x_label)):
        if text:
            item.setLabel(side, text, color=PLOT_TEXT, **{"font-size": "12px"})
    item.showGrid(x=grid, y=grid, alpha=GRID_ALPHA)
    item.hideButtons()


def data_pen(color: str, width: float = 2.0, dashed: bool = False):
    """A pen of constant on-screen width for curves and overlays."""
    import pyqtgraph as pg

    return pg.mkPen(color, width=width, style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)


# ---- style sheet -----------------------------------------------------------------------------
_QSS = Template("""
* { outline: none; }
QWidget { color: $TEXT; }
QMainWindow, QDialog, QWidget[surface="bg"] { background: $BG; }
QWidget[surface="panel"] { background: $SURFACE; }
QFrame[line="h"] { background: $LINE; max-height: 1px; min-height: 1px; border: none; }
QFrame[line="v"] { background: $LINE; max-width: 1px; min-width: 1px; border: none; }

QLabel { background: transparent; }
QLabel[role="greeting"] { font-size: 34px; font-weight: 600; }
QLabel[role="greeting-line"] { font-size: 17px; color: $TEXT_DIM; }
QLabel[role="hero"] { font-size: 26px; font-weight: 600; }
QLabel[role="title"] { font-size: 19px; font-weight: 600; }
QLabel[role="heading"] { font-size: 15px; font-weight: 600; }
QLabel[role="section"] { font-size: 12px; font-weight: 600; color: $TEXT_DIM; }
QLabel[role="figure"] { font-size: 26px; font-weight: 600; }
QLabel[role="figure-small"] { font-size: 17px; font-weight: 600; }
QLabel[role="dim"] { color: $TEXT_DIM; }
QLabel[role="faint"] { color: $TEXT_FAINT; font-size: 12px; }
QLabel[role="strong"] { font-weight: 600; }
QLabel[role="good"] { color: $GOOD; }
QLabel[role="missing"] { color: $TEXT_FAINT; }
QLabel[role="warn"] { color: $WARN; }
QLabel[role="error"] { color: $ERROR; }
QLabel:disabled { color: $DISABLED; }

QPushButton { background: $RAISED; border: 1px solid $LINE_STRONG; border-radius: ${RADIUS}px;
  padding: 0 14px; min-height: 30px; }
QPushButton:hover { background: $RAISED_HOVER; }
QPushButton:pressed { background: $LINE; }
QPushButton:focus { border: ${FOCUS_WIDTH}px solid $FOCUS; }
QPushButton::menu-indicator { image: url("$ASSETS/chevron-down.svg"); width: 12px; height: 12px;
  subcontrol-origin: padding; subcontrol-position: center right; right: 8px; }
QPushButton[menu="true"] { padding-right: 26px; }
QPushButton[kind="primary"]::menu-indicator { image: url("$ASSETS/chevron-down-on.svg"); }
QPushButton:disabled { color: $DISABLED; border-color: $LINE; background: transparent; }
QPushButton:checked { background: $ACCENT_SOFT; border-color: $ACCENT; }
QPushButton[kind="primary"] { background: $ACCENT; border-color: $ACCENT; color: $ON_ACCENT; font-weight: 600; }
QPushButton[kind="primary"]:hover { background: $ACCENT_HOVER; border-color: $ACCENT_HOVER; }
QPushButton[kind="primary"]:pressed { background: $ACCENT_PRESSED; }
QPushButton[kind="primary"]:focus { border: 2px solid $TEXT; }
QPushButton[kind="primary"]:disabled { background: $RAISED; border-color: $LINE; color: $DISABLED; }
QPushButton[kind="danger"] { background: $DANGER; border-color: $DANGER; color: $ON_DANGER; font-weight: 600; }
QPushButton[kind="danger"]:hover { border-color: $TEXT; }
QPushButton[kind="danger"]:focus { border: 2px solid $TEXT; }
QPushButton[kind="danger"]:disabled { background: $RAISED; border-color: $LINE; color: $DISABLED; }
QPushButton[kind="tile-link"] { background: transparent; border: 1px solid transparent; color: $LINK; padding: 0 8px 0 4px; min-height: 0; text-align: left; }
QPushButton[kind="tile-link"]:hover { background: $RAISED_HOVER; color: $TEXT; }
QPushButton[kind="tile-link"]:focus { border-color: $FOCUS; }
QPushButton[kind="find"] { color: $TEXT_DIM; padding: 0 16px 0 10px; min-height: 36px; text-align: left; }
QPushButton[kind="group"] { background: transparent; border: 1px solid transparent; color: $TEXT_FAINT; font-size: 12px; padding: 0 6px; min-height: 20px; max-height: 20px; text-align: left; }
QPushButton[kind="group"]:hover { color: $TEXT; }
QPushButton[kind="group"]:focus { border-color: $FOCUS; }
QPushButton[kind="quiet"] { background: transparent; border-color: transparent; color: $TEXT_DIM; padding: 0 10px; }
QPushButton[kind="quiet"]:hover { background: $RAISED_HOVER; color: $TEXT; }
QPushButton[kind="quiet"]:checked { background: $ACCENT_SOFT; color: $TEXT; }
QPushButton[kind="quiet"]:focus { border-color: $FOCUS; }
QPushButton[kind="quiet"]:disabled { color: $DISABLED; }
QPushButton[kind="chip"] { background: transparent; border-color: $LINE_STRONG; color: $TEXT_DIM; padding: 0 10px;
  min-height: 26px; border-radius: ${CHIP_RADIUS}px; }
QPushButton[kind="chip"]:hover { background: $RAISED_HOVER; color: $TEXT; }
QPushButton[kind="chip"]:checked { background: $ACCENT_SOFT; border-color: $ACCENT; color: $TEXT; }
QPushButton[kind="chip"]:focus { border-color: $FOCUS; }
QPushButton[kind="fold"] { background: transparent; border: 1px solid transparent; color: $TEXT; font-weight: 600;
  text-align: left; padding: 0 6px 0 2px; min-height: 28px; }
QPushButton[kind="fold"]:hover { background: $ROW_HOVER; }
QPushButton[kind="fold"]:focus { border-color: $FOCUS; }
QPushButton[large="true"] { min-height: 40px; font-size: 15px; padding: 0 22px; }
QPushButton[kind="link"] { background: transparent; border: 1px solid transparent; color: $LINK;
  padding: 0 4px; min-height: 24px; text-align: left; }
QPushButton[kind="link"]:hover { text-decoration: underline; }
QPushButton[kind="link"]:focus { border-color: $FOCUS; }
QPushButton[kind="link"]:disabled { color: $DISABLED; }

QToolButton { background: transparent; border: 1px solid transparent; border-radius: ${RADIUS}px; padding: 4px; }
QToolButton:hover { background: $RAISED_HOVER; }
QToolButton:pressed, QToolButton:checked { background: $ACCENT_SOFT; }
QToolButton:focus { border: ${FOCUS_WIDTH}px solid $FOCUS; }
QToolButton:disabled { color: $DISABLED; }
QToolButton::menu-indicator { image: none; }

QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit {
  background: $RAISED; border: 1px solid $LINE_STRONG; border-radius: ${RADIUS}px; padding: 0 8px;
  selection-background-color: $ACCENT; selection-color: $ON_ACCENT; }
QLineEdit, QComboBox, QAbstractSpinBox { min-height: 30px; }
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover { border-color: $DISABLED; }
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {
  border: ${FOCUS_WIDTH}px solid $FOCUS; }
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled { color: $DISABLED; border-color: $LINE;
  background: transparent; }
QLineEdit[invalid="true"] { border-color: $ERROR; }
QComboBox { padding-right: 26px; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: url("$ASSETS/chevron-down.svg"); width: 14px; height: 14px; }
QComboBox::down-arrow:disabled { image: url("$ASSETS/chevron-down-off.svg"); }
QComboBox QAbstractItemView { background: $RAISED; border: 1px solid $LINE_STRONG; padding: 4px;
  selection-background-color: $ACCENT_SOFT; selection-color: $TEXT; }
QAbstractSpinBox { padding-right: 20px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { background: transparent; border: none; width: 20px; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: $RAISED_HOVER; }
QAbstractSpinBox::up-arrow { image: url("$ASSETS/chevron-up.svg"); width: 11px; height: 11px; }
QAbstractSpinBox::down-arrow { image: url("$ASSETS/chevron-down.svg"); width: 11px; height: 11px; }

QCheckBox { spacing: 8px; min-height: 24px; background: transparent; }
QCheckBox::indicator, QTableView::indicator { width: 16px; height: 16px; border: 1px solid $DISABLED; border-radius: ${SMALL_RADIUS}px; background: $RAISED; }
QCheckBox::indicator:hover { border-color: $ACCENT_HOVER; }
QCheckBox::indicator:checked, QTableView::indicator:checked { background: $ACCENT; border-color: $ACCENT; image: url("$ASSETS/check.svg"); }
QCheckBox::indicator:indeterminate { background: $ACCENT; border-color: $ACCENT; image: url("$ASSETS/dash.svg"); }
QCheckBox::indicator:disabled { border-color: $LINE_STRONG; background: transparent; }
QCheckBox::indicator:checked:disabled { background: $DISABLED; }
QCheckBox::indicator:focus { border: 2px solid $FOCUS; }
QCheckBox:focus { color: $FOCUS; }
QCheckBox:disabled { color: $DISABLED; }

QSlider { min-height: 24px; background: transparent; }
QSlider::groove:horizontal { height: 3px; background: $LINE_STRONG; border-radius: 1px; }
QSlider::sub-page:horizontal { background: $ACCENT; border-radius: 1px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: $TEXT; }
QSlider::handle:horizontal:hover { background: $ACCENT_HOVER; }
QSlider::handle:horizontal:focus { background: $FOCUS; }
QSlider::sub-page:horizontal:disabled { background: $LINE_STRONG; }
QSlider::handle:horizontal:disabled { background: $DISABLED; }

QProgressBar { background: $LINE; border: none; border-radius: 2px; max-height: 4px; min-height: 4px; }
QProgressBar::chunk { background: $ACCENT; border-radius: 2px; }

QAbstractItemView { background: transparent; border: none; alternate-background-color: transparent;
  selection-background-color: $ACCENT_SOFT; selection-color: $TEXT; }
QListView::item { padding: 6px 8px; border-radius: ${RADIUS}px; border: 1px solid transparent; }
QListView::item:hover { background: $ROW_HOVER; }
QListView::item:selected { background: $ACCENT_SOFT; color: $TEXT; }
QListView::item:focus { border-color: $FOCUS; }
QTableView { gridline-color: transparent; }
QTableView::item { padding: 0 8px; border: none; border-bottom: 1px solid $LINE; }
QTableView::item:selected { background: $ACCENT_SOFT; color: $TEXT; }
QCalendarWidget { min-width: 252px; min-height: 200px; }
QCalendarWidget QTableView::item { padding: 0; }
QTableView { border: 1px solid transparent; }
QTableView:focus { border: 1px solid $FOCUS; }
QHeaderView { background: transparent; }
QHeaderView::section { background: $BG; color: $TEXT_FAINT; border: none; border-bottom: 1px solid $LINE_STRONG;
  padding: 0 8px; min-height: 28px; font-size: 12px; font-weight: 600; }
QHeaderView::section:hover { color: $TEXT; }
QHeaderView::up-arrow { image: url("$ASSETS/chevron-up.svg"); width: 10px; height: 10px;
  subcontrol-position: center right; right: 4px; }
QHeaderView::down-arrow { image: url("$ASSETS/chevron-down.svg"); width: 10px; height: 10px;
  subcontrol-position: center right; right: 4px; }
QWidget[surface="panel"] QHeaderView::section { background: $SURFACE; }
QTableCornerButton::section { background: transparent; border: none; }

QTabWidget::pane { border: none; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: $TEXT_DIM; padding: 6px 2px; margin-right: 20px;
  border-bottom: 2px solid transparent; }
QTabBar::tab:hover { color: $TEXT; }
QTabBar::tab:selected { color: $TEXT; font-weight: 600; border-bottom-color: $ACCENT; }
QTabBar::tab:focus { color: $FOCUS; }

QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget[surface="clear"] { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle { background: $LINE_STRONG; border-radius: ${SMALL_RADIUS}px; margin: 2px; }
QScrollBar::handle:vertical { min-height: 32px; }
QScrollBar::handle:horizontal { min-width: 32px; }
QScrollBar::handle:hover { background: $DISABLED; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QAbstractScrollArea::corner { background: transparent; }

QSplitter::handle { background: $LINE; }
QSplitter::handle:horizontal { width: 1px; }
QSplitter::handle:vertical { height: 1px; }
QSplitter::handle:hover { background: $ACCENT; }

QMenu { background: $RAISED; border: 1px solid $LINE_STRONG; padding: 4px; }
QMenu::item { padding: 6px 20px 6px 12px; border-radius: ${SMALL_RADIUS}px; }
QMenu::item:selected { background: $ACCENT_SOFT; }
QMenu::item:disabled { color: $DISABLED; }
QMenu::separator { height: 1px; background: $LINE; margin: 4px 8px; }
QToolTip { background: $RAISED; color: $TEXT; border: 1px solid $LINE_STRONG; padding: 5px 7px; }

QWidget#nav { background: $SURFACE; }
QToolButton[nav="true"] { color: $TEXT_DIM; border-radius: ${RADIUS}px; padding: 4px 10px; font-size: 13px;
  text-align: left; }
QToolButton[find="true"] { background: $RAISED; color: $TEXT_DIM; border: 1px solid $LINE_STRONG; border-radius: ${RADIUS}px; padding: 5px 8px; }
QToolButton[find="true"]:hover { background: $RAISED_HOVER; color: $TEXT; }
QToolButton[find="true"]:focus { border-color: $FOCUS; }
QToolButton[nav="true"]:hover { background: $ROW_HOVER; color: $TEXT; }
QToolButton[nav="true"]:checked { background: $ACCENT_SOFT; color: $TEXT; font-weight: 600; }
QToolButton[nav="true"]:focus { border-color: $FOCUS; }
QWidget#drop[active="true"] { background: $ACCENT_SOFT; }

QFrame[surface="raised"] { background: $SURFACE; border: 1px solid $LINE; border-radius: ${RADIUS}px; }
QFrame[surface="float"] { background: $RAISED; border: 1px solid $LINE_STRONG; border-radius: ${RADIUS}px; }
QFrame[banner="info"] { background: $SURFACE; border: none; border-left: 3px solid $ACCENT; }
QFrame[banner="good"] { background: $SURFACE; border: none; border-left: 3px solid $GOOD; }
QFrame[banner="warn"] { background: $SURFACE; border: none; border-left: 3px solid $WARN; }
QFrame[banner="error"] { background: $SURFACE; border: none; border-left: 3px solid $ERROR; }
""")

_STRONG_QSS = Template("""
QTableView::item:selected, QListView::item:selected { border-top: 1px solid $ACCENT; border-bottom: 1px solid $ACCENT; }
QToolButton[nav="true"]:checked, QToolButton:checked { border: 1px solid $ACCENT; }
QToolButton[nav="true"]:focus, QToolButton:focus { border: 2px solid $FOCUS; }
QPushButton:hover, QPushButton[kind="quiet"]:hover { border-color: $ACCENT; }
QMenu::item:selected { border: 1px solid $ACCENT; }
QPushButton:disabled { border: 1px dashed $LINE; }
QFrame[surface="raised"] { border-color: $LINE_STRONG; }
""")


# A message as a whole box in the colour of its state, instead of a stripe beside it.
_BOXED = """
QFrame[banner="info"] { border: 1px solid $LINE_STRONG; }
QFrame[banner="good"] { border: 1px solid $GOOD; }
QFrame[banner="warn"] { border: 1px solid $WARN; }
QFrame[banner="error"] { border: 1px solid $ERROR; }
"""

# Extra rules of the themes with a shape of their own (Palette.shape).
SHAPES: dict[str, str] = {
    "": "",
    # raised buttons, sunken white fields, tabs and headings that look like parts of a machine
    "bevel": _BOXED + """
QPushButton { border-color: $EDGE $LINE_STRONG $LINE_STRONG $EDGE; }
QPushButton:pressed, QPushButton:checked { border-color: $LINE_STRONG $EDGE $EDGE $LINE_STRONG; }
QPushButton:focus { border-color: $FOCUS; }
QPushButton[kind="chip"] { background: $RAISED; border-color: $EDGE $LINE_STRONG $LINE_STRONG $EDGE; }
QPushButton[kind="chip"]:checked { border-color: $LINE_STRONG $EDGE $EDGE $LINE_STRONG; }
QPushButton[kind="chip"]:focus { border-color: $FOCUS; }
QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit { background: $PLOT_BG;
  border-color: $LINE_STRONG $EDGE $EDGE $LINE_STRONG; }
QComboBox QAbstractItemView { background: $PLOT_BG; }
QCheckBox::indicator { background: $PLOT_BG; border-color: $LINE_STRONG; }
QHeaderView::section, QWidget[surface="panel"] QHeaderView::section { background: $SURFACE; color: $TEXT_DIM;
  border: 1px solid; border-color: $EDGE $LINE_STRONG $LINE_STRONG $EDGE; }
QSlider::handle:horizontal { width: 9px; border-radius: 0; background: $RAISED; border: 1px solid $LINE_STRONG; }
QFrame[surface="raised"] { border-color: $EDGE $LINE_STRONG $LINE_STRONG $EDGE; }
""",
    # no boxes where a line will do; links are underlined as in print
    "rules": _BOXED + """
QLabel[role="section"] { color: $TEXT; }
QPushButton[kind="link"], QPushButton[kind="tile-link"] { text-decoration: underline; }
QPushButton[kind="chip"] { border-color: transparent; border-bottom-color: $LINE_STRONG; }
QPushButton[kind="chip"]:checked { background: $ACCENT; border-color: $ACCENT; color: $ON_ACCENT; }
QPushButton[kind="chip"]:focus { border-color: $FOCUS; }
QLineEdit, QComboBox, QAbstractSpinBox { border-color: transparent; border-bottom-color: $LINE_STRONG; }
QHeaderView::section { color: $TEXT; border-top: 2px solid $TEXT; border-bottom: 1px solid $TEXT; }
QSlider::handle:horizontal { width: 5px; border-radius: 0; }
QToolButton[nav="true"]:checked { background: transparent; border: none; border-bottom: 1px solid $TEXT; }
QToolButton[nav="true"]:focus { border: 1px solid $FOCUS; }
""",
    "ledger": _BOXED + """
QHeaderView::section { color: $TEXT_DIM; border-bottom: 2px solid $LINE_STRONG; }
QSlider::handle:horizontal { width: 9px; border-radius: 2px; background: $ACCENT; }
""",
    "panel": _BOXED + """
QHeaderView::section { border-top: 1px solid $LINE_STRONG; }
QPushButton[kind="chip"]:checked { background: $ACCENT; border-color: $ACCENT; color: $ON_ACCENT; }
QPushButton[kind="chip"]:checked:focus { border-color: $FOCUS; }
QSlider::handle:horizontal { width: 6px; border-radius: 0; }
""",
}


def stylesheet() -> str:
    values = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (str, int))}
    values |= {"SMALL_RADIUS": min(3, RADIUS), "CHIP_RADIUS": corner(14)}
    return _QSS.substitute(values) + Template(SHAPES[current.shape]).substitute(values) + (_STRONG_QSS.substitute(values) if STRONG else "")


def apply(app: QApplication) -> None:
    """Install font, palette and style sheet of the current theme. Safe to call again after use()."""
    app.setStyle("Fusion")
    scheme = Qt.ColorScheme.Dark if current.dark else Qt.ColorScheme.Light
    app.styleHints().setColorScheme(scheme)  # title bars and the file dialogs of Windows
    app.setFont(ui_font())
    p = QPalette()
    role = QPalette.ColorRole
    for r, c in (
        (role.Window, BG), (role.Base, SURFACE), (role.AlternateBase, SURFACE), (role.Button, RAISED),
        (role.WindowText, TEXT), (role.Text, TEXT), (role.ButtonText, TEXT), (role.BrightText, TEXT),
        (role.ToolTipBase, RAISED), (role.ToolTipText, TEXT), (role.PlaceholderText, TEXT_FAINT),
        (role.Highlight, ACCENT_SOFT), (role.HighlightedText, TEXT), (role.Link, ACCENT_HOVER),
        (role.Mid, LINE), (role.Dark, LINE), (role.Light, RAISED_HOVER), (role.Shadow, BG),
    ):  # fmt: skip
        p.setColor(r, QColor(c))
    for r in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, r, QColor(DISABLED))
    app.setPalette(p)
    app.setStyleSheet(stylesheet())


def tint_title_bar(window: QWidget) -> None:
    """Let the title bar continue the window colour (Windows 11; older versions ignore it)."""
    import ctypes
    import sys

    if sys.platform != "win32" or window.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen):
        return
    c = QColor(BG)
    for attribute, value in ((20, int(current.dark)), (35, c.red() | c.green() << 8 | c.blue() << 16)):
        data = ctypes.c_int(value)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(window.winId()), attribute, ctypes.byref(data), 4)


_ARROW = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="{}" stroke-width="{}" ' \
    'stroke-linecap="round" stroke-linejoin="round"><path d="{}"/></svg>\n'  # fmt: skip


def assets(p: palettes.Palette) -> dict[str, str]:
    """The small pictures the style sheet needs as files, in this theme's colours."""
    down, up, tick = "M4 6.5l4 4 4-4", "M4 9.5l4-4 4 4", "M3.5 8.5l3 3 6-7"
    return {
        "check.svg": _ARROW.format(p.ON_ACCENT, 2, tick),
        "dash.svg": _ARROW.format(p.ON_ACCENT, 2, "M4 8h8"),
        "chevron-down.svg": _ARROW.format(p.TEXT_DIM, 1.5, down),
        "chevron-up.svg": _ARROW.format(p.TEXT_DIM, 1.5, up),
        "chevron-down-on.svg": _ARROW.format(p.ON_ACCENT, 1.8, down),
        "chevron-down-off.svg": _ARROW.format(p.DISABLED, 1.5, down),
    }


def write_assets() -> None:
    """Run after changing palettes.py: python -c "from jbvbs.ui import theme; theme.write_assets()"."""
    for p in palettes.ALL.values():
        (ASSET_ROOT / p.key).mkdir(parents=True, exist_ok=True)
        for name, svg in assets(p).items():
            (ASSET_ROOT / p.key / name).write_text(svg, encoding="utf-8", newline="\n")


use(palettes.DEFAULT)
