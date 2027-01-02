"""The selectable themes: one table of colours each, and for some also a font, corners and edges of their own.

Every theme fills in every name, so a page never has to know which one is active. tests/test_theme.py checks that text,
symbols and focus marks stay readable in all of them. The series colours keep one hue per position in every theme, so a
category is always "the blue one"; their order was chosen so that neighbours stay apart for colour-blind readers.
"""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True, slots=True)
class Palette:
    key: str
    title: str
    about: str
    dark: bool
    # surfaces
    BG: str  # window
    SURFACE: str  # navigation, side panels
    RAISED: str  # fields, buttons, menus
    RAISED_HOVER: str
    ROW_HOVER: str  # table and list rows under the pointer
    LINE: str  # separators
    LINE_STRONG: str  # outlines of fields and buttons
    # ink
    TEXT: str
    TEXT_DIM: str
    TEXT_FAINT: str
    DISABLED: str
    # one accent for "you can use this", one colour for the keyboard focus
    ACCENT: str
    ACCENT_HOVER: str
    ACCENT_PRESSED: str
    ACCENT_SOFT: str  # selected rows
    LINK: str
    FOCUS: str
    ON_ACCENT: str
    # states, never used for data
    GOOD: str
    WARN: str
    ERROR: str
    DANGER: str  # button that removes something
    ON_DANGER: str
    # graphs
    PLOT_BG: str
    PLOT_GRID: str
    PLOT_AXIS: str
    PLOT_ERRORBAR: str
    PLOT_FLAGGED: str
    PLOT_NEUTRAL: str  # things that are not findings, such as the exposures of the timeline
    SERIES: tuple[str, ...]  # blue, orange, aqua, yellow, magenta, green, violet, red
    QUIET_SERIES: str  # image-quality notes
    VIEW_BG: str  # around a photograph: always dark, so that faint detail stays visible
    FOCUS_WIDTH: int = 1
    STRONG: bool = False  # draw outlines where the other themes rely on a slight change of shade
    # shape: the five plain themes share these, the others have their own
    RADIUS: int = 5  # corners
    UI_FAMILIES: tuple[str, ...] = ("Segoe UI Variable Text", "Segoe UI", "Arial")  # only fonts that come with Windows
    EDGE: str = ""  # the lit edge of a raised button, for the "bevel" shape
    shape: str = ""  # a key of theme.SHAPES: extra rules for the style sheet


_DARK_SERIES = ("#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#0AAC23", "#9887EF", "#EB6263")

MIDNIGHT = Palette(
    "midnight", "Midnight", "Deep navy, made for long nights", True,
    BG="#0B1220", SURFACE="#101A2B", RAISED="#1A2740", RAISED_HOVER="#233352", ROW_HOVER="#152136",
    LINE="#1E2C44", LINE_STRONG="#3B4F72",
    TEXT="#E6ECF5", TEXT_DIM="#AAB8CC", TEXT_FAINT="#8797B0", DISABLED="#5C6C87",
    ACCENT="#4F9DF0", ACCENT_HOVER="#74B4F7", ACCENT_PRESSED="#3B84D1", ACCENT_SOFT="#18365B", LINK="#7DB8F8",
    FOCUS="#6ED3F2", ON_ACCENT="#06111F",
    GOOD="#4CC38A", WARN="#E8B04A", ERROR="#F07A72", DANGER="#D9544D", ON_DANGER="#170404",
    PLOT_BG="#0E1728", PLOT_GRID="#2A3B58", PLOT_AXIS="#8797B0", PLOT_ERRORBAR="#44648D", PLOT_FLAGGED="#8E98A8",
    PLOT_NEUTRAL="#6F84A6", SERIES=_DARK_SERIES, QUIET_SERIES="#9C9C9C", VIEW_BG="#070C15",
)  # fmt: skip

DARK = Palette(
    "dark", "Dark", "Neutral charcoal without a colour cast", True,
    BG="#17181A", SURFACE="#1E1F22", RAISED="#2A2C30", RAISED_HOVER="#35383D", ROW_HOVER="#242629",
    LINE="#2E3034", LINE_STRONG="#505359",
    TEXT="#ECEDEF", TEXT_DIM="#B7BAC0", TEXT_FAINT="#9699A0", DISABLED="#686B72",
    ACCENT="#5C9BD6", ACCENT_HOVER="#84B7E8", ACCENT_PRESSED="#457FB7", ACCENT_SOFT="#2A3D51", LINK="#8ABDEC",
    FOCUS="#8CC8F5", ON_ACCENT="#0B1117",
    GOOD="#58BE8B", WARN="#E3AE4E", ERROR="#EF7C74", DANGER="#D65A52", ON_DANGER="#150404",
    PLOT_BG="#1A1B1E", PLOT_GRID="#3A3C41", PLOT_AXIS="#9699A0", PLOT_ERRORBAR="#4E6A88", PLOT_FLAGGED="#96999F",
    PLOT_NEUTRAL="#82868E", SERIES=_DARK_SERIES, QUIET_SERIES="#A3A3A3", VIEW_BG="#0E0E10",
)  # fmt: skip

LIGHT = Palette(
    "light", "Light", "Clean and bright, for daytime", False,
    BG="#FBFCFD", SURFACE="#F1F3F6", RAISED="#FFFFFF", RAISED_HOVER="#E8ECF2", ROW_HOVER="#EEF1F5",
    LINE="#DFE3E9", LINE_STRONG="#A3ADBB",
    TEXT="#18202C", TEXT_DIM="#465062", TEXT_FAINT="#5E6979", DISABLED="#9AA3B0",
    ACCENT="#1D63C4", ACCENT_HOVER="#174F9E", ACCENT_PRESSED="#123F80", ACCENT_SOFT="#DAE7F9", LINK="#1A5AB3",
    FOCUS="#0A6EA8", ON_ACCENT="#FFFFFF",
    GOOD="#1B7A47", WARN="#8A5A00", ERROR="#B4262B", DANGER="#C2333A", ON_DANGER="#FFFFFF",
    PLOT_BG="#FFFFFF", PLOT_GRID="#C9D0DA", PLOT_AXIS="#5E6979", PLOT_ERRORBAR="#9DB6D6", PLOT_FLAGGED="#747C88",
    PLOT_NEUTRAL="#6B7A91",
    SERIES=("#1F6FD0", "#CF4F0C", "#00806A", "#A56E00", "#D23A7C", "#177A22", "#6A4CE2", "#CB3034"),
    QUIET_SERIES="#6A6A6A", VIEW_BG="#15181D",
)  # fmt: skip

OLED = Palette(
    "oled", "OLED", "True black, for the darkest room", True,
    BG="#000000", SURFACE="#0A0A0C", RAISED="#17181B", RAISED_HOVER="#232529", ROW_HOVER="#111214",
    LINE="#1D1E22", LINE_STRONG="#45484F",
    TEXT="#E6E7EA", TEXT_DIM="#ADB0B7", TEXT_FAINT="#888C94", DISABLED="#5C5F67",
    ACCENT="#5A90C8", ACCENT_HOVER="#84B2E2", ACCENT_PRESSED="#4476A8", ACCENT_SOFT="#14283D", LINK="#86B6E6",
    FOCUS="#86C6F2", ON_ACCENT="#02060A",
    GOOD="#4FB583", WARN="#D9A546", ERROR="#E8766E", DANGER="#CC5049", ON_DANGER="#0C0202",
    PLOT_BG="#000000", PLOT_GRID="#2B2D32", PLOT_AXIS="#888C94", PLOT_ERRORBAR="#40597A", PLOT_FLAGGED="#8B8F96",
    PLOT_NEUTRAL="#747982", SERIES=_DARK_SERIES, QUIET_SERIES="#9C9C9C", VIEW_BG="#000000",
)  # fmt: skip

HIGH_CONTRAST = Palette(
    "contrast", "High contrast", "Strongest text, outlines and focus marks", True,
    BG="#000000", SURFACE="#000000", RAISED="#0C0C0C", RAISED_HOVER="#2B2B2B", ROW_HOVER="#202020",
    LINE="#8C8C8C", LINE_STRONG="#F2F2F2",
    TEXT="#FFFFFF", TEXT_DIM="#F0F0F0", TEXT_FAINT="#DADADA", DISABLED="#9A9A9A",
    ACCENT="#5CD6FF", ACCENT_HOVER="#A6E9FF", ACCENT_PRESSED="#30BDEB", ACCENT_SOFT="#00405C", LINK="#7FE0FF",
    FOCUS="#FFE45C", ON_ACCENT="#000000",
    GOOD="#6BF0A0", WARN="#FFC24A", ERROR="#FF9C96", DANGER="#FF8A82", ON_DANGER="#000000",
    PLOT_BG="#000000", PLOT_GRID="#6E6E6E", PLOT_AXIS="#F0F0F0", PLOT_ERRORBAR="#9CB8D6", PLOT_FLAGGED="#CFCFCF",
    PLOT_NEUTRAL="#BDBDBD",
    SERIES=("#6CB6FF", "#FF9A4D", "#2FE0BE", "#FFD23F", "#FF8FC0", "#5CEB6E", "#C3B5FF", "#FF9A9A"),
    QUIET_SERIES="#D8D8D8", VIEW_BG="#000000", FOCUS_WIDTH=2, STRONG=True,
)  # fmt: skip

_LIGHT_SERIES = LIGHT.SERIES

# The themes below also change the shape of things. What they avoid on purpose, because it makes an application look
# generated: one blue accent on everything, round corners and pills, a coloured stripe beside a message, the same font as
# everybody else. See docs/DESIGN.md.

WORKBENCH = Palette(
    "workbench", "Workbench", "Grey, square, real buttons: like older desktop programs", False,
    BG="#D6D3CC", SURFACE="#CBC8C0", RAISED="#E0DDD6", RAISED_HOVER="#EBE9E3", ROW_HOVER="#DEDBD4",
    LINE="#B3AFA6", LINE_STRONG="#77736A",
    TEXT="#14130F", TEXT_DIM="#37352F", TEXT_FAINT="#474540", DISABLED="#8B877D",
    ACCENT="#16555C", ACCENT_HOVER="#1C6670", ACCENT_PRESSED="#0E3F45", ACCENT_SOFT="#AFC8C8", LINK="#0F4680",
    FOCUS="#0F4680", ON_ACCENT="#FFFFFF",
    GOOD="#1B5730", WARN="#663F00", ERROR="#96191D", DANGER="#A3262A", ON_DANGER="#FFFFFF",
    PLOT_BG="#FFFFFF", PLOT_GRID="#C4C1B9", PLOT_AXIS="#474540", PLOT_ERRORBAR="#9FB3C4", PLOT_FLAGGED="#77756E",
    PLOT_NEUTRAL="#6E7479", SERIES=_LIGHT_SERIES, QUIET_SERIES="#6A6A6A", VIEW_BG="#1B1B1A",
    RADIUS=0, UI_FAMILIES=("Tahoma", "Segoe UI", "Arial"), EDGE="#FAF9F6", shape="bevel",
)  # fmt: skip

JOURNAL = Palette(
    "journal", "Journal", "Black ink on white with thin rules, like a printed paper", False,
    BG="#FFFFFF", SURFACE="#FFFFFF", RAISED="#FFFFFF", RAISED_HOVER="#ECECE9", ROW_HOVER="#F4F4F2",
    LINE="#CDCDC9", LINE_STRONG="#6B6B68",
    TEXT="#111111", TEXT_DIM="#3C3C3A", TEXT_FAINT="#5A5A57", DISABLED="#9C9C98",
    ACCENT="#1A1A1A", ACCENT_HOVER="#444442", ACCENT_PRESSED="#000000", ACCENT_SOFT="#E3E3DF", LINK="#123F94",
    FOCUS="#123F94", ON_ACCENT="#FFFFFF",
    GOOD="#1F6B38", WARN="#7D5000", ERROR="#A81E22", DANGER="#A81E22", ON_DANGER="#FFFFFF",
    PLOT_BG="#FFFFFF", PLOT_GRID="#CFCFCC", PLOT_AXIS="#3C3C3A", PLOT_ERRORBAR="#A3B4C9", PLOT_FLAGGED="#7A7A77",
    PLOT_NEUTRAL="#70706D", SERIES=_LIGHT_SERIES, QUIET_SERIES="#6A6A6A", VIEW_BG="#161616",
    RADIUS=0, UI_FAMILIES=("Cambria", "Georgia", "Times New Roman"), shape="rules",
)  # fmt: skip

LOGBOOK = Palette(
    "logbook", "Logbook", "Pale green ledger paper and dark green ink", False,
    BG="#EDF1E4", SURFACE="#E1E8D5", RAISED="#F8FAF3", RAISED_HOVER="#D6DFC7", ROW_HOVER="#E4EBD8",
    LINE="#C3CFB0", LINE_STRONG="#7C8D6A",
    TEXT="#1A251F", TEXT_DIM="#3A473D", TEXT_FAINT="#4C594D", DISABLED="#93A08B",
    ACCENT="#24533A", ACCENT_HOVER="#2F6B4B", ACCENT_PRESSED="#163524", ACCENT_SOFT="#C9D9B5", LINK="#1D4C78",
    FOCUS="#1D4C78", ON_ACCENT="#FFFFFF",
    GOOD="#226030", WARN="#6E4700", ERROR="#9E2428", DANGER="#A52D2B", ON_DANGER="#FFFFFF",
    PLOT_BG="#FBFCF7", PLOT_GRID="#C3CFB0", PLOT_AXIS="#4C594D", PLOT_ERRORBAR="#9DB3C4", PLOT_FLAGGED="#747D70",
    PLOT_NEUTRAL="#68766A", SERIES=_LIGHT_SERIES, QUIET_SERIES="#6A6A6A", VIEW_BG="#131713",
    RADIUS=2, UI_FAMILIES=("Trebuchet MS", "Segoe UI", "Arial"), shape="ledger",
)  # fmt: skip

INSTRUMENT = Palette(
    "instrument", "Instrument", "Plain dark grey, lettered like a control panel", True,
    BG="#141414", SURFACE="#1A1A1A", RAISED="#252525", RAISED_HOVER="#323232", ROW_HOVER="#1F1F1F",
    LINE="#2E2E2E", LINE_STRONG="#5C5C5C",
    TEXT="#ECECEC", TEXT_DIM="#BEBEBE", TEXT_FAINT="#9A9A9A", DISABLED="#6A6A6A",
    ACCENT="#D4D4D4", ACCENT_HOVER="#F0F0F0", ACCENT_PRESSED="#ADADAD", ACCENT_SOFT="#393939", LINK="#8CC4BC",
    FOCUS="#7FD1C0", ON_ACCENT="#141414",
    GOOD="#6FBE85", WARN="#E0A63C", ERROR="#EE7F76", DANGER="#CF5850", ON_DANGER="#140404",
    PLOT_BG="#0F0F0F", PLOT_GRID="#383838", PLOT_AXIS="#9A9A9A", PLOT_ERRORBAR="#5A6873", PLOT_FLAGGED="#969696",
    PLOT_NEUTRAL="#868686", SERIES=_DARK_SERIES, QUIET_SERIES="#A3A3A3", VIEW_BG="#0A0A0A",
    RADIUS=0, UI_FAMILIES=("Bahnschrift", "Segoe UI", "Arial"), shape="panel",
)  # fmt: skip

RED_LIGHT = Palette(
    "red", "Red light", "For beside the telescope. Pictures and graphs keep their colours", True,
    BG="#0A0302", SURFACE="#120504", RAISED="#1E0907", RAISED_HOVER="#300E0A", ROW_HOVER="#190705",
    LINE="#3A120D", LINE_STRONG="#7A2A20",
    TEXT="#FF9F8C", TEXT_DIM="#EA7C68", TEXT_FAINT="#D66653", DISABLED="#7C382D",
    ACCENT="#E05440", ACCENT_HOVER="#F27A66", ACCENT_PRESSED="#B8402F", ACCENT_SOFT="#3A0F0A", LINK="#FF8A70",
    FOCUS="#FFB59E", ON_ACCENT="#0A0201",
    GOOD="#C9A25E", WARN="#F0A040", ERROR="#FF6F7A", DANGER="#E05440", ON_DANGER="#0A0201",
    PLOT_BG="#070201", PLOT_GRID="#3A120D", PLOT_AXIS="#D66653", PLOT_ERRORBAR="#7A3A32", PLOT_FLAGGED="#9A6A62",
    PLOT_NEUTRAL="#A85A4C", SERIES=_DARK_SERIES, QUIET_SERIES="#9C8A86", VIEW_BG="#050101",
    RADIUS=2, shape="panel",
)  # fmt: skip

# The drawings of the planets: about their natural colours on a dark sky, so the same in every theme.
PLANETS = {
    "OLD": "#FFC24A", "MOVED": "#FFD24A", "INK": "#E9EEF7", "FAINT": "#97A5BB", "SKY": "#05080F", "MOON": "#D9D9D9",
    "IO": "#F4D14E", "EUROPA": "#9CCBF7", "GANYMEDE": "#F0A070", "CALLISTO": "#C3A6F0",
    "TITAN": "#F0B050", "RHEA": "#9CCBF7", "DIONE": "#9BE0B0", "TETHYS": "#F2A0B8", "ENCELADUS": "#E9EEF7", "MIMAS": "#C3A6F0", "IAPETUS": "#D6C08A",
}  # fmt: skip

ALL: dict[str, Palette] = {p.key: p for p in (MIDNIGHT, DARK, LIGHT, OLED, HIGH_CONTRAST, WORKBENCH, JOURNAL, LOGBOOK, INSTRUMENT, RED_LIGHT)}
DEFAULT = INSTRUMENT.key


def get(key: str) -> Palette:
    return ALL.get(key, ALL[DEFAULT])


def values(p: Palette) -> dict[str, object]:
    """Only the upper-case names: what the interface sees as theme.BG, theme.TEXT and so on."""
    return {f.name: getattr(p, f.name) for f in fields(p) if f.name.isupper()}
