"""The selectable themes: one table of colours each, and nothing else.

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

# The drawings of the planets: about their natural colours on a dark sky, so the same in every theme.
PLANETS = {
    "OLD": "#FFC24A", "MOVED": "#FFD24A", "INK": "#E9EEF7", "FAINT": "#97A5BB", "SKY": "#05080F", "MOON": "#D9D9D9",
    "IO": "#F4D14E", "EUROPA": "#9CCBF7", "GANYMEDE": "#F0A070", "CALLISTO": "#C3A6F0",
    "TITAN": "#F0B050", "RHEA": "#9CCBF7", "DIONE": "#9BE0B0", "TETHYS": "#F2A0B8", "ENCELADUS": "#E9EEF7", "MIMAS": "#C3A6F0", "IAPETUS": "#D6C08A",
}  # fmt: skip

ALL: dict[str, Palette] = {p.key: p for p in (MIDNIGHT, DARK, LIGHT, OLED, HIGH_CONTRAST)}
DEFAULT = DARK.key


def get(key: str) -> Palette:
    return ALL.get(key, ALL[DEFAULT])


def values(p: Palette) -> dict[str, object]:
    """Only the upper-case names: what the interface sees as theme.BG, theme.TEXT and so on."""
    return {f.name: getattr(p, f.name) for f in fields(p) if f.name.isupper()}
