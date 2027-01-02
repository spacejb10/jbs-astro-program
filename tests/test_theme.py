"""Every theme must be complete, readable, and reach everything that is drawn."""

from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from jbvbs.ui import icons, palettes, theme

UI = Path(theme.__file__).parent


def luminance(color: str) -> float:
    parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


@pytest.fixture(autouse=True)
def restore():
    before = theme.current.key
    yield
    theme.use(before)


@pytest.mark.parametrize("p", palettes.ALL.values(), ids=lambda p: p.key)
def test_readable(p):
    grounds = (p.BG, p.SURFACE, p.RAISED, p.RAISED_HOVER, p.ROW_HOVER, p.ACCENT_SOFT, p.PLOT_BG)
    for ground in grounds:
        assert contrast(p.TEXT, ground) >= 7, ground
        assert contrast(p.TEXT_DIM, ground) >= 4.5, ground
    for ground in (p.BG, p.SURFACE, p.RAISED, p.PLOT_BG, p.ROW_HOVER):
        for ink in (p.TEXT_FAINT, p.LINK, p.GOOD, p.WARN, p.ERROR):
            assert contrast(ink, ground) >= 4.5, (ink, ground)
        assert contrast(p.FOCUS, ground) >= 3, ground
    assert contrast(p.ON_ACCENT, p.ACCENT) >= 4.5
    assert contrast(p.ON_ACCENT, p.ACCENT_HOVER) >= 4.5
    assert contrast(p.ON_DANGER, p.DANGER) >= 4.5
    for color in (*p.SERIES, p.QUIET_SERIES, p.PLOT_FLAGGED, p.PLOT_NEUTRAL, p.PLOT_AXIS):
        assert contrast(color, p.PLOT_BG) >= 3, color


def test_high_contrast_is_stronger():
    p = palettes.HIGH_CONTRAST
    assert contrast(p.TEXT_FAINT, p.BG) >= 10
    assert contrast(p.LINE_STRONG, p.BG) >= 10
    assert p.FOCUS_WIDTH > 1


@pytest.mark.parametrize("key", palettes.ALL)
def test_use_changes_everything(key):
    p = theme.use(key)
    assert theme.BG == p.BG and theme.PLOT_BG == p.PLOT_BG
    assert theme.PLOT_SERIES == list(p.SERIES)
    assert set(theme.CATEGORY_COLORS) == set(theme.CATEGORY_SYMBOLS)
    sheet = theme.stylesheet()
    assert "$" not in sheet and p.TEXT in sheet
    for name, svg in theme.assets(p).items():
        assert (theme.ASSET_ROOT / key / name).read_text(encoding="utf-8") == svg, "run theme.write_assets()"


def test_unknown_theme_falls_back():
    assert theme.use("no such theme").key == palettes.DEFAULT


def test_no_colour_outside_the_palettes():
    allowed = {"palettes.py", "theme.py"}
    for f in UI.glob("*.py"):
        if f.name not in allowed:
            text = f.read_text(encoding="utf-8")
            assert not re.search(r"#[0-9A-Fa-f]{6}\b", text), f.name
            assert not re.search(r"from \.theme import", text), f.name
            assert not re.search(r"^\w+\s*=\s*theme\.[A-Z]", text, re.M), f"{f.name}: a colour fixed at import"
            assert not re.search(r"def .*=\s*theme\.(?!S\d\b|PANEL_W|MAX_CONTENT)[A-Z]", text), f"{f.name}: a colour as a default argument"


def test_icons_draw():
    app = QApplication.instance() or QApplication([])
    assert app is not None
    for name in icons.names():
        assert not icons.pixmap(name, theme.TEXT).isNull()
    assert not icons.app_icon().isNull()


@pytest.mark.parametrize("p", palettes.ALL.values(), ids=lambda p: p.key)
def test_shape(p):
    theme.use(p.key)
    assert p.shape in theme.SHAPES and p.UI_FAMILIES
    assert theme.ui_font().families() == list(p.UI_FAMILIES)
    assert theme.corner(14) == (14 if p.RADIUS >= 5 else p.RADIUS)  # no round tiles among square buttons
    if p.shape == "bevel":
        assert p.EDGE and contrast(p.TEXT, p.EDGE) >= 7


def test_the_plain_themes_keep_their_shape():
    plain = [p for p in palettes.ALL.values() if not p.shape]
    assert [p.key for p in plain] == ["midnight", "dark", "light", "oled", "contrast"]
    assert {(p.RADIUS, p.UI_FAMILIES, p.EDGE) for p in plain} == {(5, palettes.DARK.UI_FAMILIES, "")}
