"""Lay the report out as a paginated PDF: running header, page x of y, table headers repeated on every page."""

from __future__ import annotations

import io
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Flowable,
    Frame,
    Image,
    ListFlowable,
    ListItem,
    LongTable,
    PageTemplate,
    Paragraph,
    Spacer,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from .. import APP_NAME
from ..core import brand
from ..core.errors import JbvbsError
from . import content as ct
from . import text as tx

INK, DIM, LINE = HexColor("#191919"), HexColor("#5c5c5c"), HexColor("#c9c9c9")
NAVY = HexColor(brand.TILE)
MARGIN = 18 * mm
PAD = 6  # inner margin of reportlab's page frame, in points
WIDTH = A4[0] - 2 * MARGIN - 2 * PAD
_glyphs: set[int] = set()


def _fonts() -> None:
    """Segoe UI from Windows, or DejaVu Sans, which comes with matplotlib. The standard PDF fonts lack ± in some viewers,
    Greek and most accents."""
    if _glyphs:
        return
    import matplotlib

    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for regular, bold in (
        (windows / "segoeui.ttf", windows / "segoeuib.ttf"),
        (bundled / "DejaVuSans.ttf", bundled / "DejaVuSans-Bold.ttf"),
    ):
        try:
            font = TTFont("Body", str(regular))
            pdfmetrics.registerFont(font)
            pdfmetrics.registerFont(TTFont("BodyBold", str(bold)))
        except (TTFError, OSError):
            continue
        _glyphs.update(font.face.charToGlyph)
        return
    raise JbvbsError("No usable font was found for the PDF report. Use the HTML report instead.")


def plain(text: Any) -> str:
    """Escaped for reportlab. A character the font cannot draw is written as its code, never dropped."""
    out = "".join(
        c if ord(c) in _glyphs or c in "\n\t" else c.encode("unicode_escape").decode("ascii") for c in str(text)
    )
    return escape(out).replace("\n", "<br/>")


def _style(name: str, **kw: Any) -> ParagraphStyle:
    base: dict[str, Any] = {"fontName": "Body", "fontSize": 9, "leading": 12.5, "textColor": INK, "splitLongWords": 1}
    return ParagraphStyle(name, **{**base, **kw})


STYLES = {
    "title": _style("title", fontName="BodyBold", fontSize=20, leading=25, spaceBefore=14, spaceAfter=3),
    "h1": _style("h1", fontName="BodyBold", fontSize=14, leading=18, spaceBefore=18, spaceAfter=6, textColor=NAVY),
    "h2": _style("h2", fontName="BodyBold", fontSize=11, leading=14, spaceBefore=10, spaceAfter=3),
    "h3": _style("h3", fontName="BodyBold", fontSize=9, leading=12, spaceBefore=7, spaceAfter=2),
    "normal": _style("normal", spaceAfter=4),
    "dim": _style("dim", fontSize=8, leading=11, textColor=DIM, spaceAfter=4),
    "warn": _style("warn", textColor=HexColor("#7a4b00"), spaceAfter=4),
    "error": _style("error", textColor=HexColor("#a32018"), spaceAfter=4),
    "notice": _style("notice", borderColor=HexColor("#b9b9b9"), borderWidth=0.6, borderPadding=6,
                     leftIndent=7, rightIndent=7, spaceBefore=21, spaceAfter=21),
    "cell": _style("cell", fontSize=7.5, leading=9.6),
    "head": _style("head", fontName="BodyBold", fontSize=7.5, leading=9.6, textColor=DIM),
    "key": _style("key", fontSize=7.5, leading=9.6, textColor=DIM),
    "right": _style("right", fontSize=7.5, leading=9.6, alignment=2),
    "headright": _style("headright", fontName="BodyBold", fontSize=7.5, leading=9.6, textColor=DIM, alignment=2),
    "toc": _style("toc", leading=15),
}  # fmt: skip


class _Masthead(Flowable):
    """The application's mark and name at the top of the first page."""

    def wrap(self, *_available: float) -> tuple[float, float]:
        return WIDTH, 26

    def draw(self) -> None:
        c, s = self.canv, 1.0  # drawn on the 24 x 24 grid of brand.mark_svg, upside down because PDF counts upwards
        c.saveState()
        c.setFillColor(NAVY)
        c.roundRect(0, 0, 24, 24, 5.2, stroke=0, fill=1)
        c.setStrokeColor(HexColor(brand.RING))
        c.setLineWidth(1.1 * s)
        c.setLineCap(1)
        c.circle(12, 12, 7.7, stroke=1, fill=0)
        for x1, y1, x2, y2 in ((12, 2.4, 12, 5.6), (12, 18.4, 12, 21.6), (2.4, 12, 5.6, 12), (18.4, 12, 21.6, 12)):
            c.line(x1, y1, x2, y2)
        c.setFillColor(HexColor(brand.STAR))
        star = c.beginPath()
        star.moveTo(12, 18.8)
        for (cx, cy), (x, y) in (((12.6, 12.6), (18.8, 12)), ((12.6, 11.4), (12, 5.2)), ((11.4, 11.4), (5.2, 12)), ((11.4, 12.6), (12, 18.8))):
            star.curveTo(cx, cy, cx, cy, x, y)
        c.drawPath(star, stroke=0, fill=1)
        c.setFillColor(NAVY)
        c.setFont("BodyBold", 11)
        c.drawString(32, 8, APP_NAME)
        c.restoreState()


class _Document(BaseDocTemplate):
    """Collects the headings for the contents list and the bookmarks of the PDF."""

    def __init__(self, path: str, **kw: Any):
        super().__init__(path, **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="page")
        self.addPageTemplates([PageTemplate(id="all", frames=[frame])])

    def beforeDocument(self) -> None:
        self._headings = 0
        self._under = False

    def afterFlowable(self, flowable: Flowable) -> None:
        level = getattr(flowable, "heading", None)
        if level is None:
            return
        self._headings += 1
        key, text = f"h{self._headings}", flowable.getPlainText()  # type: ignore[attr-defined]
        self.canv.bookmarkPage(key)
        self._under |= level == 1
        self.canv.addOutlineEntry(text, key, level=level - 1 if self._under else 0, closed=True)
        if level == 1:
            self.notify("TOCEntry", (0, plain(text), self.page, key))


class _Numbered(Canvas):
    """Holds the pages back until the total is known, so that every foot can say "Page 3 of 12"."""

    title = ""

    def __init__(self, *args: Any, **kw: Any):
        super().__init__(*args, **kw)
        self._pages: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._pages.append(dict(self.__dict__))
        self._startPage()  # type: ignore[attr-defined]

    def save(self) -> None:
        for page in self._pages:
            self.__dict__.update(page)
            self.setFont("Body", 7.5)
            self.setFillColor(DIM)
            self.drawString(MARGIN + PAD, 10 * mm, f"{tx.STAMP}. Candidates are unverified.")
            self.drawRightString(A4[0] - MARGIN - PAD, 10 * mm, f"Page {self._pageNumber} of {len(self._pages)}")  # type: ignore[attr-defined]
            if self._pageNumber > 1:  # type: ignore[attr-defined]
                self.drawString(MARGIN + PAD, A4[1] - 11 * mm, self.title)
            super().showPage()
        super().save()


CELL_GAP = 6  # points between columns


def _unbroken(t: ct.Table) -> ct.Table:
    """Keep file names such as "Light_M 31_60.0s.fit" on one line, if the page is wide enough for that."""
    fixed = ct.Table(t.columns, [[c.replace(" ", "\u00a0") if c.lower().endswith(tuple(tx.FITS_SUFFIXES)) else c for c in r] for r in t.rows],
                     t.total, t.csv, t.right)  # fmt: skip
    return fixed if sum(_least(fixed)) <= WIDTH else t


def _least(t: ct.Table) -> list[float]:
    """The width of each column's longest word."""
    out = []
    for i, name in enumerate(t.columns):
        cells = [(name, "head"), *((r[i], "cell") for r in t.rows)]
        out.append(max(_size(word, style) for text, style in cells for word in [*re.split(r"[ \n\t]+", text), ""]) + CELL_GAP + 1)
    return out


def _size(text: str, style: str) -> float:
    return stringWidth(text, STYLES[style].fontName, STYLES[style].fontSize)


def _widths(t: ct.Table) -> list[float]:
    """Each column gets room for its longest word or number; what is left goes to the columns with longer text."""
    least, full = _least(t), []
    for i, name in enumerate(t.columns):
        cells = [(name, "head"), *((r[i], "cell") for r in t.rows)]
        full.append(max(_size(text, style) for text, style in cells) + CELL_GAP + 1)
    spare = WIDTH - sum(least)
    if spare <= 0:  # no arrangement avoids broken words
        return [WIDTH * n / sum(least) for n in least]
    want = [f - n for f, n in zip(full, least, strict=True)]
    if sum(want) <= spare:  # everything fits on one line: spread the rest evenly
        return [f + (WIDTH - sum(full)) / len(full) for f in full]
    return [n + spare * w / sum(want) for n, w in zip(least, want, strict=True)]


# More columns than this cannot be read on an A4 page; the others are named and are in the CSV report.
MAX_COLUMNS = 9


def _table(t: ct.Table) -> list[Flowable]:
    dropped = t.columns[MAX_COLUMNS:]
    if dropped:
        t = ct.Table(t.columns[:MAX_COLUMNS], [r[:MAX_COLUMNS] for r in t.rows], t.total, t.csv, t.right)

    t = _unbroken(t)

    def cells(values: Sequence[str], style: str) -> list[Paragraph]:
        numbers = {"cell": "right", "head": "headright"}[style]
        return [Paragraph(plain(v), STYLES[numbers if i in t.right else style]) for i, v in enumerate(values)]

    data = [cells(t.columns, "head"), *(cells(r, "cell") for r in t.rows)]
    out: list[Flowable] = [
        LongTable(data, colWidths=_widths(t), repeatRows=1, splitInRow=1, hAlign="LEFT", style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, DIM),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
            ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), CELL_GAP),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ])),
        Spacer(1, 4),
    ]  # fmt: skip
    notes = [ct.cap_note(t)]
    if dropped:
        notes.append(f"Columns left out for width: {', '.join(dropped)}. They are in {t.csv}.csv of the CSV report.")
    return out + [Paragraph(plain(n), STYLES["dim"]) for n in notes if n]


def _facts(b: ct.Facts) -> Flowable:
    rows = [[Paragraph(plain(k), STYLES["key"]), Paragraph(plain(v), STYLES["cell"])] for k, v in b.rows]
    return LongTable(rows, colWidths=[WIDTH * 0.3, WIDTH * 0.7], splitInRow=1, hAlign="LEFT", style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))  # fmt: skip


def _pictures(b: ct.Chart) -> list[Flowable]:
    from . import figures as fg

    out: list[Flowable] = []
    for fig in fg.sheets(b.curve, b.candidate):
        data = io.BytesIO()
        fg.save(fig, data, "png", dpi=190)
        w, h = fig.get_size_inches()
        scale = min(WIDTH / w, (A4[1] - 2 * MARGIN - 40) / h)
        out.append(Image(data, w * scale, h * scale))
    return out


def write(d: ct.Data, blocks: Sequence[ct.Block], path: Path, step: Callable[[float], None]) -> None:
    _fonts()
    contents = TableOfContents(levelStyles=[STYLES["toc"]], dotsMinLevel=0)
    story: list[Flowable] = [
        _Masthead(),
        Paragraph(plain(d.dataset.name), STYLES["title"]),
        Paragraph(plain(f"Investigation report by {tx.STAMP}"), STYLES["dim"]),
    ]
    sections = 0
    for n, b in enumerate(blocks):
        step(0.7 * n / len(blocks))
        if isinstance(b, ct.Heading):
            sections += b.level == 1
            if b.level == 1 and sections == 2:  # after the overview
                story += [Paragraph("Contents", STYLES["h2"]), contents]
            heading = Paragraph(plain(b.text), STYLES[f"h{b.level}"])
            if b.level < 3:
                heading.heading = b.level  # type: ignore[attr-defined]  # see _Document
            story += [CondPageBreak(28 * mm), heading]
        elif isinstance(b, ct.Para):
            story.append(Paragraph(plain(b.text), STYLES[b.tone]))
        elif isinstance(b, ct.Facts):
            story += [_facts(b), Spacer(1, 6)]
        elif isinstance(b, ct.Items):
            items = [ListItem(Paragraph(plain(t), STYLES[b.tone]), leftIndent=11) for t in b.texts]
            if items:
                story.append(ListFlowable(items, bulletType="bullet", bulletFontSize=5, bulletOffsetY=-2, leftIndent=11, start="●"))
        elif isinstance(b, ct.Table):
            story += _table(b)
        else:
            pictures = _pictures(b)
            # Its heading must not stay behind at the foot of the page before.
            story.insert(len(story) - 1, CondPageBreak(pictures[0].drawHeight + 15 * mm))  # type: ignore[attr-defined]
            for picture in pictures:
                story += [picture, Spacer(1, 6)]
    title = f"{d.dataset.name}: investigation report"
    canvas = type("Pages", (_Numbered,), {"title": "".join(c if ord(c) in _glyphs else "?" for c in title)[:110]})
    doc = _Document(
        str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title=title, author="", creator=tx.STAMP, subject="Unverified candidates",
    )  # fmt: skip
    doc.multiBuild(story, canvasmaker=canvas)
