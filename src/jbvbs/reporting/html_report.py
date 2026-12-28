"""Lay the report out as one self-contained HTML page with interactive graphs."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .. import APP_NAME
from ..core import brand
from . import content as ct
from . import interactive as ia
from . import text as tx

_TONES = {"notice": "notice", "dim": "dim small", "warn": "warn", "error": "error", "normal": ""}


def _table(t: ct.Table) -> str:
    def cells(tag: str, values: Sequence[str]) -> str:
        return "".join(
            f'<{tag}{" class=r" if i in t.right else ""}>{ia.esc(v)}</{tag}>' for i, v in enumerate(values)
        )

    head = f"<thead><tr>{cells('th', t.columns)}</tr></thead>"
    body = "".join(f"<tr>{cells('td', r)}</tr>" for r in t.rows)
    return f'<div class="scroll"><table>{head}<tbody>{body}</tbody></table></div>{_more(t)}'


def _linked(text: str) -> str:
    """A web address that stands alone becomes a link; it opens only when clicked."""
    safe = ia.esc(text)
    return f'<a href="{safe}" rel="noopener noreferrer">{safe}</a>' if re.fullmatch(r"https://[^\s\"'<>]+", text) else safe


def _more(t: ct.Table) -> str:
    text = ct.cap_note(t)
    return f'<p class="dim small">{ia.esc(text)}</p>' if text else ""


def render(d: ct.Data, blocks: Sequence[ct.Block]) -> str:
    parts = [
        f'<div class="mast">{brand.mark_svg(32)}<span>{ia.esc(APP_NAME)}</span></div>',
        f"<h1>{ia.esc(d.dataset.name)}</h1>",
        f'<p class="dim">Investigation report by {ia.esc(tx.STAMP)}</p>',
    ]
    sections = [b.text for b in blocks if isinstance(b, ct.Heading) and b.level == 1]
    parts.append("<nav>" + " ".join(f'<a href="#s{i}">{ia.esc(s)}</a>' for i, s in enumerate(sections)) + "</nav>")
    charts: list[dict] = []
    section = 0
    for b in blocks:
        if isinstance(b, ct.Heading):
            if b.level == 1:
                parts.append(f'<h2 id="s{section}">{ia.esc(b.text)}</h2>')
                section += 1
            else:
                parts.append(f"<h{b.level + 1}>{ia.esc(b.text)}</h{b.level + 1}>")
        elif isinstance(b, ct.Para):
            css = _TONES[b.tone]
            parts.append(f'<p class="{css}">{ia.esc(b.text)}</p>' if css else f"<p>{ia.esc(b.text)}</p>")
        elif isinstance(b, ct.Facts):
            rows = "".join(f"<tr><th scope=row>{ia.esc(k)}</th><td>{_linked(v)}</td></tr>" for k, v in b.rows)
            parts.append(f'<div class="scroll"><table class="facts">{rows}</table></div>')
        elif isinstance(b, ct.Items):
            css = _TONES[b.tone]
            parts.append(f'<ul class="{css}">' + "".join(f"<li>{ia.esc(t)}</li>" for t in b.texts) + "</ul>")
        elif isinstance(b, ct.Table):
            parts.append(_table(b))
        else:
            for c in ia.charts_for(b.curve, d.names, b.candidate):
                parts.append(ia.chart_div(len(charts)))
                charts.append(c)
    return ia.page(f"{d.dataset.name}: investigation report", "\n".join(parts), charts)
