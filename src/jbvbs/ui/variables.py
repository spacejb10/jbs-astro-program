"""Variables & Transits: boxes in the order of the work, each with the pages that belong to it, and the earlier analyses."""

from __future__ import annotations

from typing import Any

from . import format as fmt
from . import icons, kit, run_facts, sections, theme
from .context import AppContext
from .home import Tile, TileGrid
from .page import Page
from .registry import PageEntry
from .state_list import StateList
from .widgets import label

LATEST = 4  # as many as a box has room for


def open_analysis(ctx: AppContext, dataset_id: int) -> None:
    """Make it the chosen dataset and show what was found in it."""
    ctx.set_dataset(dataset_id)
    ctx.navigate("candidates")


class VariablesPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.tiles = [Tile(s, self._go) for s in sections.STEPS]
        for t in self.tiles:
            t.clicked.connect(lambda _checked=False, s=t.section: self.ctx.navigate(s.page, **s.args))
        self.earlier = next(t for t in self.tiles if t.section.page == "earlier")
        self.grid = TileGrid(self.tiles)
        self.body.addWidget(kit.reading_column(self.grid, max_width=kit.MAX_TILES_W))

    def refresh(self) -> None:
        store = self.ctx.store
        self.latest.run(lambda _wanted: run_facts.analysed(store)[:LATEST], self._have)

    def _have(self, found: list[run_facts.Analysed]) -> None:
        self.earlier.set_links([sections.Link(a.name, "candidates", dataset=a.dataset_id) for a in found])

    def _go(self, link: sections.Link) -> None:
        if link.dataset is not None:
            open_analysis(self.ctx, link.dataset)
        else:
            self.ctx.navigate(link.page, **link.args)


class EarlierPage(Page):
    """Every dataset that was analysed, the latest first. A click opens what was found in it."""

    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.list = StateList(entry.title)
        self.list.opened.connect(self._open)
        note = label("The number is how many candidates are stored for that data. None of them is verified.", "faint", wrap=True)
        self.body.addWidget(kit.reading_column(self.list, note, spacing=theme.S3))

    def refresh(self) -> None:
        store = self.ctx.store
        self.latest.run(lambda _wanted: run_facts.analysed(store), self._show)

    def _show(self, found: list[run_facts.Analysed]) -> None:
        if not found:
            self.show_empty("No analyses yet", "Once you have run an analysis, its data is listed here, to open again with one click.",
                            ("Run an analysis", lambda: self.ctx.navigate("analysis", view="modules")))  # fmt: skip
            return
        self.list.clear()
        for a in found:
            line = f"Last analysed {run_facts.when(a.last)}  ·  {fmt.count(a.n_exposures, 'exposure')}"
            answer = fmt.count(a.n_candidates, "candidate") if a.n_candidates else "No candidates"
            self.list.add_row(a.name, line, a.dataset_id, answer, icons.pixmap("datasets", theme.TEXT_DIM, 16), tip=a.name)
        self.list.fit_height()
        self.show_content()

    def _open(self, dataset_id: Any) -> None:
        open_analysis(self.ctx, dataset_id)
