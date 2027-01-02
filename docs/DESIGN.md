# Interface design

One set of rules for every page.

## Principles

1. **The data gets the room.** Pictures, graphs and tables fill the page. Controls that are not needed all the time live
   in a menu or in the side panel, which is closed until wanted.
2. **Answer first, evidence on demand.** A page opens with its verdict in words; details are in folded sections.
3. **Say what kind of statement it is.** Observed, calculated, modelled, catalogue, interpretation: same word, same
   symbol everywhere. "Possible" and "unverified" stay. Nothing is called confirmed.
4. **One way to do each thing.** Same stepper, panel, table, message and dialog on every page.
5. **Plain words.** No field names, no "ADU" without an explanation in the tooltip, no more figures than are meaningful.

## Themes

`ui/palettes.py` holds ten palettes, each a complete table of named colours: five plain ones (Midnight, Dark, Light, OLED,
High contrast) and five with a shape of their own (Workbench, Journal, Logbook, Instrument, Red light). `theme.use(key)` makes one current, `theme.apply(app)` restyles the application, and `MainWindow.set_theme`
rebuilds the inside of the window, so nothing can keep an old colour. The choice is `Settings.theme`, Instrument until
another is chosen (`palettes.DEFAULT` and `Settings.theme` must agree).

* Read colours as `theme.NAME` at the moment of drawing or building. Not in a default argument, a class attribute or a
  module constant. `tests/test_theme.py` checks this, and the contrast of every theme.
* No colour code outside `palettes.py`. New colours are added there, for all themes.
* The style sheet's small pictures are files per theme: run `theme.write_assets()` after changing a palette.
* `VIEW_BG` (around photographs) is dark in every theme: faint detail disappears beside white.
* Corners: `theme.RADIUS`, or `theme.corner(px)` for anything drawn that is rounder in the plain themes. A theme with square
  buttons has no round tiles.
* `Palette.shape` names extra style sheet rules in `theme.SHAPES`. Fonts (`UI_FAMILIES`) must come with Windows.
* Red light keeps the colours of photographs and graphs, so it is not a full night-vision mode, and says so.
* Exported reports always use their own light "paper" colours, whatever the theme (`reporting/`).

### What makes an interface look generated

The themes with a shape of their own avoid the usual signs: one blue or purple accent on everything, gradients and glow,
round corners and pill buttons everywhere, a coloured stripe along one side of a message, and the default font. Each
follows something that existed before: older desktop programs, a printed paper, a ledger, a control panel, a red torch.
New ones should too, rather than being a recoloured Dark.

| Name | Use |
|---|---|
| BG, SURFACE, RAISED | window; navigation and side panels; fields, buttons, floating pieces |
| TEXT, TEXT_DIM, TEXT_FAINT | statements; labels; notes. All readable on every surface |
| ACCENT, LINK, FOCUS | what can be used; links; where the keyboard is |
| GOOD, WARN, ERROR, DANGER | states only, always with a symbol and words |
| PLOT_*, CATEGORY_COLORS, PLOT_SERIES | data only, always with a symbol or label |
| PLOT_NEUTRAL | things that are not findings, such as exposures on the timeline |

## Sizes

Spacing 4, 8, 12, 16, 24, 32 (`theme.S1` to `S6`). Text 13 px; 12 px is the smallest; headings 15, page title 19,
key figures 17 to 26. Controls 32 px high, table rows 30 px, menu buttons at least 26 px (18 of them in the lowest window: one more page needs another menu). Page margin 24 px. Reading pages stop growing at 1360 px;
pictures, graphs and tables use the whole width. Every page must work from 860 x 480 to 1920 x 1080 and above, at
100 to 200 % scaling: nothing clipped, nothing overlapping, no horizontal scroll bar except inside a wide table.

## Frame

* **Top row** (52 px): back, title, then the page's own main controls (`Page.tool_row`), then the dataset chooser.
  A page has no second title. A second toolbar row only where filters are the point of the page.
* **Activity bar** at the foot: only while a job runs and shortly after. Problems stay until dismissed.

## Finding things

* **Search** is at the top left at every size, on Home, and Ctrl+K. It matches plain words, not only our names (`ui/features.py`). Empty, it lists everything.
* **Menu groups** are named after what the user wants to do. They can be folded, but are open until the user folds them: a hidden page is an unknown page.
* **One line below the title** says what the page is for (`PageEntry.about`). The cross hides it everywhere, the ? beside the title brings it back.

## Home screen

Tiles come from `ui/sections.py`. To make a placeholder real, register its page in `registry.PAGES` and name that page in its
`Section`. `SHOW_PLACEHOLDERS = False` hides all that are not built, for the public release. The line under the greeting
(`ui/greeting.py`) only says what the database holds. The user's name is only in `settings.json`, never in the code, reports or logs.

## Shared pieces

| Piece | Where | Use |
|---|---|---|
| `kit.SidePanel`, `kit.PanelHost` | right of a page | details of the selection, adjustments. One section at a time, closed by default (only the list of Blink is open), remembered with `memory=` |
| `kit.Fold` | in a reading page or panel | secondary details. The summary says what is inside |
| `kit.Banner` | top of a page | something happened or needs doing, with buttons |
| `kit.Stepper` | top row | previous / "11 of 52" / next |
| `kit.ChipRow` | above a list | one filter with counts |
| `kit.menu_button`, `kit.more_button` | top row, headings | options and rare actions, in words |
| `kit.origin_tag` | beside a value or heading | observed, calculated, modelled, catalogue, interpretation |
| `kit.evidence_tag`, `kit.evidence_pixmap` | candidates | strength of evidence |
| `kit.Veil` | over a graph or list | content is being prepared; never show the previous content as if it were the new |
| `kit.reading_column` | dashboard, analysis, settings, reports | scrolling page of blocks with a maximum width |
| `Page.show_empty`, `show_no_data`, `show_loading` | whole page | nothing there yet |
| `widgets.make_table` | tables | hover lights the whole row |
| `widgets.confirm(danger=True)` | removing, replacing, stopping | Enter means Cancel, the button is red |
| `widgets.choose` | several ways on | recommended first |

Tooltips on graphs: `QToolTip.showText` at the pointer. Hover never changes the side panel; selecting does.

## Buttons

One `primary` per page: the most likely next step. Ordinary buttons for the rest, `quiet` in the top row and in
toolbars, `link` only for going to another page. Icon-only buttons need a tooltip that names the action. An action that
cannot apply is not shown; one that cannot be used right now is disabled with the reason beside it or in the tooltip.

## Words

"Exposures" (not frames, subs, images). "Total exposure time". "Analysis module". "Possible variable star".
"Not recorded" (header lacks it), "Not measured" (nothing measured), "Not run". Times are UTC and say so. British
spelling. Sentence case everywhere, no capitals for emphasis.
