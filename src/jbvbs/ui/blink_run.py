"""The thinking behind the Blink page, without Qt: which exposures, in what order, what comes next, what stays in memory.

A run is a list of exposures of one image size. Positions in it are indices from 0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.models import Exposure

SPEEDS = (0.5, 1, 2, 5, 10, 20)  # exposures per second
START_SPEED = 2
REASONS = ("Clouds", "Trail", "Poor tracking", "Out of focus", "Other")
EVERY = "every"  # no filter chosen; None is a real value, "not recorded"
SAMPLE = 5  # exposures whose sky is compared to choose a reference: enough that two odd ones do not decide
KEEP_AT_LEAST = 2  # pictures: the one on the screen and the next one

Size = tuple[int, int]  # width, height


# ---- which exposures, and their order --------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Choice:
    ids: frozenset[int] | None = None  # only these, chosen on another page; whatever kind they are
    session: Any = EVERY
    filter: Any = EVERY
    size: Size | None = None
    everything: bool = False  # also calibration exposures and stacks


@dataclass(slots=True)
class Run:
    exposures: list[Exposure] = field(default_factory=list)
    sessions: list[tuple[int | None, int]] = field(default_factory=list)  # what can be chosen, with how many each
    filters: list[tuple[str | None, int]] = field(default_factory=list)
    sizes: list[tuple[Size, int]] = field(default_factory=list)
    size: Size | None = None
    left_out: int = 0  # calibration exposures and stacks


def in_order(exposures: Iterable[Exposure]) -> list[Exposure]:
    """By time taken; undated ones last, by name."""

    def key(e: Exposure) -> tuple:
        return (e.date_obs is None and e.jd_utc_mid is None, e.jd_utc_mid is None, e.jd_utc_mid or 0.0, e.date_obs or "", e.name)

    return sorted(exposures, key=key)


def wanted_kind(e: Exposure) -> bool:
    return e.is_light and not e.is_stack


def make_run(exposures: Sequence[Exposure], choice: Choice) -> Run:
    """The exposures to flick through. Different image sizes never share a run: the size with most exposures is taken
    unless another one is chosen."""
    run = Run()
    pool = [e for e in exposures if choice.ids is None or e.id in choice.ids]
    if choice.ids is None and not choice.everything:
        run.left_out = sum(not wanted_kind(e) for e in pool)
        pool = [e for e in pool if wanted_kind(e)]
    run.sessions = list(Counter(e.session_id for e in pool).items())
    run.filters = sorted(Counter(e.filter or None for e in pool).items(), key=lambda f: (f[0] is None, (f[0] or "").casefold()))
    if choice.session != EVERY:
        pool = [e for e in pool if e.session_id == choice.session]
    if choice.filter != EVERY:
        pool = [e for e in pool if (e.filter or None) == choice.filter]
    run.sizes = sorted(Counter((e.width, e.height) for e in pool).items(), key=lambda s: (-s[1], -s[0][0] * s[0][1]))
    known = [s for s, _ in run.sizes]
    run.size = choice.size if choice.size in known else known[0] if known else None
    run.exposures = in_order(e for e in pool if (e.width, e.height) == run.size)
    return run


# ---- one reference per kind of exposure ------------------------------------------------------------
def setup(e: Exposure) -> tuple:
    """Exposures can share a reference only when this agrees: anything else makes the same sky give other numbers."""

    def rounded(v: float | None) -> float | None:
        return None if v is None else float(f"{v:.3g}")

    return ((e.filter or "").casefold(), rounded(e.exposure_s), rounded(e.gain), rounded(e.offset), (e.camera or "").casefold(),
            e.xbinning or 1, e.channels, e.bayer_pattern or "", e.is_light)  # fmt: skip


def what_differs(exposures: Sequence[Exposure]) -> list[str]:
    """In words, why one reference is not enough."""
    names = ("filter", "exposure time", "gain", "offset", "camera", "binning", "colour", "colour", "type")
    kinds = [setup(e) for e in exposures]
    return list(dict.fromkeys(n for i, n in enumerate(names) if len({k[i] for k in kinds}) > 1))


def middle(sky: dict[int, float]) -> int | None:
    """The one with middling sky brightness: half of the others are darker. Never an average, always a real exposure."""
    order = sorted(sky, key=lambda i: (sky[i], i))
    return order[(len(order) - 1) // 2] if order else None


def reference_sample(same: Sequence[Exposure], sky: dict[int, float]) -> tuple[int | None, list[Exposure]]:
    """(the reference, []) when an analysis has measured the sky of them all; else (None, those to compare), spread evenly.

    Excluded exposures only count when there is nothing else.
    """
    pool = [e for e in same if not e.excluded and e.id is not None] or [e for e in same if e.id is not None]
    if pool and all(e.id in sky for e in pool):
        return middle({e.id: sky[e.id] for e in pool if e.id is not None}), []
    n = min(SAMPLE, len(pool))
    return None, [pool[(2 * i + 1) * len(pool) // (2 * n)] for i in range(n)]


# ---- moving ------------------------------------------------------------------------------------------
def advance(i: int, direction: int, playable: Sequence[bool], back_and_forth: bool) -> tuple[int, int] | None:
    """(next position, direction) during playback, or None when there is nothing else to show."""
    n = len(playable)
    if back_and_forth:
        for d in (direction, -direction):
            at = i + d
            while 0 <= at < n:
                if playable[at]:
                    return at, d
                at += d
        return None
    for k in range(1, n):
        at = (i + k * direction) % n
        if playable[at]:
            return at, direction
    return None


def neighbour(i: int, by: int, playable: Sequence[bool]) -> int | None:
    """One step by hand. It stops at the ends."""
    at = i + by
    while 0 <= at < len(playable):
        if playable[at]:
            return at
        at += by
    return None


def ranking(i: int, direction: int, playable: Sequence[bool], back_and_forth: bool) -> list[int]:
    """All positions, soonest needed first: the present one, then as playback reaches them, then the rest by distance."""
    n = len(playable)
    if not 0 <= i < n:
        return []
    out, seen = [i], {i}
    if back_and_forth:
        ahead = range(i + direction, n if direction > 0 else -1, direction)
        path = [*ahead, *range(i - direction, -1 if direction > 0 else n, -direction)]
    else:
        path = [(i + k * direction) % n for k in range(1, n)]
    for at in path:
        if playable[at]:
            out.append(at)
            seen.add(at)
    return out + sorted((k for k in range(n) if k not in seen), key=lambda k: abs(k - i))


# ---- memory ------------------------------------------------------------------------------------------
MB = 1024**2
MOST = 1024 * MB
LEAST = 48 * MB


def memory_budget(free: float, held: int, floor: float) -> int:
    """Bytes the pictures may take: half of what is free above ``floor``, counting what they hold already."""
    return int(min(MOST, max(LEAST, (free + held - floor) / 2)))


class Shelf:
    """The pictures in memory. ``order`` is a ranking of keys, soonest needed first."""

    def __init__(self) -> None:
        self._items: dict[Any, tuple[Any, int]] = {}

    def __contains__(self, key: Any) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    @property
    def size(self) -> int:
        return sum(s for _, s in self._items.values())

    def get(self, key: Any) -> Any | None:
        found = self._items.get(key)
        return found[0] if found else None

    def put(self, key: Any, picture: Any, size: int) -> None:
        self._items[key] = (picture, size)

    def clear(self) -> None:
        self._items.clear()

    def trim(self, budget: int, order: Sequence[Any]) -> list[Any]:
        """Drop the furthest until the rest fits. The first two always stay, or nothing could be shown."""
        rank = {k: n for n, k in enumerate(order)}
        dropped, total = [], self.size
        for key in sorted(self._items, key=lambda k: rank.get(k, len(rank)), reverse=True):
            if total <= budget or rank.get(key, len(rank)) < KEEP_AT_LEAST:
                break
            total -= self._items.pop(key)[1]
            dropped.append(key)
        return dropped

    def next_missing(self, budget: int, order: Sequence[Any], skip: Callable[[Any], bool]) -> Any | None:
        """The soonest needed picture that is not here and would still fit beside all that are needed sooner."""
        typical = max((s for _, s in self._items.values()), default=0)
        total = 0
        for n, key in enumerate(k for k in order if not skip(k)):
            total += self._items[key][1] if key in self._items else typical
            if total > budget and n >= KEEP_AT_LEAST:
                return None
            if key not in self._items:
                return key
        return None


# ---- excluding -----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class State:
    excluded: bool
    reason: str | None = None


class Changes:
    """What was changed on this visit, so that it can be undone step by step."""

    def __init__(self) -> None:
        self._steps: list[dict[int, State]] = []

    def __len__(self) -> int:
        return len(self._steps)

    def clear(self) -> None:
        self._steps.clear()

    def record(self, exposures: Iterable[Exposure]) -> None:
        """Call before the change."""
        self._steps.append({e.id: State(e.excluded, e.exclude_reason) for e in exposures if e.id is not None})

    def undo(self) -> dict[int, State]:
        """The state each exposure of the last change had before it."""
        return self._steps.pop() if self._steps else {}


def by_state(states: dict[int, State]) -> list[tuple[State, list[int]]]:
    """Exposures that go to the same state together: one call to the store for each."""
    groups: dict[State, list[int]] = {}
    for i, s in states.items():
        groups.setdefault(s, []).append(i)
    return list(groups.items())
