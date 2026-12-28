"""Looking through a recording: likely meteor echoes, the hydrogen line, and likely interference.

Everything found is "possible". What ordinarily looks the same is listed beside it, always: ``CAUSES``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .hydrogen import LIGHT, REST
from .recording import AUDIO, IQ, Look, Recording, always, pieces, powers, samples, span

CAUSES = {
    "meteors": ("Aircraft reflect the same transmitters, usually for longer and with a slowly drifting tone.", "Satellites and the space station do so too, drifting faster.",
                "Lightning, electric fences, motors and switches make short clicks.", "The transmitter itself can come and go, and so can the receiver's own gain control."),
    "hydrogen": ("The filter of the receiver bends the spectrum, and a poor fit of that bend can look like a wide line.", "A steady spike is nearly always a local transmitter or the receiver's own clock.",
                 "Warm ground, trees or buildings in the beam change the level.", "The real line moves by up to 30 km/s through the year, and disappears when the antenna points away from the Milky Way."),
    "interference": ("Steady lines: broadcast stations, computers, power supplies, chargers, LED lamps, or the receiver itself.", "Lines that come and go: radio traffic, remote controls, aircraft and satellites.",
                     "Broad bursts: lightning, motors, switches, a car. Between about 10 and 1000 MHz a burst of the Sun looks alike."),
}  # fmt: skip

# ---- meteor echoes -------------------------------------------------------------------------------------------
FRAME = 0.045  # seconds, about
PATCH = 40.0  # seconds: the noise is measured anew for each
GAP = 0.3  # seconds: a shorter break does not end an echo
LONG = 20.0
ECHO, CLICK, STEADY, DRIFT = "echo", "click", "steady", "drift"
WORDS = {ECHO: "Possible meteor echo", CLICK: "Short broad click, probably electrical", STEADY: "Lasts long: probably an aircraft, a satellite or a transmitter", DRIFT: "Drifts: probably an aircraft or a satellite"}


@dataclass(slots=True)
class Echo:
    at: float  # seconds after the beginning
    length: float
    hz: float
    db: float  # above the noise, at its strongest
    kind: str = ECHO


@dataclass(slots=True)
class Echoes:
    found: list[Echo]
    seconds: float  # listened to
    band: tuple[float, float]

    @property
    def count(self) -> int:
        return sum(e.kind == ECHO for e in self.found)

    @property
    def hourly(self) -> float:
        return self.count / self.seconds * 3600

    def range(self) -> tuple[float, float]:
        """What the rate can be by the chance of counting alone (95 %)."""
        from scipy.stats import chi2

        n, k = self.count, 3600 / self.seconds
        return (float(chi2.ppf(0.025, 2 * n)) / 2 * k if n else 0.0, float(chi2.ppf(0.975, 2 * n + 2)) / 2 * k)


def _median(a: np.ndarray, axis: int) -> np.ndarray:
    return np.median(a, axis=axis, keepdims=True)


def _spread(a: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def echoes(
    r: Recording, band: tuple[float, float] | None = None, step: Callable[[float], None] = lambda _s: None, wanted: Callable[[], bool] = always
) -> Echoes | None:
    """Every short rise above the noise, in one tone or across the band that the receiver lets through."""
    if r.facts.kind not in (AUDIO, IQ) or not r.facts.rate:
        return None
    rate = r.facts.rate
    size = 2 ** max(5, round(np.log2(rate * FRAME)))
    hop = size // 2
    low, high = span(r)
    n = size if r.facts.kind == IQ else size // 2
    hz = low + (np.arange(n) + 0.5) * (high - low) / n
    use = np.ones(n, bool) if band is None else (hz >= band[0]) & (hz <= band[1])
    if r.facts.kind == AUDIO:
        use[0] = False  # the constant part of a sound is no tone, and its noise spreads differently
    if use.sum() < 4:
        return None
    hz = hz[use]
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    total = max(r.count, 1)
    patch: list[np.ndarray] = []
    have, begin, frames = 0, 0, 0
    done: list[tuple[list[Echo], np.ndarray | None, float, float]] = []  # of each patch: what was found, its noise, from when to when

    def finish() -> None:
        found, level = _patch(np.concatenate(patch), begin * hop / rate, hop / rate, hz)
        done.append((found, level, begin * hop / rate, frames * hop / rate))

    per_patch = max(64, int(PATCH * rate / hop) - 4)  # a piece of that many seconds holds a few blocks fewer; without this two would be joined
    for first, blocks in pieces(r, size, hop, wanted, most=max(size * 4, min(1 << 22, int(PATCH * rate)))):
        for i in range(0, len(blocks), 256):
            patch.append(powers(blocks[i : i + 256], window)[:, use].astype(np.float32))
        have += len(blocks)
        frames += len(blocks)
        if have >= per_patch:
            finish()
            patch, have, begin = [], 0, frames
        step(first / total)
    if not wanted():
        return None
    if patch and have >= 8:
        finish()
    if frames == 0:
        return None
    return Echoes(_joined(_long(done, hz)), frames * hop / rate, (float(hz[0]), float(hz[-1])))


def _patch(p: np.ndarray, t0: float, dt: float, hz: np.ndarray) -> tuple[list[Echo], np.ndarray | None]:
    """What rises above the noise in this patch, and that noise."""
    loud = p.sum(axis=1)
    silent = loud < 1e-3 * np.median(loud)  # no sound at all, not even noise: the recording was filled up, or not yet running
    edge = silent.copy()
    for k in (1, 2, 3):
        edge[k:] |= silent[:-k]
        edge[:-k] |= silent[k:]
    edge[:1] = edge[-1:] = True
    if (~edge).sum() < 8:
        return [], None
    level = _median(p[~edge], 0) / np.log(2)  # noise power has an exponential spread, so its average is that much above its middle
    dead = level[0] < 0.03 * np.percentile(level, 90)  # what a filter took away says nothing, and its slope only shows the clicks of its edge
    q = p / np.maximum(level, 1e-30)
    q[:, dead] = 0
    q[edge] = np.where(dead, 0, 1)
    alive = max(int((~dead).sum()), 1)
    # over the whole band, and in the best single tone; both smoothed over three steps
    smooth = np.ones(3) / 3
    wide = np.convolve(q.sum(axis=1) / alive, smooth, "same")
    wide[[0, -1]] = wide[[1, -2]]
    k = q.copy()
    k[1:-1] = (q[:-2] + q[1:-1] + q[2:]) / 3
    tone = k.max(axis=1)
    z_wide = (wide - np.median(wide)) / max(_spread(wide), 1.0 / np.sqrt(alive) / 3)
    limit = _limit(alive * len(p))
    up = (z_wide > 6.0) | (tone > max(limit, np.median(tone) + 6 * _spread(tone)))
    out = []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], up.astype(np.int8), [0]])))
    for a, b in edges.reshape(-1, 2):
        part = k[a:b]
        best = int(part.max(axis=1).argmax())
        i = int(part[best].argmax())
        share = float((part[best][~dead] > 3).mean())
        strength = 10 * np.log10(max(float(part.max()), float(wide[a:b].max()), 1e-9))
        kind = ECHO
        if (b - a) * dt > 2.0 and share < 0.2:
            line = part.argmax(axis=1)
            half = len(line) // 2
            moved = abs(float(np.median(hz[line[half:]]) - np.median(hz[line[:half]])))
            if moved > max(3 * (hz[1] - hz[0]), 40):
                kind = DRIFT
        if share > 0.6 and (b - a) * dt < 0.12:
            kind = CLICK
        out.append(Echo(float(t0 + a * dt), float((b - a) * dt), float(hz[i]), float(strength), kind))
    return out, level[0]


def _long(done: list[tuple[list[Echo], np.ndarray | None, float, float]], hz: np.ndarray) -> list[Echo]:
    """A signal that fills most of a patch passes for its noise, so only its beginning and its end are found, in the patches beside it.
    Those are pieces of something long, not echoes."""
    out: list[Echo] = []
    for k, (found, level, t0, t1) in enumerate(done):
        for e in found:
            i = int(np.abs(hz - e.hz).argmin())
            for j, touches in ((k - 1, e.at - t0 < GAP), (k + 1, t1 - e.at - e.length < GAP)):
                if not touches or not 0 <= j < len(done) or level is None:
                    continue
                other = done[j][1]
                if other is None:
                    continue
                ratio = other / np.maximum(level, 1e-30)
                near = ratio[max(i - 1, 0) : i + 2]
                if near.max() > 2 * max(float(np.median(ratio)), 1e-30):  # stronger there than the rest of the band
                    e.kind = STEADY
            out.append(e)
    return out


def _limit(tries: int) -> float:
    """What the average of three steps of pure noise (1 on average) passes once in 200 times, in so many tries."""
    x = 5.0
    for _ in range(12):
        x = (np.log(tries / 0.005) + np.log(1 + 3 * x + 4.5 * x * x)) / 3
    return 1.12 * float(x)  # neighbouring steps overlap, so they are not three separate throws


def _joined(found: list[Echo]) -> list[Echo]:
    out: list[Echo] = []
    for e in found:
        if out and e.at - (out[-1].at + out[-1].length) < GAP:
            o = out[-1]
            if e.db > o.db:
                o.hz, o.db = e.hz, e.db
            o.length = e.at + e.length - o.at
            o.kind = STEADY if STEADY in (o.kind, e.kind) else e.kind if o.kind == CLICK else o.kind
        else:
            out.append(e)
    for e in out:
        if e.length > LONG:
            e.kind = STEADY
    return out


# ---- the hydrogen line ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class Average:
    hz: np.ndarray
    power: np.ndarray
    seconds: float


@dataclass(slots=True)
class Line:
    speed: np.ndarray  # km/s, rising, plus is away from us
    excess: np.ndarray  # strength above the receiver's own, 0.05 is 5 %
    noise: float
    peaks: list[tuple[float, float]] = field(default_factory=list)  # (speed, excess), strongest first
    corrected: float | None = None  # km/s added for the motion of the Earth and the Sun; None: relative to the antenna


def average(r: Recording, size: int = 2048, step: Callable[[float], None] = lambda _s: None, wanted: Callable[[], bool] = always) -> Average | None:
    """The average spectrum of a whole recording. Short bursts of interference are left out."""
    if r.facts.kind not in (AUDIO, IQ) or not r.facts.rate:
        return None
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    group = max(1, r.count // size // 400)
    parts: list[np.ndarray] = []
    left: list[np.ndarray] = []
    for first, blocks in pieces(r, size, size, wanted, most=max(size * 64, 1 << 21)):
        p = powers(blocks, window)
        left.append(p)
        joined = np.concatenate(left)
        n = len(joined) // group * group
        parts += list(joined[:n].reshape(-1, group, joined.shape[1]).mean(axis=1))
        left = [joined[n:]]
        step(first / r.count)
    if not wanted() or not parts:
        return None
    a = np.array(parts)
    total = a.sum(axis=1)
    good = np.abs(total - np.median(total)) <= 5 * max(_spread(total), 1e-3 * float(np.median(total)))
    low, high = span(r)
    n = a.shape[1]
    # an even number of samples puts the middle frequency on a step of its own, half a step above the edge
    edge = low + np.arange(n) * (high - low) / n
    return Average(edge, a[good].mean(axis=0) if good.sum() >= 3 else a.mean(axis=0), len(a) * group * size / r.facts.rate)


def covers_hydrogen(hz: np.ndarray) -> bool:
    return bool(hz[0] < (REST - 0.3) * 1e6 and hz[-1] > (REST + 0.3) * 1e6)


def line(hz: np.ndarray, power: np.ndarray, centre: float | None = None, correct: float | None = None, middle: float = 0.0) -> Line:
    """The hydrogen line out of a spectrum. ``centre``: the receiver's own spike there is taken out. ``middle``: where the gas is expected, km/s."""
    p = np.array(power, float)
    if centre is not None:
        p[np.abs(hz - centre) < 3.5 * (hz[1] - hz[0])] = np.nan
    # up to three steps far off their neighbours are transmitters or faults; real gas is wider, also where it absorbs
    around = _running(p, 25)
    rest = p / around - 1
    off_it = np.abs(rest) > 6 * max(_spread(rest[np.isfinite(rest)]), 1e-9)
    for a, b in np.flatnonzero(np.diff(np.concatenate([[0], off_it.astype(np.int8), [0]]))).reshape(-1, 2):
        if b - a <= 3:
            p[a:b] = np.nan
    speed = LIGHT * (1 - hz / (REST * 1e6))
    # steps of about 1 km/s
    k = max(1, int(1.0 / abs(speed[1] - speed[0])))
    n = len(p) // k * k
    v = speed[:n].reshape(-1, k).mean(axis=1)[::-1]
    with np.errstate(invalid="ignore"):
        good = np.isfinite(p[:n].reshape(-1, k))
        s = (np.nansum(p[:n].reshape(-1, k), axis=1) / np.where(good.sum(axis=1) > 0, good.sum(axis=1), np.nan))[::-1]
    # the edges of the band fall off steeply; the rest is a gentle bend, fitted without the stretch where the gas is
    edge = 0.06 * (v[-1] - v[0])
    inside = (v > v[0] + edge) & (v < v[-1] - edge) & np.isfinite(s)
    free = inside & (np.abs(v - middle) > min(130.0, 0.3 * (v[-1] - v[0])))
    x = (v - v.mean()) / (np.ptp(v) / 2)
    keep = free.copy()
    fit = np.polynomial.Polynomial([float(np.nanmedian(s))])
    for _ in range(4):
        if keep.sum() < 12:
            break
        fit = np.polynomial.Polynomial.fit(x[keep], s[keep], 4)
        off = s - fit(x)
        keep = free & (np.abs(off) < 3.5 * max(_spread(off[keep]), 1e-12))
    excess = np.where(inside, s / fit(x) - 1, np.nan)
    noise = max(_spread(excess[keep]) if keep.any() else np.inf, 1e-6)
    out = Line(v + (correct or 0.0), excess, noise, corrected=correct)
    soft = _running(excess, 5)
    order = np.argsort(np.nan_to_num(soft, nan=-1))[::-1]
    for i in order:
        if soft[i] < 5 * noise:
            break
        a, b = max(i - 1, 0), min(i + 1, len(soft) - 1)
        if soft[i] < np.nan_to_num(soft[a], nan=-1) or soft[i] < np.nan_to_num(soft[b], nan=-1):
            continue
        lows = [np.nanmin(soft[min(i, j) : max(i, j) + 1]) for j in (int(np.abs(out.speed - w).argmin()) for w, _ in out.peaks)]
        if all(low < soft[i] - 4 * noise for low in lows):
            out.peaks.append((float(out.speed[i]), float(soft[i])))
        if len(out.peaks) == 5:
            break
    return out


def _running(a: np.ndarray, n: int) -> np.ndarray:
    """Middle value of the surroundings of each number."""
    pad = np.pad(a, n // 2, mode="edge")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a stretch without any number
        return np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, n), axis=1)


def to_lsr(jd: float, place: tuple[float, float], ra: float, dec: float) -> float:
    """km/s to add to a measured speed, for the Earth's turning, its way around the Sun, and the Sun's own way among the nearby stars."""
    import erfa

    from .sky import unit

    _, bary = erfa.epv00(jd, 0.0)
    v = np.array(bary["v"], float) * 149597870.7 / 86400
    turn = erfa.gmst06(jd, 0.0, jd, 0.0) + np.radians(place[1])
    v += 0.46510 * np.cos(np.radians(place[0])) * np.array([-np.sin(turn), np.cos(turn), 0.0])
    sun = 20.0 * unit(270.9595, 30.0047)  # the usual definition of radio astronomers
    return float((v + sun) @ unit(ra, dec))


# ---- interference --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Mark:
    kind: str  # "steady", "coming", "own" or "broad"
    low: float  # Hz, or seconds for a broad one
    high: float
    db: float

    @property
    def words(self) -> str:
        return {"steady": "Steady line", "coming": "Line that comes and goes", "own": "The receiver's own middle spike", "broad": "Broad burst"}[self.kind]


def interference(k: Look, centre: float | None = None, most: int = 40) -> list[Mark]:
    """Lines at one frequency, and moments at which nearly every frequency is strong."""
    d = k.db
    out: list[Mark] = []
    rows, columns = d.shape
    step = (k.high - k.low) / rows
    if rows >= 32 and columns >= 3:
        mean = np.nanmean(np.where(np.isfinite(d), d, np.nan), axis=1) if np.isfinite(d).any() else np.zeros(rows)
        base = _running(mean, max(9, rows // 24 * 2 + 1))
        over = mean - base
        noise = max(_spread(over[np.isfinite(over)]), 0.05)
        up = over > max(5 * noise, 1.0)
        for a, b in np.flatnonzero(np.diff(np.concatenate([[0], up.astype(np.int8), [0]]))).reshape(-1, 2):
            if (b - a) > rows * 0.05:  # as wide as that it is a band, not a line
                continue
            there = float(np.mean(np.where(np.isfinite(d[a:b]), d[a:b], -np.inf).max(axis=0) > np.nanmax(base[a:b]) + max(3 * noise, 1.0)))
            lo, hi = k.low + a * step, k.low + b * step
            own = centre is not None and lo - step <= centre <= hi + step
            out.append(Mark("own" if own else "steady" if there > 0.7 else "coming", lo, hi, float(np.nanmax(over[a:b]))))
    if columns >= 12 and rows >= 8:
        rest = d - np.nanmedian(d, axis=1, keepdims=True)
        noise_f = np.maximum(1.4826 * np.nanmedian(np.abs(rest), axis=1, keepdims=True), 0.05)
        share = np.nanmean(rest > 3 * noise_f, axis=0)
        up = share > 0.6
        dt = (k.t1 - k.t0) / columns
        for a, b in np.flatnonzero(np.diff(np.concatenate([[0], up.astype(np.int8), [0]]))).reshape(-1, 2):
            out.append(Mark("broad", k.t0 + a * dt, k.t0 + b * dt, float(np.nanmedian(rest[:, a:b].max(axis=1)))))
    out.sort(key=lambda m: -m.db)
    return out[:most]


__all__ = ["CAUSES", "Average", "Echo", "Echoes", "Line", "Mark", "average", "covers_hydrogen", "echoes", "interference", "line", "samples", "to_lsr"]
