"""The user's own radio recordings: what a file is, what it says about itself, and a look at any stretch of it.

Files are only ever opened for reading, and in pieces, because they can be many gigabytes long. What a file does not say is left open in
``Facts`` and asked by the page. Hints, such as a frequency in the file name, are kept apart and never used by themselves.
"""

from __future__ import annotations

import csv
import json
import re
import struct
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..core.errors import JbvbsError

AUDIO, IQ, GRID, CURVE = "audio", "iq", "grid", "curve"  # sound; samples of a radio; strength by frequency and time; one line of numbers
KINDS = {AUDIO: "Sound from a receiver", IQ: "Radio samples (IQ)", GRID: "Strength by frequency and time", CURVE: "A list of measurements"}
EPOCH = 2440587.5
COLUMNS, ROWS = 1000, 512  # of a picture, at most
BLOCKS = 6000  # transforms for one picture; longer stretches are looked at in samples, and the page says so
MOST_POINTS = 2_000_000  # lines of a CSV list
ENDINGS = (".wav", ".sigmf-meta", ".sigmf-data", ".sigmf", ".csv", ".txt", ".fit", ".fits", ".fts", ".fit.gz", ".fits.gz")


def always() -> bool:
    return True


@dataclass(slots=True)
class Facts:
    """What has to be known to read a recording rightly. ``None`` is "not known"."""

    kind: str = ""  # empty: two channels that can be stereo sound or IQ, or a list that does not say what it is
    rate: float | None = None  # samples a second
    centre: float | None = None  # Hz, the frequency in the middle of an IQ recording, or that a receiver was tuned to
    start: float | None = None  # Julian date, UTC
    place: tuple[float, float] | None = None  # latitude, longitude
    aim: tuple[float, float] | None = None  # right ascension and declination the antenna pointed at, degrees
    zone: str = ""  # for times written without one: "utc" or "local"
    axis: str = ""  # of a list: "time", "mhz" or "speed"
    scale: str = ""  # of a table: "db", or "linear" for plain strength


@dataclass(slots=True)
class Recording:
    path: Path
    form: str  # in words, such as "WAV, 16 bit"
    facts: Facts
    size: int = 0
    data: Path | None = None  # where the samples are, if not in ``path``
    offset: int = 0
    count: int = 0  # samples (one of an IQ pair counts as one)
    dtype: str = ""
    channels: int = 1
    hints: dict[str, Any] = field(default_factory=dict)  # found in the name of the file: offered, not used
    said: list[tuple[str, str]] = field(default_factory=list)  # what else the file says, for the user to read
    grid: Any = None  # for GRID from FITS: (start seconds, step seconds, MHz, values)
    x: np.ndarray | None = None  # for CURVE
    y: np.ndarray | None = None
    labels: tuple[str, str] = ("", "")
    table: list[int] = field(default_factory=list)  # of a table with a column for each frequency: which columns those are

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def seconds(self) -> float | None:
        if self.facts.kind in (AUDIO, IQ, ""):
            return self.count / self.facts.rate if self.facts.rate else None
        if self.facts.kind == GRID and self.grid is not None:
            return float(self.grid[0][-1] + self.grid[1] - self.grid[0][0])
        return None

    def missing(self) -> list[str]:
        """What the page has to ask, in the order it asks."""
        f = self.facts
        out = []
        if not f.kind:
            out.append("kind")
        if f.kind == CURVE and not f.axis:
            out.append("axis")
        if self.table and not f.scale:
            out.append("scale")
        if f.kind in (AUDIO, IQ, "") and not f.rate:
            out.append("rate")
        if f.kind in (AUDIO, IQ, "") and f.centre is None:
            out.append("centre")
        if f.zone == "ask":
            out.append("zone")
        elif f.start is None and not (f.kind == CURVE and f.axis in ("mhz", "speed")):
            out.append("start")
        if f.place is None:
            out.append("place")
        return out


@dataclass(slots=True)
class Look:
    """A stretch of a recording as a picture."""

    t0: float  # seconds after the beginning
    t1: float
    low: float  # Hz
    high: float
    db: np.ndarray  # (frequency from the lowest up, time)
    share: float  # of the samples in this stretch that were looked at
    relative: bool = True  # decibels against no known level

    @property
    def hz(self) -> np.ndarray:
        n = self.db.shape[0]
        return self.low + (np.arange(n) + 0.5) * (self.high - self.low) / n

    @property
    def times(self) -> np.ndarray:
        n = self.db.shape[1]
        return self.t0 + (np.arange(n) + 0.5) * (self.t1 - self.t0) / n

    def spectrum(self) -> np.ndarray:
        """Average strength of each frequency."""
        return _db(_mean(_power(self.db), 1))

    def strength(self, low: float | None = None, high: float | None = None) -> np.ndarray:
        """Average strength at each moment, of all frequencies or of a band."""
        p = _power(self.db)
        if low is not None and high is not None:
            use = (self.hz >= low) & (self.hz <= high)
            p = p[use] if use.any() else p
        return _db(_mean(p, 0))


def _power(db: np.ndarray) -> np.ndarray:
    return 10 ** (np.asarray(db, np.float64) / 10)


def _db(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(np.where(p > 0, p, np.nan))


def _mean(p: np.ndarray, axis: int) -> np.ndarray:
    n = np.isfinite(p).sum(axis=axis)
    return np.where(n > 0, np.nansum(p, axis=axis) / np.maximum(n, 1), np.nan)


def jd_of(t: datetime) -> float:
    t = t.astimezone(UTC)
    return t.timestamp() / 86400 + EPOCH


# ---- opening -------------------------------------------------------------------------------------------------
def open_file(path: Path) -> Recording:
    """Reads only what the file says about itself, whatever its size."""
    path = Path(path)
    low = path.name.lower()
    try:
        size = path.stat().st_size
        if size == 0:
            raise ValueError("the file is empty")
        if low.endswith((".sigmf-meta", ".sigmf-data", ".sigmf")):
            r = _sigmf(path)
        elif low.endswith(".wav"):
            r = _wav(path)
        elif low.endswith((".fit", ".fits", ".fts", ".fit.gz", ".fits.gz")):
            r = _fits(path)
        elif low.endswith((".csv", ".txt")):
            r = _csv(path)
        else:
            raise ValueError("files of this kind cannot be read")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, EOFError, struct.error, tarfile.TarError) as exc:
        raise JbvbsError(f"{path.name} could not be opened: {exc}.") from exc
    r.size = size if r.data is None or r.data == path else r.data.stat().st_size
    if r.facts.kind in (AUDIO, IQ, "") and r.count < 64:
        raise JbvbsError(f"{path.name} holds no samples.")
    r.hints |= {k: v for k, v in name_hints(path.name).items() if getattr(r.facts, k) is None}
    return r


def name_hints(name: str) -> dict[str, Any]:
    """Programs such as SDR# and HDSDR write the time and frequency into the name."""
    out: dict[str, Any] = {}
    m = re.search(r"(?<!\d)(20\d\d)-?([01]\d)-?([0-3]\d)[_T \-]([0-2]\d)[:\-]?([0-5]\d)[:\-]?([0-5]\d)(?!\d)", name)
    if m:
        try:
            out["start"] = jd_of(datetime(*map(int, m.groups()), tzinfo=UTC))
        except ValueError:
            pass
    # WSJT-X and its kin name each recording after its beginning, in UTC
    if "start" not in out and (m := re.search(r"(?<!\d)(\d\d)([01]\d)([0-3]\d)_([0-2]\d)([0-5]\d)([0-5]\d)\.wav$", name, re.IGNORECASE)):
        try:
            out["start"] = jd_of(datetime(2000 + int(m[1]), *map(int, m.groups()[1:]), tzinfo=UTC))
        except ValueError:
            pass
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(Hz|kHz|MHz)", name, re.IGNORECASE)
    if m:
        out["centre"] = float(m[1]) * {"hz": 1, "khz": 1e3, "mhz": 1e6}[m[2].lower()]
    return out


def _wav(path: Path) -> Recording:
    """WAV, also longer than 4 GB (RF64), with the notes that SDR programs add (auxi)."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(12)
        if head[:4] not in (b"RIFF", b"RF64", b"BW64") or head[8:] != b"WAVE":
            raise ValueError("it is not a WAV file")
        fmt = aux = b""
        big = start = length = 0
        while len(h := f.read(8)) == 8:
            key, n = h[:4], struct.unpack("<I", h[4:])[0]
            at = f.tell()
            if key == b"ds64":
                big = struct.unpack("<Q", f.read(16)[8:16])[0]
            elif key == b"fmt ":
                fmt = f.read(min(n, 64))
            elif key == b"auxi":
                aux = f.read(min(n, 164))
            elif key == b"data":
                start = at
                length = big if n == 0xFFFFFFFF and big else n
                # a recorder that was cut off, or that passed 4 GB, leaves a wrong number: the size of the file is right
                if length == 0 or start + length > size or (n >= 0xFFFFFF00 and not big):
                    length = size - start
                n = length
            f.seek(at + n + n % 2)
    if len(fmt) < 16 or not start:
        raise ValueError("it has no sound in it")
    code, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if code == 0xFFFE and len(fmt) >= 26:
        code = struct.unpack("<H", fmt[24:26])[0]
    dtype = {(1, 8): "u1", (1, 16): "<i2", (1, 24): "i3", (1, 32): "<i4", (3, 32): "<f4", (3, 64): "<f8"}.get((code, bits), "")
    if not dtype or channels not in (1, 2) or rate <= 0:
        raise ValueError("it is compressed, or of a kind that cannot be read")
    facts = Facts(kind=AUDIO if channels == 1 else "", rate=float(rate))
    said = []
    if len(aux) >= 36:
        t = struct.unpack("<8H", aux[:16])
        hertz = struct.unpack("<I", aux[32:36])[0]
        if 2000 <= t[0] < 2100 and 1 <= t[1] <= 12 and 1 <= t[3] <= 31 and t[4] < 24:
            when = datetime(t[0], t[1], t[3], t[4], t[5], min(t[6], 59), t[7] % 1000 * 1000, UTC)
            facts.start = jd_of(when)
            said.append(("Time", "Written in the file by the recording program, taken as UTC"))
        if hertz:
            facts.centre, facts.kind = float(hertz), IQ if channels == 2 else AUDIO
    wide = 3 if dtype == "i3" else np.dtype(dtype).itemsize
    return Recording(path, f"WAV, {bits} bit, {'one channel' if channels == 1 else 'two channels'}", facts, 0, path, start, length // (wide * channels), dtype, channels, said=said)


def _sigmf(path: Path) -> Recording:
    offset, data = 0, path
    if path.name.lower().endswith(".sigmf"):  # an archive: read in place, nothing is unpacked
        with tarfile.open(path, "r:") as t:
            meta, length = None, 0
            for m in t:
                if m.name.endswith(".sigmf-meta") and meta is None and m.size < 50_000_000:
                    f = t.extractfile(m)
                    assert f is not None
                    meta = json.loads(f.read())
                elif m.name.endswith(".sigmf-data") and not length:
                    offset, length = m.offset_data, m.size
        if meta is None or not length:
            raise ValueError("the archive holds no recording")
    else:
        base = path.name[: -len(".sigmf-meta")]
        data, about = path.with_name(base + ".sigmf-data"), path.with_name(base + ".sigmf-meta")
        if not data.exists() or not about.exists():
            raise ValueError("a SigMF recording has two files, .sigmf-meta and .sigmf-data, and one of them is not beside the other")
        meta, length = json.loads(about.read_text(encoding="utf-8")), data.stat().st_size
    g = meta["global"]
    m = re.fullmatch(r"([rc])([fiu])(\d+)(?:_([lb])e)?", str(g["core:datatype"]))
    if not m or m[3] not in ("8", "16", "32", "64") or int(g.get("core:num_channels", 1)) != 1:
        raise ValueError(f"samples of the kind {g.get('core:datatype')} cannot be read")
    dtype = ("" if m[3] == "8" else ">" if m[4] == "b" else "<") + m[2] + str(int(m[3]) // 8)
    first = (meta.get("captures") or [{}])[0]
    facts = Facts(kind=IQ if m[1] == "c" else AUDIO)
    if float(g.get("core:sample_rate") or 0) > 0:
        facts.rate = float(g["core:sample_rate"])
    if first.get("core:frequency") is not None:
        facts.centre = float(first["core:frequency"])
    if first.get("core:datetime"):
        try:
            facts.start = jd_of(datetime.fromisoformat(str(first["core:datetime"]).replace("Z", "+00:00")))
        except ValueError:
            pass
    spot = (g.get("core:geolocation") or {}).get("coordinates")
    if isinstance(spot, list) and len(spot) >= 2:
        facts.place = (float(spot[1]), float(spot[0]))
    said = [(t, str(g[k])) for t, k in (("Description", "core:description"), ("Made by", "core:author"), ("Equipment", "core:hw"), ("Licence", "core:license")) if g.get(k)]
    ch = 2 if m[1] == "c" else 1
    return Recording(path, f"SigMF, {g['core:datatype']}", facts, 0, data, offset, length // (np.dtype(dtype).itemsize * ch), dtype, ch, said=said)


def _fits(path: Path) -> Recording:
    from astropy.io import fits

    from . import callisto

    try:
        r = callisto.read(path)
    except JbvbsError:
        r = None
    if r is not None:
        rec = Recording(path, "FITS, spectra over time", Facts(kind=GRID, start=r.start))
        t = np.arange(r.power.shape[1]) * r.step
        rec.grid = (t, r.step, r.mhz, r.power.astype(np.float32))
        rec.said = [("Station", r.station)]
        with fits.open(path, memmap=False) as h:
            head = h[0].header
            if "OBS_LAT" in head and "OBS_LON" in head:
                sign = lambda k, minus: -1 if str(head.get(k, "")).strip().upper() == minus else 1  # noqa: E731
                rec.facts.place = (sign("OBS_LAC", "S") * abs(float(head["OBS_LAT"])), sign("OBS_LOC", "W") * abs(float(head["OBS_LON"])))
        return rec
    with fits.open(path, memmap=False) as h:
        for hdu in h:
            if getattr(hdu, "columns", None) is not None and hdu.data is not None:
                names = [str(n) for n in hdu.columns.names]
                pick = lambda *w: next((n for n in names if n.strip().lower() in w), None)  # noqa: E731, B023
                xn = pick("frequency", "freq", "velocity", "velo", "vlsr", "speed", "time")
                yn = pick("flux", "intensity", "power", "signal", "data", "spectrum", "temperature", "tb", "ta", "amplitude")
                if xn and yn:
                    x, y = (np.asarray(hdu.data[n], float).ravel() for n in (xn, yn))
                    unit = str(hdu.columns[xn].unit or "").strip().lower()
                    return _line(path, "FITS, table", x, y, xn, yn, unit)
            elif hdu.data is not None and np.squeeze(hdu.data).ndim == 1 and hdu.data.size > 8:
                y, head = np.squeeze(np.asarray(hdu.data, float)), hdu.header
                if "CRVAL1" not in head or not (head.get("CDELT1") or head.get("CD1_1")):
                    raise ValueError("it does not say which frequencies or speeds it covers")
                x = float(head["CRVAL1"]) + (np.arange(len(y)) + 1 - float(head.get("CRPIX1", 1))) * float(head.get("CDELT1") or head["CD1_1"])
                return _line(path, "FITS, spectrum", x, y, str(head.get("CTYPE1", "")), str(head.get("BUNIT", "")), str(head.get("CUNIT1", "")).strip().lower())
    raise ValueError("it holds no radio spectrum that can be read. Pictures of the sky belong on the Deep Sky page")


def _line(path: Path, form: str, x: np.ndarray, y: np.ndarray, x_name: str, y_name: str, unit: str) -> Recording:
    """One list of numbers. What its first column is follows from its name or unit, or stays open."""
    if len(x) != len(y):
        raise ValueError("its columns are of different length")
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        raise ValueError("it holds too few numbers")
    x, y = x[ok], y[ok]
    order = np.argsort(x, kind="stable")
    x, y, low = x[order], y[order], x_name.lower()
    axis = ""
    if unit in ("hz", "khz", "mhz", "ghz") or re.search(r"freq|[kmg]?hz\b", low):
        found = unit if unit in ("hz", "khz", "mhz", "ghz") else (m[1] if (m := re.search(r"([kmg]?hz)\b", low)) else "")
        scale = {"hz": 1e-6, "khz": 1e-3, "mhz": 1.0, "ghz": 1e3}.get(found)
        if scale is not None:
            axis, x = "mhz", x * scale
    elif unit in ("km/s", "km s-1", "m/s", "m s-1") or re.search(r"vel|speed|vlsr|km/s", low):
        if unit or "km/s" in low:
            axis, x = "speed", x / 1000 if unit.startswith("m") else x
    elif re.search(r"^time|second|\bsec\b|\(s\)", low):
        axis = "time"
    r = Recording(path, form, Facts(kind=CURVE, axis=axis), x=x, y=y, labels=(x_name, y_name))
    return r


# ---- CSV -----------------------------------------------------------------------------------------------------
RTL = re.compile(r"^\s*(\d{4}-\d\d-\d\d),\s*(\d\d:\d\d:\d\d),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+),")


def _csv(path: Path) -> Recording:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        first = f.read(20000)
    if RTL.match(first):
        return _rtl(path)
    if (t := _table(path)) is not None:
        return t
    lines = [line for line in first.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError("it holds no numbers")
    sep = max(",;\t ", key=lambda s: min(line.count(s) for line in lines[:20]))
    decimal = "," if sep == ";" and any("," in line for line in lines[1:3]) else "."

    def number(s: str) -> float:
        return float(s.strip().replace(",", ".") if decimal == "," else s)

    x: list[float] = []
    y: list[float] = []
    names: list[str] = []
    stamps = zone = False
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        for parts in csv.reader((q for q in f if q.strip() and not q.lstrip().startswith("#")), delimiter=sep, skipinitialspace=True):
            if len(parts) < 2:
                continue
            try:
                a, b = parts[0], number(parts[1])
                try:
                    v = number(a)
                except ValueError:
                    t = datetime.fromisoformat(a.strip().replace("Z", "+00:00"))
                    stamps, zone = True, zone or t.tzinfo is not None
                    v = (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp()
            except ValueError:
                if not x:
                    names = [p.strip() for p in parts]
                continue
            x.append(v)
            y.append(b)
            if len(x) > MOST_POINTS:
                raise ValueError(f"it has more than {MOST_POINTS:,} lines")
    if len(x) < 3:
        raise ValueError("no two columns of numbers were found in it")
    r = _line(path, "CSV, list", np.array(x), np.array(y), names[0] if names else "", names[1] if len(names) > 1 else "", "")
    if stamps:
        assert r.x is not None
        r.facts.axis, r.facts.start = "time", float(r.x[0]) / 86400 + EPOCH
        r.x = r.x - r.x[0]
        if not zone:
            r.facts.zone = "ask"  # the times are written without a zone
    return r


def _table(path: Path) -> Recording | None:
    """One line for each moment and one column for each frequency, whose names are the frequencies."""
    with path.open("rb") as f:
        head = b""
        for _ in range(100_000):
            line = f.readline(4_000_000)
            if not line:
                return None
            if line.strip() and not line.lstrip().startswith(b"#"):
                head = line
                break
        sep = ";" if head.count(b";") > head.count(b",") else ","
        names = [n.strip().strip("\"'") for n in head.decode("utf-8", "replace").split(sep)]
        hz: dict[int, float] = {}
        for i, n in enumerate(names):
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmg]?hz)?", n, re.IGNORECASE)
            if m and (m[2] or float(m[1]) >= 1e6):  # without a unit only a number too large for anything but Hz
                hz[i] = float(m[1]) * {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}[(m[2] or "hz").lower()]
        if len(hz) < 8 or not re.search(r"time|date|utc|unix", names[0], re.IGNORECASE):
            return None
        begin = f.tell()
        row = f.readline()
        f.seek(max(begin, path.stat().st_size - 3 * len(row) - 10))
        tail = f.read().splitlines()
        t0 = _moment(row, sep)
        t1 = next((t for raw in reversed(tail) if raw.count(sep.encode()) == len(names) - 1 and (t := _moment(raw, sep)) is not None), t0)
        f.seek(begin)
        near = [t for _ in range(20) if (t := _moment(f.readline(), sep)) is not None]
    if t0 is None or t1 is None or len(near) < 2:
        raise ValueError("the times in its first column cannot be read")
    use = [i for i in hz if i]
    order = np.argsort([hz[i] for i in use])
    r = Recording(path, "CSV, table of spectra", Facts(kind=GRID, start=t0 / 86400 + EPOCH if t0 > 1e8 else None), data=path, offset=begin)
    r.table = [use[i] for i in order]
    r.dtype = sep
    r.grid = (np.array([0.0, max(t1 - t0, 0.0)]), float(np.median(np.diff(near))) or 1.0, np.array(sorted(hz[i] for i in use)) / 1e6, None)
    return r


def _moment(raw: bytes, sep: str) -> float | None:
    text = raw.split(sep.encode(), 1)[0].decode("ascii", "replace").strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp()
    except ValueError:
        return None


def _stamp(m: re.Match[str]) -> float:
    return datetime.fromisoformat(f"{m[1]}T{m[2]}+00:00").timestamp()


def _rtl(path: Path) -> Recording:
    """rtl_power writes one line for each part of the band and each round, in the time of the computer that ran it."""
    with path.open("rb") as f:
        lows, highs, begin = set(), set(), None
        step = 0.0
        for raw in f:
            m = RTL.match(raw.decode("ascii", "replace"))
            if not m:
                continue
            t = _stamp(m)
            begin = t if begin is None else begin
            if float(m[3]) in lows and t > begin:
                break
            lows.add(float(m[3]))
            highs.add(float(m[4]))
            step = float(m[5])
        f.seek(max(0, path.stat().st_size - 200_000))
        tail = [m for raw in f.read().splitlines() if (m := RTL.match(raw.decode("ascii", "replace")))]
    if begin is None or not tail or step <= 0:
        raise ValueError("it is not a complete rtl_power file")
    end = _stamp(tail[-1])
    times = sorted({_stamp(m) for m in tail})
    every = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    r = Recording(path, "CSV from rtl_power", Facts(kind=GRID, start=begin / 86400 + EPOCH, zone="ask"), data=path)
    r.grid = (np.array([0.0, max(end - begin, 0.0)]), every, np.array([min(lows), max(highs)]) / 1e6, None)
    r.said = [("Steps of frequency", f"{step / 1000:.4g} kHz")]
    return r


# ---- samples -------------------------------------------------------------------------------------------------
def width(r: Recording) -> int:
    return (3 if r.dtype == "i3" else np.dtype(r.dtype).itemsize) * r.channels


def samples(r: Recording, f: BinaryIO, first: int, n: int) -> np.ndarray:
    """``n`` samples from ``first`` on, about -1 to 1. Complex for IQ; of stereo sound the average."""
    f.seek(r.offset + first * width(r))
    raw = f.read(max(0, min(n, r.count - first)) * width(r))
    if r.dtype == "i3":
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        a = ((b[:, 0].astype(np.int32) << 8 | b[:, 1].astype(np.int32) << 16 | b[:, 2].astype(np.int32) << 24) >> 8).astype(np.float32) / 2**23
    else:
        d = np.dtype(r.dtype)
        a = np.frombuffer(raw, d).astype(np.float32)
        if d.kind == "u":
            a = (a - (2 ** (8 * d.itemsize - 1) - (0.5 if r.facts.kind == IQ else 0))) / 2 ** (8 * d.itemsize - 1)
        elif d.kind == "i":
            a /= 2 ** (8 * d.itemsize - 1)
    if r.channels == 2:
        a = a[: len(a) // 2 * 2].reshape(-1, 2)
        a = a[:, 0] + 1j * a[:, 1] if r.facts.kind == IQ else a.mean(axis=1)
    return np.nan_to_num(a, copy=False)


def span(r: Recording) -> tuple[float, float]:
    """Lowest and highest frequency in Hz. Without a known centre an IQ recording is given around zero."""
    rate = r.facts.rate or 1.0
    if r.facts.kind == IQ:
        c = r.facts.centre or 0.0
        return c - rate / 2, c + rate / 2
    return 0.0, rate / 2


def powers(blocks: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Power of each frequency, lowest first, of blocks of samples in rows."""
    scale = 1 / (window**2).sum()
    if np.iscomplexobj(blocks):
        return np.fft.fftshift(np.abs(np.fft.fft(blocks * window, axis=1)) ** 2, axes=1) * scale
    p = np.abs(np.fft.rfft(blocks * window, axis=1)) ** 2 * 2 * scale
    return p[:, :-1]


def pieces(r: Recording, size: int, step: int, wanted: Callable[[], bool] = always, t0: float = 0.0, t1: float | None = None, most: int = 1 << 22) -> Iterator[tuple[int, np.ndarray]]:
    """The whole stretch in pieces of complete blocks: (number of the first sample, blocks in rows). Never more than ``most`` samples in memory."""
    rate = r.facts.rate or 1.0
    first, last = int(t0 * rate), r.count if t1 is None else min(r.count, int(t1 * rate))
    many = max(1, (most - size) // step)
    with (r.data or r.path).open("rb") as f:
        while first + size <= last:
            if not wanted():
                return
            n = min(many, (last - first - size) // step + 1)
            a = samples(r, f, first, (n - 1) * step + size)
            n = min(n, (len(a) - size) // step + 1)
            if n < 1:
                return
            yield first, np.lib.stride_tricks.sliding_window_view(a, size)[::step][:n]
            first += n * step


def look(r: Recording, t0: float = 0.0, t1: float | None = None, columns: int = COLUMNS, rows: int = ROWS, wanted: Callable[[], bool] = always) -> Look | None:
    """A picture of a stretch. Quick for any size of file: where there is more than can be shown, evenly spread samples are taken."""
    whole = r.seconds or 0.0
    t1 = whole if t1 is None else min(t1, whole)
    t0 = min(max(t0, 0.0), t1)
    if r.facts.kind == GRID:
        return _look_grid(r, t0, t1, columns, rows, wanted)
    if not r.facts.rate or r.facts.kind not in (AUDIO, IQ):
        return None
    rate = r.facts.rate
    first, n = int(t0 * rate), max(int((t1 - t0) * rate), 64)
    first = max(0, min(first, r.count - n))
    n = min(n, r.count - first)
    real = r.facts.kind == AUDIO
    size = rows * (2 if real else 1)
    while size > 32 and n // size < 40:  # a short stretch: finer in time, coarser in frequency
        size //= 2
    columns = max(1, min(columns, 2 * n // size))
    each = max(1, min(BLOCKS // columns, n // (columns * size))) if n > columns * size else 1
    win = np.hanning(size + 1)[:-1].astype(np.float32)
    out = np.empty((size // 2 if real else size, columns), np.float32)
    with (r.data or r.path).open("rb") as f:
        for c in range(columns):
            if not wanted():
                return None
            a, b = first + n * c // columns, first + n * (c + 1) // columns
            starts = np.linspace(a, max(a, b - size), each).astype(np.int64)
            starts = np.minimum(starts, first + n - size)
            if each > 1 and starts[-1] - starts[0] + size <= 4 * each * size:  # close together: one read
                block = samples(r, f, int(starts[0]), int(starts[-1] - starts[0]) + size)
                rowsof = np.stack([block[s - starts[0] : s - starts[0] + size] for s in starts])
            else:
                rowsof = np.stack([samples(r, f, int(s), size) for s in starts])
            out[:, c] = powers(rowsof, win).mean(axis=0)
    low, high = span(r)
    share = min(1.0, columns * each * size / n)
    return Look(first / rate, (first + n) / rate, low, high, _db(out).astype(np.float32), share)


def _look_grid(r: Recording, t0: float, t1: float, columns: int, rows: int, wanted: Callable[[], bool]) -> Look | None:
    times, step, mhz, values = r.grid
    if r.table:
        return _look_table(r, t0, t1, columns, wanted)
    if values is None:
        return _look_rtl(r, t0, t1, columns, rows, wanted)
    use = (times >= t0 - step / 2) & (times < t1)
    if not use.any():
        use[np.abs(times - t0).argmin()] = True
    v, t = values[:, use], times[use]
    k = max(1, -(-v.shape[1] // columns))
    if k > 1:
        v = np.stack([v[:, i : i + k].mean(axis=1) for i in range(0, v.shape[1], k)], axis=1)
    even = np.linspace(mhz[0], mhz[-1], min(max(len(mhz), 2), 1000))
    near = np.abs(even[:, None] - mhz[None, :]).argmin(axis=1)
    half = (even[1] - even[0]) / 2
    out = v[near].astype(np.float32)
    out[np.abs(mhz[near] - even) > 3 * np.median(np.diff(mhz))] = np.nan
    return Look(float(t[0]), float(t[-1] + step), (even[0] - half) * 1e6, (even[-1] + half) * 1e6, out, 1.0)


def _look_table(r: Recording, t0: float, t1: float, columns: int, wanted: Callable[[], bool]) -> Look | None:
    """Lines spread evenly over the stretch, found by their place in the file, because all lines are about equally long."""
    times, step, mhz, _ = r.grid
    whole = float(times[-1]) + step
    lines = (t1 - t0) / step
    columns = max(1, min(columns, int(np.ceil(lines))))
    each = max(1, min(int(np.ceil(lines / columns)), 4))
    total, count = np.zeros((len(mhz), columns)), np.zeros((len(mhz), columns))
    first = None
    with r.path.open("rb") as f:
        f.seek(r.offset)
        first = _moment(f.readline(), r.dtype) or 0.0
        size = r.path.stat().st_size - r.offset
        seen: set[int] = set()
        for i, share in enumerate((np.arange(columns * each) + 0.5) / (columns * each)):
            if i % 50 == 0 and not wanted():
                return None
            at = r.offset + int((t0 + share * (t1 - t0)) / whole * size)
            f.seek(max(r.offset, at - 1))
            if at > r.offset:
                f.readline()  # the rest of a line
            if f.tell() in seen:
                continue
            seen.add(f.tell())
            part = f.readline().decode("ascii", "replace").split(r.dtype)
            if len(part) <= max(r.table):
                continue
            t = _moment(part[0].encode(), r.dtype)
            try:
                v = np.array([part[k] or "nan" for k in r.table], float)
            except ValueError:
                continue
            if t is None or not t0 <= t - first <= t1:
                continue
            if r.facts.scale == "db":
                v = 10 ** (v / 10)
            c = min(int((t - first - t0) / (t1 - t0) * columns), columns - 1)
            ok = np.isfinite(v)
            total[ok, c] += v[ok]
            count[ok, c] += 1
    if not count.any():
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    good = np.flatnonzero(np.isfinite(out).any(axis=0))
    out = out[:, good[np.abs(np.arange(columns)[:, None] - good[None, :]).argmin(axis=1)]]  # a moment without a line shows the nearest one
    even = np.linspace(mhz[0], mhz[-1], len(mhz))
    near = np.abs(np.searchsorted(mhz, even).clip(0, len(mhz) - 1))
    half = (even[1] - even[0]) / 2
    return Look(t0, t1, (even[0] - half) * 1e6, (even[-1] + half) * 1e6, _db(out[near]).astype(np.float32), min(1.0, len(seen) / max(lines, 1)))


def _look_rtl(r: Recording, t0: float, t1: float, columns: int, rows: int, wanted: Callable[[], bool]) -> Look | None:
    """Read line by line, adding up what falls into the same dot."""
    times, step, mhz, _ = r.grid
    begin: float | None = None  # as written in the file, whatever zone that is
    low, high = float(mhz[0]) * 1e6, float(mhz[1]) * 1e6
    columns = max(1, min(columns, int(np.ceil((t1 - t0) / max(step, 1e-3)))))
    total = np.zeros((rows, columns))
    count = np.zeros((rows, columns))
    with r.path.open("rb") as f:
        for i, raw in enumerate(f):
            if i % 2000 == 0 and not wanted():
                return None
            line = raw.decode("ascii", "replace")
            m = RTL.match(line)
            if not m:
                continue
            if begin is None:
                begin = _stamp(m)
            t = _stamp(m) - begin
            if not t0 <= t < t1:
                continue
            try:
                v = np.array(line[m.end() :].split(","), float)
            except ValueError:
                continue
            f0, df = float(m[3]), float(m[5])
            at = ((f0 + (np.arange(len(v)) + 0.5) * df - low) / (high - low) * rows).astype(int)
            ok = np.isfinite(v) & (at >= 0) & (at < rows)
            c = min(int((t - t0) / (t1 - t0) * columns), columns - 1)
            np.add.at(total[:, c], at[ok], 10 ** (v[ok] / 10))
            np.add.at(count[:, c], at[ok], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = _db(total / count)
    if np.isnan(out).any():  # fewer steps of frequency than rows: each row takes its nearest step
        for c in range(columns):
            good = np.flatnonzero(np.isfinite(out[:, c]))
            if len(good):
                out[:, c] = out[good[np.abs(np.arange(rows)[:, None] - good[None, :]).argmin(axis=1)], c]
    return Look(t0, t1, low, high, out.astype(np.float32), 1.0)
