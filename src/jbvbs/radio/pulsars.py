"""Pulsars: the ATNF catalogue, measured pulse shapes from the EPN database, and a sound at the real rate of the pulses.

The sound is made here from the numbers of the catalogue. It is never a recording, and the application says so wherever it can be heard.
"""

from __future__ import annotations

import gzip
import html
import io
import json
import re
import tarfile
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LABEL = "Generated from the catalogue, not a recording"
# what is kept of the catalogue: name there -> name here
NUMBERS = {"P0": "p", "F0": "f", "DM": "dm", "DIST_A": "da", "DIST_DM": "dd", "S400": "s4", "S1400": "s14", "W50": "w", "P1": "p1", "F1": "f1"}
WORDS = {"PSRJ": "j", "PSRB": "b", "RAJ": "ra", "DECJ": "dec", "ASSOC": "in", "TYPE": "type"}
MOST = 60_000_000  # bytes: the unpacked catalogue has 11 million
RATE = 22050  # samples a second
TONE = 20.0  # pulses a second from which the ear hears a tone


def angle(text: str, hours: bool) -> float | None:
    """Degrees, from "05:34:31.97", "+22:00.5" or "17:45"."""
    m = re.match(r"^([+-]?)(\d+)(?::(\d+(?:\.\d+)?))?(?::(\d+(?:\.\d+)?))?$", text.strip())
    if not m:
        return None
    v = int(m[2]) + float(m[3] or 0) / 60 + float(m[4] or 0) / 3600
    return round((-v if m[1] == "-" else v) * (15 if hours else 1), 5)


def read_catalogue(text: str) -> dict[str, Any]:
    m = re.search(r"^#CATALOGUE\s+(\S+)", text, re.MULTILINE)
    out = []
    for block in re.split(r"^@-+\s*$", text, flags=re.MULTILINE):
        r: dict[str, Any] = {}
        for line in block.splitlines():
            part = line.split()
            if len(part) < 2 or line.startswith("#"):
                continue
            if part[0] in WORDS:
                r.setdefault(WORDS[part[0]], part[1])
            elif part[0] in NUMBERS:
                try:
                    r.setdefault(NUMBERS[part[0]], float(part[1]))
                except ValueError:
                    continue
        if "p" not in r and r.get("f"):
            r["p"] = 1 / r["f"]
        if "p1" not in r and "f1" in r and r.get("f"):
            r["p1"] = -r["f1"] / r["f"] ** 2
        r.pop("f", None)
        r.pop("f1", None)
        r["ra"], r["dec"] = angle(r.get("ra", ""), True), angle(r.get("dec", ""), False)
        if "j" in r:
            out.append(r)
    if len(out) < 2 or not m:
        raise ValueError("not the pulsar catalogue")
    return {"version": m[1], "pulsars": out}


def read_package(body: bytes) -> dict[str, Any]:
    """The catalogue out of the package that ATNF offers for download. Nothing is unpacked to the disk."""
    try:
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as t:
            for entry in t:
                if entry.isfile() and entry.name.endswith("psrcat.db") and entry.size < MOST:
                    f = t.extractfile(entry)
                    assert f is not None
                    return read_catalogue(f.read().decode("latin-1"))
    except (tarfile.TarError, OSError, EOFError, gzip.BadGzipFile) as exc:
        raise ValueError("a damaged package") from exc
    raise ValueError("the catalogue is not in it")


@dataclass(slots=True)
class Pulsar:
    j: str
    b: str
    ra: float | None
    dec: float | None
    period: float | None  # seconds
    dm: float | None
    distance: float | None  # kiloparsecs
    s400: float | None  # mJy
    s1400: float | None
    width: float | None  # milliseconds, at half height
    slowing: float | None  # seconds a second
    place: str  # the remnant or cluster it is in
    kind: str

    @property
    def name(self) -> str:
        return KNOWN.get(self.j, "") or (f"B{self.b.lstrip('B')}" if self.b else f"J{self.j.lstrip('J')}")

    @property
    def names(self) -> str:
        return " ".join(x for x in (KNOWN.get(self.j, ""), self.b, self.j) if x)

    @property
    def rate(self) -> float | None:
        return 1 / self.period if self.period else None


KNOWN = {
    "J0534+2200": "Crab pulsar", "J0835-4510": "Vela pulsar", "J1921+2153": "First pulsar found (B1919+21)", "J0332+5434": "B0329+54, brightest in the north",
    "J1939+2134": "First millisecond pulsar (B1937+21)", "J1915+1606": "Hulse-Taylor pulsar (B1913+16)", "J0437-4715": "Nearest millisecond pulsar (J0437-4715)",
    "J1748-2446ad": "Fastest known (J1748-2446ad)", "J0737-3039A": "Double pulsar, A", "J0737-3039B": "Double pulsar, B", "J0633+1746": "Geminga",
}  # fmt: skip
FAMOUS = tuple(KNOWN)


def pulsars(data: dict[str, Any]) -> list[Pulsar]:
    return [Pulsar(r["j"], r.get("b", ""), r.get("ra"), r.get("dec"), r.get("p"), r.get("dm"), r.get("da", r.get("dd")), r.get("s4"), r.get("s14"),
                   r.get("w"), r.get("p1"), r.get("in", ""), r.get("type", "")) for r in data["pulsars"]]  # fmt: skip


def search(rows: Sequence[Pulsar], text: str) -> list[Pulsar]:
    """By any part of a name. Without a text: the well-known ones first, then the brightest."""
    words = text.lower().replace("psr", "").replace("−", "-").split()
    if words:
        return [p for p in rows if all(w in p.names.lower() or w in p.place.lower() for w in words)]
    first = {j: i for i, j in enumerate(FAMOUS)}
    return sorted(rows, key=lambda p: (first.get(p.j, 99), -(p.s400 or 0), -(p.s1400 or 0)))


# ---- pulse shapes ----------------------------------------------------------------------------------------------
def read_index(body: bytes) -> dict[str, list[list[Any]]]:
    out: dict[str, list[list[Any]]] = {}
    for path, mhz, ref in re.findall(r"<a href='#([^']+)'>\s*([\d.]+) MHz,[^\[<]*\[([^\]]+)\]", body.decode("utf-8", "replace")):
        part = html.unescape(path).split("/")
        if len(part) == 3 and all(p not in ("", ".", "..") for p in part):
            out.setdefault(part[1], []).append([html.unescape(path), float(mhz), html.unescape(ref)])
    if len(out) < 2:
        raise ValueError("not the list of pulse shapes")
    return out


def best_shape(shapes: Sequence[Sequence[Any]]) -> Sequence[Any] | None:
    """The one measured nearest to 1.4 GHz, where most of them are."""
    return min(shapes, key=lambda s: abs(np.log(max(s[1], 1) / 1400)), default=None)


def read_shape(body: bytes) -> dict[str, Any]:
    raw = json.loads(body.decode("utf-8", "replace"))
    try:
        curve = np.array(raw["series"]["I"], float)
        head, ref = raw["hdr"], raw["hdr"].get("ref") or {}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("no pulse shape in it") from exc
    if curve.ndim != 2 or curve.shape[1] != 2 or len(curve) < 8 or not np.isfinite(curve).all() or np.ptp(curve[:, 1]) <= 0:
        raise ValueError("no pulse shape in it")
    y = curve[:, 1]
    if len(y) > 1024:  # more than a drawing or the ear can use
        n = len(y) // 1024 + 1
        y = np.array([p.mean() for p in np.array_split(y, len(y) // n)])
    rest = np.median(np.sort(y)[: max(len(y) // 2, 1)])
    top = float(y.max() - rest)
    y = (y - rest) / top if top > 0 else y * 0
    return {"y": [round(float(v), 4) for v in y], "mhz": float(head.get("freq") or 0), "license": str(head.get("license", "")),
            "ref": {k: str(ref.get(k, "")).strip() for k in ("authors", "year", "journal", "volume", "page", "url")}}  # fmt: skip


# ---- sound -------------------------------------------------------------------------------------------------------
def sound(period: float, shape: Sequence[float] | None = None, width: float | None = None) -> np.ndarray:
    """A piece of sound, -1 to 1, that can be repeated without a seam. ``width`` is the length of a pulse in seconds, used without a shape.

    Slow pulsars are heard as a hiss that swells with each pulse. From 20 a second on, the pulses follow each other so fast that they are a tone.
    """
    if not period > 0:
        raise ValueError("no period")
    pulses = max(1, round(8 / period))
    n = max(1, round(pulses * period * RATE))
    phase = np.arange(n) * (pulses / n) % 1
    if shape is not None and len(shape) >= 8:
        y = np.clip(np.asarray(shape, float), 0, None)
        level = np.interp(phase * len(y), np.arange(len(y) + 1), np.append(y, y[0]))
    else:
        wide = min(max((width or 0.03 * period) / period, 1.5 / (period * RATE), 0.004), 0.3)
        level = np.exp(-0.5 * ((phase - 0.5) / (wide / 2.355)) ** 2)
    if 1 / period >= TONE:
        out = level - level.mean()
    else:
        out = level * np.random.default_rng(1).normal(size=n)
    top = float(np.abs(out).max())
    return out / top * 0.6 if top > 0 else out


def wav(samples: np.ndarray) -> bytes:
    box = io.BytesIO()
    with wave.open(box, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return box.getvalue()
