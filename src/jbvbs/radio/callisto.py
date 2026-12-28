"""One solar radio recording of the e-CALLISTO network: strength for every frequency and moment."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import JbvbsError
from .online import NAME

KINDS = {
    "I": "Noise storm: many short, narrow bursts above active spots",
    "II": "Slow drift: a shock wave moving out through the corona",
    "III": "Fast drift: beams of electrons racing out from the Sun",
    "IV": "Long, broad glow after a flare",
    "V": "Glow that follows a fast drift burst",
    "VI": "Many fast drift bursts in a row",
    "J": "Fast drift that bends over: electrons in a magnetic loop",
    "U": "Rises and falls again: electrons in a magnetic loop",
    "CTM": "Broad glow without structure",
    "DCIM": "Bursts at short wavelengths, close to the flare",
    "RBR": "Reversed drift: beams of electrons heading down to the Sun",
}


def kind_words(kind: str) -> str:
    base = kind.split("/")[0].rstrip("?").rstrip("G")
    group = ", in a group" if "G" in kind else ""
    return KINDS.get(base, "Not explained in the list") + group


def station_words(name: str) -> str:
    return name.replace("_", " ")


def start_of(name: str) -> float:
    """Julian date from the name of a recording."""
    from datetime import date

    m = NAME.match(name)
    if m is None:
        raise ValueError(name)
    d, t = m["day"], m["time"]
    return date(int(d[:4]), int(d[4:6]), int(d[6:])).toordinal() + 1721424.5 + (int(t[:2]) + int(t[2:4]) / 60 + int(t[4:]) / 3600) / 24


@dataclass(slots=True)
class Recording:
    station: str
    start: float  # Julian date, UTC
    step: float  # seconds
    mhz: np.ndarray  # rising
    power: np.ndarray  # (frequency, time), in the receiver's own steps

    @property
    def end(self) -> float:
        return self.start + self.power.shape[1] * self.step / 86400

    def cleaned(self) -> np.ndarray:
        """Above the usual level of each frequency, so that steady stations and the receiver itself fade away."""
        p = self.power.astype(np.float32)
        return p - np.median(p, axis=1, keepdims=True)

    def even(self) -> tuple[np.ndarray, float, float]:
        """(cleaned picture, lowest and highest MHz) with equal steps of frequency; gaps the receiver skipped stay empty."""
        p, f = self.cleaned(), self.mhz
        step = float(np.median(np.diff(f))) if len(f) > 1 else 1.0
        n = int(min(max(round((f[-1] - f[0]) / max(step, 1e-6)) + 1, len(f)), 1000))
        at = np.linspace(f[0], f[-1], n)
        near = np.abs(at[:, None] - f[None, :]).argmin(axis=1)
        out = p[near]
        out[np.abs(f[near] - at) > 3 * step] = np.nan
        half = (at[1] - at[0]) / 2 if n > 1 else 0.5
        return out, float(f[0] - half), float(f[-1] + half)


def read(path: Path) -> Recording:
    from astropy.io import fits

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(path, memmap=False) as h:
                data, head = np.asarray(h[0].data), h[0].header
                if data.ndim != 2:
                    raise ValueError("not a picture of frequency against time")
                mhz = _axis(h, head, data.shape[0])
                start, step = _time(path, head), float(head.get("CDELT1", 0.25))
                station = str(head.get("INSTRUME", "")).strip() or (m["station"] if (m := NAME.match(path.name)) else "Unknown station")
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError) as exc:
        raise JbvbsError(f"This recording could not be read ({exc}).") from exc
    order = np.argsort(mhz, kind="stable")
    return Recording(station, start, step if step > 0 else 0.25, mhz[order], data[order])


def _axis(h: Any, head: Any, n: int) -> np.ndarray:
    if len(h) > 1 and h[1].data is not None and "FREQUENCY" in (h[1].columns.names or ()):
        f = np.asarray(h[1].data["FREQUENCY"], float).ravel()
        if len(f) == n and np.all(np.isfinite(f)) and np.ptp(f) > 0:
            return f
    if "CDELT2" in head and "FRQFILE" not in head:
        return float(head["CRVAL2"]) + (np.arange(n) + 1 - float(head.get("CRPIX2", 0))) * float(head["CDELT2"])
    raise ValueError("it does not say which frequencies it covers")


def _time(path: Path, head: Any) -> float:
    from datetime import datetime

    text = f"{str(head['DATE-OBS']).strip().replace('/', '-')[:10]}T{str(head['TIME-OBS']).strip()[:12]}"
    t = datetime.fromisoformat(text)
    return t.toordinal() + 1721424.5 + (t.hour + t.minute / 60 + (t.second + t.microsecond / 1e6) / 3600) / 24
