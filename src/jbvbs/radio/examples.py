"""Small, real, public recordings to try things with. Fetched one at a time, when the user asks for one, and kept."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..catalogues.client import Client
from ..catalogues.services import Service
from . import online

ZENODO = "https://zenodo.org/api/records/"
SAGITTARIUS = (266.4168, -29.0078)


@dataclass(frozen=True, slots=True)
class Example:
    key: str
    title: str
    size: str
    shows: str  # what to look for
    credit: str
    get: Callable[[Client, Path], Path]
    facts: dict[str, Any] = field(default_factory=dict)  # stated by those who published it, not in the file itself


def _part(client: Client, url: str, first: int, last: int, path: Path, read: Callable[[bytes], bytes]) -> Path:
    """One stretch of a file too large to fetch."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        service = Service("zenodo", "Zenodo", (url,), absent=(), part=f"bytes={first}-{last}")
        online.write(path, client.download(service, {}, read))
    return path


def _sun(client: Client, box: Path) -> Path:
    return online.recording(client, "GLASGOW_20240514_164500_01.fit.gz")


METEOR = ("250811_070600.wav", 187154767, 276217)  # name, place in the archive, packed size


def unzip_one(body: bytes, name: str) -> bytes:
    """One file out of the middle of a ZIP archive."""
    if body[:4] != b"PK\3\4" or len(body) < 30:
        raise ValueError("not the expected part of the archive")
    method, _, _, crc, packed, size, a, b = struct.unpack("<HHHIIIHH", body[8:30])
    if body[30 : 30 + a].decode("utf-8", "replace") != name or method != 8:
        raise ValueError("another file is there now")
    d = zlib.decompressobj(-15)
    out = d.decompress(body[30 + a + b :], 5_000_000)
    if not d.eof or (crc and zlib.crc32(out) != crc) or (size and len(out) != size):
        raise ValueError("the file arrived damaged")
    return out


def _meteor(client: Client, box: Path) -> Path:
    name, at, packed = METEOR
    url = ZENODO + "17059059/files/AF8A%202025-08-11%20and%20-12%20MSQP%20WAV%20Archive.zip/content"
    return _part(client, url, at, at + packed + 400, box / name, lambda b: unzip_one(b, name))


def _whole_lines(body: bytes) -> bytes:
    if not body.startswith(b"# %ECSV"):
        raise ValueError("not the expected table")
    return body[: body.rfind(b"\n") + 1]


def _hydrogen(client: Client, box: Path) -> Path:
    return _part(client, ZENODO + "10395914/files/spectrum_1420.ecsv/content", 0, 1_499_999, box / "Dwingeloo_1420MHz_2023-12-13.csv", _whole_lines)


def _json(body: bytes) -> None:
    import json

    json.loads(body)


def _size(n: int) -> Callable[[bytes], None]:
    def check(body: bytes) -> None:
        if len(body) != n:
            raise ValueError("the file arrived incomplete")

    return check


def _crab(client: Client, box: Path) -> Path:
    base = ZENODO + "13143544/files/crab-giantpulse.sigmf-"
    online.file(client, "Zenodo", base + "data/content", box / "crab-giantpulse.sigmf-data", _size(16_000_000))
    return online.file(client, "Zenodo", base + "meta/content", box / "crab-giantpulse.sigmf-meta", _json)


EXAMPLES = (
    Example("sun", "A burst of the Sun", "0.3 MB", "Bright bands across all frequencies, about two minutes after the beginning: the radio burst of a very strong flare. Try Compare with public data.",
            "Station Glasgow of the e-CALLISTO network, Institute for Data Science FHNW Brugg/Windisch, Switzerland.", _sun, {"changes": True}),
    Example("meteor", "The echo of a meteor", "0.3 MB", "A faint glow about 6.3 seconds after the beginning, half a second long: a transmitter far away, reflected by the trail of a meteor. Try Count meteor echoes.",
            "Gary Mikitin, AF8A, 2025: Meteor Scatter QSO Party. Zenodo, 10.5281/zenodo.17059059, licence CC BY 4.0.", _meteor),
    Example("hydrogen", "Hydrogen of the Milky Way", "1.5 MB", "The bump near 1420.4 MHz is hydrogen near the centre of the Milky Way. Try Find the hydrogen line.",
            "Dwingeloo radio telescope, Stichting CAMRAS, 2023: Sagittarius A lunar occultation, its first seconds. Zenodo, 10.5281/zenodo.10395914, licence CC BY 4.0.", _hydrogen,
            {"scale": "linear", "place": (52.812, 6.396), "aim": SAGITTARIUS}),
    Example("crab", "One pulse of the Crab pulsar", "16 MB", "A curved line sweeping down in frequency: one giant pulse. Its low frequencies arrive later, held up by the thin gas on the way.",
            "T. J. Dijkema, C. Fine and J. Hessels, Stichting CAMRAS, 2024. Zenodo, 10.5281/zenodo.13143544, licence CC BY 4.0 (the file itself says CC BY-SA 4.0).", _crab, {"changes": True}),
)  # fmt: skip


def fetch(client: Client, key: str) -> tuple[Example, Path]:
    e = next(x for x in EXAMPLES if x.key == key)
    return e, e.get(client, online.folder("examples"))
