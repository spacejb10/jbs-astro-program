"""What may leave this computer in a file. Every export and every log goes through here unless the user asks for more.

Three things are held back: the exact observing site, the folders files are in (they contain the user's name), and
values from which the site could be worked out again.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from .models import Candidate, LightCurve

SITE_DECIMALS = 1  # about 11 km, the same in every export
BJD_DECIMALS = 6  # 0.09 s. BJD minus JD depends on the site by up to 21 ms, and finer steps would give it away
TELLING = ("airmass",)  # with the time and the star's position, airmass says where the telescope stood

_NAME = r'[^\\/\n\r\t:*?"\'<>|]+'
_SEP = r"[\\/]+"  # error messages double every backslash
# A folder is anything between a drive, a network share or "~" and the last part of the path.
_FOLDERS = re.compile(rf"(?:\\\\\?\\)?(?<![A-Za-z0-9])[A-Za-z]:{_SEP}(?:{_NAME}{_SEP})*|\\\\(?:{_NAME}{_SEP})+|(?<![\w/~])~{_SEP}(?:{_NAME}{_SEP})*")
_POSIX = re.compile(r"(?<![\w/.:<])/(?:home|Users|mnt|media|Volumes)/(?:[^/\s\"'<>|]+/)*")
_BARE_HOME = re.compile(rf"(?<![A-Za-z0-9])[A-Za-z]:{_SEP}Users{_SEP}[^\\/\s:*?\"'<>|]+(?![^\\/\n\r\t:*?\"'<>|]*[\\/])", re.IGNORECASE)
# "Site latitude is unreadable (SITELAT = '51 28 40.1 N')." quotes the header word for word.
_SITE_KEYS = r"SITELAT|LAT-OBS|OBSGEO-[BLHXYZ]|LATITUDE|OBSLAT|SITELONG|SITELON|LONG-OBS|LONGITUD|OBSLONG|SITEELEV|ALT-OBS|ELEVATIO|OBSALT"
SITE_KEY = re.compile(_SITE_KEYS)  # header keywords that hold the place
_SITE_VALUE = re.compile(rf"\(({_SITE_KEYS}) = .*?\)(?=[.;]|$)")


def _home() -> re.Pattern[str]:
    parts = [re.escape(p) for p in re.split(r"[\\/]+", str(Path.home())) if p]
    return re.compile(r"(?<![A-Za-z0-9])" + _SEP.join(parts) + r"(?![\w.-])", re.IGNORECASE)


_HOME = _home()


def short_paths(text: str) -> str:
    """File names without the folders they are in. The user's own folder by itself becomes "~"."""
    if "\\" not in text and "/" not in text:
        return text
    text = _HOME.sub("~", text)
    text = _BARE_HOME.sub("~", text)
    return _POSIX.sub("", _FOLDERS.sub("", text))


_SERIAL = re.compile(
    r"\s*[(\[]?\s*\b(?:s/?n|serial(?:\s*(?:no|nr|number))?)\b[.:#\s]*(?=[\w-]*\d)[\w-]+[)\]]?"  # (SN:123), serial no. 123
    r"|\s*#\s*(?=[\w-]*\d)[\w-]+"  # #123
    r"|[\s_-]+(?=[0-9a-f]*\d)[0-9a-f]{6,}$",  # S50_1a2b3c4d, as smart telescopes name themselves
    re.IGNORECASE,
)


def model(name: str | None) -> str | None:
    """The name of a camera or telescope without the serial number of this one."""
    return name and (_SERIAL.sub("", name).strip() or None)


def clean(text: str) -> str:
    """Any stored sentence, without folders and without a quoted observing site."""
    return _SITE_VALUE.sub(r"(\1, value left out)", short_paths(text))


def clean_all(value: Any) -> Any:
    """The same for every text inside lists and dictionaries, keys included."""
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, Mapping):
        return {clean(k) if isinstance(k, str) else k: _bjd(v) if "bjd" in str(k).lower() else clean_all(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_all(v) for v in value]
    return value


def texts[T: (LightCurve, Candidate)](record: T) -> T:
    """The same for the texts that name a record, such as those a graph writes beside it."""
    return replace(record, **{f.name: clean(v) for f in fields(record) if isinstance(v := getattr(record, f.name), str)})


def _bjd(value: Any) -> Any:
    return round(value, BJD_DECIMALS) if isinstance(value, float) else clean_all(value)


def clean_row(columns: Sequence[str], row: Sequence[Any]) -> list[Any]:
    """One row of a table, whose column names say which values are barycentric times."""
    return [_bjd(v) if "bjd" in c.lower() else clean_all(v) for c, v in zip(columns, row, strict=True)]


def coarse(degrees: float | None) -> float | None:
    """A latitude or longitude as exports give it."""
    return None if degrees is None else round(degrees, SITE_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0


def curve(lc: LightCurve) -> LightCurve:
    """A light curve without the values that tell where it was observed."""
    return replace(
        texts(lc),
        bjd_tdb=[None if t is None else round(t, BJD_DECIMALS) for t in lc.bjd_tdb],
        aux={k: v for k, v in lc.aux.items() if k not in TELLING},
    )


def curves(items: Sequence[LightCurve]) -> list[LightCurve]:
    return [curve(lc) for lc in items]


class LogFormatter(logging.Formatter):
    """People send logs along with a problem, so folders are left out of them too, also inside error traces."""

    def format(self, record: logging.LogRecord) -> str:
        return clean(super().format(record))


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
