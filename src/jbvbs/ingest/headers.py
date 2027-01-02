"""Turn a FITS header into an Exposure. Pure functions: nothing here opens a file.

ASIAIR files come first, but NINA, SharpCap, Siril, ASIStudio and MaxIm spellings are accepted too. Nothing
raises on bad metadata. A value that is missing, malformed or out of range becomes None and is explained in
``Exposure.issues``, so an analysis can never mistake a guess for a reading.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from ..core.models import Exposure

BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
_COMMENTARY = ("COMMENT", "HISTORY", "")

_JD_UNIX_EPOCH = 2440587.5  # 1970-01-01T00:00 UTC
_MJD_ZERO = 2400000.5
_EARLIEST_YEAR = 1990  # older stamps are clocks that were never set (devices boot in 1970 or 1980)

# A time tag that disagrees by more than this is reported: 2 s covers rounding and readout overhead.
_TIME_AGREEMENT_S = 2.0

_TYPE_WORDS = (  # first match wins: "dark flat" calibrates flats and is not a sky image
    ("bias", "bias"),
    ("offset", "bias"),
    ("zero", "bias"),
    ("dark", "dark"),
    ("flat", "flat"),
    ("light", "light"),
    ("object", "light"),
    ("science", "light"),
    ("snapshot", "light"),
)
_NAME_PREFIX = re.compile(r"^(light|dark|flat|bias)[ _-]", re.IGNORECASE)
_STACK_NAME = re.compile(r"^(stacked|master)[ _-]?", re.IGNORECASE)
_STACK_PROGRAMS = (
    "deepskystacker",
    "autostakkert",
    "registax",
    "astropixelprocessor",
    "astro pixel processor",
)


# ---- small value parsers ---------------------------------------------------------------------------
def number(value: Any) -> float | None:
    """A finite float, or None. Booleans are not numbers here."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def text(value: Any) -> str | None:
    """A non-empty string, or None."""
    if value is None or isinstance(value, bool):
        return None
    out = str(value).strip()
    return out or None


def sexagesimal(value: Any) -> float | None:
    """'05 35 17.3', '-05:23:28' or '5h35m17s' as a decimal number in the leading unit."""
    s = text(value)
    if s is None:
        return None
    m = re.fullmatch(
        r"([+-]?)\s*(\d+(?:\.\d+)?)\s*[\s:hd°]\s*(\d+(?:\.\d+)?)\s*(?:[\s:m'′]\s*(\d+(?:\.\d+)?)?\s*[s\"″]?)?\s*",
        s,
        re.IGNORECASE,
    )
    if m is None:
        return None
    whole, minutes, seconds = float(m[2]), float(m[3]), float(m[4] or 0.0)
    if minutes >= 60 or seconds >= 60:
        return None
    out = whole + minutes / 60 + seconds / 3600
    return -out if m[1] == "-" else out


def parse_datetime(value: Any) -> tuple[datetime | None, bool]:
    """(naive UTC datetime, whether a time of day was given). An explicit UTC offset is applied."""
    s = text(value)
    if s is None:
        return None, False
    m = re.fullmatch(
        r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
        r"(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:[.,](\d+))?)?\s*(Z|UTC|[+-]\d{2}:?\d{2})?)?",
        s,
        re.IGNORECASE,
    )
    if m is None:
        old = re.fullmatch(r"(\d{2})/(\d{2})/(\d{2})", s)  # pre-2000 FITS form: DD/MM/YY means 19YY
        if old is None:
            return None, False
        try:
            return datetime(1900 + int(old[3]), int(old[2]), int(old[1])), False
        except ValueError:
            return None, False
    try:
        day = datetime(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None, False
    if m[4] is None:
        return day, False
    hour, minute, second = int(m[4]), int(m[5]), int(m[6] or 0)
    if hour > 23 or minute > 59 or second > 60:  # 60 is a legal leap second
        return None, False
    micro = round(float(f"0.{m[7]}") * 1e6) if m[7] else 0
    try:
        out = day + timedelta(hours=hour, minutes=minute, seconds=second, microseconds=micro)
        zone = m[8]
        if zone and zone[0] in "+-":
            shift = timedelta(hours=int(zone[1:3]), minutes=int(zone[-2:]))
            out = out - shift if zone[0] == "+" else out + shift
    except OverflowError:
        return None, False
    return out, True


def datetime_to_jd(when: datetime) -> float:
    """Julian date (UTC) of a naive UTC datetime."""
    return _JD_UNIX_EPOCH + (when - datetime(1970, 1, 1)) / timedelta(days=1)


def jd_to_datetime(jd: float) -> datetime:
    return datetime(1970, 1, 1) + timedelta(days=jd - _JD_UNIX_EPOCH)


def _iso(when: datetime) -> str:
    return when.isoformat(timespec="microseconds")


# ---- header access ---------------------------------------------------------------------------------
def _safe_value(value: Any) -> Any:
    """JSON-safe copy of one header value; undefined and non-finite values become None."""
    if value is None or type(value).__name__ == "Undefined":
        return None
    if isinstance(value, (bool, str)):
        return value
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def header_to_dict(header: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """JSON-safe copy of a header plus problems found. Works for plain dicts and astropy Headers."""
    out: dict[str, Any] = {}
    issues: list[str] = []
    conflicts: list[str] = []
    unreadable: list[str] = []
    cards = getattr(header, "cards", None)
    if cards is None:
        pairs: list[Any] = [(k, header[k]) for k in header]
    else:
        pairs = []
        for card in cards:
            try:
                pairs.append((card.keyword, card.value))
            except Exception:  # astropy raises several types for a malformed card
                unreadable.append(str(card)[:8].strip() or "?")
    for key, raw in pairs:
        key, value = str(key).strip().upper(), _safe_value(raw)
        if key in _COMMENTARY:
            if value not in (None, ""):
                name = key or "BLANK"
                out[name] = f"{out[name]}\n{value}" if name in out else str(value)
        elif key in out:
            if out[key] != value:
                conflicts.append(key)
        else:
            out[key] = value
    if unreadable:
        issues.append(
            f"Some header entries are malformed and were ignored: {', '.join(sorted(set(unreadable)))}."
        )
    if conflicts:
        issues.append(
            f"The header repeats {', '.join(sorted(set(conflicts)))} with different values; the first was used."
        )
    return out, issues


class _Reader:
    """Looks up the first usable spelling of a value and records why others were rejected."""

    def __init__(self, header: dict[str, Any], issues: list[str]):
        self.h, self.issues = header, issues

    def text(self, *keys: str) -> str | None:
        return next((t for k in keys if (t := text(self.h.get(k))) is not None), None)

    def found(
        self, keys: Sequence[str], label: str, low: float, high: float, parse: Any = number
    ) -> tuple[float | None, str | None]:
        """(value, keyword). Out-of-range or unreadable entries are reported and skipped."""
        for k in keys:
            if text(self.h.get(k)) is None:
                continue
            value = parse(self.h[k])
            if value is None:
                self.issues.append(f"{label} is unreadable ({k} = {self.h[k]!r}).")
            elif not low <= value <= high:
                self.issues.append(f"{label} is out of range and was ignored ({k} = {self.h[k]!r}).")
            else:
                return value, k
        return None, None

    def num(
        self, keys: Sequence[str], label: str, low: float, high: float, parse: Any = number
    ) -> float | None:
        return self.found(keys, label, low, high, parse)[0]


# ---- parts of the header ---------------------------------------------------------------------------
def _exposure_time(r: _Reader) -> tuple[float | None, str | None]:
    value, key = r.found(("EXPTIME", "EXPOSURE", "EXP_TIME", "EXPTIME1"), "Exposure time", 0.0, 86400.0)
    other = number(r.h.get("EXPOSURE")) if key == "EXPTIME" else None
    if value is not None and other is not None and abs(other - value) > max(0.01, 0.01 * value):
        r.issues.append(f"EXPTIME ({value:g} s) and EXPOSURE ({other:g} s) disagree; EXPTIME was used.")
    if value is None:
        r.issues.append("No usable exposure time in the header.")
    return value, key


def _timestamp(r: _Reader, key: str) -> datetime | None:
    """A full timestamp from one keyword, or None with the reason recorded."""
    raw = text(r.h.get(key))
    if raw is None:
        return None
    when, has_time = parse_datetime(raw)
    if when is None:
        r.issues.append(f"{key} is not a valid date and time ({raw!r}).")
        return None
    if not has_time and key == "DATE-OBS":  # older convention: time of day in its own keyword
        for k in ("TIME-OBS", "UT", "UTSTART", "UT-START", "UTC-OBS"):
            clock = text(r.h.get(k))
            if clock and re.match(r"\d{1,2}:\d{2}", clock):
                joined, ok = parse_datetime(f"{when:%Y-%m-%d}T{clock}")
                if joined is not None and ok:
                    when, has_time = joined, True
                    break
    if not has_time:
        r.issues.append(
            f"{key} holds only a date ({raw}), not a time of day, so it cannot be used for timing."
        )
        return None
    return _to_utc(r, key, when)


def _to_utc(r: _Reader, key: str, when: datetime) -> datetime | None:
    """Apply TIMESYS and reject stamps from a clock that was clearly not set."""
    system = (r.text("TIMESYS") or "UTC").upper()
    if system in ("TT", "TAI", "TDB", "GPS"):
        from astropy.time import Time  # leap seconds are bundled, so this works offline

        # TDB differs from TT by under 2 ms, far below any camera's time stamp; GPS = TAI - 19 s.
        source = when + timedelta(seconds=19) if system == "GPS" else when
        scale = "tt" if system in ("TT", "TDB") else "tai"
        when = Time(source, scale=scale).utc.to_datetime()
        _once(r.issues, f"Header times are in {system}; they were converted to UTC.")
    elif system not in ("UTC", "UT", "UT1", "GMT", "Z"):
        _once(
            r.issues,
            f"The header says its times are in {system!r}, which is not a known time system; not used.",
        )
        return None
    if when.year < _EARLIEST_YEAR:
        r.issues.append(
            f"{key} is {when:%Y-%m-%d}: the capture clock was probably not set, so it was not used."
        )
        return None
    if when > datetime.now(UTC).replace(tzinfo=None) + timedelta(days=1):
        _once(r.issues, f"{key} is in the future ({when:%Y-%m-%d}): check the clock of the capture device.")
    return when


def _once(issues: list[str], message: str) -> None:
    if message not in issues:
        issues.append(message)


def _jd_keyword(r: _Reader, keys: Sequence[str]) -> tuple[datetime | None, str | None]:
    for k in keys:
        value = number(r.h.get(k))
        if value is None:
            continue
        jd = value + _MJD_ZERO if k.startswith("MJD") else value
        if not 2440000.0 < jd < 2500000.0:  # 1968 to 2132
            r.issues.append(f"{k} is not a plausible Julian date ({value:g}).")
            continue
        when = _to_utc(r, k, jd_to_datetime(jd))
        if when is not None:
            return when, k
    return None, None


def _times(
    r: _Reader, exptime: float | None, exp_key: str | None
) -> tuple[str | None, str | None, float | None]:
    """(date_obs, time_source, jd_utc_mid) from the best source available.

    A start time plus the exposure time is preferred because that is what ASIAIR writes. A keyword that is
    explicitly mid-exposure is next, then the end time.
    """
    start = key = None
    for k in ("DATE-OBS", "DATE-BEG", "DATE-STA"):
        if (start := _timestamp(r, k)) is not None:
            key = k
            break
    middle, mid_key = _timestamp(r, "DATE-AVG"), "DATE-AVG"
    if middle is None:
        middle, found = _jd_keyword(r, ("MJD-AVG", "JD-AVG", "JD-MID"))
        mid_key = found or mid_key
    end = _timestamp(r, "DATE-END")
    if start is None:
        start, key = _jd_keyword(r, ("MJD-OBS", "MJD-BEG", "JD-OBS", "JD-BEG", "JD_UTC", "JD"))
        if start is not None:
            r.issues.append(
                f"The only start time is {key}; by convention it was read as the start of the exposure."
            )

    half = timedelta(seconds=exptime / 2) if exptime is not None else None
    if start is not None and half is not None:
        mid = start + half
        for other, name in ((middle, mid_key), (end - half if end else None, "DATE-END")):
            if other is not None and abs((other - mid).total_seconds()) > max(
                _TIME_AGREEMENT_S, 0.1 * half.total_seconds()
            ):
                r.issues.append(
                    f"{name} disagrees with {key} plus half the exposure by {(other - mid).total_seconds():+.1f} s; "
                    f"{key} was used."
                )
        return _iso(start), f"{key} + {exp_key}/2", datetime_to_jd(mid)
    if middle is not None:
        begun = start or (middle - half if half is not None else None)
        return _iso(begun) if begun else None, mid_key, datetime_to_jd(middle)
    if end is not None and half is not None:
        r.issues.append("Only the end of the exposure is recorded; mid-exposure was computed from it.")
        return _iso(end - 2 * half), f"DATE-END - {exp_key}/2", datetime_to_jd(end - half)
    if start is not None:
        r.issues.append("Mid-exposure time cannot be computed without an exposure time.")
        return _iso(start), key, None
    return None, None, None


def _local_time_notes(r: _Reader, date_obs: str | None) -> None:
    local = text(r.h.get("DATE-LOC")) or text(r.h.get("DATE-LT"))
    if local is None:
        return
    if date_obs is None:
        r.issues.append(
            f"Only a local time is recorded ({local}). Without its UTC offset it cannot be turned into UTC."
        )
        return
    when, ok = parse_datetime(local)
    start, _ = parse_datetime(date_obs)
    if ok and when and start and abs((when - start).total_seconds()) < 1:
        r.issues.append(
            "DATE-OBS is identical to the local time. Either the site was on UTC or DATE-OBS was written in "
            "local time; it was read as UTC."
        )


def _pointing(r: _Reader) -> tuple[float | None, float | None]:
    def ra_value(v: Any) -> float | None:
        plain = number(v)
        if plain is not None:
            return plain
        hours = sexagesimal(v)
        return None if hours is None else hours * 15

    def dec_value(v: Any) -> float | None:
        plain = number(v)
        return plain if plain is not None else sexagesimal(v)

    def hours_value(v: Any) -> float | None:
        h = sexagesimal(v)
        h = number(v) if h is None else h
        return None if h is None else h * 15

    ra, ra_key = r.found(("RA", "RA_DEG", "RA-D", "RA_OBJ"), "Right ascension", 0.0, 360.0, ra_value)
    dec = r.num(("DEC", "DEC_DEG", "DEC-D", "DEC_OBJ"), "Declination", -90.0, 90.0, dec_value)
    obj_ra = r.num(("OBJCTRA",), "Object right ascension", 0.0, 360.0, hours_value)
    obj_dec = r.num(("OBJCTDEC",), "Object declination", -90.0, 90.0, dec_value)
    if ra is not None and dec is not None and obj_ra is not None and obj_dec is not None:
        gap = separation_deg(ra, dec, obj_ra, obj_dec)
        if gap > 1.0:
            if ra <= 24 and separation_deg(ra * 15, dec, obj_ra, obj_dec) < 1.0:
                r.issues.append(f"{ra_key} appears to be in hours, not degrees; OBJCTRA was used instead.")
                ra, dec = obj_ra, obj_dec
            else:
                r.issues.append(f"RA/DEC and OBJCTRA/OBJCTDEC differ by {gap:.1f} degrees; RA/DEC was used.")
    elif ra is not None and dec is not None and ra <= 24 and _given_in_hours(r, ra_key, ra, dec):
        r.issues.append(f"{ra_key} is in hours in this file; it was converted to degrees.")
        ra *= 15
    if ra is None or dec is None:
        ra, dec = obj_ra, obj_dec
    if (ra is None or dec is None) and _has_celestial_wcs(r.h):
        lon = 1 if str(r.h.get("CTYPE1", "")).upper().startswith("RA") else 2
        ra, dec = number(r.h.get(f"CRVAL{lon}")), number(r.h.get(f"CRVAL{3 - lon}"))
    if ra == 0 and dec == 0:
        r.issues.append(
            "The recorded position is exactly RA 0, Dec 0, which usually means no mount was connected."
        )
        ra = dec = None
    if ra is None or dec is None:
        return None, None
    return ra % 360.0, dec


def _given_in_hours(r: _Reader, key: str | None, ra: float, dec: float) -> bool:
    """Whether a plain number of at most 24 is hours. AstroImageJ writes RA_OBJ so, NASA's TESS files write degrees.

    Only the file's own sky solution decides, because nothing else tells the two apart safely.
    """
    if not _has_celestial_wcs(r.h):
        return False
    kind = str(r.h.get("CTYPE1") or "").upper()[:4], str(r.h.get("CTYPE2") or "").upper()[:4]
    if "RA--" not in kind:
        return False
    lon = 1 if kind[0] == "RA--" else 2
    ra0, dec0 = number(r.h.get(f"CRVAL{lon}")), number(r.h.get(f"CRVAL{3 - lon}"))
    if ra0 is None or dec0 is None or not -90 <= dec0 <= 90:
        return False
    # The solution's reference point lies in or near the picture. 3 degrees allows for wide fields.
    as_hours, as_degrees = separation_deg(ra * 15, dec, ra0, dec0), separation_deg(ra, dec, ra0, dec0)
    return as_hours < 3.0 and as_degrees > 3 * max(as_hours, 0.5)


def separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Angular separation in degrees (haversine, stable for small angles)."""
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((a2 - a1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h))))


def _has_celestial_wcs(h: Mapping[str, Any]) -> bool:
    """Whether the header carries a complete celestial solution (it is validated properly on use)."""
    kinds = {str(h.get(k) or "").upper()[:4] for k in ("CTYPE1", "CTYPE2")}
    if kinds not in ({"RA--", "DEC-"}, {"GLON", "GLAT"}, {"ELON", "ELAT"}):
        return False
    if any(number(h.get(k)) is None for k in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2")):
        return False
    return number(h.get("CD1_1")) is not None or (number(h.get("CDELT1")) or 0.0) != 0.0


def _site(r: _Reader) -> tuple[float | None, float | None, float | None]:
    def angle(v: Any) -> float | None:
        plain = number(v)
        return plain if plain is not None else sexagesimal(v)

    lat = r.num(("SITELAT", "LAT-OBS", "OBSGEO-B", "LATITUDE", "OBSLAT"), "Site latitude", -90.0, 90.0, angle)
    lon = r.num(
        ("SITELONG", "SITELON", "LONG-OBS", "OBSGEO-L", "LONGITUD", "OBSLONG"),
        "Site longitude",
        -180.0,
        360.0,
        angle,
    )
    elev = r.num(("SITEELEV", "ALT-OBS", "OBSGEO-H", "ELEVATIO", "OBSALT"), "Site elevation", -500.0, 9000.0)
    if lat is None or lon is None or (lat == 0 and lon == 0):  # 0, 0 is the default of an unset site
        return None, None, None
    return lat, lon - 360.0 if lon > 180 else lon, elev


def separation_days(a: float | None, b: float | None) -> float:
    """Between two dates, infinite when one is not known."""
    return math.inf if a is None or b is None else abs(a - b)


def _image_type(r: _Reader, filename: str) -> str:
    raw = r.text("IMAGETYP", "FRAMETYP", "IMAGETYPE", "OBSTYPE", "FRAME")
    kind = "unknown"
    if raw is not None:
        kind = next((v for word, v in _TYPE_WORDS if word in raw.lower()), "unknown")
    m = _NAME_PREFIX.match(filename)
    named = m[1].lower() if m else None
    if raw is None and named is not None:
        r.issues.append(f"No IMAGETYP in the header; the type “{named}” was taken from the file name.")
        return named
    if raw is None:
        r.issues.append("The header does not say whether this is a light, dark, flat or bias frame.")
    elif kind == "unknown":
        r.issues.append(f"The frame type {raw!r} is not recognised.")
    elif named is not None and named != kind:
        r.issues.append(f"The file name says “{named}” but the header says “{kind}”; the header was used.")
    return kind


def _is_stack(
    r: _Reader, filename: str, channels: int, bitpix: int, pixels: int, creator: str | None
) -> bool:
    reason: str | None = None
    explicit_single = False
    for k in ("STACKCNT", "NCOMBINE", "NSTACK", "STACKNUM", "NUMFRAME", "SNAPSHOT"):
        n = number(r.h.get(k))
        if n is not None and n > 1:
            reason = f"{k} = {n:g}"
            break
        explicit_single |= n == 1
    program = f"{creator or ''} {r.text('SWCREATE', 'PROGRAM', 'SOFTWARE') or ''}".lower()
    history = str(r.h.get("HISTORY") or "").lower()
    if reason is None:
        if _STACK_NAME.match(filename):
            reason = "the file name"
        elif hint := next((p for p in _STACK_PROGRAMS if p in program), None):
            reason = f"it was written by {hint}"
        elif "imageintegration" in history:
            reason = "its processing history"
        elif bitpix < 0 and pixels > 1_000_000 and not explicit_single:
            # Raw subs from any astronomy camera are integers. A large floating-point image has been processed;
            # with colour planes, from ASIAIR, or without a start time it is almost certainly a combination.
            if channels == 3 or "asiair" in program or r.text("DATE-OBS", "DATE-BEG") is None:
                reason = "it is a large floating-point image, unlike a single raw exposure"
            else:
                r.issues.append(
                    "The pixels are floating point, so the file has been processed. If it is a stack, exclude it."
                )
    if reason is None:
        return False
    r.issues.append(
        f"This looks like a stacked image ({reason}). A stack averages many exposures and has no single time, "
        "so it is unsuitable for light curves, moving objects or any other time-series work."
    )
    return True


def _bayer(r: _Reader, channels: int, height: int, camera: str | None) -> str | None:
    """Pattern as stored from row 0, column 0.

    BAYERPAT describes the sensor from its top-left corner; XBAYROFF/YBAYROFF say where the image starts in
    that pattern. When ROWORDER is BOTTOM-UP the first stored row is the bottom of the picture, so with an
    even height the two rows of the pattern swap (the convention used by Siril and PixInsight).
    """
    if channels != 1:
        return None  # already a colour image
    raw = r.text("BAYERPAT", "COLORTYP", "CFAPAT", "BAYER")
    pattern = (raw or "").upper().replace(" ", "")
    single_shot = bool(camera and re.search(r"ASI\s?\d+\s?MC", camera, re.IGNORECASE))
    if pattern not in BAYER_PATTERNS:
        if raw and pattern not in ("NONE", "MONO", "RGB", "GRAY", "GREY"):
            r.issues.append(
                f"The Bayer pattern {raw!r} is not recognised; the image is treated as monochrome."
            )
        elif single_shot:
            r.issues.append(
                "This is a colour camera but no Bayer pattern is recorded; the image is treated as monochrome."
            )
        return None
    if camera and re.search(r"ASI\s?\d+\s?MM", camera, re.IGNORECASE):
        r.issues.append(
            f"The camera ({camera}) is monochrome but the header gives a Bayer pattern; it was ignored."
        )
        return None
    dx, dy = (int(number(r.h.get(k)) or 0) % 2 for k in ("XBAYROFF", "YBAYROFF"))
    if "BOTTOM" in str(r.h.get("ROWORDER") or "").upper() and height % 2 == 0:
        dy ^= 1
        r.issues.append(
            "Rows are stored bottom-up, so the Bayer pattern was flipped to match the stored rows."
        )
    return shift_pattern(pattern, dx, dy)


def shift_pattern(pattern: str, dx: int, dy: int) -> str:
    """The 2x2 pattern seen when the image starts dx columns and dy rows into it."""
    return "".join(pattern[((y + dy) % 2) * 2 + (x + dx) % 2] for y in range(2) for x in range(2))


_SECTION = re.compile(r"\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]")


def light_area(h: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1), end excluded, of the part of an untouched file that saw light. None if that is all of it or not known.

    Cameras of observatories store a border that never saw light, and say in TRIMSEC what to keep. Programs that cut it off often leave the
    entry, so it only counts if it fits into the image and is smaller. With a colour matrix, cutting could swap the colours: then left alone.
    """
    found = _SECTION.fullmatch(str(h.get("TRIMSEC") or "").strip())
    w, height = (int(number(h.get(k)) or 0) for k in ("NAXIS1", "NAXIS2"))
    if not found or number(h.get("NAXIS")) != 2 or h.get("BAYERPAT"):
        return None
    x0, x1, y0, y1 = (int(v) for v in found.groups())
    if not (1 <= x0 < x1 <= w and 1 <= y0 < y1 <= height):
        return None
    area = x0 - 1, y0 - 1, x1, y1
    size = (x1 - x0 + 1) * (y1 - y0 + 1)
    return area if 0.5 * w * height < size < w * height else None


# ---- entry point -----------------------------------------------------------------------------------
def parse_header(header: Mapping, path: str) -> Exposure:
    """Read everything useful from a header. Never raises for bad metadata; see ``Exposure.issues``."""
    h, issues = header_to_dict(header)
    r = _Reader(h, issues)
    filename = path.replace("\\", "/").rsplit("/", 1)[-1]

    width, height = (int(number(h.get(k)) or 0) for k in ("NAXIS1", "NAXIS2"))
    channels = 3 if number(h.get("NAXIS")) == 3 and number(h.get("NAXIS3")) == 3 else 1
    bitpix = int(number(h.get("BITPIX")) or 16)
    camera = r.text("INSTRUME", "CAMERA", "DETNAM")
    creator = r.text("CREATOR", "SWCREATE", "PROGRAM", "SOFTWARE", "ORIGIN")

    exptime, exp_key = _exposure_time(r)
    date_obs, source, jd = _times(r, exptime, exp_key)
    if date_obs is None and jd is None:
        issues.append("No usable observation time, so this frame cannot take part in time-series work.")
    _local_time_notes(r, date_obs)
    image_type = _image_type(r, filename)
    is_stack = _is_stack(r, filename, channels, bitpix, width * height, creator)

    xbin = r.num(("XBINNING", "CCDXBIN", "BINX", "BINNING"), "Horizontal binning", 1, 16)
    ybin = r.num(("YBINNING", "CCDYBIN", "BINY", "BINNING"), "Vertical binning", 1, 16)
    if xbin and ybin and xbin != ybin:
        issues.append(f"Binning differs between the axes ({xbin:g} x {ybin:g}).")

    temp = r.num(("CCD-TEMP", "CCDTEMP", "DET-TEMP", "TEMPERAT"), "Sensor temperature", -120.0, 80.0)
    set_temp = r.num(("SET-TEMP", "CCD-TSET", "SETTEMP"), "Set temperature", -120.0, 80.0)
    if temp is not None and set_temp is not None and abs(temp - set_temp) > 3:
        issues.append(
            f"The sensor was at {temp:.1f} C but was set to {set_temp:.1f} C: cooling had not settled."
        )

    filt = r.text("FILTER", "FILTER1", "FILTNAM")
    if filt and filt.lower() in ("none", "no filter", "nofilter", "unknown", "n/a"):
        filt = None
    bayer = _bayer(r, channels, height, camera)
    sky_frame = image_type in ("light", "unknown")
    if filt is None and bayer is None and channels == 1 and sky_frame:
        issues.append("No filter is recorded.")
    if camera is None:
        issues.append("No camera name is recorded.")
    ra, dec = _pointing(r)
    if ra is None and sky_frame:
        issues.append("No sky position is recorded.")
    lat, lon, elev = _site(r)

    egain = r.num(("EGAIN", "E-GAIN"), "Electronic gain", 0.0, 1000.0)
    return Exposure(
        path=path,
        width=width,
        height=height,
        channels=channels,
        bitpix=bitpix,
        bayer_pattern=bayer,
        image_type=image_type,
        is_stack=is_stack,
        date_obs=date_obs,
        time_source=source,
        jd_utc_mid=jd,
        exposure_s=exptime,
        camera=camera,
        telescope=r.text("TELESCOP"),
        filter=filt,
        gain=r.num(("GAIN", "CAMGAIN"), "Gain", 0.0, 100000.0),
        offset=r.num(("OFFSET", "BLKLEVEL", "CAMOFFS"), "Offset", 0.0, 100000.0),
        egain=egain or None,  # zero electrons per ADU is an unset field
        ccd_temp=temp,
        set_temp=set_temp,
        focal_length_mm=r.num(("FOCALLEN", "FOCAL"), "Focal length", 0.0, 100000.0) or None,
        pixel_size_um=r.num(("XPIXSZ", "PIXSIZE1", "PIXSCAL1"), "Pixel size", 0.0, 200.0) or None,
        xbinning=int(xbin) if xbin else None,
        ybinning=int(ybin) if ybin else None,
        creator=creator,
        object_name=r.text("OBJECT", "OBJNAME"),
        ra_deg=ra,
        dec_deg=dec,
        has_wcs=_has_celestial_wcs(h),
        site_lat_deg=lat,
        site_lon_deg=lon,
        site_elev_m=elev,
        header=h,
        issues=issues,
    )
