"""Daily lists of sunspot groups since May 1874, one file a year: Greenwich until 1976, then the US Air Force and NOAA.

Collected and corrected by David Hathaway, solarcyclescience.com. Only the year is asked for; nothing about the user or the
picture is sent. Greenwich sizes are about 1.4 times larger than the later ones, as its author says.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import erfa

from ..catalogues.client import CatalogueError, Client, OfflineMiss, Service
from . import online
from .spots import Known, Lists

URL = "https://solarcyclescience.com/AR_Database/g{year}.txt"
DAILY = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries/{0:%Y}/{0:%m}/{0:%Y%m%d}SRS.txt"
FIRST_YEAR = 1874
FIRST_DAILY = 1996
RENEW = 7.0  # days after which the list of a year that is not over is fetched again
NAME = "Lists of sunspot groups"


def day_number(d: date) -> float:
    """Julian date at the beginning of a day, UTC."""
    return float(sum(erfa.cal2jd(d.year, d.month, d.day)))


def read(text: str) -> Lists:
    """{day: groups}. The day is the Julian date of the list, at whole days, for a picture taken nearest to it.

    Columns: year (4), month (2), day with decimals (6), group (8 or so), type, then numbers of which the last six are the
    size, the distance from the middle, the position angle, the longitude, the latitude and the degrees west.
    """
    days: dict[float, list[Known]] = defaultdict(list)
    for line in text.splitlines():
        if len(line) < 60:
            continue
        try:
            year, month, day = int(line[:4]), int(line[4:6]), float(line[6:12])
            size, _r, _pa, _lon, lat, west = (float(v) for v in line.split()[-6:])
        except ValueError:
            continue
        number = line[12:].split()[0]
        if not number.strip("0") or not 1 <= month <= 12:
            continue  # days without spots, and days without observations
        jd = sum(erfa.cal2jd(year, month, int(day))) + day % 1
        if year < 1977:
            number = "Greenwich " + number[:-2]
        else:
            number = "AR " + (number[:-2] if year < 1982 else number[:5])  # until 1981 with two digits for its parts
        kind = next((w for w in line[20:36].split() if len(w) == 3 and w[0] in "ABCDEFH" and w.isalpha()), "")
        days[jd].append(Known(number, jd, lat, west, size, kind))
    if not days:
        raise ValueError("no sunspot groups in this list")
    return dict(days)


_GROUP = re.compile(r"^(\d{4})\s+([NS])(\d\d)([EW])(\d\d)\s+\d+\s+(\d+)\s+(\w{3})\s")


def read_daily(text: str) -> Lists:
    """NOAA's report of one day. It holds at midnight UTC, when the day in its name begins."""
    issued = re.search(r":Issued:\s*(\d{4}) (\w{3}) (\d\d)", text)
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    if not issued or issued[2] not in months:
        raise ValueError("not a report of sunspot groups")
    d = date(int(issued[1]), months.index(issued[2]) + 1, int(issued[3]))
    jd, groups = day_number(d), []
    for line in text.splitlines():
        if line.startswith(("IA.", "II.")):
            break
        if m := _GROUP.match(line):
            number = int(m[1]) + (10000 if d >= date(2002, 6, 15) and int(m[1]) < 9000 else 0)  # the report leaves out the first digit
            groups.append(Known(f"AR {number}", jd, int(m[3]) * (1 if m[2] == "N" else -1), int(m[5]) * (1 if m[4] == "W" else -1), float(m[6]), m[7]))
    return {jd: groups}


# ---- fetching ------------------------------------------------------------------------------------------------
def _file(year: int) -> Path:
    return online.folder() / f"groups-{year}.txt"


def year(client: Client, number: int, today: date) -> Lists:
    """The groups of a year, from the saved copy where that is complete. Raises CatalogueError or OfflineMiss without any."""
    path = _file(number)
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if old:
        saved = date.fromtimestamp(path.stat().st_mtime)
        if saved.year > number + 1 or (today - saved).days < RENEW:
            return read(old)

    def keep(text: str) -> Lists:
        found = read(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return found

    try:
        return client.download(Service("solar.groups", NAME, (URL.format(year=number),)), {}, keep)
    except (CatalogueError, OfflineMiss):
        if old:
            return read(old)
        raise


def around(client: Client, d: date, today: date) -> Lists:
    """The lists for a picture of one day: those of that midnight and the next. NOAA's daily reports fill in what the yearly list does not have yet."""
    want = [day_number(d), day_number(d + timedelta(1))]
    out: Lists = {}
    problem: Exception | None = None
    for y in sorted({d.year, (d + timedelta(1)).year}):
        if FIRST_YEAR <= y <= today.year:
            try:
                out |= {jd: k for jd, k in year(client, y, today).items() if want[0] - 0.6 <= jd <= want[1] + 0.6}
            except (CatalogueError, OfflineMiss) as exc:
                problem = exc
    if not out and d.year >= FIRST_DAILY:
        for i in (0, 1):
            that = d + timedelta(i)
            if that <= today:
                try:
                    out |= client.download(Service("solar.daily", "Daily reports of NOAA", (DAILY.format(that),)), {}, read_daily)
                except (CatalogueError, OfflineMiss) as exc:
                    problem = exc
    if not out and problem is not None:
        raise problem
    return out
