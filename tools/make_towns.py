"""Writes planning/data/towns.json, the towns that the place forms know without the internet.

    python tools/make_towns.py                    from the time zone table in the tzdata package (public domain, about 400 towns)
    python tools/make_towns.py cities15000.txt    plus a GeoNames list (geonames.org, CC BY 4.0), if somebody has fetched one

One line for each town: name, country, latitude, longitude, the largest first.
"""

from __future__ import annotations

import json
import re
import sys
from importlib.resources import files
from pathlib import Path

OUT = Path(__file__).parents[1] / "src/jbvbs/planning/data/towns.json"


def degrees(text: str) -> float:
    sign, digits = -1 if text[0] == "-" else 1, text[1:]
    seconds = digits[-2:] if len(digits) > 5 else ""
    rest = digits[:-2] if seconds else digits
    return round(sign * (int(rest[:-2]) + int(rest[-2:]) / 60 + int(seconds or 0) / 3600), 2)


def main(extra: str | None) -> None:
    root = files("tzdata") / "zoneinfo"
    countries = dict(x.split("\t") for x in (root / "iso3166.tab").read_text("utf8").splitlines() if x and x[0] != "#")
    countries |= {"XK": "Kosovo", "GB": "United Kingdom", "US": "United States"}
    rows: dict[tuple[str, str], list] = {}
    if extra:
        found = [x.split("\t") for x in Path(extra).read_text("utf8").splitlines()]
        for f in sorted(found, key=lambda f: -int(f[14] or 0)):
            where = countries.get(f[8], f[8])
            if f[8] in ("US", "CA", "AU") and f[10].isalpha():
                where = f"{f[10]}, {where}"
            rows.setdefault((f[1], where), [f[1], where, round(float(f[4]), 2), round(float(f[5]), 2)])
    for line in (root / "zone.tab").read_text("utf8").splitlines():
        if not line or line[0] == "#":
            continue
        code, place, zone = line.split("\t")[:3]
        name = zone.rsplit("/", 1)[1].replace("_", " ")
        a, b = re.findall(r"[+-]\d+", place)
        if not any(k[0] == name and countries[code] in k[1] for k in rows):
            rows[name, countries[code]] = [name, countries[code], degrees(a), degrees(b)]
    OUT.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows.values()) + "\n]\n", "utf8")
    print(len(rows), "towns,", OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
