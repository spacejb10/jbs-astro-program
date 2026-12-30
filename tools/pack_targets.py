"""Makes src/jbvbs/planning/data/targets.json from OpenNGC (address and licence: docs/CREDITS.md).

    python tools/pack_targets.py NGC.csv addendum.csv
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

KINDS = {
    "G": "Galaxy", "GPair": "Galaxies", "GTrpl": "Galaxies", "GGroup": "Galaxies", "GCl": "Globular cluster", "OCl": "Open cluster",
    "PN": "Planetary nebula", "SNR": "Supernova remnant", "HII": "Nebula", "EmN": "Nebula", "Neb": "Nebula", "RfN": "Reflection nebula",
    "Cl+N": "Cluster and nebula", "DrkN": "Dark nebula",
}  # fmt: skip
NICKNAMES = {"IC1805": "Heart Nebula", "IC1848": "Soul Nebula", "NGC2237": "Rosette Nebula", "IC0434": "Horsehead and its glow"}
SKIP = {"NGC2246"}  # a second entry for a part of the Rosette
FAINTEST = {"Galaxy": 10.5, "Galaxies": 10.5, "Globular cluster": 8.0, "Open cluster": 6.5}


def number(text: str) -> float | None:
    return float(text) if text.strip() else None


def degrees(text: str) -> float:
    sign = -1 if text.startswith("-") else 1
    d, m, s = (float(p) for p in text.lstrip("+-").split(":"))
    return sign * (d + m / 60 + s / 3600)


def main(*files: str) -> None:
    out = []
    for file in files:
        for r in csv.DictReader(Path(file).open(encoding="utf-8"), delimiter=";"):
            kind = KINDS.get(r["Type"])
            if kind is None or r["Name"] in SKIP or r["Name"].startswith("MWSC") or not r["RA"] or not r["Dec"]:
                continue
            size, mag = number(r["MajAx"]), number(r["V-Mag"]) or number(r["B-Mag"])
            messier = f"M {int(r['M'])}" if r["M"].strip().isdigit() else ""
            caldwell = bool(re.search(r"(^|,)C \d{3}(,|$)", r["Identifiers"])) or bool(re.fullmatch(r"C\d{3}", r["Name"]))
            common = NICKNAMES.get(r["Name"]) or r["Common names"].split(",")[0].strip()
            bright = mag is not None and mag <= FAINTEST.get(kind, -99)
            large = kind in ("Nebula", "Cluster and nebula", "Reflection nebula", "Supernova remnant") and (size or 0) >= 15
            if not (messier or caldwell or bright or large or (common and (size or 0) >= 3)):
                continue
            if not messier and size is None:
                continue
            m = re.fullmatch(r"(NGC|IC|B|C)(\d+)(.*)", r["Name"])
            name = {"C": "Caldwell"}.get(m[1], m[1]) + f" {int(m[2])}{m[3]}" if m else r["Name"]
            fame = 3 if messier else 2 if common else 1 if caldwell else 0
            out.append([messier or name, name if messier else "", common, kind, round(degrees(r["RA"]) * 15, 4), round(degrees(r["Dec"]), 4), size,
                        number(r["MinAx"]), mag, fame, number(r["PosAng"])])  # fmt: skip
    out.sort(key=lambda r: (-r[9], r[0]))
    target = Path(__file__).parents[1] / "src/jbvbs/planning/data/targets.json"
    target.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n", encoding="utf-8", newline="\n")
    print(len(out), "objects,", target.stat().st_size // 1024, "KB,", sum(r[9] == 3 for r in out), "Messier")


if __name__ == "__main__":
    main(*sys.argv[1:])
