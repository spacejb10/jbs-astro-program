"""Pack the published theories of planet and moon motion into src/jbvbs/planetary/data/theory.npz.

Only needed to make that file again. Give the folder that holds the original files of IMCCE, Paris Observatory
(https://ftp.imcce.fr/pub/ephem/): planets/vsop87/VSOP87A.* , satel/galilean/L1/L1.2/GalileanL1.2.dat, satel/tass17/tass17.f
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PLANETS = {"mercury": "mer", "venus": "ven", "earth": "ear", "mars": "mar", "jupiter": "jup", "saturn": "sat", "uranus": "ura", "neptune": "nep"}
LEAST = {"jupiter": 5e-7, "saturn": 1e-6, "uranus": 2e-6, "neptune": 3e-6}  # au: smaller terms move a planet by less than 0.1"
SPAN = 0.1  # thousands of years around 2000 for which those limits hold


def num(text: str) -> float:
    return float(text.replace("D", "e").replace("d", "e"))


def vsop(path: Path, least: float) -> np.ndarray:
    rows, power = [], 0
    for line in path.read_text().splitlines():
        if "VSOP87" in line:
            power = int(line.split("*T**")[1][0])
            continue
        a, b, c = (float(x) for x in line.split()[-3:])
        axis = int(line[3])  # code: version, body, variable, power
        if a * SPAN**power > least:
            rows.append((axis - 1, power, a, b, c))
    return np.array(rows)


def galilean(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text().splitlines()
    at = next(i for i, x in enumerate(lines) if "masses" in x)
    out = {"jup_mu": np.array([num(x) for x in lines[at + 1].split()])}
    at = next(i for i, x in enumerate(lines) if "rotations" in x)
    out["jup_angles"] = np.array([num(x) for x in lines[at + 1].split()[:2]])
    terms, rates, moon, var, i = [], {}, 0, 0, at + 2
    while "Tch" not in lines[i]:
        x = lines[i]
        if x.strip().startswith("sat"):
            moon, var = int(x.split()[1]) - 1, var % 4 + 1 if terms else 1
            n = int(lines[i + 1].split()[0])
            i += 2
            if var == 2:
                rates[moon] = [num(v) for v in lines[i][3:54].split()]
                i += 1
            for x in lines[i : i + n]:
                terms.append((moon, var - 1, *(num(v) for v in x.split()[1:4])))
            i += n
        else:
            i += 1
    out["jup_terms"], out["jup_rates"] = np.array(terms), np.array([rates[k] for k in range(4)])
    out["jup_span"] = np.array([num(v) for v in lines[i].split()[:2]])
    slow = [[num(v) for v in x.split()[1:6]] for x in lines[i + 1 :] if len(x.split()) == 6 and x.split()[0].isdigit()]
    out["jup_slow"] = np.array(slow).reshape(4, 9, 5)
    return out


def tass(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text().splitlines()
    end = max(i for i, x in enumerate(lines) if x.strip().upper() == "END")
    lines = [x for x in lines[end + 1 :]]
    values = lambda x: [num(v) for v in x.replace(",", " ").split()]  # noqa: E731
    first = next(i for i, x in enumerate(lines) if x.strip() and x.strip()[0].isdigit() or x.strip().startswith("."))
    body = [x for x in lines[first:] if x.strip()]
    flat: list[float] = []
    i = 0
    while len(flat) < 4 + 18:
        flat += values(body[i])
        i += 1
    out = {"sat_const": np.array(flat[:4]), "sat_mass": np.array(flat[4:13]), "sat_motion": np.array(flat[13:22])}
    rates, terms = np.zeros((8, 2)), []
    while True:
        moon, eq = (int(v) for v in values(body[i])[:2])
        i += 1
        if moon == 7:  # Hyperion has a theory of its own and is left out
            break
        if eq == 2:
            rates[moon - 1] = values(body[i])[1:3]
            i += 1
        start, marked = len(terms), False
        while True:
            v = values(body[i])
            i += 1
            if v[0] == 9999:
                break
            if v[0] == 9998:
                marked = True
                terms[start:] = [(*t[:-1], float(eq == 2)) for t in terms[start:]]
                continue
            terms.append((moon - 1, eq - 1, *v[1:4], *v[4:12], 0.0))
        if eq == 2 and not marked:
            terms[start:] = [(*t[:-1], 1.0) for t in terms[start:]]
        if moon == 8 and eq == 4:
            break
    return out | {"sat_rates": rates, "sat_terms": np.array(terms)}


if __name__ == "__main__":
    src = Path(sys.argv[1])
    data = {f"vsop_{p}": vsop(src / f"vsop.{x}", LEAST.get(p, 1e-7)) for p, x in PLANETS.items()}
    data |= galilean(src / "GalileanL1.2.dat") | tass(src / "tass17.f")
    target = Path(__file__).parents[1] / "src/jbvbs/planetary/data/theory.npz"
    np.savez_compressed(target, **data)
    print(target.stat().st_size, {k: v.shape for k, v in data.items()})
