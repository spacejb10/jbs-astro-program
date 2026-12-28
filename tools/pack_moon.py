"""Makes the Moon's data in src/jbvbs/lunar/data from the published files (addresses and licences: docs/CREDITS.md).

    python tools/pack_moon.py <folder with the downloads> [maps] [names] [stars]

The folder holds color8k.tif and ldem64.tif (CGI Moon Kit), moon.zip (IAU gazetteer), bsc5.dat.gz (Bright Star
Catalogue) and csn.txt (IAU star names).

Maps hold only what can ever be seen from the Earth: 100 degrees to each side of the middle, 22.76 points a degree. Heights are in
steps of 2 m from -10 km, stored as JPEG 2000 tiles, and a second time twice as fine; the loss is printed. How deep a crater is and how high a mountain
stands is measured here on the full height map (64 points a degree).
"""

from __future__ import annotations

import gzip
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
OUT = Path(__file__).parents[1] / "src/jbvbs/lunar/data"
WIDE = 8192  # points around the whole Moon
SIDE = round(100 / 360 * WIDE)  # to each side of the middle
TILE, RIM = 512, 4  # of the heights; see lunar/relief.py
KINDS = {
    "Crater": "crater", "Satellite": "satellite", "Rima": "rille", "Mons": "mountain", "Dorsum": "ridge", "Mare": "mare", "Lacus": "lake",
    "Catena": "chain", "Vallis": "valley", "Sinus": "bay", "Promontorium": "cape", "Rupes": "cliff", "Palus": "marsh", "Oceanus": "ocean",
    "Planitia": "plain", "Astronaut": "small", "Statio": "landing", "Albedo": "marking",
}  # fmt: skip


def heights(folder: Path) -> np.ndarray:
    """Metres above a ball of 1737.4 km; longitude -180 at the left edge."""
    return np.asarray(Image.open(folder / "ldem64.tif"))


def metres(a: np.ndarray) -> np.ndarray:
    return a.astype("f4") * 0.5 - 10000


def coarser(h: np.ndarray, k: int) -> np.ndarray:
    """The mean of the full map over each point of one with ``k`` times WIDE points around, a strip at a time."""
    n, wide, side = h.shape[1], WIDE * k, SIDE * k
    out = np.empty((wide // 2, 2 * side), "f4")
    # the edges of the points fall between those of the full map: whole and part points are added up exactly
    edge, left = np.arange(wide // 2 + 1) * n / wide, np.arange(wide // 2 - side, wide // 2 + side + 1) * n / wide
    whole = np.minimum(left.astype(int), n - 1)
    for i in range(wide // 2):
        a, b = edge[i], edge[i + 1]
        first, last = int(a), min(int(np.ceil(b)), h.shape[0])
        share = np.minimum(np.arange(first, last) + 1, b) - np.maximum(np.arange(first, last), a)
        line = (metres(h[first:last]) * share[:, None]).sum(0) / share.sum()
        total = np.concatenate([[0], np.cumsum(line, dtype="f8")])
        upto = total[whole] + (left - whole) * line[whole]
        out[i] = np.diff(upto) / (n / wide)
    return out


def tiled(h: np.ndarray, name: str, rate: float) -> None:
    """Heights in tiles: small ones open without holding the window up. Each has a rim of its neighbours, so that no seam shows."""
    out = np.rint((h + 10000) / 2).astype("u2")
    round_it = np.pad(out, RIM, mode="edge")
    off, worst = [], 0.0
    f = OUT / name
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
        for r in range(0, out.shape[0], TILE):
            for c in range(0, out.shape[1], TILE):
                tile = np.ascontiguousarray(round_it[r : r + TILE + 2 * RIM, c : c + TILE + 2 * RIM])
                b = io.BytesIO()
                Image.fromarray(tile).save(b, "JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[rate])
                z.writestr(zipfile.ZipInfo(f"{r // TILE}-{c // TILE}", (2026, 12, 28, 0, 0, 0)), b.getvalue())
                d = (np.asarray(Image.open(b)).astype(float) - tile)[RIM:-RIM, RIM:-RIM] * 2
                off.append((d * d).mean())
                worst = max(worst, float(np.abs(d).max()))
    print(f"{name} {out.shape}: off by {np.sqrt(np.mean(off)):.1f} m, worst {worst:.0f} m, {f.stat().st_size / 1e6:.2f} MB")


def maps(folder: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    im = np.asarray(Image.open(folder / "color8k.tif").convert("RGB"))
    im = im[:, WIDE // 2 - SIDE : WIDE // 2 + SIDE]
    Image.fromarray(im).save(OUT / "moon.jpg", quality=92, subsampling=1, optimize=True)
    h = heights(folder)
    tiled(coarser(h, 1), "heights.zip", 4.0)
    tiled(coarser(h, 2), "heights_fine.zip", 8.0)
    for f in sorted(OUT.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")


def table(folder: Path) -> list[dict[str, str]]:
    z = zipfile.ZipFile(folder / "moon.zip")
    b = z.read(next(n for n in z.namelist() if n.endswith(".dbf")))
    count, head, long = struct.unpack("<IHH", b[4:12])
    fields, o = [], 32
    while b[o] != 13:
        fields.append((b[o : o + 11].split(b"\0")[0].decode(), b[o + 16]))
        o += 32
    out = []
    for k in range(count):
        r, q, d = b[head + k * long + 1 : head + (k + 1) * long], 0, {}
        for name, w in fields:
            d[name] = r[q : q + w].decode("utf8").strip()
            q += w
        out.append(d)
    return out


def around(h: np.ndarray, lat: float, lon: float, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(metres, km east, km north) of the points within ``reach`` km, or None near a pole."""
    if abs(lat) > 84:
        return None
    per = h.shape[1] / 360
    dy = int(np.ceil(reach / 30.3234 * per))
    dx = int(np.ceil(dy / np.cos(np.radians(lat))))
    row, col = (90 - lat) * per - 0.5, ((lon + 180) % 360) * per - 0.5
    y = np.arange(round(row) - dy, round(row) + dy + 1)
    x = np.arange(round(col) - dx, round(col) + dx + 1)
    if y[0] < 0 or y[-1] >= h.shape[0]:
        return None
    lats = 90 - (y + 0.5) / per
    east, north = np.meshgrid((x - col) / per * 30.3234, (row - y) / per * 30.3234)
    return metres(h[np.ix_(y, x % h.shape[1])]), east * np.cos(np.radians(lats))[:, None], north


def crater_depth(h: np.ndarray, lat: float, lon: float, size: float) -> float | None:
    """From the middle height of the rim down to the floor. None where the rim is too broken to say."""
    got = around(h, lat, lon, size * 0.75)
    if got is None:
        return None
    a, x, y = got
    far, turn = np.hypot(x, y) / (size / 2), np.arctan2(y, x)
    rim = []
    for k in range(36):  # the highest point in each direction, near where the rim should be
        on = (far > 0.8) & (far < 1.25) & (np.abs((turn - np.radians(k * 10 - 175) + np.pi) % (2 * np.pi) - np.pi) < np.radians(5))
        if not on.any():
            return None
        rim.append(float(a[on].max()))
    floor = float(np.percentile(a[far < 0.6], 10))
    depth = float(np.median(rim)) - floor
    # a rim that is nowhere to be seen for a third of the way round, or a hollow hardly deeper than the ground is rough: not said
    whole = np.mean(np.array(rim) - floor > 0.5 * depth)
    return depth if depth > 150 and whole > 0.7 else None


def mountain_height(h: np.ndarray, lat: float, lon: float, size: float) -> float | None:
    """The highest point within the named area over the low ground around it (10th percentile within one and a half times its size)."""
    got = around(h, lat, lon, max(size, 12) * 1.5)
    if got is None:
        return None
    a, x, y = got
    far = np.hypot(x, y)
    top = float(a[far < size / 2 + 1].max())
    low = float(np.percentile(a[far < max(size, 12) * 1.5], 10))
    return top - low if top - low > 100 else None


def names(folder: Path) -> None:
    h = heights(folder)
    out = []
    for d in table(folder):
        kind = next(v for k, v in KINDS.items() if d["type"].startswith(k))
        lat, lon, size = float(d["center_lat"]), (float(d["center_lon"]) + 180) % 360 - 180, float(d["diameter"])
        tall = None
        if abs(lon) < 100 and d["approval"] == "Adopted by IAU":
            if kind in ("crater", "satellite") and 8 <= size <= 320:
                tall = crater_depth(h, lat, lon, size)
            elif kind == "mountain" and size <= 80:  # a range has no single height
                tall = mountain_height(h, lat, lon, size)
        out.append([d["name"], d["clean_name"], kind, round(lat, 3), round(lon, 3), round(size, 2 if size < 10 else 1),
                    None if tall is None else int(round(tall, -2 if tall > 1000 else -1)), "" if kind == "satellite" else d["origin"]])  # fmt: skip
    out.sort(key=lambda r: -r[5])
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()
    (OUT / "names.json.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    print(len(out), "names,", sum(r[6] is not None for r in out), "with a height or depth,", (OUT / "names.json.gz").stat().st_size, "bytes")
    known = {r[1]: r for r in out}
    for n in ("Tycho", "Copernicus", "Theophilus", "Plato", "Eratosthenes", "Clavius", "Aristarchus", "Moretus", "Newton", "Ptolemaeus",
              "Mons Pico", "Mons Piton", "Mons Hadley", "Mons Huygens", "Mons Rümker", "Mons La Hire"):  # fmt: skip
        print(n, known.get(n, known.get(n.replace("ü", "u"), ["?"] * 8))[5:7])


GREEK = {"Alp": "Alpha", "Bet": "Beta", "Gam": "Gamma", "Del": "Delta", "Eps": "Epsilon", "Zet": "Zeta", "Eta": "Eta", "The": "Theta", "Iot": "Iota",
         "Kap": "Kappa", "Lam": "Lambda", "Mu": "Mu", "Nu": "Nu", "Xi": "Xi", "Omi": "Omicron", "Pi": "Pi", "Rho": "Rho", "Sig": "Sigma", "Tau": "Tau",
         "Ups": "Upsilon", "Phi": "Phi", "Chi": "Chi", "Psi": "Psi", "Ome": "Omega"}  # fmt: skip
OF = {"Ari": "Arietis", "Tau": "Tauri", "Gem": "Geminorum", "Cnc": "Cancri", "Leo": "Leonis", "Vir": "Virginis", "Lib": "Librae", "Sco": "Scorpii",
      "Sgr": "Sagittarii", "Cap": "Capricorni", "Aqr": "Aquarii", "Psc": "Piscium", "Oph": "Ophiuchi", "Aur": "Aurigae", "Cet": "Ceti", "Ori": "Orionis",
      "Sex": "Sextantis", "Crv": "Corvi", "Tri": "Trianguli"}  # fmt: skip


def stars(folder: Path) -> None:
    """Everything down to magnitude 4.5 that the Moon can ever pass over. Positions in the Bright Star Catalogue are good to about one arcsecond."""
    proper = {}
    for line in (folder / "csn.txt").read_text("utf8").splitlines():
        if line and line[0] not in "#$":
            cells = line[82:].split()
            if len(cells) > 3 and cells[3].isdigit():
                proper[int(cells[3])] = line[18:36].strip()  # by HD number
    out = []
    tilt = np.radians(23.4393)
    for line in gzip.decompress((folder / "bsc5.dat.gz").read_bytes()).decode("latin1").splitlines():
        if not line[102:107].strip() or not line[75:83].strip() or float(line[102:107]) > 4.5:
            continue
        ra = 15 * (int(line[75:77]) + int(line[77:79]) / 60 + float(line[79:83]) / 3600)
        de = (-1 if line[83] == "-" else 1) * (int(line[84:86]) + int(line[86:88]) / 60 + int(line[88:90]) / 3600)
        a, d = np.radians(ra), np.radians(de)
        if abs(np.degrees(np.arcsin(np.sin(d) * np.cos(tilt) - np.cos(d) * np.sin(tilt) * np.sin(a)))) > 6.8:
            continue
        flam, greek, num, of = line[4:7].strip(), line[7:10].strip(), line[10:11].strip(), line[11:14].strip()
        bayer = f"{GREEK[greek]}{num and '-' + num} {OF[of]}" if greek in GREEK and of in OF else f"{flam} {OF[of]}" if flam and of in OF else ""
        name = proper.get(int(line[25:31].strip() or 0)) or bayer or f"HR {int(line[:4])}"
        move = [round(1000 * float(line[k : k + 6].strip() or 0), 1) for k in (148, 154)]
        out.append([name, bayer, float(line[102:107]), round(ra, 6), round(de, 6), *move])
    out.sort(key=lambda s: s[2])
    kept: list[list] = []
    for s in out:  # of a close pair only the brighter one
        if all(abs(s[3] - k[3]) > 0.006 or abs(s[4] - k[4]) > 0.005 for k in kept):
            kept.append(s)
        else:
            print("close companion left out:", s)
    (OUT / "stars.json").write_text(json.dumps(kept, ensure_ascii=False, separators=(",", ":")), "utf8")
    print(len(kept), "stars;", [s[0] for s in kept])


if __name__ == "__main__":
    folder, wanted = Path(sys.argv[1]), sys.argv[2:] or ["maps", "names", "stars"]
    for w in wanted:
        {"maps": maps, "names": names, "stars": stars}[w](folder)
