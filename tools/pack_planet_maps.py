"""Makes the maps in src/jbvbs/planetary/data/maps from the published ones (see docs/CREDITS.md for each address and licence).

    python tools/pack_planet_maps.py <folder with the downloads> [names ...]

Every map comes out the same way: longitude 0 at the left edge and growing to the east, north at the top, even steps of
longitude and of latitude measured at the centre of the planet. Nothing is painted in: where a source has no data, near a pole,
the average colour of the last good rows goes on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label

Image.MAX_IMAGE_PIXELS = None
OUT = Path(__file__).parents[1] / "src/jbvbs/planetary/data/maps"


def encode(linear: np.ndarray) -> np.ndarray:
    """Reflected light to screen values (the sRGB curve)."""
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055) * 255


def decode(screen: np.ndarray) -> np.ndarray:
    x = np.asarray(screen, float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def store(name: str, screen: np.ndarray, quality: int = 88) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.jpg"
    Image.fromarray(np.clip(np.rint(screen), 0, 255).astype("u1")).save(f, quality=quality, subsampling=0, optimize=True)
    print(f"{name}: {screen.shape[1]} x {screen.shape[0]}, {f.stat().st_size / 1e6:.2f} MB")


def centric_rows(rows: int, flat: float) -> np.ndarray:
    """For each output row (latitude at the centre, north first) the row of a map in latitude by the plumb line, south first."""
    lat = np.radians(90 - (np.arange(rows) + 0.5) * 180 / rows)
    return (np.degrees(np.arctan(np.tan(lat) / flat**2)) + 90) * rows / 180 - 0.5


def by_rows(a: np.ndarray, at: np.ndarray) -> np.ndarray:
    lo = np.clip(np.floor(at).astype(int), 0, len(a) - 2)
    k = np.clip(at - lo, 0, 1).reshape(-1, *[1] * (a.ndim - 1))
    return a[lo] * (1 - k) + a[lo + 1] * k


def cap_poles(a: np.ndarray, north: float, south: float, fade: float = 4.0) -> np.ndarray:
    """Beyond these latitudes only the average colour of the rows just before."""
    n = len(a)
    lat = 90 - (np.arange(n) + 0.5) * 180 / n
    for edge, side in ((north, 1), (south, -1)):
        near = (lat * side < edge * side) & (lat * side > (edge * side) - fade)
        mean = np.nanmedian(a[near], axis=(0, 1))
        k = np.clip((lat * side - (edge * side - fade)) / fade, 0, 1)[:, None, None]
        k = k * k * (3 - 2 * k)
        a = np.where(k > 0, np.nan_to_num(a) * (1 - k) + mean * k, a)
    return a


def hubble(folder: Path, prefix: str, scale: tuple[float, float, float]) -> np.ndarray:
    """Red, green and blue as shares of the sunlight sent back, turned to have the south first (the files have the north first)."""
    return np.stack([fits.getdata(folder / f"{prefix}_{f}.fits").astype(float) * s for f, s in zip(("f631n", "f502n", "f467m"), scale, strict=True)], axis=-1)[::-1]


def balanced(a: np.ndarray, colour: tuple[float, float, float], contrast: float, tint: float) -> np.ndarray:
    """With this average colour (its share of red, green and blue light sent back), more contrast, and stronger or weaker tints."""
    x = np.log(a / np.nanmedian(a.reshape(-1, 3), axis=0))
    x[..., 1] = 0.3 * x[..., 1] + 0.35 * (x[..., 0] + x[..., 2])  # the green filter sees more methane than an eye does
    grey = x.mean(-1, keepdims=True)
    return np.array(colour) * np.exp(contrast * grey + tint * (x - grey))


def jupiter(folder: Path) -> None:
    a = hubble(folder, "j", (0.00383, 0.00386, 0.00376))
    a[(a <= 0.02).any(-1)] = np.nan
    a = by_rows(a, centric_rows(len(a), 66854 / 71492))
    # the left edge is 0 degrees west, falling to the right: that is east longitude growing from 0
    a = cap_poles(a, 80, -78)
    store("jupiter", encode(balanced(a, (0.56, 0.475, 0.37), 1.7, 1.7)), 92)
    # the middle of the Red Spot: where the map is reddest between 15 and 30 degrees south
    n = len(a)
    top, low = int((90 + 14) * n / 180), int((90 + 29) * n / 180)
    red = gaussian_filter(np.log(a[top:low, :, 0] / a[top:low, :, 2]), 6, mode=("nearest", "wrap"))
    blobs, _ = label(red > red.max() * 0.62)
    mine = blobs == blobs[np.unravel_index(red.argmax(), red.shape)]
    y, x = np.nonzero(mine)
    print(f"Red Spot: {(x.min() + x.max() + 1) / 2 * 360 / a.shape[1]:.1f} east, {90 - (top + (y.min() + y.max() + 1) / 2) * 180 / n:.1f} north,"
          f" {np.ptp(x) * 360 / a.shape[1]:.1f} x {np.ptp(y) * 180 / n:.1f} degrees")  # fmt: skip


def saturn(folder: Path) -> None:
    """Two years together, because the rings and their shadow hide another strip each year. Averaged along each latitude."""
    years = []
    for prefix, scale in (("s26", (0.00378, 0.00278, 0.00496)), ("s25", (0.00362, 0.00285, 0.00507))):
        a = hubble(folder, prefix, scale)
        a[(a <= 0.03).any(-1)] = np.nan
        seen = np.isfinite(a).all(-1).mean(1) > 0.98
        # not the ragged rows beside a gap
        seen = gaussian_filter1d(seen.astype(float), 5) > 0.995
        with np.errstate(all="ignore"):
            years.append(np.where(seen[:, None], np.nanmedian(np.where(seen[:, None, None], a, 0), axis=1), np.nan))
    both = np.isfinite(years[0]) & np.isfinite(years[1])
    years[1] *= np.nanmedian(np.where(both, years[0] / years[1], np.nan), axis=0)
    p = np.nanmean(years, axis=0)
    good = np.isfinite(p).all(1)
    rows = np.arange(len(p))
    print("rows without data", [(int(x[0]) / 5 - 90, int(x[-1]) / 5 - 90) for x in np.split(rows[~good], np.flatnonzero(np.diff(rows[~good]) > 1) + 1)])
    p = np.stack([np.interp(rows, rows[good], p[good, c]) for c in range(3)], axis=1)
    p = gaussian_filter1d(p, 1.5, axis=0)
    p = by_rows(p, centric_rows(len(p), 54364 / 60268))
    store("saturn", np.repeat(encode(balanced(p, (0.62, 0.50, 0.31), 1.1, 0.7))[:, None], 16, axis=1), 95)


def rings(folder: Path) -> None:
    """Colour and thickness of Saturn's rings from 74,500 to 137,000 km. Colours from a Cassini picture, thickness from published averages."""
    a = np.asarray(Image.open(folder.parent / "rings" / "PIA11142.jpg").convert("RGB"), float)[726:735].mean(0)
    # edges known to a few km, and the columns where they lie in the picture
    column, km = np.array([(1690, 77960), (3309, 87360), (3755, 90200), (8102, 117507), (10558, 133410), (10607, 133740), (11065, 136775)], float).T
    fit = np.polyfit(column, km, 2)
    print("rings: edges off by", np.round(np.polyval(fit, column) - km), "km")
    line = np.arange(74500, 137000, 25) + 12.5
    colour = np.stack([np.interp(line, np.polyval(fit, np.arange(len(a))), a[:, c]) for c in range(3)], axis=-1)
    inside = (line > 74658) & (line < 136775)
    light = decode(colour).mean(-1)
    # thick parts: rounded averages of the optical depth measured when stars passed behind the rings
    depth = np.interp(line, [91975, 95000, 99500, 104500, 110000, 117507, 122170, 124500, 133400, 136775], [0.9, 1.1, 1.8, 3.0, 3.0, 1.8, 0.8, 0.5, 0.55, 0.55])
    thin = (line < 91975) | ((line > 117507) & (line < 122050))  # there light sent back and thickness go together
    for part, mean in ((thin & (line < 91975) & inside, 0.12), (thin & (line > 117507), 0.12)):
        depth[part] = light[part] / light[part].mean() * mean
    depth[((line > 133410) & (line < 133740)) | ~inside] = 0
    colour[~inside] = 0
    out = np.c_[colour, np.minimum(depth * 80, 255)].round().astype("u1")
    Image.fromarray(out[None], "RGBA").save(OUT / "saturn_rings.png", optimize=True)


def turned(a: np.ndarray) -> np.ndarray:
    """From a map with longitude 0 in the middle."""
    return np.roll(a, a.shape[1] // 2, axis=1)


def resized(f: Path, size: tuple[int, int], mode: str = "RGB") -> np.ndarray:
    im = Image.open(f)
    im.draft(mode, (size[0] * 2, size[1] * 2))
    return np.asarray(im.convert(mode).resize(size, Image.Resampling.LANCZOS), float)


def mars(folder: Path) -> None:
    a = decode(turned(resized(folder / "mars.jpg", (3072, 1536))))
    # The mosaic was stretched towards blue. Ground goes back to the colour Mars has in natural pictures, frost stays white.
    light = np.clip((a.min(-1, keepdims=True) - 0.28) / 0.3, 0, 1)
    a = a * ((1 - light) * np.array([1.95, 1.33, 0.86]) + light * np.array([1.25, 1.18, 1.1]))
    # and dark ground has no blue of its own
    a[..., 1:] = np.minimum(a[..., 1:], a[..., :1] * (light * 0.35 + np.array([0.62, 0.40])) + light * a[..., 1:])
    store("mars", encode(a))


def moon(folder: Path) -> None:
    store("moon", encode(decode(turned(resized(folder / "moon4k.tif", (3072, 1536)))) * 0.95))


def mercury(folder: Path) -> None:
    a = decode(turned(resized(folder / "merc6k.jpg", (3072, 1536), "L")))
    store("mercury", encode(cap_poles(a[..., None] * np.array([1.06, 0.99, 0.91]), 86, -86) ** 0.8 * 1.9))


def venus(folder: Path) -> None:
    """Four pictures a day apart. The clouds go around in about four days, so together they show the whole ball."""
    import h5py  # only needed here

    turn = -90.0  # degrees of longitude a day
    total = weight = 0.0
    first = None
    for f in sorted((folder / "v").glob("*.nc"))[:4]:
        h = h5py.File(f)

        def grid(key: str, h: h5py.File = h) -> np.ndarray:
            v = h[key]
            return v[0, ::2, ::2] * float(np.ravel(v.attrs.get("scale_factor", 1))[0]) + float(np.ravel(v.attrs.get("add_offset", 0))[0])

        r, sun, eye = grid("radiance").astype(float), np.cos(np.radians(grid("inangle"))), np.cos(np.radians(grid("emangle")))
        day = float(h["time"][0]) / 24
        first = first if first is not None else day
        ok = (r > 0) & (sun > 0.17) & (eye > 0.17) & (grid("emangle") > 0) & (grid("inangle") > 0)
        # a smooth fit to the lighting over the disc is taken out; what is left are the clouds
        x = np.stack([np.ones_like(sun), eye, sun, sun * eye, eye**2, sun**2], axis=-1)
        y = np.log(np.where(ok, r, 1))
        y -= x @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
        w = np.where(ok, np.clip(np.minimum(sun, eye) - 0.17, 0, 1) ** 1.5, 0)
        by = -round(turn * (day - first) * r.shape[1] / 360)
        total, weight = total + np.roll(np.where(ok, y, 0) * w, by, 1), weight + np.roll(w, by, 1)
    known = weight > 0.004
    clouds = np.where(known, total / np.maximum(weight, 1e-6), 0)
    print(f"seen: {known[len(known) // 2 - 240 : len(known) // 2 + 240].mean():.0%} between 60 south and 60 north")
    soft = gaussian_filter(known.astype(float), 14, mode=("nearest", "wrap"))
    filled = gaussian_filter(clouds, 14, mode=("nearest", "wrap")) / np.maximum(soft, 0.02)
    mix = np.clip(gaussian_filter(known.astype(float), 8, mode=("nearest", "wrap")) * 2 - 1, 0, 1)
    lat = np.abs(np.linspace(-90, 90, len(clouds)))[:, None]
    clouds = (clouds * mix + filled * (1 - mix) * np.clip(soft * 2, 0, 1))[::-1] * np.clip((68 - lat) / 25, 0, 1)  # near the poles too slanted
    # pale yellow as to the eye; the patterns are strong only in ultraviolet, so they are toned down, most of all in red
    base = np.array([0.80, 0.72, 0.52])
    store("venus", encode(base * np.exp(clouds[..., None] * np.array([0.55, 0.85, 1.3]))), 90)


ALL = {"jupiter": jupiter, "saturn": saturn, "rings": rings, "mars": mars, "moon": moon, "mercury": mercury, "venus": venus}

if __name__ == "__main__":
    for which in sys.argv[2:] or ALL:
        ALL[which](Path(sys.argv[1]))
