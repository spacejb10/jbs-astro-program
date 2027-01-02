"""Turn raw pixels into an 8-bit picture for the viewer. Display only: nothing here is measured."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

STRETCHES = ("auto", "asinh", "linear")
_TARGET_SKY = 0.22  # brightness given to the sky by the automatic stretch


@dataclass(frozen=True, slots=True)
class Levels:
    """Everything the stretch works out from one picture, one value per colour channel.

    Kept from a reference exposure and used on others, it shows them all alike: a brighter sky then looks brighter.
    ``sky`` matters as much as black and white, because the midtones are balanced on it.
    """

    black: tuple[float, ...]
    white: tuple[float, ...]
    sky: tuple[float, ...]


@dataclass(slots=True)
class DisplayImage:
    """An 8-bit picture plus the exact mapping back to the original file.

    raw = display * scale + offset, for 0-based pixel centres on both axes.
    """

    data: np.ndarray  # uint8, (h, w) grey or (h, w, 3) RGB, row 0 = first stored row
    scale: float  # raw pixels per display pixel
    offset: float
    raw_shape: tuple[int, int]  # (h, w)
    black: tuple[float, ...]  # stored ADU shown as black, one per colour channel
    white: tuple[float, ...]  # stored ADU shown as white
    stretch: str
    linear: (
        np.ndarray
    )  # float32 block-averaged ADU, kept so the stretch can change without re-reading the file

    def to_raw(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale + self.offset, y * self.scale + self.offset

    def from_raw(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.offset) / self.scale, (y - self.offset) / self.scale

    def restretch(
        self,
        stretch: str = "auto",
        black: float | None = None,
        white: float | None = None,
        softness: float = 0.1,
    ) -> DisplayImage:
        """The same picture with other controls. See ``stretch_to_u8`` for their meaning."""
        data, blacks, whites = _render(self.linear, stretch, black, white, softness)
        return replace(self, data=data, black=blacks, white=whites, stretch=stretch)


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean of k x k blocks as float32; an incomplete block at the edge is dropped. NaN stays NaN."""
    h, w = a.shape[0] // k, a.shape[1] // k
    if k == 1:
        return a.astype(np.float32)
    return a[: h * k, : w * k].reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32)


def downsample(raw: np.ndarray, bayer: str | None, max_side: int) -> tuple[np.ndarray, int]:
    """(float32 image no larger than max_side, block size in raw pixels)."""
    h, w = raw.shape[-2:]
    k = max(1, -(-max(h, w) // max(1, max_side)))
    if raw.ndim == 3:
        k = min(k, h, w)
        return np.stack([_block_mean(c, k) for c in raw], axis=-1), k
    if not bayer:
        k = min(k, h, w)
        return _block_mean(raw, k), k
    k = min(max(2, k + k % 2), min(h, w) // 2 * 2)  # whole 2x2 colour cells
    h2, w2 = h // 2 * 2, w // 2 * 2
    layers = []
    for colour in "RGB":
        cells = [raw[i // 2 : h2 : 2, i % 2 : w2 : 2] for i, c in enumerate(bayer) if c == colour]
        layers.append(sum(_block_mean(c, k // 2) for c in cells) / np.float32(len(cells)))
    return np.stack(layers, axis=-1), k


def fill_colours(mosaic: np.ndarray, bayer: str, y0: int = 0, x0: int = 0) -> np.ndarray:
    """(h, w, 3) float32 ADU from a piece of a Bayer mosaic whose first pixel is row y0, column x0 of the file.

    Each pixel keeps its stored value in its own colour. The two it did not measure are the mean of the nearest pixels
    that did. For looking at only: two thirds of the result is interpolated.
    """
    h, w = mosaic.shape
    stored = mosaic.astype(np.float32)
    out = np.zeros((h, w, 3), np.float32)

    def spread(a: np.ndarray) -> np.ndarray:
        """Sum over the 3 x 3 neighbourhood with weights 1 2 1 in both directions."""
        a = np.pad(a, 1)
        a = a[:-2] + 2 * a[1:-1] + a[2:]
        return a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]

    for c, colour in enumerate("RGB"):
        own = np.zeros((h, w), np.float32)
        for i, k in enumerate(bayer):
            if k == colour:
                own[(i // 2 - y0) % 2 :: 2, (i % 2 - x0) % 2 :: 2] = 1
        weight = spread(own)
        np.divide(spread(np.where(own > 0, stored, 0)), weight, out=out[..., c], where=weight > 0)
        out[..., c][own > 0] = stored[own > 0]
    return out


def _auto_levels(channel: np.ndarray) -> tuple[float, float, float]:
    """(black, white, sky) from robust statistics of one channel."""
    values = channel[np.isfinite(channel)]
    if values.size == 0:
        return 0.0, 1.0, 0.0
    values = values[:: max(1, values.size // 200_000)]
    sky = float(np.median(values))
    noise = 1.4826 * float(np.median(np.abs(values - sky)))
    black = max(float(values.min()), sky - 2.8 * noise)
    white = float(np.percentile(values, 99.8))
    if white <= black:
        white = black + 1.0
    return black, white, sky


def _spread_above(channel: np.ndarray, sky: float) -> float:
    """How far the brighter half of the values typically lies above the sky: noise, where a cut has left none below."""
    values = channel[np.isfinite(channel)]
    values = values[:: max(1, values.size // 200_000)]
    above = values[values > sky]
    return 1.4826 * float(np.median(above - sky)) if above.size else 0.0


def _brightened_together(planes: np.ndarray, found: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Levels for a colour picture in which the sky of a colour was cut to black, as some programs do when stacking.

    Such a colour has its sky at its black level, and the automatic stretch would brighten it far more than the others:
    a pink galaxy on a green sky. So all colours then start at their own sky and share one range and one balance.
    """
    spread = [_spread_above(planes[..., c], sky) for c, (_, _, sky) in enumerate(found)]
    if all(sky - lo >= 0.5 * s for (lo, _, sky), s in zip(found, spread, strict=True)):
        return found
    span = max(hi - sky for _, hi, sky in found)
    lift = max(sky - lo for lo, _, sky in found) or min(max(spread), 0.2 * span)
    return [(sky, sky + span, sky + lift) for _, _, sky in found]


def _planes(linear: np.ndarray) -> np.ndarray:
    return linear[..., None] if linear.ndim == 2 else linear


def levels_of(linear: np.ndarray, black: float | None = None, white: float | None = None) -> Levels:
    """The automatic levels of a block-averaged picture. ``black`` and ``white`` replace the automatic ones."""
    found = []
    planes = _planes(linear)
    for c in range(planes.shape[-1]):
        # Channels are stretched separately where nothing was cut off, which also neutralises the colour of the sky background.
        lo, hi, sky = _auto_levels(planes[..., c])
        lo = lo if black is None else float(black)
        hi = hi if white is None else float(white)
        found.append((lo, hi if hi > lo else lo + 1.0, sky))
    if len(found) == 3 and black is None and white is None:
        found = _brightened_together(planes, found)
    blacks, whites, skies = zip(*found, strict=True)
    return Levels(blacks, whites, skies)


def shade(values: np.ndarray, levels: Levels, c: int, stretch: str = "auto", softness: float = 0.1) -> np.ndarray:
    """uint8 brightness of ADU values of colour channel ``c``. Nothing is worked out from the values themselves."""
    if stretch not in STRETCHES:
        raise ValueError(f"Unknown stretch {stretch!r}")
    lo, hi, sky = levels.black[c], levels.white[c], levels.sky[c]
    v = np.clip((values - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    v = np.nan_to_num(v, nan=0.0, copy=False)
    if stretch == "asinh":
        s = np.float32(max(1e-4, softness))
        v = np.arcsinh(v / s) / np.arcsinh(1 / s)
    elif stretch == "auto":
        # Midtones transfer function: the balance m is chosen so the sky lands on _TARGET_SKY.
        level = min(max((sky - lo) / (hi - lo), 1e-4), 0.9999)
        m = level * (1 - _TARGET_SKY) / (level * (1 - 2 * _TARGET_SKY) + _TARGET_SKY)
        v = (1 - m) * v / ((1 - 2 * m) * v + m)
    return np.rint(v * 255).astype(np.uint8)


def render(linear: np.ndarray, levels: Levels, stretch: str = "auto", softness: float = 0.1) -> np.ndarray:
    """The uint8 picture of a block-averaged one with these levels, its own or those of another exposure."""
    planes = _planes(linear)
    if planes.shape[-1] != len(levels.black):
        raise ValueError("the levels belong to a picture with other colour channels")
    out = np.empty(planes.shape, dtype=np.uint8)
    for c in range(planes.shape[-1]):
        out[..., c] = shade(planes[..., c], levels, c, stretch, softness)
    return out[..., 0].copy() if linear.ndim == 2 else out


def _render(
    linear: np.ndarray, stretch: str, black: float | None, white: float | None, softness: float
) -> tuple[np.ndarray, tuple[float, ...], tuple[float, ...]]:
    levels = levels_of(linear, black, white)
    return render(linear, levels, stretch, softness), levels.black, levels.white


def stretch_to_u8(
    raw: np.ndarray,
    bayer: str | None,
    max_side: int,
    stretch: str = "auto",
    black: float | None = None,
    white: float | None = None,
    softness: float = 0.1,
    levels: Levels | None = None,
) -> DisplayImage:
    """Shrink and stretch raw pixels ((h, w) or (3, h, w)) for the screen.

    ``stretch``: "auto" brightens faint detail, "asinh" compresses highlights (smaller ``softness`` = stronger),
    "linear" is proportional. ``black`` and ``white`` are stored ADU; leave them None for automatic levels.
    Bayer mosaics become colour by using each 2x2 cell as one pixel, which shifts colours by up to half a raw pixel.
    ``levels`` are those of another exposure, to show both alike; ``black`` and ``white`` are then not used.
    """
    linear, k = downsample(raw, bayer if raw.ndim == 2 else None, max_side)
    levels = levels or levels_of(linear, black, white)
    data, blacks, whites = render(linear, levels, stretch, softness), levels.black, levels.white
    return DisplayImage(
        data, float(k), (k - 1) / 2, (raw.shape[-2], raw.shape[-1]), blacks, whites, stretch, linear
    )
