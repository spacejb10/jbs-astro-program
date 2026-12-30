"""Write a few pictures as a moving GIF that repeats for ever."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .text import atomic


def write_gif(frames: Sequence[np.ndarray], path: Path, each_ms: int) -> Path:
    """``frames``: uint8 (h, w, 3), all of one size. A GIF holds 256 colours, chosen here for every picture on its own."""
    from PIL import Image

    def few_colours(frame: np.ndarray) -> Image.Image:
        if (frame == frame[..., :1]).all():
            # Every grey there is fits in. The list runs from white to black: with one from black to white Pillow leaves out
            # the colours of the pictures that follow.
            grey = Image.fromarray(np.ascontiguousarray(255 - frame[..., 0]))
            grey.putpalette(np.arange(255, -1, -1, dtype=np.uint8).repeat(3).tobytes())
            return grey
        image = Image.fromarray(np.ascontiguousarray(frame))
        palette = image.quantize(256, method=Image.Quantize.MEDIANCUT, kmeans=1)
        return image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)  # or a faint nebula would come out in steps

    pictures = [few_colours(f) for f in frames]
    with atomic(path) as tmp:
        # A GIF counts time in hundredths of a second.
        pictures[0].save(tmp, format="GIF", save_all=True, append_images=pictures[1:], duration=max(2, round(each_ms / 10)) * 10, loop=0, disposal=1, optimize=False)
    return path


def write_pictures(frames: Sequence[np.ndarray], paths: Sequence[Path]) -> None:
    """The same pictures as single PNG files, with all their colours."""
    from PIL import Image

    for frame, path in zip(frames, paths, strict=True):
        with atomic(path) as tmp:
            Image.fromarray(np.ascontiguousarray(frame)).save(tmp, format="PNG")
