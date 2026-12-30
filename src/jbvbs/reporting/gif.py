"""Write a few pictures as a moving GIF that repeats for ever."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .text import atomic


def write_gif(frames: Sequence[np.ndarray], path: Path, each_ms: int) -> Path:
    """``frames``: uint8 (h, w, 3), all of one size. A GIF holds 256 colours, chosen here for every picture on its own."""
    from PIL import Image

    # Dithering, or a faint nebula would come out in steps.
    pictures = [Image.fromarray(np.ascontiguousarray(f)).quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pictures = [Image.fromarray(np.ascontiguousarray(f)).quantize(palette=p, dither=Image.Dither.FLOYDSTEINBERG) for f, p in zip(frames, pictures, strict=True)]
    with atomic(path) as tmp:
        # A GIF counts time in hundredths of a second.
        pictures[0].save(tmp, format="GIF", save_all=True, append_images=pictures[1:], duration=max(2, round(each_ms / 10)) * 10, loop=0, disposal=1, optimize=False)
    return path
