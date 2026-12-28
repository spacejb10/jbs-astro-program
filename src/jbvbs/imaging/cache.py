"""Disk cache for regenerable products. Never touches anything outside its own folder."""

from __future__ import annotations

import logging
import os
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("jbvbs.imaging")

_TMP = ".partial"
_DAMAGED = (OSError, ValueError, KeyError, EOFError, TypeError, IndexError, zipfile.BadZipFile, zlib.error)
_TARGET = 0.9  # evict down to 90 % so that eviction is not needed again for every file


class DiskCache:
    """npz files under one root, held below a size limit by removing the least recently used first."""

    def __init__(self, root: Path, limit_gb: float):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit = max(0.0, limit_gb) * 1024**3
        self._total: int | None = None  # measured on first use, then tracked

    def path(self, kind: str, name: str) -> Path:
        target = (self.root / kind / name).resolve()
        if not target.is_relative_to(self.root) or target == self.root:
            raise ValueError("cache names may not leave the cache folder")
        return target

    def _files(self) -> list[tuple[float, int, Path]]:
        """(last use, size, path) of every real file inside the root. Links are ignored."""
        out = []
        for folder, subfolders, names in os.walk(self.root, followlinks=False):
            subfolders[:] = [d for d in subfolders if not os.path.islink(os.path.join(folder, d))]
            for name in names:
                p = Path(folder, name)
                try:
                    if p.is_symlink() or not p.resolve().is_relative_to(self.root):
                        continue
                    st = p.stat()
                except OSError:
                    continue
                out.append((st.st_mtime, st.st_size, p))
        return out

    def evict(self, keep: Path | None = None) -> None:
        """Remove the oldest files until the total is within the limit. ``keep`` was only just written."""
        files = self._files()
        total = sum(size for _, size, _ in files)
        if total > self.limit:
            for _, size, p in sorted(files):
                if total <= self.limit * _TARGET:
                    break
                if p == keep:
                    continue
                try:
                    p.unlink()
                    total -= size
                except OSError:  # open in another process: leave it for next time
                    continue
        self._total = total

    def write(self, target: Path, save: Callable[[Path], Any]) -> bool:
        """Let ``save`` write a temporary file, then move it into place in one step.

        A full disk or a locked file only costs the cached copy, so it is logged and False is returned.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}{_TMP}")
        try:
            before = target.stat().st_size if target.exists() else 0
            save(tmp)
            size = tmp.stat().st_size
            os.replace(tmp, target)
        except OSError as exc:
            log.warning("could not cache %s: %s", target.name, exc)
            tmp.unlink(missing_ok=True)
            return False
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self.added(size - before, target)
        return True

    def added(self, size: int, target: Path) -> None:
        """Count a file that was just written, also by another cache that looks after a larger part of the same folder."""
        if self._total is not None:
            self._total += size
        if self._total is None or self._total > self.limit:
            self.evict(keep=target)

    def save_arrays(self, target: Path, arrays: dict[str, Any], compress: bool = True) -> bool:
        def save(tmp: Path) -> None:
            with open(tmp, "wb") as fh:  # a handle, because numpy appends ".npz" to names
                (np.savez_compressed if compress else np.savez)(fh, **arrays)

        return self.write(target, save)

    def load(self, target: Path, read: Callable[[Path], Any]) -> Any | None:
        """``read(target)``, or None when absent or damaged. A damaged file is deleted and made again."""
        if not target.is_file():
            return None
        try:
            out = read(target)
        except _DAMAGED as exc:
            log.warning("cached file %s is damaged (%s); it will be made again", target.name, exc)
            try:
                target.unlink()
            except OSError:
                pass
            return None
        try:
            os.utime(target)  # marks it as recently used
        except OSError:
            pass
        return out

    def load_arrays(self, target: Path) -> dict[str, np.ndarray] | None:
        def read(p: Path) -> dict[str, np.ndarray]:
            with np.load(p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}

        return self.load(target, read)
