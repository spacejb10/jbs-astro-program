"""Descriptions of the analysis modules, read in a helper process.

Importing the engines pulls in the numerical libraries (a few hundred MB). The interface only needs
their names, texts and parameters, so a short-lived process collects those and its memory is returned.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .. import __version__
from ..core import paths
from ..engines.base import Param
from ..engines.registry import ENGINES, get_engine

log = logging.getLogger("jbvbs.ui")


@dataclass(frozen=True, slots=True)
class EngineInfo:
    key: str
    title: str
    version: str = ""
    summary: str = ""
    description: str = ""
    min_exposures: int = 1
    params: tuple[Param, ...] = ()
    error: str | None = None  # why the module cannot be used


# The titles of the modules, so that a run has the same name everywhere without loading any module for it.
TITLES = {
    "combined": "Combined analysis",
    "forensics": "Camera and sharpness",
    "cosmic_ray": "Cosmic rays",
    "satellite": "Satellite trails",
    "variable_star": "Variable stars",
    "transit": "Planets of other stars",
    "moving_object": "Asteroids and comets",
    "transient": "Flashes and new sources",
    "discovery": "Anything unusual",
}


def default_title(key: str) -> str:
    return TITLES.get(key, key.replace("_", " ").capitalize())


def collect() -> list[EngineInfo]:
    """Import every engine. One that fails is reported as unavailable and does not affect the rest."""
    out = []
    for key in ENGINES:
        try:
            e = get_engine(key)
            out.append(
                EngineInfo(
                    key, e.title, e.version, e.summary, e.description, e.min_exposures, tuple(e.params)
                )
            )
        except Exception as exc:
            log.warning("engine %s is unavailable: %s", key, exc)
            out.append(EngineInfo(key, default_title(key), error=f"This module could not be loaded: {exc}"))
    return out


def _signature() -> str:
    if getattr(sys, "frozen", False):  # the packaged application has no source files, only the program itself
        newest = Path(sys.executable).stat().st_mtime_ns
    else:
        newest = max(p.stat().st_mtime_ns for p in Path(__file__).parents[1].rglob("*.py"))
    return f"{__version__}:{newest}"


def load() -> list[EngineInfo]:
    """Slow the first time (seconds): call from a background thread."""
    cache = paths.cache_dir() / "engine_info.json"
    signature = _signature()
    try:
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored["signature"] == signature:
            return [_from_dict(d) for d in stored["engines"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as helper:
        infos = helper.submit(collect).result(timeout=180)
    if all(i.error is None for i in infos):  # a failure may be temporary, so it is never remembered
        try:
            cache.write_text(
                json.dumps({"signature": signature, "engines": [asdict(i) for i in infos]}), encoding="utf-8"
            )
        except OSError as exc:
            log.warning("could not store module descriptions: %s", exc)
    return infos


def _from_dict(d: dict) -> EngineInfo:
    params = tuple(Param(**{**p, "choices": tuple(p["choices"])}) for p in d.pop("params"))
    return EngineInfo(**d, params=params)
