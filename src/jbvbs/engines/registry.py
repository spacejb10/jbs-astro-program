"""The analysis modules, in the order Combined Analysis runs them."""

from __future__ import annotations

from importlib import import_module

from .base import Engine

# key -> "module:Class". Imported lazily so one broken engine cannot stop the others.
ENGINES: dict[str, str] = {
    "forensics": "forensics:ForensicsEngine",
    "cosmic_ray": "cosmic:CosmicRayEngine",
    "variable_star": "variable:VariableStarEngine",
    "transit": "transit:TransitEngine",
    "moving_object": "moving:MovingObjectEngine",
    "transient": "transient:TransientEngine",
    "discovery": "discovery:DiscoveryEngine",
    "satellite": "satellite:SatelliteEngine",
}

# Only run when the user ticks them. The text stands beside the name.
OPTIONAL: dict[str, str] = {"satellite": "Takes a long time"}
REGULAR: tuple[str, ...] = tuple(k for k in ENGINES if k not in OPTIONAL)


def get_engine(key: str) -> type[Engine]:
    module, _, name = ENGINES[key].partition(":")
    return getattr(import_module(f"{__package__}.{module}"), name)
