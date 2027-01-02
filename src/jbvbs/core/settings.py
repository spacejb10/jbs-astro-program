"""User settings, stored as JSON. Unknown or invalid values fall back to defaults."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

from . import hardware, paths


@dataclass(slots=True)
class Settings:
    # Processing limits
    workers: int = 0  # 0 = choose from detected hardware
    min_free_ram_gb: float = 0.7  # pause new frames when free RAM is below this
    low_priority: bool = True  # run analysis below normal priority
    cache_limit_gb: float = 5.0
    # Observing site: used only when a FITS header has no site. None = unknown.
    site_lat_deg: float | None = None
    site_lon_deg: float | None = None  # east positive
    site_elev_m: float | None = None
    telescope_aperture_mm: float | None = None  # for scintillation noise, when the header lacks it
    # Network
    online_enabled: bool = False  # catalogue lookups are strictly opt-in
    catalogue_cache_days: int = 30
    auto_identify: bool = True  # look new variable stars, transits and moving objects up after an analysis, when lookups are allowed
    weather_enabled: bool = False  # the cloud forecast on the Tonight page; it sends the rounded place, so it is asked for by itself
    update_checks: bool = False  # look for a new version at every start; separate from the lookups above
    update_asked: bool = False
    # Finding sky positions: "own" tries the built-in star matching first, "astap" the program ASTAP. The other one is the backup.
    solver: str = "own"
    # A separately installed ASTAP. Empty = look in the usual places.
    astap_path: str = ""
    # Session grouping
    session_gap_hours: float = 4.0
    # Per-engine parameter overrides: {engine_key: {param: value}}
    engine_params: dict[str, dict] = field(default_factory=dict)
    last_dataset_id: int | None = None
    # Interface
    theme: str = "instrument"
    user_name: str = ""  # for the greeting on the home screen; stays in this file
    name_asked: bool = False
    setup_asked: bool = False  # the place and the lookups, on the home screen
    window: str = ""  # position and size, as Qt describes them
    ui: dict = field(default_factory=dict)  # small choices such as open panels: {name: plain value}
    color_close_ups: bool = False  # fill in the two missing colours of each pixel in enlarged pictures

    def effective_workers(self, hw: hardware.Hardware | None = None) -> int:
        if self.workers > 0:
            return self.workers
        return hardware.default_workers(hw or hardware.detect())

    def save(self) -> None:
        target = paths.settings_file()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(target)


def load() -> Settings:
    try:
        raw = json.loads(paths.settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    defaults = Settings()
    if not isinstance(raw, dict):
        return defaults
    kwargs = {}
    optional_float = {"site_lat_deg", "site_lon_deg", "site_elev_m", "telescope_aperture_mm"}
    for f in fields(Settings):
        if f.name not in raw:
            continue
        value, default = raw[f.name], getattr(defaults, f.name)
        if f.name in optional_float or f.name == "last_dataset_id":
            ok = value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
        elif isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            ok = isinstance(value, type(default))
        if ok:
            kwargs[f.name] = value
    return Settings(**kwargs)
