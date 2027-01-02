"""What every page shares: the store, settings, jobs, the chosen dataset and navigation."""

from __future__ import annotations

import contextlib
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..core import hardware
from ..core.settings import Settings
from ..core.store import Store
from . import background, kit, registry
from .jobs import JobInfo, JobManager
from .updates import Updates


class AppContext(QObject):
    dataset_changed = Signal(object)  # int | None: the user chose another dataset
    data_changed = Signal()  # stored datasets, exposures, runs or candidates changed
    settings_changed = Signal()
    about_changed = Signal()  # see Page.explained
    color_changed = Signal(bool)  # enlarged pictures in colour, or as stored pixels
    hardware_ready = Signal()
    theme_requested = Signal(str)  # the window restyles itself, see MainWindow.set_theme
    navigate_requested = Signal(str, dict)

    def __init__(self, store: Store, settings: Settings, parent: QObject | None = None):
        super().__init__(parent)
        self.store = store
        self.settings = settings
        kit.bind_memory(settings)
        self.jobs = JobManager(self, store)
        self.updates = Updates(self)
        self.hardware: hardware.Hardware | None = None
        self.dataset_id: int | None = None
        known = [d.id for d in store.datasets()]
        if settings.last_dataset_id in known:
            self.dataset_id = settings.last_dataset_id
        elif known:
            self.dataset_id = known[0]
        self.jobs.finished.connect(self._job_finished)
        self.jobs.module_changed.connect(self._module_changed)

    def detect_hardware(self) -> None:
        """Asking the graphics driver can take seconds, so this never happens on the UI thread."""

        def done(hw: hardware.Hardware) -> None:
            self.hardware = hw
            self.hardware_ready.emit()

        background.run(self, hardware.detect, done)

    def set_dataset(self, dataset_id: int | None) -> None:
        if dataset_id == self.dataset_id:
            return
        self.dataset_id = dataset_id
        self.settings.last_dataset_id = dataset_id
        self.settings.save()
        self.dataset_changed.emit(dataset_id)

    def set_color(self, on: bool) -> None:
        if on == self.settings.color_close_ups:
            return
        self.settings.color_close_ups = on
        with contextlib.suppress(OSError):  # the pictures still change; the choice is just not remembered
            self.settings.save()
        self.color_changed.emit(on)

    def has_page(self, key: str) -> bool:
        """Check before showing any control that leads to another page."""
        return registry.has(key)

    def navigate(self, key: str, **kwargs: Any) -> None:
        self.navigate_requested.emit(key, kwargs)

    def _job_finished(self, _info: JobInfo) -> None:
        self.data_changed.emit()

    def _module_changed(self, info: JobInfo, key: str) -> None:
        if info.modules[key].status not in ("waiting", "running"):
            self.data_changed.emit()
