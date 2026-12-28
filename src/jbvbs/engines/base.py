"""The contract every analysis engine implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from ..core.errors import Cancelled
from ..core.models import Dataset, EngineResult, Exposure
from ..core.settings import Settings
from ..core.store import Store

if TYPE_CHECKING:
    from ..imaging.products import ProductStore


@dataclass(slots=True, frozen=True)
class Param:
    """A user-adjustable setting, rendered by the interface."""

    name: str
    label: str
    default: float | int | bool | str
    help: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()


@dataclass(slots=True)
class AnalysisContext:
    """Everything an engine may use. Engines never open the database or read files themselves."""

    dataset: Dataset
    exposures: list[Exposure]  # usable light frames, time ordered; user-excluded ones removed
    products: ProductStore
    params: dict[str, Any]
    settings: Settings
    store: Store  # read-only use (e.g. earlier candidates); the worker saves results
    artifact_dir: Path  # this run's own folder
    on_progress: Callable[[float, str], None]
    is_cancelled: Callable[[], bool]
    warnings: list[str] = field(default_factory=list)

    def progress(self, fraction: float, message: str = "") -> None:
        """Report 0..1. Also raises Cancelled, so call it at least once per frame or star batch."""
        self.check_cancelled()
        self.on_progress(min(1.0, max(0.0, fraction)), message)

    def subprogress(self, start: float, end: float) -> Callable[[float, str], None]:
        """A progress callback mapping 0..1 on to a slice of this run."""
        return lambda f, m="": self.progress(start + (end - start) * f, m)

    def check_cancelled(self) -> None:
        if self.is_cancelled():
            raise Cancelled("Cancelled by the user.")

    def warn(self, message: str) -> None:
        """A recoverable problem (one unreadable frame, say). Shown with the results."""
        if message not in self.warnings:
            self.warnings.append(message)


class Engine(ABC):
    key: ClassVar[str]
    title: ClassVar[str]
    version: ClassVar[str] = "1.0"
    summary: ClassVar[str]  # one sentence for the interface
    description: ClassVar[str]  # method in plain words, for the interface and reports
    min_exposures: ClassVar[int] = 1
    params: ClassVar[tuple[Param, ...]] = ()

    @classmethod
    def resolve_params(cls, overrides: dict[str, Any] | None) -> dict[str, Any]:
        """Defaults plus valid overrides, coerced to the default's type and clamped to range."""
        out: dict[str, Any] = {}
        for p in cls.params:
            value = (overrides or {}).get(p.name, p.default)
            try:
                if isinstance(p.default, bool):
                    value = bool(value)
                elif isinstance(p.default, int):
                    value = int(value)
                elif isinstance(p.default, float):
                    value = float(value)
                    if value != value:
                        value = p.default
                else:
                    value = str(value)
            except (TypeError, ValueError, OverflowError):
                value = p.default
            if p.choices and value not in p.choices:
                value = p.default
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if p.minimum is not None:
                    value = max(value, type(value)(p.minimum))
                if p.maximum is not None:
                    value = min(value, type(value)(p.maximum))
            out[p.name] = value
        return out

    @abstractmethod
    def run(self, ctx: AnalysisContext) -> EngineResult:
        """Analyse. Raise InsufficientData when the dataset cannot support the method."""
