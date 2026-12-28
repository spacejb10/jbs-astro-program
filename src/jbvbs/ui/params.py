"""A form for an engine's adjustable parameters, built from their Param descriptions."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from ..engines.base import Param
from . import theme
from .widgets import clear_layout, label

_INT_LIMIT = 2**31 - 1


class WheelGuard(QObject):
    """Scrolling the page must not change a value the pointer happens to pass over."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QWidget) and not obj.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(obj, event)


def guard_wheel(w: QWidget, owner: QObject) -> None:
    w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    w.installEventFilter(WheelGuard(owner))


def decimals_for(p: Param) -> int:
    """Enough decimals to show the default and the limits exactly, plus one to adjust them."""
    values = [v for v in (p.default, p.minimum, p.maximum) if isinstance(v, (int, float))]
    exponents = [Decimal(repr(float(v))).normalize().as_tuple().exponent for v in values]
    needed = max((-e for e in exponents if isinstance(e, int)), default=0)
    return min(10, max(2, needed + 1))


class PlainDoubleSpinBox(QDoubleSpinBox):
    """Shows 0.01, not 0.0100000, while still accepting every decimal."""

    def textFromValue(self, value: float) -> str:
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        return text.rstrip("0").removesuffix(point) if point in text else text


class ParamForm(QWidget):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(theme.S3)
        self._grid.setVerticalSpacing(theme.S1)
        self._grid.setColumnStretch(0, 1)
        self._params: Sequence[Param] = ()
        self._fields: dict[str, QWidget] = {}

    def set_params(self, params: Sequence[Param], values: dict[str, Any]) -> None:
        clear_layout(self._grid)
        self._params, self._fields = params, {}
        for i, p in enumerate(params):
            field = self._field(p)
            field.setAccessibleName(p.label)
            field.setAccessibleDescription(p.help)
            self._fields[p.name] = field
            self._grid.addWidget(label(p.label, wrap=True), 2 * i, 0, Qt.AlignmentFlag.AlignVCenter)
            self._grid.addWidget(field, 2 * i, 1, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
            note = label(p.help, "faint", wrap=True)
            note.setContentsMargins(0, 0, 0, theme.S3)
            self._grid.addWidget(note, 2 * i + 1, 0, 1, 2)
        self._write({p.name: values.get(p.name, p.default) for p in params})

    def _field(self, p: Param) -> QWidget:
        if isinstance(p.default, bool):
            w: Any = QCheckBox("On")
            w.toggled.connect(lambda _v: self.changed.emit())
            return w
        if p.choices:
            w = QComboBox()
            w.addItems(list(p.choices))
            w.currentIndexChanged.connect(lambda _v: self.changed.emit())
        elif isinstance(p.default, (int, float)):
            whole = isinstance(p.default, int)
            w = QSpinBox() if whole else PlainDoubleSpinBox()
            limit = _INT_LIMIT if whole else 1e12
            low = -limit if p.minimum is None else p.minimum
            high = limit if p.maximum is None else p.maximum
            if not whole:
                w.setDecimals(decimals_for(p))
            w.setRange(int(low) if whole else low, int(high) if whole else high)
            w.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
            w.setKeyboardTracking(False)
            if p.minimum is not None and p.maximum is not None:
                w.setToolTip(f"Between {p.minimum:g} and {p.maximum:g}")
            w.valueChanged.connect(lambda _v: self.changed.emit())
        else:
            w = QLineEdit()
            w.editingFinished.connect(self.changed.emit)
        guard_wheel(w, self)
        w.setFixedWidth(118)
        return w

    def _write(self, values: dict[str, Any]) -> None:
        self.blockSignals(True)
        for p in self._params:
            w, v = self._fields[p.name], values[p.name]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(max(0, w.findText(str(v))))
            elif isinstance(w, QSpinBox):
                w.setValue(int(v))
            elif isinstance(w, QDoubleSpinBox):
                w.setValue(float(v))
            elif isinstance(w, QLineEdit):
                w.setText(str(v))
        self.blockSignals(False)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, w in self._fields.items():
            if isinstance(w, QCheckBox):
                out[name] = w.isChecked()
            elif isinstance(w, QComboBox):
                out[name] = w.currentText()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                out[name] = w.value()
            elif isinstance(w, QLineEdit):
                out[name] = w.text().strip()
        return out

    def overrides(self) -> dict[str, Any]:
        """Only what differs from the defaults, so improved defaults reach the user later."""
        now = self.values()
        return {p.name: now[p.name] for p in self._params if now[p.name] != p.default}

    def reset(self) -> None:
        self._write({p.name: p.default for p in self._params})
        self.changed.emit()
