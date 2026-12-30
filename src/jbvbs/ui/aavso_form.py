"""Asks for what an AAVSO file needs besides the measurements."""

from __future__ import annotations

import math
from collections.abc import Sequence

from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit, QWidget

from ..core.models import LightCurve
from ..reporting import aavso
from . import kit
from .widgets import Dialog

ABOUT = (
    "The AAVSO collects measurements of variable stars from amateurs. You need a free observer code and a star chart, both from aavso.org. "
    "The chart gives the label and the magnitude of each comparison star. This writes a file for you to upload there. JBAP sends nothing."
)


class AavsoForm(Dialog):
    def __init__(self, parent: QWidget | None, stars: Sequence[tuple[str, LightCurve]]):
        super().__init__(parent, "Report to the AAVSO", ABOUT, "Save file")
        self.stars = list(stars)
        self.star, self.comparison, self.check, self.filter = (QComboBox() for _ in range(4))
        self.name, self.observer, self.label, self.magnitude, self.check_label, self.chart = (QLineEdit() for _ in range(6))
        for n, (title, _) in enumerate(self.stars):
            for box in (self.star, self.comparison, self.check):
                box.addItem(title, n)
        self.check.insertItem(0, "None", None)
        self.comparison.setCurrentIndex(1)
        self.check.setCurrentIndex(3 if len(self.stars) > 2 else 0)
        for code, text in aavso.FILTERS:
            self.filter.addItem(f"{code}, {text}", code)
        self.filter.setCurrentIndex(self.filter.findData(aavso.likely_filter(self.stars[0][1])))
        self.observer.setText(str(kit.recall("aavso.observer", "")))
        self.name.setPlaceholderText("For example SS Cyg")
        self.label.setPlaceholderText("For example 113")
        self.magnitude.setPlaceholderText("For example 11.3")
        self.chart.setPlaceholderText("For example X16382L")
        form = QFormLayout()
        for text, w in (
            ("Variable star", self.star), ("Its name", self.name), ("Your observer code", self.observer), ("Filter", self.filter),
            ("Comparison star", self.comparison), ("Its label on the chart", self.label), ("Its magnitude on the chart", self.magnitude),
            ("Check star", self.check), ("Its label on the chart", self.check_label), ("Chart ID", self.chart),
        ):  # fmt: skip
            w.setAccessibleName(text)
            form.addRow(text, w)
        self.fields.addLayout(form)
        self.setMinimumWidth(520)
        self.check.currentIndexChanged.connect(lambda _i: self.check_label.setEnabled(self.check.currentData() is not None))
        self.check_label.setEnabled(self.check.currentData() is not None)
        self.validate = self._problem

    def chosen(self) -> tuple[LightCurve, LightCurve, LightCurve | None]:
        k = self.check.currentData()
        return self.stars[self.star.currentData()][1], self.stars[self.comparison.currentData()][1], None if k is None else self.stars[k][1]

    def details(self) -> aavso.Details:
        try:
            magnitude = float(self.magnitude.text().strip().replace(",", "."))
        except ValueError:
            magnitude = math.nan
        check = self.check_label.text() if self.check.currentData() is not None else ""
        return aavso.Details(self.name.text(), self.observer.text(), self.filter.currentData(), self.label.text(), magnitude, self.chart.text(), check)

    def _problem(self) -> str | None:
        picked = [b.currentData() for b in (self.star, self.comparison, self.check) if b.currentData() is not None]
        if len(set(picked)) < len(picked):
            return "The variable star, the comparison star and the check star must be different stars."
        if self.check.currentData() is not None and not self.check_label.text().strip():
            return "Enter the label of the check star, or choose None."
        if problem := aavso.problem_with(self.details()):
            return problem
        star, comparison, _ = self.chosen()
        if not aavso.spread(star, [comparison]):
            return "No exposure has a usable measurement of both the star and the comparison star."
        kit.remember("aavso.observer", self.observer.text().strip().upper())
        return None
