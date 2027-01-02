"""Asks for what a report to the Minor Planet Center needs besides the places, measures those, and saves the file."""

from __future__ import annotations

import math
import re
from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QFormLayout, QLineEdit, QPushButton, QWidget

from ..core import paths
from ..core.models import Candidate, Exposure, Provenance
from ..reporting import ades
from . import exports, kit, names
from . import format as fmt
from .background import run
from .context import AppContext
from .widgets import Dialog, inform, label

TITLE = "Report to the Minor Planet Center"
ABOUT = (
    "The Minor Planet Center collects the places of asteroids from all over the world. JBAP measures up to five exposures of the night against "
    "the stars of Gaia, and writes a file for you to upload at minorplanetcenter.net. JBAP sends nothing there."
)
FIRST_TIME = (
    "No observatory code yet? Leave XXX. To get one you need ten numbered near-Earth asteroids fainter than magnitude 16, each on two nights, "
    "all in one file, and their form for a new code."
)
SUFFIX = ".psv"
KIND = "Asteroid report, ADES"


def designation(c: Candidate) -> str:
    """The number, or else the provisional designation, of the known asteroid that fits. Empty if none does."""
    name = names.asteroid_name(c)
    if not name:
        return ""
    for e in c.evidence:
        if e.provenance == Provenance.CATALOGUE and (m := re.search(r"consistent with \((\d+)\) " + re.escape(name) + ",", e.text)):
            return m[1]
    return name if ades.identify(name) else ""


class MpcForm(Dialog):
    def __init__(self, parent: QWidget | None, c: Candidate, aperture_mm: float | None):
        super().__init__(parent, TITLE, ABOUT, "Measure and save")
        self.designation, self.code, self.observer, self.aperture = (QLineEdit() for _ in range(4))
        self.design, self.detector = QComboBox(), QComboBox()
        self.design.addItems(ades.DESIGNS)
        self.design.setCurrentText(str(kit.recall("mpc.design", ades.DESIGNS[0])))
        for code, text in ades.DETECTORS:
            self.detector.addItem(text, code)
        self.detector.setCurrentIndex(max(0, self.detector.findData(kit.recall("mpc.detector", ades.DETECTORS[0][0]))))
        self.designation.setText(designation(c))
        self.designation.setPlaceholderText("For example 433, or 2009 KO42")
        self.code.setText(str(kit.recall("mpc.code", ades.NEW_CODE)))
        self.observer.setText(str(kit.recall("mpc.observer", "")))
        self.observer.setPlaceholderText("First initial and last name")
        self.aperture.setText(str(kit.recall("mpc.aperture", "")) or (f"{aperture_mm:g}" if aperture_mm else ""))
        self.aperture.setPlaceholderText("For example 200")
        form = QFormLayout()
        for text, w in (
            ("Asteroid", self.designation), ("Observatory code", self.code), ("Your name", self.observer), ("Telescope", self.design),
            ("Its diameter (mm)", self.aperture), ("Camera sensor", self.detector),
        ):  # fmt: skip
            w.setAccessibleName(text)
            form.addRow(text, w)
        self.fields.addLayout(form)
        self.add_to = QCheckBox("Add it to a report I saved before")
        self.fields.addWidget(self.add_to)
        self.fields.addWidget(label(FIRST_TIME, "faint", wrap=True))
        self.setMinimumWidth(520)
        self.validate = self._problem

    def details(self) -> ades.Details:
        try:
            metres = float(self.aperture.text().strip().replace(",", ".")) / 1000
        except ValueError:
            metres = math.nan
        return ades.Details(self.designation.text(), self.code.text(), self.observer.text(), self.design.currentText(), metres, self.detector.currentData())

    def _problem(self) -> str | None:
        d = self.details()
        if problem := ades.problem_with(d):
            return problem
        for key, value in (("code", d.code.strip().upper()), ("observer", d.observer.strip()), ("design", d.design), ("detector", d.detector),
                           ("aperture", self.aperture.text().strip())):  # fmt: skip
            kit.remember(f"mpc.{key}", value)
        return None


def _ask_old(parent: QWidget) -> Path | None:
    folder = kit.recall("mpc.folder")
    start = folder if isinstance(folder, str) and Path(folder).is_dir() else str(paths.exports_dir())
    chosen, _ = QFileDialog.getOpenFileName(parent, "Choose the report to add to", start, f"{KIND} (*{SUFFIX})")
    return Path(chosen) if chosen else None


def report(ctx: AppContext, parent: QWidget, pressed: QPushButton, c: Candidate, exposures: dict[int, Exposure]) -> None:
    """The whole way from the button to the saved file."""
    from ..catalogues import astrometry
    from ..photometry.measure import telescope_aperture_mm

    window, ds = parent.window(), ctx.dataset_id
    if (why := astrometry.refusal(c)) or ds is None:
        inform(window, "This cannot be reported", why or "Choose a dataset first.")
        return
    first = next((exposures[s.exposure_id] for s in c.sightings if s.exposure_id in exposures), None)
    form = MpcForm(window, c, (telescope_aperture_mm(first)[0] if first else None) or ctx.settings.telescope_aperture_mm)
    if form.exec() != MpcForm.DialogCode.Accepted:
        return
    details, add = form.details(), form.add_to.isChecked()
    path = _ask_old(window) if add else exports.ask_path(window, TITLE, f"Asteroid {details.designation.strip()}", SUFFIX, KIND, memory="mpc.folder")
    if path is None:
        return
    text = pressed.text()
    pressed.setEnabled(False)
    pressed.setText("Measuring…")

    def work() -> astrometry.Result:
        from ..catalogues.client import Client

        found = astrometry.measure(ctx.store, ctx.settings, c, ds, Client(ctx.store, ctx.settings))
        ades.export(details, found.places, path, add)
        ctx.store.log("asteroid report saved", str(path), dataset_id=ds)
        return found

    def again() -> None:
        try:
            pressed.setText(text)
            pressed.setEnabled(True)
        except RuntimeError:  # another finding is shown by now
            pass

    def done(found: astrometry.Result) -> None:
        again()
        worst = max(max(p.rms_ra, p.rms_dec) for p in found.places)
        mags = [p.mag for p in found.places if p.mag is not None]
        said = f"{fmt.count(len(found.places), 'place')} of {details.designation.strip()} saved in {path.name}, each good to about {worst:.2f} arcseconds or better."
        if mags:
            said += f" Measured magnitude {min(mags):.1f}" + (f" to {max(mags):.1f}." if max(mags) - min(mags) >= 0.1 else ".")
        said += " Check that the clock of the camera's computer was right to about a second. Then upload the file at minorplanetcenter.net yourself."
        inform(window, "Report saved", said, "\n".join(found.left_out))

    def failed(exc: Exception) -> None:
        from ..catalogues.client import OfflineMiss

        again()
        text = "The stars around it are needed from Gaia, and online lookups are off in Settings." if isinstance(exc, OfflineMiss) else str(exc)
        inform(window, "No report was saved", text)

    run(parent, work, done, failed, slow=True)
