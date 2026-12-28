"""Take pictures of the real interface without showing a window. Used to check pages, themes, sizes and scaling.

    python tools/screens.py OUT_FOLDER [--size 1280x690] [--scale 1.5] [--theme NAME] [--pages dashboard,viewer]
                            [--script steps.py]

Works on whatever JBVBS_HOME points to, and refuses the user's own data folder. A script file defines
`drive(w, shot, settle)`: `w` is the main window, `shot(name)` saves a picture, `settle(seconds)` lets it work.
Only two copies run at a time, so that a small computer stays usable.
"""

from __future__ import annotations

import argparse
import msvcrt
import os
import runpy
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _wait_for_slot():
    while True:
        for i in range(2):
            f = open(Path(tempfile.gettempdir()) / f"jbvbs-screens-{i}.lock", "w")  # noqa: SIM115  held until exit
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return f
            except OSError:
                f.close()
        time.sleep(1)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--size", default="1280x690")
    p.add_argument("--scale")
    p.add_argument("--theme")
    p.add_argument("--pages", default="dashboard,datasets,viewer,timeline,analysis,candidates,lightcurves,reports,settings")
    p.add_argument("--script")
    a = p.parse_args()
    home = os.environ.get("JBVBS_HOME")
    if not home or Path(home).resolve() == (Path.home() / "JBs Vibecoded BS Data").resolve():
        sys.exit("Set JBVBS_HOME to a copy of the data folder first.")
    if a.scale:
        os.environ["QT_SCALE_FACTOR"] = a.scale
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    slot = _wait_for_slot()

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from jbvbs.core import settings
    from jbvbs.core.store import Store
    from jbvbs.ui import theme
    from jbvbs.ui.window import MainWindow

    app = QApplication([])
    cfg = settings.load()
    if a.theme:
        cfg.theme = a.theme
    if hasattr(theme, "use"):
        theme.use(getattr(cfg, "theme", ""))
    theme.apply(app)
    store = Store()
    datasets = store.datasets()
    w = MainWindow(store, cfg)
    if datasets and w.ctx.dataset_id is None:
        w.ctx.set_dataset(datasets[0].id)
    w.resize(*(int(v) for v in a.size.split("x")))
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def settle(seconds: float = 0.5) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    def shot(name: str, widget=None) -> None:
        settle(0.1)
        (widget or w).grab().save(str(out / f"{name}.png"))
        print(out / f"{name}.png")

    settle(1)
    if a.script:
        runpy.run_path(a.script)["drive"](w, shot, settle)
    else:
        for key in a.pages.split(","):
            w.navigate(key)
            settle(2.5)
            shot(key)
    w.ctx.jobs.shutdown()
    w.close()
    del slot
    return 0


if __name__ == "__main__":
    sys.exit(main())
