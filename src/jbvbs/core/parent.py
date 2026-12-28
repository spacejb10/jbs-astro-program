"""Notice when the process that started this one is gone, so that no background process is left behind."""

from __future__ import annotations

import multiprocessing as mp
import threading
from collections.abc import Callable


def on_parent_exit(action: Callable[[], None]) -> None:
    """Call ``action`` from a helper thread once the starting process has ended, for whatever reason.

    Waiting costs nothing: the operating system wakes the thread. In the main process this does nothing.
    """
    parent = mp.parent_process()
    if parent is None:
        return

    def wait() -> None:
        parent.join()
        action()

    threading.Thread(target=wait, name="jbvbs-parent", daemon=True).start()
