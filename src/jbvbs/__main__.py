"""Entry point: ``python -m jbvbs``.

Nothing else is imported at module level: worker processes import this file again when they start, and
they must not load the interface.
"""

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    from jbvbs.ui.app import run

    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
