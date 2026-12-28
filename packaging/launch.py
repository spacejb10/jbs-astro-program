"""Start of the packaged application. Worker processes start this same file, so nothing heavy is imported here."""

import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()  # a worker process does its job in here and never comes back
    if "--self-test" in sys.argv:
        from jbvbs.selftest import run_self_test

        return run_self_test(sys.argv[sys.argv.index("--self-test") + 1])
    from jbvbs.ui.app import run

    return run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
