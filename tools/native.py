"""Build src/jbvbs/native/pixels.dll from the C files beside it. Needs the developer package ziglang, which holds a C compiler."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "src" / "jbvbs" / "native"
# x86_64_v2 is what numpy itself asks for, so every computer that runs the application can run this.
# No contraction: a combined multiply-add rounds differently from numpy.
FLAGS = ["-target", "x86_64-windows-gnu", "-mcpu=x86_64_v2", "-O3", "-ffp-contract=off", "-fno-math-errno", "-Wall", "-Wno-format", "-shared", "-s"]

if __name__ == "__main__":
    out = HERE / "pixels.dll"
    # Names without the folder: SEP writes them into its messages, and nobody needs to know where this was built.
    sources = ["pixels.c", "stars.c", *sorted(f"sep/{p.name}" for p in (HERE / "sep").glob("*.c"))]
    code = subprocess.call([sys.executable, "-m", "ziglang", "cc", *FLAGS, "-o", out.name, *sources], cwd=HERE)
    for extra in ("pixels.lib", "pixels.pdb"):
        (HERE / extra).unlink(missing_ok=True)
    print("built" if code == 0 else "failed", out, out.stat().st_size if out.exists() else "")
    sys.exit(code)
