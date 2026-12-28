"""Run a developer command gently: low priority, few threads. Usage: python tools/quiet.py pytest tests/x.py"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
env = dict(os.environ)
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[name] = "1"
env["PYTHONPATH"] = str(ROOT / "src")
env.setdefault("QT_QPA_PLATFORM", "offscreen")
flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
sys.exit(subprocess.call([sys.executable, "-m", *sys.argv[1:]], cwd=ROOT, env=env, creationflags=flags))
