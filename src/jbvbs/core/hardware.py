"""Hardware detection and the processing limits derived from it."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass

import psutil


@dataclass(slots=True, frozen=True)
class Hardware:
    cpu: str
    physical_cores: int
    logical_cores: int
    ram_gb: float
    gpu: str | None  # NVIDIA name reported by nvidia-smi, or None

    @property
    def low_end(self) -> bool:
        return self.ram_gb < 12 or self.physical_cores <= 4


def _cpu_name() -> str:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or "Unknown CPU"


def _nvidia_gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    return lines[0].strip() if out.returncode == 0 and lines else None


def detect() -> Hardware:
    return Hardware(
        cpu=_cpu_name(),
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=os.cpu_count() or 1,
        ram_gb=round(psutil.virtual_memory().total / 1024**3, 1),
        gpu=_nvidia_gpu(),
    )


def default_workers(hw: Hardware) -> int:
    """One process per ~3 GB beyond a 4 GB reserve, never more than half the physical cores."""
    by_ram = int((hw.ram_gb - 4) // 3)
    return max(1, min(by_ram, max(1, hw.physical_cores // 2)))


def available_ram_gb() -> float:
    return psutil.virtual_memory().available / 1024**3
