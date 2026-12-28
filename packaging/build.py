"""Build the Windows application, and optionally the installer, into release/.

    .venv/Scripts/python.exe packaging/build.py [--installer]

Steps: icon and version details from the application itself, PyInstaller, tidy copy in release/, Inno Setup.
Everything temporary goes to build/. Neither folder is stored in git.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "packaging"
RELEASE = ROOT / "release"
NAME = "JBAP"
LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
sys.path.insert(0, str(ROOT / "src"))


def version() -> str:
    text = (ROOT / "src/jbvbs/__init__.py").read_text(encoding="utf-8")
    found = re.search(r'__version__ = "([\d.]+)"', text)
    if not found:
        sys.exit("No version number in src/jbvbs/__init__.py")
    return found[1]


def make_icon() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtWidgets import QApplication

    from jbvbs.ui import icons

    app = QApplication.instance() or QApplication([])
    images = []
    for size in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not icons.app_pixmap(size).save(buffer, "PNG"):
            sys.exit("The icon could not be drawn")
        images.append((size, bytes(buffer.data().data())))
    # An .ico file: a small table, then the pictures as PNG, which Windows has read since Vista.
    head = b"\0\0\1\0" + len(images).to_bytes(2, "little")
    at, table, body = 6 + 16 * len(images), b"", b""
    for size, png in images:
        side = 0 if size == 256 else size
        table += bytes((side, side, 0, 0)) + (1).to_bytes(2, "little") + (32).to_bytes(2, "little")
        table += len(png).to_bytes(4, "little") + (at + len(body)).to_bytes(4, "little")
        body += png
    (WORK / "app.ico").write_bytes(head + table + body)
    del app


def make_version_file(v: str) -> None:
    numbers = ([int(n) for n in v.split(".")] + [0, 0, 0, 0])[:4]
    strings = {
        "CompanyName": "JB", "FileDescription": "JB's Astro Program", "FileVersion": v, "InternalName": NAME,
        "OriginalFilename": f"{NAME}.exe", "ProductName": "JB's Astro Program", "ProductVersion": v,
    }  # fmt: skip
    table = ", ".join(f"StringStruct({k!r}, {s!r})" for k, s in strings.items())
    (WORK / "version.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={tuple(numbers)}, prodvers={tuple(numbers)}, mask=0x3f, flags=0x0, "
        "OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)), kids=[StringFileInfo([StringTable('040904B0', "
        f"[{table}])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n",
        encoding="utf-8",
    )


def write_licences(target: Path) -> None:
    """The licences of everything inside have to go wherever the application goes."""
    from importlib import metadata

    def key(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    known = {key(d.metadata["Name"]): d for d in metadata.distributions()}
    todo = [m[0] for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if (m := re.match(r"[\w.-]+", line))]
    todo = [n for n in todo if key(n) not in ("astroquery", "photutils")] + ["requests", "pyinstaller"]  # those two stay out, see jbvbs.spec
    used: dict[str, metadata.Distribution] = {}
    while todo:
        name = key(todo.pop())
        if name in used or name not in known:
            continue
        used[name] = known[name]
        if name != "pyinstaller":  # only its small starter program goes along
            todo += [m[0] for r in known[name].requires or [] if "extra ==" not in r and (m := re.match(r"[\w.-]+", r))]
    folder = ROOT / "packaging" / "licences"
    parts = [(folder / "ABOUT.txt").read_text(encoding="utf-8")]
    texts = []
    for name in sorted(used):
        d = used[name]
        files = [Path(str(f.locate())) for f in d.files or [] if re.search(r"(licen[cs]e|copying|notice)[^/]*$", str(f), re.I)
                 and not re.search(r"\.(py|pyc|json)$|DarkGarden|Qt-Commercial", str(f))]  # fmt: skip
        files = [f for f in files if f.is_file()]
        parts.append(f"  {d.metadata['Name']} {d.version}" + ("" if files else "  (see above)"))
        texts += [(f"{d.metadata['Name']} {d.version}: {f.name}", f) for f in files]
    texts.append(("Python: LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt"))
    texts.append(("GNU Lesser General Public License, version 3", folder / "LGPL-3.0.txt"))
    for title, f in texts:
        parts.append(f"\n\n{'=' * 100}\n{title}\n{'=' * 100}\n\n{f.read_text(encoding='utf-8', errors='replace').strip()}")
    (target / "THIRD-PARTY LICENCES.txt").write_text("\n".join(parts) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", target / "LICENSE.txt")
    shutil.copy2(ROOT / "docs" / "CREDITS.md", target / "CREDITS.txt")


def run(args: list[str]) -> None:
    if subprocess.call(args, cwd=ROOT, creationflags=LOW):
        sys.exit(f"This step failed: {args[0]}")


def find_iscc() -> Path | None:
    roots = [os.environ.get("LOCALAPPDATA", "") + "/Programs", os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")]
    return next((p for r in roots if (p := Path(r) / "Inno Setup 6/ISCC.exe").is_file()), None)


def main() -> int:
    v = version()
    WORK.mkdir(parents=True, exist_ok=True)
    make_icon()
    make_version_file(v)
    dist = ROOT / "build" / "dist"
    run([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging/jbvbs.spec"), "--noconfirm", "--clean",
         "--distpath", str(dist), "--workpath", str(ROOT / "build" / "work"), "--log-level", "WARN"])  # fmt: skip
    target = RELEASE / NAME
    if target.exists():
        shutil.rmtree(target)
    RELEASE.mkdir(exist_ok=True)
    shutil.copytree(dist / NAME, target)
    write_licences(target)
    for doc in ("RELEASE NOTES.txt", "HOW TO INSTALL.txt"):
        source = ROOT / "packaging" / doc
        if source.is_file():
            shutil.copy2(source, RELEASE / doc)
    (RELEASE / "VERSION.txt").write_text(f"JB's Astro Program {v}\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"{target}: {size / 1e6:.0f} MB")
    if "--installer" in sys.argv:
        iscc = find_iscc()
        if iscc is None:
            sys.exit("Inno Setup 6 is needed for the installer: winget install JRSoftware.InnoSetup")
        run([str(iscc), "/Qp", f"/DAppVersion={v}", f"/DSourceDir={target}", f"/DOutputDir={RELEASE}",
             f"/DIconFile={WORK / 'app.ico'}", str(ROOT / "packaging/installer.iss")])  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
