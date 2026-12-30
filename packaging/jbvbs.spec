# PyInstaller recipe. Run it through packaging/build.py, which also makes the icon and the version details.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
WORK = ROOT / "build" / "packaging"

# Pages and analysis modules are imported by name when they are first needed, so they have to be listed.
# Taken from the files themselves: PyInstaller's own collect_submodules does not see src/ and silently finds nothing.
SRC = ROOT / "src"
hidden = [".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__") for p in SRC.rglob("*.py") if p.stem != "__main__"]
assert {"jbvbs.ui.dashboard", "jbvbs.engines.forensics"} <= set(hidden)
hidden += ["matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf", "PySide6.QtSvg", "PySide6.QtNetwork"]
# pyqtgraph loads these two by name, whether or not graphs are drawn with OpenGL.
hidden += ["PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets"]

datas = [(str(ROOT / "src/jbvbs/ui/assets"), "jbvbs/ui/assets"), (str(ROOT / "src/jbvbs/planetary/data"), "jbvbs/planetary/data"),
         (str(ROOT / "src/jbvbs/lunar/data"), "jbvbs/lunar/data"),
         (str(ROOT / "src/jbvbs/planning/data"), "jbvbs/planning/data"),
         (str(ROOT / "src/jbvbs/catalogues/data"), "jbvbs/catalogues/data")]
datas += collect_data_files("plotly", includes=["package_data/plotly.min.js"])

a = Analysis(
    [str(ROOT / "packaging/launch.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    # LibRaw lies beside the module; pixels.dll holds the fast loops (tools/native.py builds it).
    binaries=collect_dynamic_libs("rawpy") + [(str(ROOT / "src/jbvbs/native/pixels.dll"), "jbvbs/native")],
    hiddenimports=hidden,
    # Installed for development, or pulled in by a library but never used by the application.
    excludes=["tkinter", "_tkinter", "pytest", "IPython", "jupyter", "notebook", "astroquery", "photutils", "pyvo",
              "keyring", "bs4", "html5lib", "setuptools", "pip", "ruff", "pyright", "pandas", "narwhals.pandas",
              "PySide6.QtQml", "PySide6.QtQuick", "astropy.visualization.wcsaxes"],
    noarchive=False,
)
unwanted = ("opengl32sw.dll", "qt6qml", "qt6quick", "qt6pdf", "qt6virtualkeyboard", "translations")
a.binaries = [b for b in a.binaries if not any(u in b[0].lower() for u in unwanted)]
a.datas = [d for d in a.datas if not any(u in d[0].lower() for u in ("pyside6/translations", "pyside6\\translations", "mpl-data/sample", "mpl-data\\sample"))
           and "\\tests\\" not in d[0].lower()]
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="JBAP",
    icon=str(WORK / "app.ico"),
    version=str(WORK / "version.txt"),
    console=False,
    upx=False,  # packed programs are slower to start and more often mistaken for malware
)
coll = COLLECT(exe, a.binaries, a.datas, name="JBAP", upx=False)
