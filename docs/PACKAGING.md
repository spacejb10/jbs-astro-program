# Windows application

## Build

```
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt      (once; or uv, see tools/setup.ps1)
.venv\Scripts\python.exe packaging\build.py --installer
```

The installer step needs Inno Setup 6 (`winget install JRSoftware.InnoSetup`). Without `--installer` only the folder is
made. The version number comes from `src/jbvbs/__init__.py`; also change it in `pyproject.toml`, the two texts in
`packaging/` and the README.

| Result, in `release/` | What it is |
|---|---|
| `JBAP/` | the application: the .exe and its `_internal` folder. Works from any folder |
| `JBAP Setup X.exe` | installer: folder choice, desktop and Start Menu shortcuts, uninstaller |
| `JBAP/LICENSE.txt`, `CREDITS.txt`, `THIRD-PARTY LICENCES.txt` | must stay with the application wherever it goes |
| `HOW TO INSTALL.txt`, `RELEASE NOTES.txt`, `VERSION.txt` | for the user |

`build/` and `release/` are not stored in git.

## How it is put together

* PyInstaller, one folder, no console. One folder starts faster than a single file, which would unpack itself on every
  start, and is less often mistaken for malware.
* `packaging/launch.py` is the entry point. Analysis runs in separate processes, which start the same .exe again;
  `multiprocessing.freeze_support()` sends them to their work before anything of the interface is loaded.
* Pages and modules are imported by name, so `jbvbs.spec` lists all of `jbvbs` as hidden imports. It leaves out Qt parts
  and libraries that are never used. After adding a dependency, run the self-test below.
* The icon is drawn by `core/brand.py`, the same mark as in the window and the reports.
* The installer works for the current user without administrator rights; "for all users" can be chosen.
  An update replaces `_internal` completely. `AppId` in `installer.iss` must never change, or updates install twice.

## Data

The name changed from "JB's Vibecoded BS" to "JB's Astro Program" (files: JBAP) in 1.4.0. These keep the old name on purpose:
the data folder, `AppId`, `APP_ID`, `JBVBS_HOME` and the Python package `jbvbs`.

The application writes only to `JBs Vibecoded BS Data` in the user's folder (`core/paths.py`), never beside the program.
Installing, updating and uninstalling do not touch it. The packaged and the development version use the same folder and
refuse to run at the same time. If the folder was used before but the database is gone, `ui/app.py: database_agreed`
asks what to do; it never quietly creates an empty one. A copy of the database is made before a schema upgrade.

## Test a build

```
set JBVBS_HOME=<an empty test folder>
set JBVBS_TEST_SUBS=<a folder of real exposures>        (optional; they are only read)
"JBAP.exe" --self-test result.json
```

It loads every library, module and page, imports four exposures, runs two modules in worker processes and writes all three
kinds of report. It refuses the user's own data folder. Exit code 0 means everything passed; the JSON file has the
details.

Do it from another folder and with a PATH that has no Python. Then by hand: start with a copy of a real data folder,
close and start again, install, start from the shortcut, uninstall, and check that the data folder is still there.

## What was tested for 1.0.0 (27 December 2026, on the laptop it was built on, Windows 11)

| Test | Result |
|---|---|
| Self-test from another folder, PATH without Python, 4 real exposures | passed: 16 libraries, 8 modules, 9 pages, import, two modules, PDF, HTML, CSV |
| Silent install into a chosen folder | 14 s; both shortcuts made and pointing to the right program |
| Start from the desktop shortcut with a copy of the real data | window after 3.1 s, second time 0.9 s; closes cleanly |
| Second start while it runs | the second copy ends, one window stays |
| Data folder whose database was removed | asks; no empty database is made |
| Uninstall | program and shortcuts gone, data folder unchanged |

Two earlier builds failed the self-test (pages, modules and a graphics library were missing). That is what it is for:
run it on every build.

**1.1.0 (27 December 2026, same laptop):** self-test passed with 10 pages and the predictions; 1.0.0 installed silently and
updated to 1.1.0 in the same folder (35 s, one entry in Windows, no old files left, both shortcuts right); the updated program
opened a copy of the real data in 5.3 s and closed cleanly; uninstall left nothing behind; the real data unchanged.

**1.3.0 (27 December 2026, same laptop):** self-test passed (six checks, 10 pages, four real exposures). Installing, updating and
uninstalling were not repeated.

**1.4.0 (27 December 2026, same laptop):** self-test passed; 1.3.0 installed silently and updated to 1.4.0 (new name): old program
file and shortcuts gone, one entry in Windows; started on a copy of the real data in 2.4 s; uninstall left nothing behind.

**1.6.0 (27 December 2026, same laptop):** 262 MB; self-test passed (six checks, 11 pages); started and closed on a copy of the real
data. Installing, updating and uninstalling were not repeated.

**1.7.0 (28 December 2026, same laptop):** 310 MB, installer 128 MB (the maps of the Moon and planets are new); self-test passed with a PATH
without Python (seven checks, 16 pages, four real exposures; it now also opens every map, a recording and every view). Installed silently
with both shortcuts in 12 s, window after 1.2 s on test data, closed cleanly, uninstall left nothing; the real data unchanged. Updating an
older installed version was not repeated.

**1.8.0 (28 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (eight checks, 16 pages, four
real exposures; it now also reads and imports a raw photo with a number pattern). Installing, updating and uninstalling were not repeated.

**1.8.1 (28 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (eight checks, 16 pages, four
real exposures). Installing, updating and uninstalling were not repeated.

**1.9.0 (28 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (eight checks, 17 pages, four
real exposures; it now also waits for Blink to show a picture). Installing, updating and uninstalling were not repeated.

**1.9.1 (28 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (eight checks, 17 pages, four
real exposures). Installing, updating and uninstalling were not repeated.

**1.9.2 (29 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (nine checks, 17 pages, four
real exposures; it now also checks the C library). Installing, updating and uninstalling were not repeated.

**2.0.0 (29 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python (nine checks, 17 pages, four
real exposures). Installing, updating and uninstalling were not repeated, and a complete update from inside the application was not tried.

**2.3.0 (31 December 2026, same laptop):** 339 MB, installer 150 MB; self-test passed with a PATH without Python (10 checks, four real exposures).
Installing, updating and uninstalling were not repeated.

**2.2.5 (31 December 2026, same laptop):** as 2.2.1 below, self-test passed (9 checks).

**2.2.4 (30 December 2026, same laptop):** as 2.2.1 below, self-test passed (9 checks).

**2.2.3 (30 December 2026, same laptop):** as 2.2.1 below, self-test passed (9 checks).

**2.2.2 (30 December 2026, same laptop):** as 2.2.1 below, self-test passed (9 checks).

**2.2.1 (30 December 2026, same laptop):** 338 MB, installer 149 MB; self-test passed with a PATH without Python (9 checks, no real exposures).
Installing, updating and uninstalling were not repeated.

**2.2.0 (30 December 2026, same laptop):** 336 MB, installer 148 MB (the stars for finding positions are new); self-test passed with a PATH without
Python (9 checks, four real exposures). Installing, updating and uninstalling were not repeated.

**2.1.1 (30 December 2026, same laptop):** as 2.1.0 below, self-test passed (nine checks).

**2.1.0 (30 December 2026, same laptop):** 314 MB, installer 129 MB; self-test passed with a PATH without Python and four real exposures.
Installing, updating and uninstalling were not repeated.

**Not tested:** a computer that never had Python, Windows 10, another computer at all, "install for all users", and the visible pages of the installer.
