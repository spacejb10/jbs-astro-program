# JB's Astro Program (JBAP)

A free Windows application for amateur astronomers. It searches your own exposures for things that changed, names what is in your
pictures, and helps you plan what to look at: planets, the Moon, the Sun and the radio sky.

![The Home screen](docs/screenshots/home.png)

## An asteroid, caught moving

![A faint dot, circled, moves slowly between the stars](docs/screenshots/asteroid.gif)

**This is most likely the asteroid Jessedouglas, found by JBAP in 45 exposures from a DSLR.** It is too faint to be found in any single one of them, so
the application added them up along many possible motions. Then it compared the place with the known asteroids, and Jessedouglas fits. It is roughly
6 to 13 km across, estimated from its brightness, and was 238 million km from the Earth. JBAP saved this moving picture too: each frame is
the average of 4 exposures, and the whole clip covers under two hours.

## Download

Get `JBAP.Setup.3.0.0.exe` from the [latest release](../../releases/latest) and double-click it. You need Windows 11, or Windows 10
version 1809 or newer, 64-bit, and about 340 MB. Nothing else: no Python and no administrator password.

Windows may show a blue "Windows protected your PC" window, because the program has no paid signature. If you downloaded it from this
page, choose **More info**, then **Run anyway**. The release lists a SHA-256 checksum, so that you can check the file.

## What it does

| | |
|---|---|
| **Your images** | Import FITS exposures or raw photos from a DSLR, look at them at full size, flick through them to spot clouds, trails and poor tracking (Blink), and leave bad ones out. Open a stacked picture and see which galaxies, nebulae, clusters and stars are in it, and how far away. Compare a picture with a photo of the same place from the 1950s, and see which stars moved (Then and now). Fill a Messier collection with your own pictures, and fly through a picture with its stars at their real distances |
| **Find what changed** | Variable stars, planets of other stars, asteroids and comets (save a found one as a moving GIF, or as a report for the Minor Planet Center), flashes, cosmic rays and faults in the images, and satellites if you switch them on (that takes long), each with its evidence and its ordinary explanations. Join several nights of one star, and write a report for the AAVSO. Reports as a web page, PDF or tables |
| **Tonight** | What is worth pointing your telescope at tonight, best first and why: galaxies, nebulae, clusters, planets and stars that change. With a forecast of the clouds if you want one. Or pick a target yourself by height, type and filter, and see it in the frame of your own camera |
| **Sky events** | When known variable stars and planet transits are predicted. Filter by date, time of day, dip, magnitude, and whether it has started |
| **Planetary** | Which planets are worth a look, Jupiter's moons, shadows and Red Spot, Saturn's rings, every planet as a globe |
| **Lunar** | Tonight's Moon and its best craters, a large map with real shadows, eclipses, and nights without moonlight. Open your own Moon photo to name its craters and measure heights from the shadows |
| **Solar** | The latest pictures of the Sun, sunspots, flares, aurora chance, eclipses and space station transits. Open your own Sun photo to name its sunspots |
| **Radio** | Meteor showers, solar bursts, a hydrogen map, pulsars, and tools for your own recordings. You need no radio to begin |

Press **Ctrl+K** anywhere and type what you want in plain words, such as "craters" or "aurora".

> **Never look at the Sun, or point a telescope, binoculars or a camera at it, without a proper solar filter on the front.**

| | |
|---|---|
| ![Tonight](docs/screenshots/tonight.png) | ![Meteor showers and what is up](docs/screenshots/radio-on.png) |
| ![Lunar](docs/screenshots/lunar.png) | ![Planetary](docs/screenshots/planetary.png) |
| ![Solar](docs/screenshots/solar.png) | ![Radio](docs/screenshots/radio.png) |
| ![Search](docs/screenshots/search.png) | ![Messier collection](docs/screenshots/messier.png) |

## Tested on a real planet

![JBAP's light curve of WASP-12: the star dims by about 1.5 % for three hours](docs/screenshots/wasp-12b.png)

**The exoplanet WASP-12 b passing in front of its star, found by JBAP in public data.** Each dot is the star's brightness in one of 115
exposures from the night of 26 to 27 January 2013. The application was not told which star to look at.

| | JBAP | Published |
|---|---|---|
| Dip | 1.5 % | 1.5 % |
| Length | 3.0 ± 0.2 hours | 3.0 hours |
| Middle of the dip | within 3 minutes of the prediction | [Leonardi et al. 2024](https://ui.adsabs.harvard.edu/abs/2024A&A...686A..84L/abstract) |

It says "moderate" because the application never rates a dip higher when it has seen it only once. Exposures: University of Louisville, the
[AstroImageJ example set](https://www.astro.louisville.edu/software/astroimagej/examples/).

## How far you can trust it

**It has found real planets in real data.** Given public exposures and no hints, it picked out WASP-12 b and HAT-P-32 b. For WASP-12 b the depth,
length and time of the dip match the published values (see above). These nights also helped to set its limits.

**The test for 3.0.0: 4 of 6 right.** It ran once on six public nights that were kept apart until then, and nothing was adjusted afterwards:

| Night | Result |
|---|---|
| GJ 436 b (planet) | found |
| WASP-52 b (planet) | found |
| Eros (asteroid) | found |
| TrES-3, a night without a dip | stayed quiet, as it should |
| GJ 1214 b (planet) | missed: the dip was noticed but left out, because the star's brightness followed its width |
| Didymos (asteroid) | missed: it passed over an overexposed star. Only its tail was listed |

It also gave two false alarms. The exposures are from the [Las Cumbres Observatory](https://lco.global) archive.

**What is not known yet:** six nights are few, so how much it misses in general is not known. Another planet, TrES-3 b, was missed while its limits were being set. It has not
yet been shown to find a known variable star. The new search for fainter asteroids is part of Asteroids and comets: in one set of exposures
nearly all it found were known asteroids, in another it found nothing. So treat a candidate as a good lead to check, not as a discovery.

**It is made for all FITS exposures and for most raw photos** from DSLR and mirrorless cameras; First steps below lists the file types. So far it has
been tried on FITS files from a ZWO ASIAIR and two observatories, and on raw photos from one camera. If yours does not open or looks wrong,
please open an issue and say which camera or program it came from.

It has only been run on the computer it was built on, with Windows 11.

- Measured, calculated, modelled and catalogue values are labelled as such. Missing measurements stay missing.
- The rating of a candidate describes the strength of the evidence. It is not a probability.
- [docs/METHODS.md](docs/METHODS.md) explains every method and its limits.

## First steps

1. **Datasets, Import:** choose a folder of FITS exposures (`.fit`, `.fits`, `.fts`, also `.gz` and `.fz`), XISF files from PixInsight or raw photos (`.cr2`, `.cr3`, `.nef`,
   `.arw`, `.dng`, `.pef`, `.orf`, `.rw2`, `.raf`). Set the camera's clock and time zone correctly, use full RAW, and sort calibration photos
   into folders called Darks, Flats and Bias. Fujifilm X-Trans sensors and JPEG are not supported. Single subs are best: a finished
   stack has lost the changes over time that most searches need.
   **Darks, flats and bias frames are optional:** the import asks for them, and you can just go on without. If you add some (at least 3 of a
   kind), the app picks those that fit and cleans a copy in memory. This has been tried on one public set of bias frames and flats only.
2. **Blink** (optional): flick through the exposures and press X to leave a bad one out. This only marks it: no file is moved, changed or deleted.
3. **Analysis, Run combined analysis.** Satellite trails are left out unless you tick them: that search takes a long time.
4. **Candidates:** look at the evidence of each, then mark it for follow-up or dismiss it.
5. **Reports:** save the result.

Or skip your own images and open Lunar, Planetary, Solar or Radio.

| Search | Fewest exposures |
|---|---|
| Image faults, cosmic rays, satellites, anything unusual | 1 |
| Flashes | 2 |
| Asteroids and comets | 4 |
| Variable stars | 8 |
| Planets of other stars | 15 |

These are the numbers needed to run at all. Useful transit or variable star results need hours of exposures.

## Your files and your privacy

- Your files are only read. They are never changed, moved or renamed.
- There is no account, no tracking and no advertising.
- It connects to the internet only if you allow online lookups in Settings, allow it to look for new versions (it asks once), or press a
  button that says it fetches something. Looking for a new version asks GitHub one question that is the same for everybody. Settings
  lists what is sent and where. Your name and your exact observing site are never sent. The cloud forecast
  on the Tonight page is the one thing that needs a place: it has its own switch, is off until you say yes, and sends your place rounded to 0.1 degrees (about 11 km).
- Everything it writes is in the folder `JBs Vibecoded BS Data` in your user folder, named after the application's first name. Back it up
  to keep your work. Uninstalling leaves it alone.
- Exports leave private details out by default: your observing site is rounded to 0.1 degrees (about 11 km) or left out, and files are named
  without their folders. This holds for reports (PDF, web and CSV), candidates (CSV and JSON), light curves, radio results and pictures.
  Values that would give your place away again are left out or rounded too: airmass is not in the tables, and barycentric times are given
  to 0.09 s, and serial numbers are cut from the names of cameras and telescopes. Things you type yourself, such as notes and names, are exported as you wrote them.
- One thing can still give your place away: the track of a satellite or of something else near the Earth. Its exact positions and times
  are the result itself, so they are in the candidate files and reports, and an expert could work out from them where you stood. Leave
  such findings out of what you share if that matters to you.
- To delete your name, your place and all saved copies of what was fetched, open Settings, Data storage. Your results stay. Backups, and
  reports and logs made earlier, are not changed by it.
- For your own use, a CSV report can hold everything: tick **Include my exact location and file paths** on the Reports page. It is off
  every time. Only tick it if you're not sharing the file.
- CSV and JSON files saved with an earlier copy of the application may hold your exact location or the folders of your files, which contain
  your Windows user name. Export them again before you share them.
- Error logs leave out folders as well. The one exception is `crash.log`, which can hold the folder the application is installed in.

## Run it from the source code

Double-click `Start JBAP.bat`. The first time it installs a private Python and the libraries into this folder (about 750 MB).

```
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt      (or: uv pip install -r requirements-dev.txt)
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe packaging\build.py --installer
```

- [docs/CONTRACTS.md](docs/CONTRACTS.md): how the code is divided, and its rules, including no invented astronomical data
- [docs/DESIGN.md](docs/DESIGN.md): rules of the interface
- [docs/PACKAGING.md](docs/PACKAGING.md): how the application and the installer are built and tested

The code was written with the help of Claude, an AI by Anthropic.

## Licence

Copyright (C) 2026 JB's Astro Program. This program is free software under the [GNU General Public License, version 3](LICENSE).
It comes without any warranty.

The maps, pictures, catalogues and recordings of others keep their own licences and credits: [docs/CREDITS.md](docs/CREDITS.md).
The installed application includes the licences of the libraries it uses.
