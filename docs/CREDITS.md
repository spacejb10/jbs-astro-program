# Credits

First the maps of the planets, then what the Solar page and the Lunar page use.

# Maps of the planets

These maps come with the application, in `src/jbvbs/planetary/data/maps`. `tools/pack_planet_maps.py` makes them from the original files.
The application shows the same credits under Planetary, three dots, Map credits. Nothing was taken from Stellarium or other planetarium programs.

## Jupiter

- Hubble Space Telescope, OPAL programme, 11 to 12 December 2025 (cycle 32, rotation 2025a), filters F631N, F502N and F467M.
- Credit: NASA, ESA, A. Simon (NASA GSFC) and the OPAL team.
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on the [OPAL page](https://archive.stsci.edu/hlsp/opal).
- Source: <https://doi.org/10.17909/T9G593>
- Changed: the three filters put together as red, green and blue, contrast and colour strengthened, latitudes made planetocentric,
  one colour where there are no data (within about 10° of the poles).

This work used data acquired from the NASA/ESA HST Space Telescope, associated with OPAL program (PI: Simon, GO13937), and archived by the
Space Telescope Science Institute, which is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract
NAS 5-26555. All maps are available at <http://dx.doi.org/10.17909/T9G593>.

## Saturn

- Globe: Hubble Space Telescope, OPAL programme, September 2026 (cycle 33) and August 2025 (cycle 32), filters F631N, F502N and F467M.
  Credit, licence (CC BY 4.0), source (<https://doi.org/10.17909/T9G593>) and required words as for Jupiter.
  Changed: averaged along each latitude, because the rings and their shadow hide another strip each year; colour set to Saturn's natural pale gold.
- Rings: Cassini, 26 November 2008, natural colour, "A Full Sweep of Saturn's Rings" (PIA11142).
  Credit: NASA/JPL/Space Science Institute. Free to use with credit ([NASA](https://www.nasa.gov/nasa-brand-center/images-and-media/)).
  Source: <https://science.nasa.gov/photojournal/a-full-sweep-of-saturns-rings>
  Changed: one line of the picture, from the inside to the outside, matched to the known distances of the gaps.
  How much light each ring lets through is rounded from published averages, not taken from this picture.

## Mars

- Viking orbiters, coloured global mosaic (MDIM 2.1). Credit: NASA, JPL and the U.S. Geological Survey. Public domain.
- Source: <https://astrogeology.usgs.gov/search/map/mars_viking_colorized_global_mosaic_232m>
- Changed: made smaller, colour set closer to natural. The polar caps are as Viking saw them, not as large as they are today.

## The Moon

- Lunar Reconnaissance Orbiter camera, CGI Moon Kit. Credit: NASA's Scientific Visualization Studio, Ernie Wright; LRO, Arizona State University.
  Free to use with credit.
- Source: <https://svs.gsfc.nasa.gov/4720>
- Changed: made smaller.

## Mercury

- MESSENGER, global mosaic (PIA15063). Credit: NASA, Johns Hopkins University Applied Physics Laboratory, Carnegie Institution of Washington.
  Free to use with credit.
- Source: <https://photojournal.jpl.nasa.gov/catalog/PIA15063>
- Changed: made smaller and brighter, given a faint warm tint. The original is black and white.

## Venus

- Akatsuki, ultraviolet camera (365 nm), Longitude-Latitude Map Data v1.1, 24 to 27 December 2016. Credit: JAXA/ISAS, S. Murakami and others.
- Licence: Government of Japan Standard Terms of Use 2.0, which allows the same as CC BY 4.0.
- Source: <https://doi.org/10.17597/isas.darts/vco-00016>
- Changed: four pictures a day apart put together, the lighting taken out, the patterns toned down and given the pale colour that the eye sees.
  The clouds go around Venus in about four days and keep changing, so the pattern is never that of today.

## Uranus and Neptune

No map. Each is one plain colour, chosen after the published study of their true colours (Irwin and others, 2024).

# The Solar page

Nothing of this comes with the application. It is fetched while the page is open, if online lookups are allowed, and the same credits stand
under Solar, three dots, Credits. None of these organisations has checked or endorsed the application.

## Pictures of the Sun

- Solar Dynamics Observatory, "browse" pictures (HMI continuum and magnetogram, AIA 17.1, 19.3 and 30.4 nm).
- Credit: "Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams."
- Not copyrighted; use for non-commercial purposes and public education is encouraged ([data rules](https://sdo.gsfc.nasa.gov/data/rules.php)).
- Shown unchanged, with the numbers of the sunspot groups drawn over them.

## Daily lists of sunspot groups since 1874
- Royal Greenwich Observatory (until 1976), US Air Force and NOAA, collected and corrected by David Hathaway, https://solarcyclescience.com/activeregions.html
- NOAA's daily Solar Region Summary since 1996, kept by NOAA NCEI. Public domain.
- Fetched when a photo of the Sun is opened under Solar, My photo. Not part of the application.

## Sunspot groups, X-rays, flares, solar wind, magnetic storms, aurora

- NOAA Space Weather Prediction Center, <https://services.swpc.noaa.gov>. Public domain ([terms](https://www.weather.gov/disclaimer)).
- The words that explain the numbers are ours, not NOAA's.

## Orbit of the space station

- CelesTrak, T.S. Kelso, <https://celestrak.org>, from data of the US Space Force. Asked at most every two hours, as its
  [usage policy](https://celestrak.org/usage-policy.php) wants.
- Carried forward with [sgp4](https://pypi.org/project/sgp4/) for Python by Brandon Rhodes, MIT licence. It comes with the application.

## Used only in the tests

- Eclipse catalogue and path tables: "Eclipse Predictions by Fred Espenak, NASA's GSFC". Times for single places: US Naval Observatory.
  How the Sun stands: JPL Horizons. Orbit of the space station: NASA, Johnson Space Center.

# Test data of the star pages

- `tests/data/tess_*.fits`: shortened light curves of the TESS mission, NASA, from the archive MAST. Public domain.
- `sun_20240509.jpg`: the Sun on 9 May 2024, courtesy of NASA/SDO and the AIA, EVE, and HMI science teams, made smaller. `sunspot_groups_202405.txt`: David Hathaway's list
  (solarcyclescience.com). `sunspot_report_20240509.txt`: NOAA.
- `moon_2024-05-16.jpg` and `moon_2021-06-21.jpg`: the Moon from the International Space Station, NASA photos iss071e081873 and iss065e133389.
- `stars_that_moved.json`: places of stars measured on two plates of the Digitized Sky Survey (STScI), no pictures, and motions from Gaia DR3 (ESA, DPAC).
- `gaia_s_cnc.tsv`, `gcvs_rows.tsv`, `vsx_rows.tsv`, `deepsky_*.json`: short excerpts of catalogues, from VizieR (CDS, Strasbourg): Gaia (ESA, DPAC),
  the General Catalogue of Variable Stars, the AAVSO International Variable Star Index and the catalogues named inside.

# SDSS on the Deep Sky page
Redshifts of galaxies: Sloan Digital Sky Survey, data release 16 (Ahumada et al. 2020), from https://skyserver.sdss.org, fetched when an image is looked up. Funding for the Sloan Digital Sky Survey IV has
been provided by the Alfred P. Sloan Foundation, the U.S. Department of Energy Office of Science, and the Participating Institutions. www.sdss.org. `tests/data/sdss_m51.json` is a short excerpt.

# Sky pictures on the Deep Sky page
None of them is part of the app: each is fetched when it is needed and kept on that computer.

- **Then and now:** The Digitized Sky Surveys were produced at the Space Telescope Science Institute under U.S. Government grant NAG W-2166. The images are based on
  photographic data obtained using the Oschin Schmidt Telescope on Palomar Mountain and the UK Schmidt Telescope. The plates of the 1950s are from the National Geographic
  Society and Palomar Observatory Sky Survey (POSS-I), made by the California Institute of Technology with grants from the National Geographic Society. <https://archive.stsci.edu/dss/>
- **Framing:** the colour version of the Digitized Sky Survey by CDS and AAO, through the service hips2fits of CDS, Strasbourg.

# The Tonight page

- Galaxies, nebulae and clusters: OpenNGC by Mattia Verga, <https://github.com/mattiaverga/OpenNGC>, under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The file `src/jbvbs/planning/data/targets.json` is under the same licence.
- Changed: a selection of 474 objects, made by `tools/pack_targets.py`, with fewer columns, rounded positions and four names added or replaced.
- Transits and eclipses: the same lists as on the Sky events page.
- The towns in the place forms: GeoNames (cities15000, 2 January 2027), <https://www.geonames.org>, under CC BY 4.0, shortened to name, country and place; a few more from the time zone table of the tz database, public domain.
- The same objects are used by "Pick a target" on the Deep Sky page, with the direction in which they lie, also from OpenNGC.
- Clouds: weather data by [Open-Meteo.com](https://open-meteo.com), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Averages and words are ours.
  Its free service is for non-commercial use, which this application is.

# Built-in stars for finding sky positions

`src/jbvbs/catalogues/data/stars.npz`: places and brightnesses of 4.4 million stars from Gaia DR3, moved to 2025 with their own motions, made by
`tools/pack_stars.py`. This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by
the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)). Funding for the DPAC has been provided by
national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.

# Names of satellites

- Orbits: SatChecker, IAU Centre for the Protection of the Dark and Quiet Sky from Satellite Constellation Interference, <https://satchecker.readthedocs.io>,
  from CelesTrak and Space-Track. `tests/data/passes.json` holds twelve of them with its own predictions, `tests/data/forecast.json` one answer of Open-Meteo.

# The Lunar page

All of it comes with the application (33 MB in `src/jbvbs/lunar/data`, made by `tools/pack_moon.py`); nothing is fetched. The same
credits stand under Lunar, three dots, Credits. None of these organisations has checked or endorsed the application.

## Picture and heights of the Moon

- CGI Moon Kit, NASA's Scientific Visualization Studio, Ernie Wright and Noah Petro, <https://svs.gsfc.nasa.gov/4720>.
- Colours: pictures by the Lunar Reconnaissance Orbiter (LROC, Arizona State University). Heights: its laser altimeter LOLA (NASA Goddard).
- NASA media, free to use with credit ([guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)).
- Changed: only the side that can be seen from the Earth, 4552 x 4096 points, about 1.3 km each, and the heights a second time
  twice as fine. Heights are packed with a typical error of 2 to 3 m, at worst 42 m.

## Names, sizes, landing sites

- Names and sizes: Gazetteer of Planetary Nomenclature, IAU and US Geological Survey, <https://planetarynames.wr.usgs.gov>. Public domain.
- Depths and heights: measured by us from the height map above, not published values. They are rounded and called "about".
- Apollo landing sites: Wagner and others 2017, from pictures by the Lunar Reconnaissance Orbiter.

## Stars that the Moon can hide

- Bright Star Catalogue, 5th revised edition, Hoffleit and Warren 1991. It comes without a licence text; only its measured values are used, with credit.
- Proper names: IAU Working Group on Star Names, IAU Catalog of Star Names. IAU texts are under CC BY 4.0.

## Used only in the tests

- Phases, rising and setting: US Naval Observatory. How the Moon stands: JPL Horizons. Eclipses: "Eclipse Predictions by Fred Espenak,
  NASA's GSFC". Hidden stars: tables for 2026 by RASC and IOTA. Lunar X: Ian Musgrave, Astroblog.

# Raw photos from cameras

- Unpacked by [LibRaw](https://www.libraw.org) (LibRaw LLC, based on dcraw by Dave Coffin; LGPL 2.1) through
  [rawpy](https://pypi.org/project/rawpy/) (MIT licence). Camera settings read with [ExifRead](https://pypi.org/project/ExifRead/) (BSD licence).
  They come with the application.

# XISF files of PixInsight

- Read by the application itself after the public [XISF 1.0 specification](https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html) of
  Pleiades Astrophoto. No PixInsight code is used. Unpacked by [lz4](https://pypi.org/project/lz4/) and
  [zstandard](https://pypi.org/project/zstandard/) (both BSD licence), which come with the application.

# The Radio page
Nothing below is part of the app: each is fetched when the user asks for it, then kept on that computer with its date.

- **Solar bursts:** e-CALLISTO network, Institute for Data Science FHNW Brugg/Windisch, Switzerland. Free to use with credit. They ask to contact
  the hosts of a station before publishing with its data, so none of their recordings are in this project.
- **Hydrogen map and spectra:** HI4PI survey (HI4PI Collaboration, 2016, A&A 594, A116), from the copies at CDS, Strasbourg, licence ODbL 1.0.
  The profile server in Bonn is not used: its notice objects to automated traffic.
- **Pulsars:** ATNF Pulsar Catalogue (Manchester, Hobbs, Teoh & Hobbs, 2005, AJ 129, 1993), the official package. Its search form is not used,
  since robots.txt forbids that. **Pulse shapes:** EPN Database of Pulsar Profiles, Jodrell Bank, each with the paper it comes from.
- **Examples:** a meteor echo by Gary Mikitin, AF8A (Zenodo 10.5281/zenodo.17059059, CC BY 4.0); hydrogen by the Dwingeloo radio telescope, Stichting
  CAMRAS (10.5281/zenodo.10395914, CC BY 4.0); a pulse of the Crab pulsar by T. J. Dijkema, C. Fine and J. Hessels, CAMRAS
  (10.5281/zenodo.13143544, CC BY 4.0; the file itself says CC BY-SA 4.0); a solar burst from station Glasgow, e-CALLISTO.

## Used only in the tests
- `radio_meteor_250811_070600.wav`: the meteor echo above, unchanged. `radio_hydrogen_dwingeloo.csv`: the first ten spectra of the hydrogen above, with fewer digits.
- `radio_public.json`, `radio_published.json`: short excerpts of the public lists above and published values to compare with.

# Sizes of known asteroids
NASA/JPL Small-Body Database (ssd-api.jpl.nasa.gov/sbdb.api), Solar System Dynamics group, Jet Propulsion Laboratory. Asked only when a known asteroid fits.

# minstfarlig mode
`src/jbvbs/ui/assets/minstfarlig.gif` was made by JB. It shows the game Geometry Dash by RobTop Games, which owns the game and its graphics.
The licence of this application does not cover those graphics. The application has nothing to do with the game or its maker.
