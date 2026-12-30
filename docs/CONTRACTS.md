# Contracts between modules

Read `src/jbvbs/core/models.py`, `src/jbvbs/imaging/types.py` and `src/jbvbs/engines/base.py` first:
they define every shared structure and the conventions (0-based pixels, RAW vs analysis coordinates,
UTC, None/NaN for missing). This page lists the functions each module must expose.

## Layers (imports only go downwards)
`ui` -> `worker` -> `engines`, `reporting` -> `photometry`, `catalogues` -> `imaging` -> `ingest` -> `core`.
Only `ui` may import Qt. `core` may not import numpy. `ui` may import `ingest.reader`, `ingest.raw`,
`imaging.display`, `imaging.types`, `imaging.blink`, `imaging.products.saved_alignment`, `reporting` and `catalogues.links`; everything
else goes through jobs. The two for Blink only read, and run in a background thread, never in the interface thread.

## Non-negotiable scientific rules
1. Never write to, rename or move a user's exposure (FITS or raw photo). Open read-only.
2. No synthetic astronomical data anywhere: no fake FITS exposures, star fields, light curves,
   injected transits or trails, sample candidates or demo reports. That includes tests, docstrings,
   screenshots and scratch scripts. Tests may use plain arithmetic: hand-worked numbers, coordinate
   geometry, header keyword dictionaries, small integer arrays for array-shape helpers, files with
   plain number patterns to test reading (`tests/test_raw_photos.py`), empty input.
   Never feed made-up arrays to a detector to see whether it "finds" something.
3. No claim that anything was validated on data. Say "tried on one night, not validated", and name what was never tested.
4. No interpolation of missing measurements. Gaps stay NaN/None. Flagged points are kept and flagged.
5. Carry uncertainties. Label provenance. Offer alternative explanations. Never say "discovery" or
   "confirmed"; use "possible", "candidate", "consistent with".
6. A candidate's Quality describes strength of evidence with stated reasons, not a probability.
7. State each threshold and its justification in a comment or in `Candidate.method`. Account for the
   number of trials (stars x periods, pixels) when setting significance thresholds.

## ingest
* `ingest/headers.py`: `parse_header(header: Mapping, path: str) -> Exposure`. Pure function. ASIAIR first,
  tolerant of others (NINA, SharpCap, Siril, ASIStudio). Problems go in `issues`, never raise.
* `ingest/reader.py`: `read_exposure(path) -> Exposure` (header + content id, no pixel load);
  `read_raw(exposure) -> np.ndarray` native-endian stored ADU with BZERO/BSCALE applied, shape (h,w) or
  (3,h,w); `read_plane(exposure, plane=None) -> Frame`. Raise `FitsReadError` with a helpful message.
* `ingest/scanner.py`: `import_paths(store, dataset_id, paths, recursive, settings, progress, cancelled) ->
  ImportSummary(added, duplicates, relinked, failed: list[tuple[path, reason]], warnings)`; groups new
  exposures into sessions by time gap.

* `ingest/calibration.py`: `prepare(store, dataset_id, progress, cancelled) -> Outcome` combines darks, flats and bias frames into the folder
  `calibration` of the application data and writes `Exposure.calibration`; `apply(raw, exposure)` is called by `read_plane` only. `read_raw`
  always gives the stored pixels. Anything kept on disk that depends on measured pixels is named with `Exposure.pixels_id`, not `content_id`.

## imaging
* `imaging/products.py`: `ProductStore(settings, cache_dir, store, cancelled)` with
  * `frame(exposure, plane=None) -> Frame` (most recent one kept; caller may not modify in place)
  * `products(exposure) -> FrameProducts` (disk cached)
  * `ensure(exposures, progress) -> dict[int, FrameProducts]` in parallel within the memory limits;
    unreadable frames are left out and listed in `failures: dict[int, str]`
  * `groups(exposures) -> list[FrameGroup]`
  * `register(group, progress) -> dict[int, FrameProducts]` fills `transform` and `group.reference_id`
  * `master(group, progress) -> Master` (streamed, cached)
  * `photometry(group, progress) -> PhotometrySet` delegates to `photometry.measure.build_photometry`
  * `sky(exposure) -> astropy WCS | None` celestial WCS of the raw frame if the header has one
  * `close()`
* `imaging/registration.py`: `apply_transform(T, x, y) -> (x, y)`, `invert(T)`.
* `imaging/background.py`: `estimate(data, mask) -> (median, rms, mesh, rms_mesh)`,
  `full_map(mesh, shape) -> np.ndarray`.
* `imaging/warp.py`: `warp_to_reference(data, T, shape, fill=nan) -> float32` for images used in detection only,
  never for photometry.
* `imaging/detector.py`: raw-pixel sharpness test, per-pixel persistence over frames (`SensorSurvey`), cached.
  Shared by cosmic-ray and forensics engines. Works in RAW pixels.
* `imaging/display.py`: `stretch_to_u8(raw, bayer, max_side) -> DisplayImage` for the viewer (display only). `levels_of(linear) -> Levels`
  freezes black, white and sky level of each colour; `stretch_to_u8(..., levels=)` and `render(linear, levels)` apply them to another exposure.
* `imaging/blink.py`: `PictureLibrary(cache_dir, limit_gb).get(exposure, wanted) -> Reduced | None`: small copies for flicking through, kept
  on disk before the stretch, so other levels need no file (`Reduced.picture(levels)`). Display only, never measured.
* `imaging/products.py`: `saved_alignment(cache_dir, limit_gb, exposures, wanted) -> {exposure id: 3x3 raw -> raw}` of an earlier
  analysis. It never aligns anything itself.

## photometry
* `photometry/measure.py`: `build_photometry(group, products: ProductStore, settings, progress) -> PhotometrySet`
* `photometry/differential.py`: ensemble solution with error propagation.
* `photometry/timing.py`: `airmass(...)`, `to_bjd_tdb(jd_utc_mid, ra, dec, site) -> array | None`. BJD needs a
  position; without a site use the geocentre and say so. Must work offline (no IERS download).
* `photometry/lightcurve.py`: `make_lightcurve(phot, star_index, group, products) -> LightCurve`
* `photometry/variability.py`, `photometry/period.py`: statistics and Lomb-Scargle.

## engines
One file each, class name as in `engines/registry.py`.
`engines/faint_movers.py`: adding up along motions, numpy only, `search(maps, slow, fast) -> Outcome`; used by `engines/moving.py`.
`engines/combine.py`: `merge_duplicates(store, dataset_id, parent_run_id)`.

## catalogues
* `catalogues/crossmatch.py`: `crossmatch_candidates(store, candidate_ids, settings, progress) -> dict`; adds
  Evidence with provenance CATALOGUE. Respects `settings.online_enabled`; cached results work offline.
* `catalogues/passing.py`: `orbits(client, jd)` (one download per night, kept in the cache), `compare(orbits, trail, lat, lon, elevation) -> Match`. The result
  is stored by `crossmatch.py` in `extra["satellites"]`; never store the distance to the satellite, it tells the place.
* `planning/forecast.py`: clouds from Open-Meteo, `fetch(store, settings, site)`, only with `settings.weather_enabled`. The only request that holds a place (0.1 degrees).
* `catalogues/survey.py`: sky pictures, `colour(client, ra, dec, degrees)` and `oldest(client, ra, dec, arcmin) -> Plate`; only a place in the sky is sent. Kept in the data folder.
* `catalogues/links.py`: `links_for(ra_deg, dec_deg, jd) -> list[(label, url)]`, no network.

## reporting
* `reporting/build.py`: `write_report(store, job: ReportJob, progress) -> Path`
* `reporting/figures.py`: matplotlib figures; `reporting/interactive.py`: self-contained offline HTML plot.
* `reporting/lightcurves.py`: `export_lightcurves(curves, path, fmt)` for csv/png/html/pdf.
* `core/updates.py`: the only way to ask for and fetch a new version. Sends nothing about the user or this copy; an installer is started only if its size
  and SHA-256 are those GitHub states.
* `core/privacy.py`: what may leave the computer. Every export and log passes its texts through `clean`, sites through `coarse` and light
  curves through `curve`. Only `ReportJob(exact=True)` with CSV skips it. A new export must be added to `tests/test_privacy.py`.

## Working rules
* The application has to stay usable on a laptop with 8 GB: `tools/quiet.py` runs pytest, ruff and pyright at low priority.
* Python 3.13, type hints, line length 110, short docstrings that say why.

## Identification (Dec 2026)
Catalogue identity and the evidence in the user's own data are two separate assessments. Nothing found in a
catalogue changes `Candidate.quality`. All of this lives in `Candidate.extra`, so the database schema stays at 1.

`extra["identity"]`, written by `catalogues/crossmatch.py` for variable stars and transits, rules in `catalogues/identity.py`:
```
{"class": one of identity.CLASSES, "headline": short sentence, "reasons": [sentence, ...], "checked": iso UTC,
 "star": best name or None, "names": [other designations], "gaia": id or None,
 "position": {"ra","dec","error_arcsec","n_solutions","note"},
 "answered": [service key], "missing": [{"service": name, "why": text}],
 "matches": [{"service": display name, "name","identifier","kind","separation" (arcsec),"reliable": bool,"doubts": [text],
              "type","type_text","period_d","url","fetched" (iso),"facts": [[label, text], ...]}],
 "transits": [comparison, ...]}      # from catalogues/ephemeris.py, best match first; transits only
```
Classes and labels, in `identity.LABELS`: known_variable, potential_variable, possible_match, unidentified, incomplete
(a needed catalogue did not answer: never read as "not listed"), known_transit, known_host, potential_transit.

A comparison (JSON-safe dict made by `ephemeris.compare_host / compare_toi(...)`):
```
{"planet","verdict","summary","reasons":[...],"warnings":[...],"reference","reference_url","source",
 "mid_bjd_tdb","mid_jd_utc","sigma_d" (1 sigma, None = not published),"duration_d","duration_err_d","depth" (fraction),"depth_err",
 "period_d","epochs","timing_diff_d","timing_diff_err_d","observed":{"mid_bjd_tdb","mid_err_d","depth","depth_err","duration_d","duration_err_d"},
 "coverage" (0..1 of the predicted window),"n_in","before_h","after_h"}
```
verdict: consistent | inconsistent | insufficient_coverage | uncertain_ephemeris | not_predicted | no_ephemeris | not_transiting.

`extra["checks"]`, written by the engines through `photometry/explanations.py`: the ordinary causes that were looked at,
`[{"cause": text, "result": "unlikely" | "possible" | "not_tested", "why": text with numbers}]`.

`extra["transit"]` additionally holds `mid_err_d`, `duration_err_d`, `depth_err` (None when unknown).

`Exposure.solution` is a plate solution made by this application. `imaging.products.celestial_wcs` prefers a valid header
solution and falls back to it. `ingest/platesolve.py`: `find_astap(settings) -> Path | None`,
`solve_dataset(store, dataset_id, settings, progress, cancelled, own) -> {"solved": n, "already": n, "failed": [[file, reason]], "messages": []}`.
`own(exposure, position) -> (solution | None, reason)` is the built-in way, `catalogues/solver.py`, handed in by the worker because `ingest` may not
import it. The worker calls `catalogues/skies.py`, which solves two exposures of
each group and carries the rest over from the alignment (`ProductStore.register`); such a solution also has `"from"`: file name. `Settings.solver`: `"own"` or `"astap"` first. The stars are in `catalogues/data/stars.npz`, made by `tools/pack_stars.py`.
