# Methods and limits

What each module does, and what it cannot tell you. The module texts and settings below are the ones shown in the application.

**Status: December 2026.** Checked by reading, derivation and arithmetic tests, and tried on **one night of real exposures**.
That is a first trial, not a validation: the share of real events that is missed is still unknown.

## What the first trial changed

Causes of false findings that were fixed:

- **Nebula.** Knots and filaments are in no star list, so they looked like moving or missing sources. Detections are now also compared
  with the light of the combined image, and every line is compared with other frames. A real object crossing a bright nebula
  is therefore harder to find than one on empty sky.
- **Focus.** Stars beside a nebula, a neighbour or the border seemed to change with the star width. If that explains at least half of the
  variation, the star is named in the notes instead of being reported.
- **Few stars.** The sharpness limit for cosmic rays and hot pixels needed 20 bright stars per colour position. It now pools all positions.
  Exposures with fewer than 20 suitable stars cannot be used for it.
- **Flicker.** Pixels that dip in a few frames were called cold. They jump both ways and are now called unstable.

## Common ground

- **Pixels.** Mono cameras: raw pixels. Colour cameras: the mean of the two real green pixels of each 2 x 2 cell, so half the
  resolution. Colours are never interpolated. Cosmic rays and sensor defects are searched on the raw pixels.
- **Blank border.** Cameras of observatories store a border that never saw light. If the header says which part to keep (TRIMSEC), the rest is left out on import, for
  calibration frames too, and a note says so. An entry that reaches outside the image, covers all of it or less than half is ignored, and so are files with a colour matrix. Files imported
  before version 3 keep their border until they are imported again.
- **Alignment.** Frames are matched by triangles of stars, including across a meridian flip. Brightness is always measured on the
  original, unaligned pixels. Aligned copies are used only for combined images and night-to-night differences.
- **Noise.** Photon noise, sky noise and, when the telescope aperture is known, scintillation. The camera gain comes from the header,
  or is estimated from the images and labelled as such.
- **Time.** Middle of the exposure, UTC. BJD (TDB) is added when the sky position is known. DATE-OBS is taken as the UTC start.
- **Thresholds** allow for the number of stars, pixels, lines or start times that were tried.
- **Hot pixels.** With five or more raw frames, light-curve points are flagged when hot pixels add more than the measurement error.
- **Rating.** High, medium and low describe how strong the evidence is. They are not probabilities.
- **Origin labels.** Observed (from the file), calculated, modelled (fitted), catalogue (from a public service), interpretation.

## Raw photos from DSLR and mirrorless cameras

**Not tried on real photos yet**, only on files with number patterns that show whether pixels, colours and settings arrive in the right place.
LibRaw unpacks them. Nothing is developed: no white balance, no brightening, no mixing of colours. From there on they are treated like FITS files.

- **Time.** The camera writes the time of its own clock, in local time. If the photo holds the offset from UTC, that is used. Otherwise the time
  zone of the computer is assumed and every exposure says so. A camera's clock can be off by minutes: set it before observing if times matter.
  Written shutter times are rounded ("30 s" can be 32 s), so the middle of the exposure can be off by about a second.
- **Kind of frame.** Taken from a folder called Lights, Darks, Flats or Bias. Otherwise a photo counts as a light frame.
- **Gain.** ISO is shown, but it is not electrons per count, so photon noise is estimated from the images, as for FITS files without a gain.
- **Stars that are too bright** are judged by the white level that LibRaw knows for the camera, or by many pixels sharing one highest value.
- **The camera may have changed the numbers already:** lossy compression, removal of hot pixels, or filtering of stars at long exposures. This can
  hide cosmic rays and disturb brightness. Lossless RAW with noise reduction switched off is best.
- **Not supported:** reduced sizes (sRAW, mRAW), colour DNG files, Fujifilm X-Trans sensors, JPEG.

## XISF files of PixInsight

**Not tried on files written by PixInsight yet.** Checked with number patterns after the XISF 1.0 specification, and with real exposures that another,
independent program had written as XISF: pixels, times and settings were the same as in the FITS files.

- **Read:** the first image of a file, one or three colours, whole numbers of 8, 16 and 32 bits and decimal ones of 32 and 64 bits, uncompressed or packed with
  zlib, LZ4 or Zstandard. A checksum in the file is compared. Masks beside the picture are left out. Not read: complex numbers, CIE L*a*b* colours,
  pixels kept in another file.
- **Time and settings** come from the FITS entries in the file, or from the XISF properties where such an entry is missing.
- **Position in the sky:** PixInsight's own solution is used, but only its flat part; the fine distortion of the optics is ignored. A position that is only there as FITS
  entries does not say from which side its rows are counted, so it could be upside down. It only serves as a start for finding the position from the stars.
- A picture with three finished colours counts as a stack, as with FITS, and takes no part in searches over time.
- **Sky positions** always need "Find sky positions". ASTAP gets a temporary FITS copy, which is deleted afterwards.

## Darks, flats and bias frames (optional)

Nothing needs them. Tried on one set of real bias and flat frames, of an observatory (TrES-3, January 2027); its darks had another exposure time and were refused. Real darks have not been tried, only files with number patterns that show whether the arithmetic is right.

- **What is done:** cleaned = (stored - dark) / flat + level of the dark. The level is added back so that values keep the scale of the file.
  This happens in memory whenever an exposure is measured or averaged. No file is changed, and no cleaned file is written.
- **Combining:** at least 3 single frames of a kind, at most 30 (spread evenly over the set). For each pixel the lowest and highest tenth are left out,
  at least one of each, and the rest averaged. Finished master frames made by other programs are not used.
- **Darks** must have the same camera, size, binning, gain, offset and exposure time (within 2 %), and a sensor temperature within 5 °C. A setting
  that one of the files does not record cannot be compared and is accepted. Darks are never scaled to another exposure time. Where none
  fit, bias frames take their place. Darks brighter than the exposure are refused.
- **Flats** must have the same camera, size, binning, filter and focal length (within 5 %). Of several days the nearest is used. They need darks
  of their own exposure time, bias frames, or at least the level of darks with the same gain. Overexposed or very dark ones are refused.
  Each colour of a colour sensor is handled apart, so colours do not change. A flat cannot know whether the camera was turned: that is up to you.
- **Left alone:** stacks, colour cubes, and files whose header says that another program calibrated them (CALSTAT).
- **Not cleaned:** the pictures in the image viewer, Blink and the close-ups show the stored pixels. The search for cosmic rays and the check of
  the sensor also look at the stored pixels, because they recognise sensor defects by comparing exposures.
- Clipped pixels are found before cleaning. The noise added by the calibration frames themselves is not part of the error bars.

## Camera and sharpness (version 1.4)

Each frame is measured for sky level and gradient, star size and shape, saturation, dimming, position and rotation, and is rated against the others of its group in the table of frames. The raw pixels of all frames from one camera are compared at fixed sensor positions: a pixel that is brighter or darker than its surroundings in frame after frame is a sensor defect, not a star. Only sensor defects are reported as findings; problems with the pictures themselves, such as poor focus or a bright sky, are not.

Needs at least 1 exposure.

| Setting | Default |
|---|---|
| Map sensor defects | on |
| Strictness of frame comparison | 1.0 |

## Cosmic rays (version 1.5)

Starlight is always blurred over several pixels, whereas a particle passing through the sensor leaves an unblurred spot or thin track. Every raw pixel is compared with its neighbours, each against the sky level of its own colour, and is kept when it is sharper than the sharpest stars of the same frame allow. Connected pixels are joined into events. An event that repeats at the same sensor pixel in other frames is a hot or unstable pixel; one that has a star at the same place in the sky is not a hit; one on a long streak belongs to a trail. Whatever lies on or right beside a saturated star is left out, because the cut-off core looks sharp. What remains was seen once, as a cosmic-ray hit would be. Natural radioactivity in the camera leaves identical marks.

Hits are listed from the most pixels to the fewest, whatever their evidence rating. The largest ones are chosen when there are more than the list holds.

Needs at least 1 exposure.

| Setting | Default |
|---|---|
| Minimum strength (sigma) | 6.0 |
| Noise events accepted per run | 1.0 |
| Most events listed as candidates | 50 |

## Naming a satellite

"Check catalogues" compares a trail with the known orbits of all satellites on that day (SatChecker, IAU CPS, from CelesTrak and Space-Track, since July 2019). Only the date is sent; the comparison is made on the computer with the exposure's plate solution, time and place. A satellite is a possible match when, while the shutter was open and the Sun shone on it, its path ran within the allowed distance of the middle of the trail and in the same direction to 1 degree. Allowed are 0.02 degrees plus the angle of three times (0.7 km + 0.5 km for every day between orbit and exposure) at its distance. Orbits may be 3 days old, 10 days for those far out. The moment inside the exposure is not known, so several satellites can fit. The shadow of the Earth is taken as a cylinder. The strength of the finding never changes.

Checked against SatChecker's own predictions for Greenwich on two evenings: 24 of 24 satellites were named, each as the only match among 32,000. Not checked yet on a real trail that a satellite is known to have made.

## Satellite trails (version 1.2)

Not part of the combined analysis unless it is ticked, because it takes a long time. A combined run says when it was left out.

Known stars are hidden and the light along every possible straight line is added up, so trails too faint to see in single pixels are found as well. The threshold takes the very large number of lines tried into account. Each trail is then followed to both ends on the original pixels and its width, brightness, fading and flashing are measured. The same place is checked in up to seven other frames, near and far in time, which separates a passing object from sensor defects, diffraction spikes, nebulae and galaxies. Weak lines that stay undecided are counted but not listed. Width, shape and parallel lines help to tell satellites, aircraft, meteors and cosmic-ray tracks apart.

Needs at least 1 exposure.

| Setting | Default |
|---|---|
| Detection threshold (sigma) | 7.0 |
| Accepted false lines per run | 0.01 |
| Shortest trail (raw pixels) | 200.0 |
| Most trails per frame | 8 |
| Fine search (slower) | off |

## Variable stars (version 1.4)

Every star is measured in every exposure with a circular aperture on the original pixels. Its brightness is divided by a weighted average of steady comparison stars, never including itself. A star is reported when it scatters clearly more than other stars of similar brightness and the changes follow a pattern in time, or are very large. Under thin cloud the scatter of all stars from one exposure to the next hides a slow change. So averages of a twentieth of the exposures (at least 5) are compared in the same way. A star that stands out only there must also change smoothly from one exposure to the next, and both must pass the limit that allows for the number of stars. Chosen on fourteen sets of exposures, where it added one star: SW Andromedae, which really varies. Each report is then checked against ordinary causes: airmass, focus, sky brightness, clouds, position on the sensor, neighbours, saturation and the choice of comparison stars.

Needs at least 8 exposures.

| Setting | Default |
|---|---|
| Faintest star to test (signal-to-noise) | 20.0 |
| Most stars to test | 1000 |
| False-alarm level | 0.01 |
| Fewest measurements per star | 8 |
| Search for periods | on |

## Planets of other stars (version 1.6)

Uses the same comparison-star photometry as the variable-star module. Boxes of many lengths are slid along every light curve while the star's normal brightness around the box is fitted at the same time. The depth is judged against the real, time-correlated noise, and the limit allows for the number of places tried. The same search for brightenings shows how often noise alone makes such shapes. Data covering several possible orbits are also searched for repeating dips. Each dip is checked against clouds, comparison stars, position, focus, airmass, sky, gaps, neighbours and saturation, and its shape is measured with a trapezoid. A dip is not a planet: eclipsing binaries and artefacts look alike and are always listed as alternatives. Other stars that dip at the same time count against a dip only if they are measured well enough to show one half as deep, and do so; with fewer than 10 such stars, all stars count. Airmass and sky brightness, which both follow the height of the star, count as one weakness and not two when each explains only part of the dip.

**Long dips.** A dip may fill up to three quarters of the longest unbroken observations. From 60 % on, little normal brightness is left to compare with, so that counts as a weakness.

**Uneven places on the sensor.** When the field drifts, each star crosses places where a little less light is measured, at its own time, so comparison stars cannot correct it. Pairs of exposures less
than 40 minutes apart are compared for the 100 best stars: if they differ more the further the field moved between them, the size and reach of that are fitted, and the depth is measured again with an error
that near places share. If less than 60 % of the depth is left, that is a weakness, and the rating is low when what is left is also below 5 times its error and the dip was seen only once. Differences of 0.5 % or more,
if larger than the scatter at one place, are said in the result. The reason was one real night (HAT-P-32, 2021-10-21, drift 25 x 50 px): four false dips of 2 to 4.5 %, two of them rated medium, kept 32 to 58 %. Known planets on
four other nights kept 91 % or more, or had too little drift to be tested. The limits were chosen on these nights. The planet of that night could not be found: at its calculated time nothing is seen, and a real dip on such a night would be rated low too.
Why the places differ is not known: the background of the sky shows only 0.2 % of it.

**Overexposed stars.** A star that is cut off at the limit of the camera cannot show a dip. Besides the limit in the files, the program looks for a peak that stops: if the brightest pixel
of the brightest star stays within 3 % in nine of ten exposures (20 or more), while the peaks of the next five stars change at least five times as much, that value is taken as the limit, and every star
that comes within 2 % of it counts as saturated. In very steady seeing, or when every star is cut off, this cannot be told. If the brightest star is overexposed, the result says so. This holds for variable stars too.
It was needed for one real night, in which the star stopped at 131 000 while the file named 154 000. Without that star among the comparison stars, two false dips in other stars were gone too.

Needs at least 15 exposures.

| Setting | Default |
|---|---|
| Faintest star to test (signal-to-noise) | 30.0 |
| Most stars to test | 600 |
| Least useful detection limit (percent) | 3.0 |
| Longest dip (hours) | 8.0 |
| False-alarm level | 0.01 |
| Search for repeating dips | on |
| Shortest period (days) | 0.4 |

## Asteroids and comets (version 1.7)

Every star that belongs to the fixed sky is removed from the list of detections in each exposure, together with sensor defects and the surroundings of saturated stars. The module then looks for detections in different exposures that lie on one straight path at one constant speed, using the exposure times. How many are needed depends on how many unexplained detections there are, so that chance alignments are unlikely. Each track is checked for sensor drift, missing detections, brightness and shape.

**Fainter objects (on, can be switched off, takes longer).** Asteroids too faint for any single exposure can show when all exposures of a night are added up along their
motion. The fixed sky is taken away from each exposure, what remains is turned into signal-to-noise, and no exposure counts more than 4 sigma, so that a flash or a hot pixel
cannot do it alone. The exposures are then added along every motion up to the limit, usually a thousand or more. With so many trials noise alone reaches high values, so the
limit follows from their number, and must also be 0.3 sigma above the best result of the same search for dark moving spots. Those cannot be real, so they show how high the leftovers of stars reach in these very exposures. A finding must
be there throughout the night, look like a point and not be fixed to the sensor. Its marks in the single exposures are calculated places, not detections, and there are no MPC lines for it.
Tried on two sets of exposures: in one nearly all findings were known asteroids, the other gave none, where an earlier version without the control for dark spots gave only false ones. Take those near the limit as noise until seen again.

Bright and dark spots are looked for in the same sums, and the exposures are prepared by several threads. On six nights this gave exactly the same findings as the slower way before it, in a sixth to two fifths of the time.

With little free memory the sums are made in strips from a temporary file of some hundred MB, which is deleted afterwards. They are the same sums. Only when the disk is
nearly full as well is the grid made coarser, and the result says so.

**Wide objects and tails.** Detection cuts a comet, or an asteroid with dust, into pieces now and then. A track that stays within the width of an object found already is not listed again. A fainter finding
joins a wide object (1.7 star widths or more) as a part of its tail if it moves with it to within a tenth of the speed, and if, with the exposures added up along that motion, light of 4 sigma or more
fills the way between them. Both are needed, since two asteroids can share their motion by chance. The object then says how far the tail reaches, and its width no longer lowers the rating. Tried on one
night only: Didymos after the impact of DART, where four pieces of the tail had been listed as objects of their own.

**Hot pixels.** A defect stays at one place on the sensor and only seems to move because the field drifts. A track is rejected if it stays within 2 px on the sensor, or within a tenth
of its apparent path up to 5 px, because a blurred defect is not measured at quite the same place every time. In both cases the path must be more than three times as long.

**Objects the telescope followed.** If a telescope tracks an asteroid or comet, the object keeps its place on the sensor like a defect, and the stars drift. It is told from a defect by three things: at least 15 exposures
show it, it is 0.6 to 1.7 times as wide as the stars, and it lies at least 1.5 times closer to a straight path in the sky than to one place on the sensor, since guiding is never perfect. Tried on Eros, which had been lost
before. With perfect guiding, few exposures, or too faint for single exposures, such an object is still lost.

**Leftovers among the fainter objects.** Two kinds are thrown out, and the result says how many:
- A weak spot of the sensor draws a track when the field drifts slowly or stops. Rejected if the track covers at most 10 star widths of the sensor and is at least 1.5 times brighter within half a star width of
  one place than elsewhere, by at least 3.5 sigma. On the two TrES-3 nights this caught all 26 such tracks. None of the 22 other faint findings of four nights, real ones as far as they were looked up, was lost.
- The glare of bright stars has arms, and these turn during the night on some mounts. Pieces of them go round the star. If at least four findings went round one of the 40 brightest stars, by 30 degrees or more and by the same angle
  to within 12, they are glare, and so is whatever went round such a star the same way closer in. In the night that showed this, 71 of 75 findings were glare; the other four were one known asteroid of magnitude 21.4, in four colours.
  A real asteroid passing that close to a bright star in such a night could be lost.

**One object, several pointings or filters.** Tracks in different exposures of one night become one finding if their speed and direction agree to within a tenth and each leads to the place of the other, to within 10 arcsec and a
twentieth of the way between them.

**Show it moving.** The Candidates page plays a found object with the stars held still, and saves it as a GIF. The pictures show measured pixels on one brightness scale, with hot pixels filled in from their neighbours: a pixel four times higher than the brightest one around it, which a star never makes. If the object
is fainter than 5 sigma in one exposure, neighbouring ones are averaged, and each picture says how many. From four exposures on, a value far above all others at its place is left out
of the average, as hot pixels and cosmic rays are. The circle is the calculated place on the straight path. The name comes from the catalogue check, only if a single known object fits, and as a possible match.

Needs at least 4 exposures, for fainter objects 10.

| Setting | Default |
|---|---|
| Faintest detection (signal-to-noise) | 7.0 |
| Fewest detections per track | 4 |
| Slowest motion (arcsec/min) | 0.1 |
| Fastest motion (arcsec/min) | 60.0 |
| Fastest motion without image scale (raw px/h) | 1000.0 |
| Accepted false tracks per session | 0.01 |
| Also search for fainter objects | on |
| Fastest motion for fainter objects (arcsec/min) | 1.2 |
| Most tracks to list per session | 50 |

## Flashes and new sources (version 1.2)

Within a night, every source is followed from exposure to exposure. One that is seen in a single block of frames and missing in the others, although it should have been visible, is measured again on the pixels of every frame. Between nights, the exposures of each night are averaged, aligned, brought to the same star width and brightness scale and subtracted. Star-like remains that are not explained by a star at the same place are reported. Sources of the opposite sign show how many of them could be false. Within a night, a source less than half as wide as the stars is left out and counted: real light is blurred as much as a star, hot pixels are not, and they seem to come and go when the telescope shifts once.

Needs at least 2 exposures.

| Setting | Default |
|---|---|
| Faintest detection in one exposure (signal-to-noise) | 7.0 |
| Threshold for differences (sigma) | 6.0 |
| Accepted false findings per comparison | 0.01 |
| Compare nights | on |
| Most findings to list per field | 30 |

## Anything unusual (version 1.4)

This module compares every frame with the others taken of the same field. It looks for stars that vary more than similar stars, detections that repeat at one place in the sky but are missing from the combined image, detections fixed to the sensor while the field moves, and unusually long structures. Each finding is a prompt for a specialist module, not a result in itself.

**Large galaxies and nebulae.** In single exposures a faint galaxy falls into long pieces that differ from one to the next. A long structure is therefore also compared with the combined image, and its place with the
outline (size, shape and angle from OpenNGC, inside the program, nothing is sent) of large known objects, a fifth larger than listed. The finding then says, for example, that it lies inside NGC 891 and whether it runs
the same way. It stays in the list, after those that nothing explains, because a supernova, an asteroid or a satellite in front of a galaxy is real. Smaller galaxies that are not in the list are only caught by the combined image.
Long detections whose centre lies in the outermost row or column are not listed, because those are often uneven; a note says how many.

Needs at least 1 exposure.

| Setting | Default |
|---|---|
| Minimum detection strength | 8.0 |
| Star scatter threshold | 5.0 |
| Minimum elongation | 4.0 |
| Most findings of each kind | 25 |

## How a run can end

Completed, not enough data, failed (a fault in the analysis), cancelled (stopped by the user) or interrupted (the process, the
application or the computer stopped). Only a completed run says anything about what is there. Reports on a whole dataset use the
latest completed run of each module, or its last attempt when none was completed.

## Rate of particle hits

Events of one frame closer than 50 raw pixels (less when events are dense) are counted as pieces of one particle, because far more
pairs lie that close than chance would give. The rate is compared with published totals, not with muons alone. Source: D. Groom,
"Cosmic Rays and Other Nonsense in Astronomical CCD Imagers": muons 0.6 to 0.9 and other events 0.4 to 2.2 per cm² per minute near sea level,
about half the muons for an upright sensor. Those CCDs had much thicker sensitive layers than a CMOS camera, so this is a rough comparison.

## Colour close-ups

Each pixel of a color camera measures one color. Close-ups therefore show the stored pixels in gray by default. The color option keeps the
stored value in its own color and fills in the other two with the mean of the nearest pixels that measured them. It is for looking at only: no
module uses it. A particle has no color of its own; it takes the color of the filter over the pixels it hit.

## What a star is: catalogue identity

Two questions are kept apart: which star is it, and is the change in your data real? A catalogue answer never changes the evidence label.

- **When:** after a run of the variable-star or transit module, if online lookups and automatic lookups are on, or on request. Answers are
  kept, so they stay readable offline.
- **Position:** the median over up to 25 plate solutions, with an error from their agreement. Catalogue positions are moved to the date of the
  exposure with their proper motion where it is known.
- **Asked:** Gaia DR3, AAVSO VSX, SIMBAD, and for dips the planet and candidate lists of the NASA Exoplanet Archive. The NASA lists are
  downloaded whole and searched on this computer.
- **Ambiguity:** the nearest entry is not simply taken. If several objects could be the star, all are listed and the match is called possible.
- **A service that does not answer** is named. It is never read as "not listed".
- **Classes:** known variable star, potential variable star, known exoplanet transit consistent, known exoplanet host with an unconfirmed event,
  potential exoplanet transit, possible catalogue match, unidentified. None of them means confirmed.

**Predicted transits.** For a known host the published period and mid-time are carried forward to the date of the exposures, and so is their
error, which grows with every orbit. The dip counts as consistent only if the time agrees within the errors, the errors are small enough for that
to mean something, and depth or duration agrees too. If the prediction has become too uncertain, the answer is that the times cannot be compared.
The light curve shows the predicted start, centre and end with their uncertainty behind the measured points.

Measurements more than 6 hours apart belong to different nights. Up to 30 nights get a graph each, all on one brightness scale; when most
nights have fewer than 4 points, or there are more nights, one time axis is used. This changes only the drawing, no measurement or search.

## Ordinary causes and corrections

Every variable star and dip gets a list of 14 ordinary causes, such as thin cloud, focus, tracking, hot pixels, neighbours and eclipsing
binaries. Each is "could explain it", "unlikely" (a test was made and passed) or "cannot tell". The rating and the list come from the same tests.

Brightness is divided by comparison stars in the same exposure. No trend, airmass, colour or position term is removed, because that could erase a
real change. The uncorrected counts, the comparison stars with their weights and a description of the steps are stored with each light curve.

## Sky positions without the ASIAIR's solution

The application reads the plate solution in the header. If there is none, "Find sky positions" on the Datasets page works it out from the stars, in one
of two ways. Settings, Analysis decides which is tried first; the other one is the backup. The files are only read, and the result is stored in the
database, marked as calculated.

**Built-in star matching.** The application comes with 4.4 million bright stars from Gaia DR3 (to magnitude 12.6, and to 13.5 away from the Milky Way,
at most 130 in a square degree). The brightest stars of the picture and of the sky within 3 degrees of the place in the file, then 10, are joined into
figures of four, whose proportions do not depend on direction or size. Places that several figures name are tested with all stars. An answer needs at
least 8 stars, 40 % of those that could agree, a probability of accident below 1 in 10^12, and pixels that are square to 1.5 %. If the picture
should hold fewer than 30 built-in stars and online lookups are allowed, Gaia's fainter stars around the place are fetched from VizieR. The estimated
error is 1.5 times the distance that 95 % of the matched stars stay below, and at least 3 pixels. It is a flat fit: the bending of a wide lens is not
corrected. For exposures in a dataset, the file must say roughly where the telescope pointed.

**Whole sky.** On the Deep Sky page, if nothing fits near the place in the file, or it names none, the whole sky is searched in overlapping pieces, with the brightest
60 stars of the picture first, then 120 and 250. This needs the size of the pixels, from the file or from its old position, to about 15 %.

**Checking positions from elsewhere.** Files can carry the position of another target. On the Deep Sky page a position from the file or from ASTAP is therefore compared with
the stars, under the same rules as an answer of the built-in matching; its middle may be off by at most 2 % of the diagonal. If it does not fit, the whole sky is searched.
A better answer replaces it, on this computer only, and the page says by how much the old one was wrong. If none is found, the old one is shown with a warning. With fewer
than 30 stars in the picture or in the list nothing can be said, and the position is used as it is. Tried on one picture given a position 94 degrees away. Positions of
exposures in datasets are not checked in this way.

**From few exposures.** Two exposures of each field are solved, the best one and the one furthest from it in time. If both agree within their errors,
the others get their position by lining up the stars they share, so dithering, drift and a turned camera are included. The error of lining up is added
to the estimate. Exposures that cannot be lined up, and all of a field whose two solutions disagree, are solved one by one.

**ASTAP**, a separate free program, may be more accurate, knows many more stars and can search the whole sky. Its estimated error is taken as 5 raw pixels.

Tried in December 2026 on three set-ups only, not validated: both ways agreed to a few arcsec, and none of about 580 star lists sent to a wrong place
in the sky was accepted.

## Joined nights

The same star is found in other datasets by its position, and only sets with the same filter and colour are used. Each set gives brightness relative to its own median, so the comparison stars that both sets share are used to bring them to one level. At least three are needed, and the level must be known to 3 %; otherwise the nights are shown each on its own level and the text says so. Tried on one public night cut in two: a step of 1.0168 came back as 1.0165. Two really different nights have not been tried.

## Reports to the AAVSO

The magnitude is the star's instrumental magnitude minus that of the comparison star, plus the comparison star's magnitude from the AAVSO chart, which the user types in. It is not transformed to a standard colour system (TRANS is NO). Flagged measurements are left out. The airmass is left out too, because it would tell where the observer lives. No file has been uploaded to the AAVSO yet.

## The Tonight page

Objects must stand above 30 degrees for at least one dark hour. They are sorted by points for the hours, the height, the moonlight (how full, how far away, and how much that kind of object suffers), the fit into the user's field, and how well known they are. The points are a rule of thumb chosen by us, not a measurement. Transits are listed only when all of them falls into the dark hours, eclipses when the faintest moment does. The clouds, if switched on, are Open-Meteo's forecast by the hour for the rounded place. They are shown beside the list and never change its order. An hour counts as clear below 30 % cloud.

## Pick a target and framing

The same objects and points as on the Tonight page. An object must stay above the chosen height, in the dark, for the chosen time. Emission nebulae, planetary nebulae and supernova
remnants count as dual-band or narrowband targets, since most of their light is in a few colours; everything else is broadband. How much moonlight such a filter keeps out is a rule of thumb.
The size of the picture comes from pixel size, picture size and focal length in the user's exposures, or from a camera in the list and a focal length. Mosaics overlap by 15 %.

## Distances of galaxies from SDSS
Many galaxies of GLADE+ have only a redshift estimated from colours, or none. The Sloan Digital Sky Survey (data release 16, about a third of the sky) is asked for the field. Its place and that of the
galaxy must agree within 6 arcseconds. A redshift measured in the galaxy's spectrum, without a warning by SDSS, replaces an estimate and fills gaps. It is freed from the Sun's own motion.
Distances measured without the redshift, and other measured redshifts, stay. A galaxy so near that its own motion hides the distance loses its estimate and says so: near M 101 these were mostly
parts of M 101 itself. An SDSS estimate from colours is used only where there is no distance at all, from redshift 0.1 on, and not if it contradicts another estimate.
Why 0.1: compared with measured redshifts, 71 of 75 such estimates between 0.05 and 0.08 were wrong by more than half in the Coma cluster, and 12 of 101 in two ordinary fields; from 0.12 on it was 4 of 426
in all fields. Asked without SDSS: nothing changes.

## Then and now

The old picture is a scanned photographic plate of the Digitized Sky Survey, the oldest there is for the place, mostly from the 1950s. It is redrawn on the user's picture with both sky positions, then
laid on more exactly with the stars that both show. The page says how many stars that were and how well they agree. It is for looking, not for measuring: the plate was taken in other
colours with another telescope, so a change of brightness means nothing.

"Colour" adds the plate in blue light of the same survey, laid on in the same way, if it was taken within three years of the red one. In the 1950s both were usually taken in the
same night. There was no green plate: green is the mean of the two. Each plate has its own black and white level, so the colours show differences within the picture and are not
calibrated. Marks that show in one colour only are often faults of a plate, or something that was there during one of the two exposures. Without a blue plate the picture stays black and white.

**Stars that moved.** Gaia lists which stars of the field move, and how fast. For the date of the plate and the date of your picture this gives two places for each. A star is marked only
if something was found within 2.5 arcseconds of both (for bright, burnt-in stars within a quarter of their width), the step between the two places found agrees with the expected one, and nothing
stands still at either place. The step shown is measured between the two pictures; the speed is Gaia's. Steps under 3 arcseconds, or under four times the scatter of the other stars, are left out.
Tried on three real pairs: plates of 1950 and 1997 around Groombridge 1830 (11 of 17 stars found, that star by 333 arcseconds, 332 expected), plates of 1950 and 1991 around Barnard's star (2 of 4),
and one amateur picture against a plate of 1951. With the motions turned in 17 wrong directions about 2 of 100 were still "found": so many marks may be chance. The missing ones are mostly
too faint or blended. In crowded or very wide fields the fast stars are asked for separately; if that fails, faint ones may be missing.

"Save" writes the part in view with the date of the plate and the date of your picture, drawn from the pixels of the file and not from those of the screen: as a GIF, at most
1600 pixels long and with 256 colours per picture, or as two PNG pictures, at most 3000 pixels long and with all colours. The plate itself has about 1 to 1.7 arcseconds per pixel.
The date of your picture is the date of observation in the file, or the one the camera wrote into a photo. Without either it is the oldest date of the file itself, which may be
the day of processing; the window says so. A date you type replaces all of them, and is kept for that picture. No file is changed.

## Sunspots in the user's own photo (Solar, My photo)
The edge is the circle on which the light falls most steeply, measured in ratios; at least 80 % of it must be found. The darker edge and thin cloud are divided out. A spot is at
least 5 % and 6 times the grain darker than its surroundings; spots within 7 degrees on the Sun are one group. Sizes are corrected for the slanted view. Blur and cloud make them too small.
A photo does not say where north is, or whether it is mirrored, so it is turned and mirrored until the groups agree best with the list of that day. Names are given only if the
agreement is at least 0.35 (of 1) and no other position that is about as good gives other names. With one or two groups this often fails, and no name is given.
**The date from the spots:** every day of the chosen years is compared in the same way, at four hours. It is a calculated suggestion, never a reading: one day is offered alone only with
three groups, an agreement of 0.6 and 0.12 more than the next day; otherwise up to four days are listed.
Tried on nine NASA pictures from 2016 to 2026, turned and partly mirrored, and one amateur frame through cloud, against 11 years of lists: the right day came first every time, but
only three times clearly enough to be offered alone. **Not tried:** photos before 2016, Greenwich lists, hydrogen-alpha pictures, more than 11 years at once.

## The user's own Moon photo (Lunar, My photo)

The round edge gives a first circle. The picture is turned and mirrored until its ground agrees with NASA's map, and the five likeliest ways are tried. Then many small
pieces are matched one by one with the map as it would be lit, in three rounds: tilt held, tilt gently free, tilt free. The fit gives place, size, turn, mirroring and
libration, so no date is needed. A photo is refused when fewer than 25 pieces, or less than 60 % of them, agree. The round edge, or part of it, has to be in the picture.

Where the Sun stood: the zone where it is 5 to 30 degrees high is drawn from NASA's heights for several positions and several amounts of blur, and compared with the photo.
Without clear shadows the answer is "not known", and no heights are given.

Heights: along three lines through each crater, away from the Sun, the ends of the shadow are taken where the light is half way between shadow and ground.
With the shadow s (an angle at the Moon's centre) and the Sun's height a at its end, the rim stands R (cos a / cos(a + s) - 1) above that end. Only shadows at least
10 pixels long, darker than 36 % of the ground beside them, and under a Sun of 2.5 to 12 degrees count. The error holds 1 degree for the Sun, 1.5 pixels for the length,
8 % and the spread of the lines; results with more than 40 % are left out. NASA's height between the same two places is shown beside it.

Tried on 2026-12-31: of seven NASA photos from the Space Station with nothing but the Moon in them six were recognised, and each was best matched by the day on which it was
taken, or was in good agreement with it. One, overexposed, was refused, and so were the photos in which the Earth fills most of the picture, and pictures of the Sun. These
photos are too small for heights. Weaker shadows, or a higher Sun, give heights up to twice too large, and are left out for that reason. Not tried: thin crescents, and photos
through a phone at the eyepiece.

A time in the file is checked against the tilt (within 2 degrees) and the Sun (within 5 degrees). If it does not fit, the nearest time that does within 15 days is named.

## Known limits

- **Variable stars:** a slow real change that follows airmass or sensor position closely is rated low, because it cannot be told apart.
- **Transits:** only the strongest dip of each star is reported. The repeating search covers the 30 best stars. A dip seen once is never
  rated above medium. It is rated low when one exposure makes more than a fifth of it, or when the star's brightness scatters at least twice as
  much during the dip as outside it, as with passing cloud (more than twice with few exposures, where chance does more). Both limits were chosen on five dips only, two of them of known planets. The shape is a trapezoid without limb darkening, so the planet-to-star size is approximate.
- **Satellites:** curved, very short or strongly defocused trails can be missed, and so can trails almost exactly along sensor rows or
  columns. A name is only a possible match, and only for satellites with a public orbit. Weak lines over a nebula or galaxy are not listed when too few frames can decide:
  "Show uncertain ones" on the Candidates page shows them.
- **Cosmic rays:** a hit on or right beside a saturated star is not reported. In a single exposure, or without alignment, a bright
  star that is not quite saturated can still look like a hit, because nothing can be compared.
- **Asteroids and comets:** only straight paths at constant speed. The search for fainter objects misses what is slower than about 3 star widths in a night, or behind bright stars and nebulae. MPC lines are drafts to check, not submissions.
- **Transients:** a source that lies on the path of a moving object found in the same analysis is merged with it. Events shorter than three frames are not reported. One night alone cannot reveal a supernova. Different filters or
  cameras are never compared with each other.
- **Few frames:** below about four frames, hot pixels cannot be recognised by their sensor position.
- **Hot pixels under a star** stay unseen when the telescope never moves between frames.
- **Sky coordinates** need a plate solution in at least one aligned exposure. Without one there are no catalogue matches.
- **Candidate numbers:** a finding is recognised again by its raw position in the exposures both runs share, or by its sky position. With
  neither in common it may be listed under a new number.
- **Memory:** combining 26-megapixel mono frames needs about 1 GB of free memory, colour frames about 0.3 GB.
- **Graphics card:** not used. There is no measured benefit yet.
- **A dip in other colours:** the same star is measured over the same box in exposures through other filters taken at the same time, or in the red and blue pixels of a colour camera (up to 200 exposures, up to five dips rated above low). A colour does not show the dip if its depth plus
  3 errors stays below half of it. It is different if the depths differ by more than 4 errors and by more than 35 %. Either lowers the rating to low. The same dip in all colours does not raise it, because two alike stars do that too. The errors are never smaller than the scatter of the other stars in the same box.
- **Report to the Minor Planet Center:** up to five exposures a night, the clearest of each fifth. The stars within 0.25 degrees are fitted to Gaia DR3, moved to the date, with a shift, turn and scale; at least eight are needed, with a scatter below 1 arcsec. The stated error is that scatter and the error of the centre
  (width / 2.355 / signal-to-noise) together. Magnitudes are in Gaia's G next to the same stars, without a colour correction; their scatter is in the error. Objects seen only in added-up exposures are not reported. The file is ADES PSV, version 2022.
- **About a known asteroid:** if a moving object fits exactly one known one, a box on the Candidates page shows its type, the calculated magnitude and distances of that night, size, once round the Sun, length of its day, discovery, and
  whether NASA/JPL lists it as near-Earth or potentially hazardous. All of it is from SkyBoT and the Small-Body Database, and none of it changes the rating. Finds looked up before version 3 show the box after a new lookup.
- **Size of a known asteroid:** the measured diameter in the NASA/JPL Small-Body Database, or else D = 1329 km / sqrt(p) x 10^(-H/5) from its absolute
  magnitude H, for reflecting p = 5 % to 25 % of the light. The distance is the one SkyBoT calculates for the time of the exposure.
- **Catalogues:** Gaia, VSX, SkyBoT and the lists of the NASA Exoplanet Archive were tried against the live services. SIMBAD answered
  single questions during development but was out of order when the finished lookup was tried. No match is never proof that an object is new.
- **Transit comparison and overlay:** checked with arithmetic only. No real transit has been compared yet.
- **Plate solving:** compared with the ASIAIR for a few exposures of one telescope only. A search without any known position is untested.
- **Light curves of stars that are not candidates:** “Open in viewer” centres on the star only in the reference exposure.
