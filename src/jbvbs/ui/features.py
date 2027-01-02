"""Everything the application can do, in plain words: what the search looks through, and what the tiles on Home list.

A new page or view belongs in here too; ``tests/test_finding.py`` fails when one is missing. Nothing here uses Qt.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from . import registry


@dataclass(frozen=True, slots=True)
class Feature:
    title: str
    page: str  # key in registry.PAGES
    about: str  # one line: what you get there
    words: str = ""  # other words someone may type
    args: dict[str, Any] = field(default_factory=dict)  # for Page.activate


def _view(title: str, page: str, view: str, about: str, words: str = "") -> Feature:
    return Feature(title, page, about, words, {"view": view})


def _module(title: str, key: str, about: str, words: str = "") -> Feature:
    return Feature(title, "analysis", about, words, {"engine": key})


FEATURES: tuple[Feature, ...] = (
    Feature("Home", "home", "The start screen, with a tile for each area", "start main menu overview"),
    Feature("Variables & Transits", "variables", "Import your exposures, run an analysis, see what was found, or open earlier data", "begin start here steps workflow exposures"),
    Feature("Previous analyses", "earlier", "All data you have analysed, the latest first: one click opens what was found", "earlier old past history last switch change dataset open again"),
    # your images
    Feature("Dashboard", "dashboard", "What was found in your exposures, how good the night was, and what to do next", "summary result overview quality night"),
    Feature("Import exposures", "datasets", "Open a folder of exposures: FITS files, XISF files from PixInsight, or raw photos from a DSLR. They are only read, never changed", "add load open files fits xisf pixinsight subs dslr mirrorless camera photos cr2 cr3 nef arw dng canon nikon sony lights asiair folder raw start", {"import_now": True}),
    Feature("Calibration frames", "datasets", "Optional: add darks, flats and bias frames when importing, or later with the three dots", "dark darks flat flats bias offset calibrate calibration dust vignetting hot pixels master clean"),
    Feature("Datasets", "datasets", "All exposures in a table. Exclude bad ones, sort them into sessions", "manage exclude delete rename session list subs frames header"),
    Feature("Rename or remove datasets", "datasets", "The Manage button lists all your datasets: rename them, remove some or all", "clear all delete data wipe reset test name manage empty clean start over"),
    Feature("Image viewer", "viewer", "One exposure at full size: zoom, brightness, and marks on what was found", "look picture photo zoom stretch pixel frame sub"),
    Feature("Blink", "blink", "Flick quickly through your exposures to spot clouds, trails, poor tracking and bad focus, and exclude those", "flick through flip bad subs frames clouds cull compare reject select sort play animation film movie slideshow exclude quality"),
    Feature("Timeline", "timeline", "When each exposure was taken, and in which ones something was found", "time when gaps night order"),
    Feature("Find galaxies and nebulae in my picture", "deepsky", "Open a stacked picture: every catalogued object in it, with its distance", "deep sky image label annotate identify object name distance galaxy nebula cluster quasar star stack tiff png jpeg xisf pixinsight messier ngc what is this furthest"),
    Feature("Then and now", "deepsky", "Open an image, then compare it with a photo of the same place from the 1950s: slide or blink between them, in black and white or colour, see which stars moved, and save the blinking as a GIF", "stars that moved moving fast star gif animation save export share video then versus now coloured old photo 1950s 1951 dss palomar expansion crab nebula grown moved compare history plate proper motion", {"view": "image"}),
    Feature("Fly through my picture", "deepsky", "Open an image, then fly into it past its stars at their real distances, and save the flight as a video", "3d fly through flight video clip mp4 tiktok animation travel stars distance depth space journey zoom gaia parallax movie"),
    Feature("Pick a target", "deepsky", "Choose a galaxy or nebula by height, type, filter and size, and see it in the frame of your camera", "target finder framing frame field of view fov camera sensor telescope focal length mosaic dual band narrowband broadband emission planetary nebula galaxy height altitude rotation plan", {"view": "targets"}),
    _view("Messier collection", "deepsky", "messier", "All 110 Messier objects: those you photographed with your own picture, what to get next, and all of it as one picture", "messier catalogue list m1 m31 m42 110 collect checklist progress marathon complete missing"),
    # find what changed
    Feature("Run an analysis", "analysis", "Search your exposures with one module, or with several at once", "search scan start detect modules engine", {"view": "modules"}),
    _view("All runs of this dataset", "analysis", "runs", "Earlier analyses and what they found", "history old results log"),
    _module("Find asteroids and comets", "moving_object", "Faint objects that move in a straight line", "moving object minor planet"),
    _module("Find variable stars", "variable_star", "Stars whose brightness changes more than that of similar ones", "brightness change pulsating eclipsing"),
    _module("Find planets of other stars", "transit", "Small dips in starlight, like those of a planet crossing its star", "exoplanet transit dip"),
    _module("Find flashes and new sources", "transient", "Something that is there for only part of a session, or on one night and not on another", "transient nova supernova new star event"),
    _module("Find cosmic rays", "cosmic_ray", "Particles that hit the sensor", "radiation muon particle hit pixel"),
    _module("Sensor defects and star sizes", "forensics", "Hot, dead and unstable pixels of the camera, and the star size and sky of every exposure", "image forensics quality hot pixel bad blurry star size sky glow dust clouds cloudy"),
    _module("Look for anything unusual", "discovery", "Scans everything, and names the module to use next", "discovery mode odd strange"),
    _module("Find satellites", "satellite", "Straight trails in single exposures, and what could have made them. Takes a long time, so tick it yourself on the Analysis page", "trail streak starlink aircraft plane meteor iss line name identify which"),
    Feature("Candidates", "candidates", "Judge each finding: its evidence, and what else it could be", "review finding result confirm dismiss not real false wrong uncertain group maths catalogue check simbad gaia"),
    Feature("See a found object move, and save a GIF", "candidates", "Pick a moving object, then Show it moving: the stars stand still, and it can be saved with its name and speed", "animation clip film movie asteroid comet"),
    Feature("Report to the Minor Planet Center", "candidates", "Pick a moving object, then Report to the Minor Planet Center: saves its exact places and magnitudes as a file to upload", "mpc ades astrometry asteroid comet observatory code position submit psv"),
    Feature("Light curves", "lightcurves", "Brightness of a star over time, over several nights, folded on a period, or with a predicted transit", "join nights combine merge several nights separate graph each night gap days aavso report graph plot magnitude period phase airmass csv export"),
    Feature("Reports", "reports", "Write what was found as a web page, a PDF or tables", "export pdf html csv save share print"),
    # the sky
    Feature("What to shoot tonight", "tonight", "Galaxies, nebulae, clusters, planets and changing stars that are well placed tonight, best first", "tonight plan planner target best object moon field framing telescope imaging suggest what to photograph up now messier weather clouds cloudy forecast clear"),
    Feature("When stars and planets change", "events", "Predicted times of known variable stars and planet transits. Filter by date, time of day, dip, magnitude, and started or not", "filter date hours percent magnitude started happening now sky events calendar variable eclipse algol exoplanet transit tonight predict aavso"),
    _view("Which planets are up", "planetary", "planets", "Worth a look tonight or in the next 30 days, and why", "what's up tonight visible see planning rise set"),
    _view("Jupiter: moons and Red Spot", "planetary", "jupiter", "Its moons, their shadows and the Red Spot, at any time", "io europa ganymede callisto shadow transit great red spot grs"),
    _view("Saturn and its rings", "planetary", "saturn", "How the rings are tilted, and where its moons are", "titan ring"),
    _view("Mars", "planetary", "mars", "Which side faces you, as a globe with a real map", "syrtis olympus polar cap opposition"),
    _view("Venus", "planetary", "venus", "Its phase and size", "crescent phase"),
    _view("Mercury", "planetary", "mercury", "Its phase and size", "phase"),
    _view("Uranus", "planetary", "uranus", "Its size, colour and tilt", ""),
    _view("Neptune", "planetary", "neptune", "Its size, colour and tilt", ""),
    _view("The Moon's face at any time", "planetary", "moon", "A globe with a real map, turned as you see it", "phase"),
    _view("Oppositions and close pairings", "planetary", "coming", "When planets are at their best, and when they meet", "coming up conjunction opposition elongation closest best"),
    _view("The Moon tonight", "lunar", "tonight", "Its phase, when it rises, and the best craters to look at", "phase moonrise moonset crater terminator full new"),
    _view("Map of the Moon", "lunar", "moon", "Zoom, search a crater, and see its shadows at any time", "crater sea mare apollo landing name mountain tycho copernicus"),
    _view("Names on my own Moon photo", "lunar", "mine", "Open your photo of the Moon: names its craters and seas, and measures heights from the shadows", "moon picture label identify crater mountain height shadow depth open annotate"),
    _view("Moon events and lunar eclipses", "lunar", "coming", "Eclipses, Lunar X and V, stars and planets behind the Moon", "coming up lunar x v occultation hidden libration supermoon"),
    _view("Dark hours without the Moon", "lunar", "dark", "A month of nights, and how long each is really dark", "calendar moonlight astronomical darkness twilight plan imaging night dark sky"),
    _view("The Sun now", "solar", "now", "The latest NASA pictures, with numbered sunspot groups", "sdo picture live photo"),
    _view("Sunspots", "solar", "spots", "Each group: how large, how likely to flare, and when it turns out of view", "sun spot region group"),
    _view("Sunspots in my own photo", "solar", "mine", "Open your photo of the Sun: finds and names its sunspots, and can work out the date it was taken", "sun spot picture label identify date when taken old measure group open"),
    _view("Flares and aurora chance", "solar", "activity", "X-rays from the Sun, the solar wind, and the chance of northern lights", "activity storm kp aurora borealis space weather flare wind"),
    _view("Sunrise, sunset and the Sun's tilt", "solar", "today", "The Sun at your place today, and which way up it is", "today twilight noon height day length"),
    _view("Solar eclipses", "solar", "eclipses", "The next ones, and what you would see from your place", "sun eclipse partial total annular"),
    _view("ISS in front of the Sun", "solar", "station", "When the space station crosses the Sun, and where to stand", "international space station transit pass"),
    _view("Meteor showers and radio storms", "radio", "on", "When meteors come, when Jupiter may be heard, and what is up for a radio", "meteor shower perseids geminids quadrantids shooting star jupiter storm radiant peak"),
    _view("Radio bursts of the Sun", "radio", "sun", "Recordings from radio stations around the world", "solar burst callisto recording"),
    _view("Hydrogen map of the sky", "radio", "gas", "Click anywhere to see how much gas there is and how fast it moves", "milky way 21 cm hi4pi gas speed"),
    _view("Pulsars", "radio", "pulsars", "Search them, see their pulse, and hear how fast they turn", "crab vela sound listen neutron star"),
    _view("Open my radio recording", "radio", "mine", "WAV, IQ, CSV or FITS. Count meteor echoes, find the hydrogen line, or try an example", "my data sdr rtl sigmf waterfall spectrum interference meteor echo hydrogen line example"),
    _view("Beginner's guide to radio", "radio", "guide", "What you can receive with nothing, a USB radio, a wire or a small dish", "start help antenna dish learn"),
    # settings
    _view("Change the colours", "settings", "appearance", "Ten themes, dark and light", "theme color colour colors appearance look dark mode light oled contrast midnight night red telescope classic retro grey journal logbook instrument workbench font"),
    _view("Change my name", "settings", "appearance", "The name in the greeting on Home", "greeting user"),
    _view("Set my place", "settings", "analysis", "Where you observe from. It stays on this computer", "location site latitude longitude coordinates where telescope aperture"),
    _view("Turn on online lookups", "settings", "catalogues", "What may be asked online, and exactly what is sent", "internet network privacy offline catalogue gaia simbad connection"),
    _view("Speed and memory", "settings", "performance", "How much of the computer an analysis may use", "slow fast heat hot cpu ram performance processor"),
    _view("Where my data is kept", "settings", "storage", "The folder with your results, and how much room it takes", "storage disk space folder backup cache clear"),
    _view("Delete my name and place", "settings", "storage", "Also the saved copies of what was fetched. Your results stay", "privacy forget erase remove location cache personal"),
    _view("Look for a new version", "settings", "application", "Update the program, or choose whether it looks by itself", "update upgrade newer latest github download release check"),
    _view("Words explained", "settings", "application", "Magnitude, comparison star, FWHM and others, in one sentence each", "glossary help meaning what is magnitude arcminute comparison check star scatter fwhm airmass role definition"),
    _view("Keyboard shortcuts", "settings", "application", "Also the version, the log files and Restore defaults", "keys hotkey help version reset about"),
)  # fmt: skip


def shown() -> list[Feature]:
    """Those whose page exists, in the order of the menu."""
    order = {p.key: i for i, p in enumerate(registry.PAGES)}
    return sorted((f for f in FEATURES if registry.has(f.page)), key=lambda f: order[f.page])


def where(f: Feature) -> str:
    e = registry.entry(f.page)
    return "" if e is None or e.title == f.title else e.title


SMALL = frozenset("a an and are at be can do does for how i in is it me my next of on or see show the there to was what when where which will with you".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))


def _fit(word: str, f: Feature, close: bool) -> int:
    """How well one typed word fits, 0 when it does not."""
    best = 0
    for text, worth in ((f.title, 8), (f.words, 5), (where(f), 4), (f.about, 2)):
        for w in _words(text):
            if w == word:
                best = max(best, worth + 2)
            elif w.startswith(word) or (len(w) > 3 and word.startswith(w) and len(word) - len(w) <= 2):  # also "craters" for "crater"
                best = max(best, worth)
            elif close and len(word) > 3 and (alike := difflib.SequenceMatcher(None, w, word).ratio()) >= 0.8:
                best = max(best, worth // 2 + (alike >= 0.88))
    return best


KINDS = frozenset("galaxy galaxies nebula nebulae cluster clusters star stars".split())
PLANETS = frozenset("mercury venus mars jupiter saturn uranus neptune moon sun".split())


def objects(typed: list[str]) -> list[Feature]:
    """Galaxies, nebulae and clusters by name or number: "orion", "m31", "ngc 7000". The best known first."""
    from ..planning import tonight

    joined = "".join(typed)
    if len(joined) < 2 or joined in PLANETS or set(typed) <= KINDS or not registry.has("deepsky"):
        return []
    found = []
    for t in tonight.targets():
        numbers = ["".join(_words(n)) for n in (t.name, t.other) if n]
        name = _words(t.common)
        if joined in numbers:
            worth = 0
        elif t.common and all(len(w) > 2 and any(n.startswith(w) for n in name) for w in typed):
            worth = 1
        else:
            continue
        found.append((worth, t.name not in tonight.FIRST, -t.fame, t))
    return [Feature(t.title, "deepsky", f"{t.kind}. When it is up tonight, and how it fits your camera", args={"view": "targets", "find": t.name})
            for *_, t in sorted(found, key=lambda q: q[:3])[:6]]  # fmt: skip


def search(text: str) -> list[Feature]:
    """Best first, objects in the sky before functions. Every word has to fit; small words such as "the" are left out, and small typing mistakes are forgiven if nothing else fits."""
    typed = _words(text)
    typed = [w for w in typed if w not in SMALL] or typed
    everything = shown()
    if not typed:
        return everything
    sky = objects(typed)
    for close, need in ((False, len(typed)), (True, len(typed)), (True, max(1, len(typed) - 1))):
        found = []
        for f in everything:
            fits = [_fit(w, f, close) for w in typed]
            if sum(x > 0 for x in fits) >= need:
                found.append((-sum(fits), f))
        if found:
            best = [f for _, f in sorted(found, key=lambda q: q[0])]
            return [*sky, *(best if need == len(typed) and not (close and sky) else [])] if sky else best
    return sky


__all__ = ["FEATURES", "Feature", "search", "shown", "where"]
