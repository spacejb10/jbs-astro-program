"""How a planet looks from the Earth: direction, size, phase, tilt, the side that faces us, and where its moons are."""

from __future__ import annotations

from dataclasses import dataclass

import erfa
import numpy as np

from . import theory as th

# Equatorial radius (km), polar over equatorial radius, and the IAU rotation model (Archinal et al. 2018): pole (right ascension,
# declination, and their change in a century), prime meridian at J2000 and its turn in a day. Jupiter: System II.
BODIES: dict[str, tuple[float, float, tuple[float, float, float, float], tuple[float, float]]] = {
    "mercury": (2440.53, 1.0, (281.0103, -0.0328, 61.4155, -0.0049), (329.5988, 6.1385108)),
    "venus": (6051.8, 1.0, (272.76, 0.0, 67.16, 0.0), (160.20, -1.4813688)),
    "mars": (3396.19, 0.99411, (317.68143, -0.1061, 52.88650, -0.0609), (176.630, 350.89198226)),
    "jupiter": (71492.0, 0.93513, (268.056595, -0.006499, 64.495303, 0.002413), (43.3, 870.270)),
    "saturn": (60268.0, 0.90204, (40.589, -0.036, 83.537, -0.004), (38.90, 810.7939024)),
    "uranus": (25559.0, 0.97707, (257.311, 0.0, -15.175, 0.0), (203.81, -501.1600928)),
    "sun": (696000.0, 1.0, (286.13, 0.0, 63.87, 0.0), (84.176, 14.1844)),  # as used by solar/sun.py, which allows for its light
    "neptune": (24764.0, 0.98292, (299.36, 0.0, 43.46, 0.0), (249.978, 541.1397757)),
}
SYSTEM_III = (284.95, 870.5360000)
RINGS_KM = ((74658, 91975), (91975, 117507), (122170, 136775))  # C, B and A


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@dataclass(slots=True)
class Seen:
    """Positions at the moments the light left. ``at_tt`` is when it left the planet."""

    from_earth: np.ndarray
    from_sun: np.ndarray
    earth: np.ndarray  # seen from the Sun, when the light arrives
    distance: np.ndarray
    at_tt: np.ndarray


def look(name: str, jd: np.ndarray, source: th.Theory = th.THEORY) -> Seen:
    tt = np.atleast_1d(np.asarray(jd, float)) + th.TT_MINUS_UTC
    here, _ = th.earth(tt)
    left = tt
    for _ in range(3):
        there = source.planet(name, left)
        far = np.linalg.norm(there - here, axis=1)
        left = tt - far / th.LIGHT
    return Seen(there - here, there, here, far, left)


def direction(name: str, jd: np.ndarray) -> np.ndarray:
    """Apparent direction from the centre of the Earth in au, for "sun", "moon" or a planet; light time and aberration included."""
    tt = np.atleast_1d(np.asarray(jd, float)) + th.TT_MINUS_UTC
    here, speed = th.earth(tt)
    if name == "moon":
        return th.moon(tt)
    v = -here if name == "sun" else look(name, jd).from_earth
    far = np.linalg.norm(v, axis=1, keepdims=True)
    return unit(v / far + speed / th.LIGHT) * far


def separation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degrees between two directions."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), dot(a, b)))


def longitude(name: str, jd: np.ndarray) -> np.ndarray:
    """Along the ecliptic of the date, degrees."""
    tt = np.atleast_1d(np.asarray(jd, float)) + th.TT_MINUS_UTC
    v = np.einsum("nij,nj->ni", erfa.ecm06(tt, 0.0), direction(name, jd))
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360


# ---- one planet ------------------------------------------------------------------------------------------
def pole(name: str, tt: np.ndarray) -> np.ndarray:
    ra, dra, dec, ddec = BODIES[name][2]
    century = (np.asarray(tt) - th.J2000) / 36525
    a, d = np.radians(ra + dra * century), np.radians(dec + ddec * century)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


def facing(name: str, towards: np.ndarray, tt: np.ndarray, turn: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(longitude east, latitude measured at the centre) of the point below somebody in this direction from the planet."""
    up = pole(name, tt)
    node = unit(np.cross(np.array([0.0, 0.0, 1.0]), up))
    v = unit(towards)
    w0, rate = turn or BODIES[name][3]
    lon = np.degrees(np.arctan2(dot(v, np.cross(up, node)), dot(v, node))) - (w0 + rate * (np.asarray(tt) - th.J2000))
    return lon % 360, np.degrees(np.arcsin(dot(v, up)))


@dataclass(slots=True)
class Look:
    size: np.ndarray  # diameter at the equator, arcseconds
    distance: np.ndarray  # au
    elongation: np.ndarray  # degrees from the Sun
    evening: np.ndarray  # east of the Sun: seen after sunset
    lit: np.ndarray  # share of the disc that is sunlit
    tilt: np.ndarray  # degrees: which way its poles lean, above 0 the north pole towards us
    sun_tilt: np.ndarray
    lon_east: np.ndarray  # degrees, in the middle of the disc
    axis: np.ndarray  # degrees from north towards east, direction of its north pole in the sky
    bright_side: np.ndarray  # degrees from north towards east, where the Sun is


def _angle(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Position angle in the sky of a vector, seen in direction u."""
    north = np.array([0.0, 0.0, 1.0])
    y = unit(north - dot(u, north)[:, None] * u)
    return np.degrees(np.arctan2(dot(v, np.cross(y, u)), dot(v, y))) % 360


def appearance(name: str, jd: np.ndarray) -> Look:
    s = look(name, jd)
    u = unit(s.from_earth)
    km = BODIES[name][0]
    lon, tilt = facing(name, -s.from_earth, s.at_tt)
    _, sun_tilt = facing(name, -s.from_sun, s.at_tt)
    sun, body = direction("sun", jd), direction(name, jd)
    lead = (longitude(name, jd) - longitude("sun", jd)) % 360
    lit = (1 + dot(unit(s.from_sun), u)) / 2
    return Look(np.degrees(2 * np.arcsin(km / th.AU_KM / s.distance)) * 3600, s.distance, separation(sun, body), lead < 180, lit, tilt,
                sun_tilt, lon, _angle(pole(name, s.at_tt), u), _angle(-s.from_sun, u))  # fmt: skip


# The Moon turns so unevenly that its pole and rotation need a series: IAU report 2009. Angles E1 to E13 as (degrees, degrees a day).
MOON_KM = 1737.4
_E = np.array([(125.045, -0.0529921), (250.089, -0.1059842), (260.008, 13.0120009), (176.625, 13.3407154), (357.529, 0.9856003), (311.589, 26.4057084),
               (134.963, 13.0649930), (276.617, 0.3287146), (34.226, 1.7484877), (15.134, -0.1589763), (119.743, 0.0036096), (239.961, 0.1643573),
               (25.053, 12.9590088)])  # fmt: skip
_MOON_RA = np.array([-3.8787, -0.1204, 0.0700, -0.0172, 0, 0.0072, 0, 0, 0, -0.0052, 0, 0, 0.0043])  # sines
_MOON_DEC = np.array([1.5419, 0.0239, -0.0278, 0.0068, 0, -0.0029, 0.0009, 0, 0, 0.0008, 0, 0, -0.0009])  # cosines
_MOON_TURN = np.array([3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028, 0.0052, 0.0040, 0.0019, -0.0044])  # sines


@dataclass(slots=True)
class Aspect:
    """How a planet or the Moon stands at one moment, seen from the centre of the Earth: what is needed to draw it."""

    lon_east: float  # in the middle of the disc
    tilt: float  # above 0 the north pole leans towards us
    sun: tuple[float, float, float]  # its direction, as in ``seen_from_earth``
    size: float  # arcseconds across
    lit: float
    distance: float  # au


def aspect(name: str, jd: float) -> Aspect:
    if name != "moon":
        a, s = appearance(name, np.array([jd])), look(name, np.array([jd]))
        x, y, z = (float(v) for v in sunlight(name, s)[0])
        return Aspect(float(a.lon_east[0]), float(a.tilt[0]), (x, y, z), float(a.size[0]), float(a.lit[0]), float(a.distance[0]))
    tt = np.array([jd]) + th.TT_MINUS_UTC
    far = th.moon(tt)
    tt = tt - np.linalg.norm(far, axis=1) / th.LIGHT
    from_earth, (here, _) = th.moon(tt), th.earth(tt)
    d = float(tt[0]) - th.J2000
    e, century = np.radians(_E[:, 0] + _E[:, 1] * d), d / 36525
    ra = np.radians(269.9949 + 0.0031 * century + _MOON_RA @ np.sin(e))
    dec = np.radians(66.5392 + 0.0130 * century + _MOON_DEC @ np.cos(e))
    w = np.radians(38.3213 + 13.17635815 * d - 1.4e-12 * d * d + _MOON_TURN @ np.sin(e))
    up = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    node = np.array([-np.sin(ra), np.cos(ra), 0.0])
    to_us, to_sun = -from_earth[0], -(here + from_earth)[0]
    u, light = to_us / np.linalg.norm(to_us), to_sun / np.linalg.norm(to_sun)
    lon = float(np.degrees(np.arctan2(u @ np.cross(up, node), u @ node) - w)) % 360
    y = up - (up @ u) * u
    y /= np.linalg.norm(y)
    x = np.cross(-u, y)
    distance = float(np.linalg.norm(from_earth))
    return Aspect(lon, float(np.degrees(np.arcsin(u @ up))), (float(light @ x), float(light @ y), float(light @ u)),
                  float(np.degrees(2 * np.arcsin(MOON_KM / th.AU_KM / distance)) * 3600), float(1 + light @ u) / 2, distance)  # fmt: skip


@dataclass(slots=True)
class Spot:
    """Where a moon, or its shadow, is. In radii of the planet's equator, seen with the planet's north pole up."""

    west: np.ndarray
    north: np.ndarray
    behind: np.ndarray  # above 0: further away than the planet
    rim: np.ndarray  # below 0: inside the outline of the planet, 0 on its edge


def _against(name: str, viewer: np.ndarray, planet: np.ndarray, moon: np.ndarray, tt: np.ndarray) -> Spot:
    """How the moon stands against the planet for somebody at ``viewer``."""
    radius, flat = BODIES[name][0] / th.AU_KM, BODIES[name][1]
    to_planet, to_moon = planet - viewer, moon - viewer
    far = np.linalg.norm(to_planet, axis=1)
    u = to_planet / far[:, None]
    up = pole(name, tt)
    sine = dot(up, u)
    y = unit(up - sine[:, None] * u)
    depth = dot(to_moon, u)
    west, north = (dot(to_moon, a) / depth * far / radius for a in (np.cross(u, y), y))
    height = np.sqrt(flat**2 * (1 - sine**2) + sine**2)  # of the outline: a flattened ball seen at an angle
    return Spot(west, north, (depth - far) / radius, np.hypot(west, north / height) - 1)


def moon_and_shadow(name: str, number: int, jd: np.ndarray, s: Seen | None = None, source: th.Theory = th.THEORY) -> tuple[Spot, Spot, Spot]:
    """(the moon seen from the Earth, the moon seen from the Sun, its shadow on the planet seen from the Sun).

    Behind the outline as seen from the centre of the Sun is the middle of an eclipse's fading; almanacs use the same rule.
    """
    s = s or look(name, jd, source)
    u = unit(s.from_earth)
    first = source.moon(name, number, s.at_tt)
    lag = dot(first, u) / th.LIGHT  # its light left earlier when it is further away
    seen_at = s.at_tt - lag
    orbit = (s.from_sun - source.planet(name, s.at_tt - 0.01)) / 0.01  # how the planet moves in the meantime
    seen = s.from_sun - orbit * lag[:, None] + source.moon(name, number, seen_at)
    down = np.abs(dot(first, unit(s.from_sun))) / th.LIGHT
    caster = s.from_sun + source.moon(name, number, s.at_tt - down)
    zero = np.zeros_like(s.earth)
    return (_against(name, s.earth, s.from_sun, seen, s.at_tt), _against(name, zero, s.from_sun, seen, s.at_tt),
            _against(name, zero, s.from_sun, caster, s.at_tt))  # fmt: skip


def axes(name: str, towards: np.ndarray, tt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What somebody who looks along ``towards`` calls right (west in the sky), up (the planet's north) and nearer."""
    u, up = unit(towards), pole(name, tt)
    y = unit(up - dot(up, u)[:, None] * u)
    return np.cross(u, y), y, -u


def seen_from_earth(name: str, s: Seen, v: np.ndarray) -> np.ndarray:
    """A direction or place as (west, north, nearer) for a drawing with the planet's north up."""
    return np.stack([dot(v, a) for a in axes(name, s.from_earth, s.at_tt)], axis=-1)


def sunlight(name: str, s: Seen) -> np.ndarray:
    """Direction of the Sun from the planet, in the terms of ``seen_from_earth``."""
    return seen_from_earth(name, s, -unit(s.from_sun))


def shadow_axis(name: str, s: Seen, shadow: Spot) -> np.ndarray:
    """A point on the line through the Sun and a moon, in radii of the planet and the terms of ``seen_from_earth``.

    Everything of the planet close to the line that runs from here along the sunlight lies in the shadow.
    """
    x, y, _ = axes(name, s.from_sun, s.at_tt)
    return seen_from_earth(name, s, shadow.west[:, None] * x + shadow.north[:, None] * y)


def shadow_on_disc(name: str, jd: np.ndarray, shadow: Spot, s: Seen | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(west, north) as seen from the Earth of a shadow known as seen from the Sun. Only for shadows inside the outline."""
    s = s or look(name, jd)
    flat, up = BODIES[name][1], pole(name, s.at_tt)

    x, y, back = axes(name, s.from_sun, s.at_tt)
    u = -back
    start = shadow.west[:, None] * x + shadow.north[:, None] * y
    # along the sunlight to the flattened ball: stretch the polar axis until it is round
    stretch = lambda v: v + (1 / flat - 1) * dot(v, up)[:, None] * up  # noqa: E731
    a, b = stretch(start), stretch(u)
    aa, ab, bb = dot(b, b), dot(a, b), dot(a, a) - 1
    k = (-ab - np.sqrt(np.maximum(ab**2 - aa * bb, 0))) / aa
    point = start + k[:, None] * u
    x, y, _ = axes(name, s.from_earth, s.at_tt)
    return dot(point, x), dot(point, y)
