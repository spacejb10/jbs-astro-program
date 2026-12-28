"""Align frames by matching star patterns (triangles), then refining a similarity transform.

A similarity (shift, rotation, one scale) is what a rigid telescope and camera can do between frames of the
same set-up, including the half turn of a meridian flip. Mirror images are impossible and are never accepted.
Working on complex numbers makes this exact: z' = a z + b has no reflected solutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

MIN_MATCHES = 6  # a similarity has 4 unknowns = 2 stars; 6 leaves 8 redundant coordinates to test it
MAX_RMS_PX = 1.5  # beyond this the stars do not line up well enough to measure or subtract
MAX_SCALE_CHANGE = 0.05  # focus and temperature change scale by far less; more means a false match
_NEIGHBOURS = 5  # triangles are built from each star and pairs of its nearest neighbours
_RATIO_TOL = 0.01  # side ratios agree this well for ~0.3 px centroids and sides of tens of pixels
_MIN_SIDE_PX = 12.0  # shorter triangles have side ratios dominated by centroid error
_MAX_HYPOTHESES = 3000
_FIRST_TOL_PX = 5.0  # a small triangle extrapolated across the field is only this accurate
_LISTS = (40, 100, 250)  # brightest stars tried; longer lists cost more and are rarely needed


class RegistrationError(Exception):
    """Why a frame could not be aligned, in words for the user."""


@dataclass(slots=True)
class Match:
    transform: np.ndarray  # 3x3, source px -> reference px
    rms_px: float
    source_index: np.ndarray  # matched pairs, as indices into the lists given
    reference_index: np.ndarray


def apply_transform(T: np.ndarray, x, y):
    """Map coordinates (scalars or arrays) with a 3x3 or 2x3 matrix: [x', y', 1] = T @ [x, y, 1]."""
    return T[0, 0] * x + T[0, 1] * y + T[0, 2], T[1, 0] * x + T[1, 1] * y + T[1, 2]


def invert(T: np.ndarray) -> np.ndarray:
    full = np.vstack([T, [0.0, 0.0, 1.0]]) if T.shape == (2, 3) else T
    return np.linalg.inv(full)


def _to_matrix(a: complex, b: complex) -> np.ndarray:
    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0.0, 0.0, 1.0]])


def fit_similarity(src: np.ndarray, ref: np.ndarray) -> tuple[complex, complex]:
    """Least-squares a, b in ref = a * src + b, for complex positions x + iy."""
    src_mean, ref_mean = src.mean(), ref.mean()
    d = src - src_mean
    norm = float(np.sum(np.abs(d) ** 2))
    if norm == 0:
        raise RegistrationError("the matched stars all coincide")
    a = complex(np.sum(np.conj(d) * (ref - ref_mean)) / norm)
    return a, complex(ref_mean - a * src_mean)


def _triangles(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertex indices [n,3], shape invariants [n,2], longest side [n]).

    Vertices are ordered by the length of the opposite side, so equal shapes list matching corners in the same
    order. The invariants (short/long, middle/long) do not change with shift, rotation or scale.
    """
    n = len(z)
    _, near = cKDTree(np.column_stack([z.real, z.imag])).query(
        np.column_stack([z.real, z.imag]), k=min(_NEIGHBOURS + 1, n)
    )
    found = {
        tuple(sorted((int(row[0]), int(p), int(q)))) for row in near for p, q in combinations(row[1:], 2)
    }
    index = np.array([t for t in sorted(found) if len(set(t)) == 3], dtype=np.intp).reshape(-1, 3)
    if len(index) == 0:
        return index, np.empty((0, 2)), np.empty(0)
    corners = z[index]
    opposite = np.abs(
        np.stack(
            [corners[:, 1] - corners[:, 2], corners[:, 2] - corners[:, 0], corners[:, 0] - corners[:, 1]], 1
        )
    )
    order = np.argsort(opposite, axis=1)
    sides = np.take_along_axis(opposite, order, 1)
    index = np.take_along_axis(index, order, 1)
    ok = sides[:, 0] >= _MIN_SIDE_PX
    sides, index = sides[ok], index[ok]
    return index, sides[:, :2] / sides[:, 2:3], sides[:, 2]


def _hypotheses(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Candidate (a, b) rows from pairs of similar triangles, largest triangles first."""
    s_index, s_shape, s_size = _triangles(src)
    r_index, r_shape, _ = _triangles(ref)
    if len(s_index) == 0 or len(r_index) == 0:
        return np.empty((0, 2), complex)
    near = cKDTree(r_shape).query_ball_point(s_shape, _RATIO_TOL)
    counts = np.array([len(m) for m in near])
    if counts.sum() == 0:
        return np.empty((0, 2), complex)
    si = np.repeat(np.arange(len(near)), counts)
    ri = np.concatenate([np.asarray(m, dtype=np.intp) for m in near if m])
    zs, zr = src[s_index[si]], ref[r_index[ri]]
    ms, mr = zs.mean(1), zr.mean(1)
    ds, dr = zs - ms[:, None], zr - mr[:, None]
    a = np.sum(np.conj(ds) * dr, 1) / np.sum(np.abs(ds) ** 2, 1)
    b = mr - a * ms
    misfit = np.max(np.abs(a[:, None] * ds - dr), 1)  # large for mirrored triangles
    good = (np.abs(np.abs(a) - 1) <= MAX_SCALE_CHANGE) & (misfit <= 1.5)
    order = np.argsort(-s_size[si][good], kind="stable")[:_MAX_HYPOTHESES]
    return np.column_stack([a[good][order], b[good][order]])


def _pair_up(moved: np.ndarray, ref_tree: cKDTree, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one nearest pairs within ``tol``: where two stars want the same partner the closer one wins."""
    distance, partner = ref_tree.query(np.column_stack([moved.real, moved.imag]), distance_upper_bound=tol)
    hit = np.flatnonzero(np.isfinite(distance))
    hit = hit[np.argsort(distance[hit], kind="stable")]
    _, first = np.unique(partner[hit], return_index=True)
    chosen = np.sort(hit[first])
    return chosen, partner[chosen]


def match_stars(src_xy: np.ndarray, ref_xy: np.ndarray, field: tuple[float, float]) -> Match:
    """Find the transform from ``src_xy`` to ``ref_xy`` ([n,2] arrays, brightest first).

    ``field`` is the (width, height) of the reference in pixels, used to judge how many pairs chance would give.
    """
    src_all = src_xy[:, 0] + 1j * src_xy[:, 1]
    ref_all = ref_xy[:, 0] + 1j * ref_xy[:, 1]
    if min(len(src_all), len(ref_all)) < MIN_MATCHES:
        raise RegistrationError(
            f"too few usable stars ({len(src_all)} here, {len(ref_all)} in the reference; {MIN_MATCHES} needed)"
        )
    tree_all = cKDTree(np.column_stack([ref_all.real, ref_all.imag]))
    tried = 0
    for n in _LISTS:
        if n > _LISTS[0] and max(len(src_all), len(ref_all)) <= tried:
            break  # the longer list would hold the same stars
        tried = n
        src, ref = src_all[:n], ref_all[:n]
        tree = cKDTree(np.column_stack([ref.real, ref.imag]))
        best, best_count = None, 0
        enough = max(MIN_MATCHES, int(0.6 * min(len(src), len(ref))))
        for a, b in _hypotheses(src, ref):
            count = len(_pair_up(a * src + b, tree, _FIRST_TOL_PX)[0])
            if count > best_count:
                best, best_count = (a, b), count
                if count >= enough:
                    break
        if best is None or best_count < MIN_MATCHES:
            continue
        result = _refine(src_all, ref_all, tree_all, best, field)
        if result is not None:
            return result
    raise RegistrationError("no star pattern in common with the reference frame was found")


def _refine(
    src: np.ndarray,
    ref: np.ndarray,
    tree: cKDTree,
    start: tuple[complex, complex],
    field: tuple[float, float],
) -> Match | None:
    """Iterate pairing and least squares with a shrinking tolerance, then judge the result."""
    a, b = start
    tol = _FIRST_TOL_PX
    for _ in range(8):
        i, j = _pair_up(a * src + b, tree, tol)
        if len(i) < MIN_MATCHES:
            return None
        a, b = fit_similarity(src[i], ref[j])
        rms = float(np.sqrt(np.mean(np.abs(a * src[i] + b - ref[j]) ** 2)))
        tighter = min(tol, max(3 * rms, 1.0))  # never under 1 px: faint stars have poorer centroids
        if tighter >= 0.98 * tol:
            break
        tol = tighter
    i, j = _pair_up(a * src + b, tree, tol)
    if len(i) < MIN_MATCHES:
        return None
    rms = float(np.sqrt(np.mean(np.abs(a * src[i] + b - ref[j]) ** 2)))
    # Pairs expected if the two lists were unrelated: stars x density x search area. The match must exceed that
    # by five Poisson sigma as well as reach the fixed minimum, which matters in crowded fields.
    by_chance = len(src) * len(ref) * np.pi * tol**2 / max(1.0, field[0] * field[1])
    if len(i) < MIN_MATCHES + by_chance + 5 * np.sqrt(by_chance):
        return None
    if rms > MAX_RMS_PX or abs(abs(a) - 1) > MAX_SCALE_CHANGE:
        return None
    return Match(_to_matrix(a, b), rms, i, j)
