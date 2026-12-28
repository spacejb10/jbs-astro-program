"""Arithmetic helpers only. The detector itself awaits real exposures."""

import tracemalloc
from types import SimpleNamespace

import numpy as np

from jbvbs.engines.discovery import DiscoveryEngine, cluster, repeats_needed, robust_z


def test_robust_z():
    z = robust_z(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert z[2] == 0 and np.isclose(z[4], 2 / 1.4826)
    assert np.isnan(robust_z(np.array([1.0, np.nan, 2.0]))).all()  # too few values to judge
    assert robust_z(np.array([1.0, 1.0, 1.0, 1.1]), floor=1.0)[3] < 0.2


def test_more_clutter_needs_more_repeats():
    few = repeats_needed(20, 10, 1e6, 2.0)
    many = repeats_needed(200_000, 10, 1e6, 2.0)
    assert few == 3 and few < many <= 10
    assert repeats_needed(0, 0, 0, 1) == 3


def test_cluster_partitions_points():
    groups = cluster(np.array([[0, 0], [1, 0], [9, 9]], float), 1.5)
    assert [len(g) for g in groups] == [2, 1]
    assert cluster(np.empty((0, 2)), 1.0) == []


def test_cluster_matches_the_definition():
    """Coordinates on a small lattice: every group lies within the radius of one member and nothing is lost."""
    points = np.array([[x * 1.0, y * 4.0] for x in range(7) for y in range(3)])
    groups = cluster(points, 1.5)
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(points)))
    for g in groups:
        apart = np.hypot(*(points[g][:, None] - points[g][None]).transpose(2, 0, 1))
        assert (apart.max(axis=1) <= 1.5).any()


def test_cluster_memory_grows_with_points_not_pairs():
    """20 positions listed 500 times each: full neighbour lists would hold five million numbers (80 MB or more)."""
    points = np.repeat(np.column_stack([np.arange(20) * 100.0, np.zeros(20)]), 500, axis=0)
    tracemalloc.start()
    groups = cluster(points, 1.5)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert [len(g) for g in groups] == [500] * 20
    assert peak < 10e6


def test_star_positions_use_the_aligned_products():
    shift = np.array([[1, 0, 10.0], [0, 1, 0], [0, 0, 1]])  # this frame's x + 10 = reference x
    aligned = SimpleNamespace(transform=shift, to_raw=lambda x, y: (2 * x + 0.5, 2 * y + 0.5))
    phot = SimpleNamespace(exposure_ids=np.array([7]), x_ref=np.array([110.0]), y_ref=np.array([50.0]))
    assert DiscoveryEngine._raw_in_frame({7: aligned}, phot, 0, 0) == (200.5, 100.5)
    assert DiscoveryEngine._raw_in_frame({}, phot, 0, 0) == (None, None)
