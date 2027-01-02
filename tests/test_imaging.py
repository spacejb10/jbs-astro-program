"""Geometry, bookkeeping and cache logic only. Nothing here runs a detector or invents an image."""

import os

import numpy as np
import pytest

from jbvbs.core.errors import FitsReadError
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging import background, display, registration
from jbvbs.imaging.cache import DiskCache
from jbvbs.imaging.grouping import group_exposures
from jbvbs.imaging.master import RunningStats, keep_mask
from jbvbs.imaging.products import ProductStore, _pack, _unpack, celestial_wcs, choose_reference
from jbvbs.imaging.registration import MIN_MATCHES, RegistrationError, apply_transform, invert, match_stars
from jbvbs.imaging.types import SOURCE_DTYPE, FrameGroup, FrameProducts
from jbvbs.imaging.warp import warp_to_reference

# Ten hand-written positions for the matcher's geometry; they are not measurements of anything.
POINTS = np.array(
    [
        [100, 120],
        [340, 90],
        [610, 210],
        [820, 130],
        [150, 480],
        [420, 390],
        [700, 520],
        [900, 410],
        [260, 700],
        [560, 760],
    ],
    float,
)


def similarity(angle_deg, scale, dx, dy):
    c, s = scale * np.cos(np.radians(angle_deg)), scale * np.sin(np.radians(angle_deg))
    return np.array([[c, -s, dx], [s, c, dy], [0, 0, 1.0]])


@pytest.mark.parametrize(
    "T", [similarity(0, 1, 12, -7), similarity(180, 1, 1000, 850), similarity(3, 1.01, 5, 9)]
)
def test_matcher_recovers_known_geometry(T):
    x, y = apply_transform(invert(T), POINTS[:, 0], POINTS[:, 1])
    m = match_stars(np.column_stack([x, y])[::-1], POINTS, (1000, 850))
    assert len(m.source_index) == 10 and m.rms_px < 1e-6
    np.testing.assert_allclose(m.transform, T, atol=1e-6)


def test_matcher_refuses_mirror_images_and_short_lists():
    with pytest.raises(RegistrationError):
        match_stars(POINTS * [-1, 1] + [1000, 0], POINTS, (1000, 850))
    with pytest.raises(RegistrationError, match="too few"):
        match_stars(POINTS[: MIN_MATCHES - 1], POINTS, (1000, 850))


def test_transform_and_inverse():
    T = similarity(90, 2, 10, 20)
    assert apply_transform(T, 1.0, 0.0) == pytest.approx((10, 22))
    x, y = apply_transform(invert(T[:2]), 10.0, 22.0)
    assert (x, y) == pytest.approx((1, 0))


def test_warp_axis_order():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = warp_to_reference(a, similarity(0, 1, 1, 0), (3, 4))  # one column to the right
    assert np.isnan(out[:, 0]).all()
    np.testing.assert_allclose(out[:, 1:], a[:, :3])
    out = warp_to_reference(a, similarity(0, 1, 0, 1), (3, 4))  # one row down
    assert np.isnan(out[0]).all()
    np.testing.assert_allclose(out[1:], a[:2])


def test_full_map_rebuilds_a_plane():
    rows, cols = np.mgrid[0:130, 0:200]
    plane = (2.0 * rows + 3.0 * cols + 5).astype(np.float32)
    mesh = background.sample(plane)
    assert mesh.size < plane.size / 50
    np.testing.assert_allclose(background.full_map(mesh, plane.shape), plane, atol=1e-2)


def test_running_stats_and_leave_one_out_clip():
    stats, rows = RunningStats((1, 2)), slice(0, 1)
    samples = [
        np.array([[v, w]], np.float32) for v, w in [(10, 1), (11, np.nan), (9, 3), (10, 5), (500, np.nan)]
    ]
    for s in samples:
        stats.add(rows, s, np.isfinite(s))
    assert stats.count.tolist() == [[5, 3]]
    assert stats.mean[0, 0] == pytest.approx(108) and stats.mean[0, 1] == pytest.approx(3)
    assert stats.std()[0, 1] == pytest.approx(2)
    assert keep_mask(stats, rows, samples[4], 1.0).tolist() == [[False, False]]
    assert keep_mask(stats, rows, samples[0], 1.0).tolist() == [[True, True]]


def test_empty_pixels_are_nan():
    stats = RunningStats((1, 1))
    assert np.isnan(stats.std()).all() and np.isnan(stats.finished_mean()).all()


# ---- grouping ----------------------------------------------------------------------------------------
def exposure(n, **kw):
    base = {
        "path": f"C:/x/{n}.fit", "id": n, "content_id": f"c{n}", "width": 6248, "height": 4176, "camera": "ZWO ASI2600MM Pro",
        "filter": "L", "ra_deg": 10.0, "dec_deg": 41.0, "focal_length_mm": 400.0, "pixel_size_um": 3.76,
        "jd_utc_mid": 2460000.0 + n, "image_type": "light",
    }  # fmt: skip
    return Exposure(**{**base, **kw})


def test_groups_split_by_setup_and_field():
    es = [exposure(1), exposure(2, ra_deg=10.05), exposure(3, filter="R"), exposure(4, dec_deg=60.0),
          exposure(5, is_stack=True), exposure(6, ra_deg=None), exposure(7, xbinning=2), exposure(8, jd_utc_mid=None)]  # fmt: skip
    groups = group_exposures(es)
    assert [e.id for e in groups[0].exposures] == [1, 2, 8]
    assert len(groups) == 6 and len({g.key for g in groups}) == 6
    assert any("pointing unknown" in g.label for g in groups)
    assert (
        group_exposures([exposure(2, ra_deg=10.05)])[0].key == groups[0].key
    )  # stable when frames come and go


def test_field_across_ra_zero():
    assert len(group_exposures([exposure(1, ra_deg=359.99), exposure(2, ra_deg=0.01)])) == 1


# ---- cache ---------------------------------------------------------------------------------------------
def test_eviction_removes_oldest_and_stays_inside(tmp_path):
    outside = tmp_path / "keep.txt"
    outside.write_bytes(b"x" * 5000)
    cache = DiskCache(tmp_path / "cache", 2500 / 1024**3)
    for i in range(4):
        target = cache.path("k", f"{i}.npz")
        cache.write(target, lambda p: p.write_bytes(b"x" * 1000))
        os.utime(target, (1000 + i, 1000 + i))
    left = sorted(p.name for p in (tmp_path / "cache").rglob("*") if p.is_file())
    assert left == ["2.npz", "3.npz"] and outside.exists()
    with pytest.raises(ValueError):
        cache.path("..", "keep.txt")


def test_damaged_and_failed_files(tmp_path):
    cache = DiskCache(tmp_path / "cache", 1.0)
    target = cache.path("k", "a.npz")
    assert cache.save_arrays(target, {"v": np.arange(3)})
    got = cache.load_arrays(target)
    assert got is not None and got["v"].tolist() == [0, 1, 2]
    target.write_bytes(b"PK broken")
    assert cache.load_arrays(target) is None and not target.exists()

    def explode(path):
        path.write_bytes(b"half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        cache.write(target, explode)
    assert list(target.parent.iterdir()) == []


def empty_products(i, **kw):
    base = {
        "exposure_id": i, "plane": "G", "scale": 2, "shape": (4, 6), "bkg_median": 1.0, "bkg_rms": 1.0,
        "bkg_mesh": np.zeros((2, 2), np.float32), "rms_mesh": np.ones((2, 2), np.float32),
        "sources": np.empty(0, SOURCE_DTYPE), "fwhm_px": 3.0, "ellipticity": 0.1, "theta": float("nan"),
        "n_saturated_px": 7, "saturation_adu": 65000.0,
    }  # fmt: skip
    return FrameProducts(**{**base, **kw})


def test_products_round_trip(tmp_path):
    cache = DiskCache(tmp_path, 1.0)
    cache.save_arrays(cache.path("p", "a.npz"), _pack(empty_products(1), ["note"]))
    arrays = cache.load_arrays(cache.path("p", "a.npz"))
    assert arrays is not None
    p, notes = _unpack(arrays, 42)
    assert (p.exposure_id, p.plane, p.scale, p.shape, p.n_saturated_px) == (42, "G", 2, (4, 6), 7)
    assert notes == ["note"] and np.isnan(p.theta) and p.fwhm_px == 3.0


def test_reference_prefers_sharp_round_dark():
    items = [
        empty_products(1, fwhm_px=4.0),
        empty_products(2, fwhm_px=2.5),
        empty_products(3, fwhm_px=float("nan")),
    ]
    assert choose_reference(items).exposure_id == 2


def test_unreadable_frames_are_listed(tmp_path):
    bad = tmp_path / "bad.fits"
    bad.write_text("text, not an image")
    es = [exposure(1, path=str(bad)), exposure(2, path=str(tmp_path / "gone.fits"))]
    ps = ProductStore(Settings(), tmp_path / "cache", None)
    assert ps.ensure(es) == {} and set(ps.failures) == {1, 2}
    assert "no longer" in ps.failures[2]


def group_of(*ids):
    return FrameGroup("G-x", "x", [exposure(i, content_id=f"c{i}", dataset_id=1) for i in ids], None, None)


def test_master_leaves_out_a_file_that_has_gone(tmp_path, monkeypatch):
    """Bookkeeping only: every "image" is a block of ones and nothing is searched for."""
    ps = ProductStore(Settings(), tmp_path / "cache", None)
    group = group_of(1, 2, 3)
    frames = {i: empty_products(i, transform=np.eye(3)) for i in (1, 2, 3)}

    def register(g, progress=None):
        g.reference_id = 1
        return frames

    def aligned(e, p, factor, shape):
        if e.id == 2:
            raise FitsReadError("gone")
        return np.ones(shape, np.float32)

    monkeypatch.setattr(ps, "register", register)
    monkeypatch.setattr(ps, "_aligned", aligned)
    monkeypatch.setattr(ps, "_master_sources", lambda *a: np.empty(0, SOURCE_DTYPE))
    m = ps.master(group)
    assert m.n_frames == 2 and (m.count == 2).all() and (m.mean == 1).all()
    assert ps.failures == {2: "gone"}
    assert not list((tmp_path / "cache").rglob("*.npz"))  # an incomplete average is not kept


def test_photometry_cache_follows_the_frames_that_could_be_used(tmp_path, monkeypatch):
    from jbvbs.photometry import measure

    saved = []

    class Index:
        def register_photometry(self, dataset_id, group_key, params, path):
            saved.append(path)

    class Result:
        reference_id = 1

        def save(self, path):
            path.write_bytes(b"result")

    ps = ProductStore(Settings(), tmp_path / "cache", Index())
    usable = {1: None, 2: None}

    def register(g, progress=None):
        g.reference_id = 1
        return dict(usable)

    monkeypatch.setattr(ps, "register", register)
    monkeypatch.setattr(measure, "build_photometry", lambda *a: Result())
    ps.photometry(group_of(1, 2, 3))  # frame 3 could not be measured this time
    usable[3] = None
    ps.photometry(group_of(1, 2, 3))  # now it can: the result without it must not be found again
    assert len(saved) == 2 and saved[0] != saved[1]
    ps.failures[2] = "in use by another program"  # measured earlier but not readable for the photometry
    ps.photometry(group_of(1, 2, 3))
    assert len(saved) == 2


# ---- sky coordinates and display -------------------------------------------------------------------------
def test_wcs_with_swapped_axes_is_refused():
    swapped = {**WCS, "CTYPE1": "DEC--TAN", "CTYPE2": "RA---TAN", "CRVAL1": 41.0, "CRVAL2": 10.0}
    assert celestial_wcs(exposure(1, width=200, height=100, has_wcs=True, header=swapped)) is None


WCS = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 10.0, "CRVAL2": 41.0, "CRPIX1": 101.0, "CRPIX2": 51.0,
       "CD1_1": -5e-4, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 5e-4}  # fmt: skip


def test_wcs_is_zero_based_and_checked():
    e = exposure(1, width=200, height=100, has_wcs=True, header=WCS)
    w = celestial_wcs(e)
    assert w is not None
    ra, dec = w.all_pix2world(100, 50, 0)
    assert (float(ra), float(dec)) == pytest.approx((10.0, 41.0))
    assert (
        celestial_wcs(exposure(1, width=200, height=100, has_wcs=True, header={**WCS, "CD2_2": 0.0})) is None
    )
    assert (
        celestial_wcs(exposure(1, width=200, height=100, has_wcs=True, header={**WCS, "IMAGEW": 400})) is None
    )
    assert celestial_wcs(exposure(1)) is None


def test_display_coordinates():
    raw = np.arange(64, dtype=np.uint16).reshape(8, 8)
    d = display.stretch_to_u8(raw, None, 4)
    assert d.data.shape == (4, 4) and d.data.dtype == np.uint8 and (d.scale, d.offset) == (2.0, 0.5)
    assert d.linear[0, 0] == pytest.approx((0 + 1 + 8 + 9) / 4)
    assert d.from_raw(*d.to_raw(3.0, 1.0)) == (3.0, 1.0)
    assert display.stretch_to_u8(raw, None, 100).scale == 1.0


def test_display_colour_cells():
    raw = np.array([[1, 10], [30, 5]] * 2, np.uint16).repeat(1, axis=1)
    d = display.stretch_to_u8(np.hstack([raw, raw]), "RGGB", 2)
    assert d.data.shape == (2, 2, 3) and d.linear[0, 0].tolist() == [1.0, 20.0, 5.0]
    cube = np.stack([np.full((4, 4), v, np.uint8) for v in (1, 2, 3)])
    assert display.stretch_to_u8(cube, None, 2).linear[1, 1].tolist() == [1.0, 2.0, 3.0]


def test_restretch_controls():
    d = display.stretch_to_u8(np.array([[0, 50], [100, 200]], np.uint16), None, 10, "linear", 0, 100)
    assert d.data.tolist() == [[0, 128], [255, 255]]
    assert d.restretch("asinh", 0, 100).data[0, 1] > 128
    assert (d.black, d.white) == ((0.0,), (100.0,))


def test_fit_similarity_by_hand():
    a, b = registration.fit_similarity(np.array([0, 1, 1j]), np.array([2 + 0j, 2 + 1j, 1 + 0j]))
    assert a == pytest.approx(1j) and b == pytest.approx(2)


@pytest.mark.parametrize("bayer", ["RGGB", "BGGR", "GRBG", "GBRG"])
def test_filled_colours_keep_every_stored_value(bayer):
    """Index arithmetic: pixels of one colour share a number, so each colour must come out flat at that number."""
    level = {"R": 10, "G": 20, "B": 30}
    whole = np.tile(np.array([level[c] for c in bayer]).reshape(2, 2), (4, 4)).astype(np.uint16)
    for y0, x0 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert (display.fill_colours(whole[y0:7, x0:6], bayer, y0, x0) == [10, 20, 30]).all()
    numbered = np.arange(48, dtype=np.uint16).reshape(6, 8)
    out = display.fill_colours(numbered, bayer)
    for y, x in np.ndindex(6, 8):
        assert out[y, x, "RGB".index(bayer[y % 2 * 2 + x % 2])] == numbered[y, x]
    assert (out[1:-1, 1:-1] == numbered[1:-1, 1:-1, None]).all()  # on a plane the mean of the neighbours is exact


def test_a_colour_whose_sky_was_cut_is_not_brightened_alone():
    """Plain numbers, not a picture of the sky: three equal channels, then two of them cut at their middle value."""
    from jbvbs.imaging.display import levels_of, render

    numbers = np.random.default_rng(1).normal(1000, 10, (200, 200)).astype(np.float32)
    numbers[:60, :60] += 60
    whole = np.dstack([numbers] * 3)
    cut = whole.copy()
    for c in (0, 2):
        cut[..., c] = np.maximum(cut[..., c] - np.median(cut[..., c]), 0)
    shown = render(cut, levels_of(cut)).astype(int)
    for part in (shown[100:], shown[:60, :60]):
        middle = np.median(part.reshape(-1, 3), axis=0)
        assert np.ptp(middle) <= 6, middle
    assert np.median(shown[:60, :60]) > np.median(shown[100:]) + 40
    alone = [levels_of(whole[..., c]) for c in range(3)]
    together = levels_of(whole)  # nothing cut: every colour keeps its own levels, exactly as before
    assert together.black == tuple(a.black[0] for a in alone) and together.sky == tuple(a.sky[0] for a in alone)
