"""Bookkeeping tests. They use index records only: no image data exists in any of them."""

import numpy as np
import pytest

from jbvbs.core import hardware, settings
from jbvbs.core.errors import JbvbsError
from jbvbs.core.identity import recognise, separation
from jbvbs.core.models import (
    Candidate,
    Category,
    Evidence,
    Exposure,
    Measurement,
    Provenance,
    Sighting,
    Status,
)
from jbvbs.core.store import json_safe
from jbvbs.engines.base import Engine, Param
from jbvbs.engines.combine import merge_duplicates, same_thing


def record(category="anomaly", key="k", sightings=()):
    return Candidate(category, "bookkeeping record", "none", "low", [], list(sightings), key)


def test_dataset_names_are_unique_and_required(store):
    store.create_dataset("A")
    with pytest.raises(JbvbsError):
        store.create_dataset("A")
    with pytest.raises(JbvbsError):
        store.create_dataset("  ")


def test_exposure_round_trip_and_duplicates(store, tmp_path):
    ds = store.create_dataset("A")
    e = Exposure(path=str(tmp_path / "a.fit"), content_id="c1", gain=100.0, header={"GAIN": 100})
    assert store.add_exposures(ds, [e]).added == 1
    got = store.exposures(ds)[0]
    assert (got.gain, got.header, got.exposure_s) == (100.0, {"GAIN": 100}, None)
    e.path = str(tmp_path / "moved.fit")  # original path does not exist, so this is a relink
    assert store.add_exposures(ds, [e]).relinked == 1
    assert store.exposures(ds)[0].path.endswith("moved.fit")
    store.set_plate_solution(got.id, {"source": "test"})
    e.path = str(tmp_path / "again.fit")
    assert store.add_exposures(ds, [e]).relinked == 1
    assert store.exposures(ds)[0].solution == {"source": "test"}


def test_untraceable_exposure_is_refused(store):
    ds = store.create_dataset("A")
    with pytest.raises(JbvbsError):
        store.add_exposures(ds, [Exposure(path="x.fit")])


def test_dismissal_needs_a_reason_and_survives_a_rerun(store):
    ds = store.create_dataset("A")
    run = store.start_run(ds, "discovery", "1", {})
    cid = store.save_candidates(ds, run, "discovery", [record()])[0]
    with pytest.raises(JbvbsError):
        store.set_status(cid, Status.DISMISSED, " ")
    store.set_status(cid, Status.DISMISSED, "hot pixel")
    run2 = store.start_run(ds, "discovery", "1", {})
    assert store.save_candidates(ds, run2, "discovery", [record()]) == [cid]
    c = store.candidate(cid)
    assert (c.status, c.status_reason, c.run_id) == ("dismissed", "hot pixel", run2)
    assert len(store.candidates(run_id=run)) == len(store.candidates(run_id=run2)) == 1


def test_removing_a_dataset_leaves_files_alone(store, tmp_path):
    f = tmp_path / "keep.txt"
    f.write_text("x")
    ds = store.create_dataset("A")
    store.add_exposures(ds, [Exposure(path=str(f), content_id="c")])
    store.delete_dataset(ds)
    assert f.exists() and store.exposures(ds) == []


def test_json_safe_never_emits_nan():
    assert json_safe({"a": np.float32("nan"), "b": np.arange(2), "c": np.bool_(True)}) == {"a": None, "b": [0, 1], "c": True}


def test_same_thing_uses_position_and_shared_exposures():
    a = record("variable_star", sightings=[Sighting(i, 10, 10) for i in range(10)])
    ray = record("cosmic_ray", sightings=[Sighting(3, 11, 10)])
    twin = record("anomaly", sightings=[Sighting(i, 12, 10) for i in range(10)])
    assert not same_thing(a, ray)
    assert same_thing(a, twin)


def test_a_moving_object_at_one_of_its_places_is_the_same_thing():
    track = record("moving_object", sightings=[Sighting(i, 100 + 5 * i, 50) for i in range(20)])
    assert same_thing(track, record("transient", sightings=[Sighting(i, 101, 50) for i in range(2)]))
    assert not same_thing(track, record("transient", sightings=[Sighting(i, 101, 50) for i in range(5)]))  # stays while the object moves on
    assert not same_thing(track, record("cosmic_ray", sightings=[Sighting(0, 101, 50)]))
    assert not same_thing(track, record("transient", sightings=[Sighting(30, 250, 50)]))  # no common exposure
    track.extra["added_up"] = 20  # calculated places
    assert not same_thing(track, record("transient", sightings=[Sighting(i, 101, 50) for i in range(2)]))


def test_what_a_known_object_explains_comes_last_in_its_rating(store):
    ds = store.create_dataset("A")
    known, other = record(key="a"), record(key="b")
    known.extra["part_of"] = "NGC 891"
    store.save_candidates(ds, store.start_run(ds, "discovery", "1", {}), "discovery", [other, known])
    assert [c.dedupe_key for c in store.candidates(ds)] == ["b", "a"]


def test_params_are_coerced_and_clamped():
    class E(Engine):
        params = (Param("k", "K", 5.0, "", 1.0, 9.0), Param("n", "N", 3, ""), Param("m", "M", "a", "", choices=("a", "b")))

        def run(self, ctx): ...

    assert E.resolve_params({"k": "20", "n": "x", "m": "z"}) == {"k": 9.0, "n": 3, "m": "a"}


def test_settings_ignore_bad_values():
    s = settings.Settings(workers=2)
    s.save()
    p = settings.paths.settings_file()
    p.write_text(p.read_text().replace('"workers": 2', '"workers": "lots"'))
    assert settings.load().workers == 0


def test_low_end_machine_uses_one_worker():
    assert hardware.default_workers(hardware.Hardware("", 4, 8, 7.7, None)) == 1
    assert hardware.default_workers(hardware.Hardware("", 8, 16, 24.0, None)) == 4


def test_rerun_keeps_catalogue_evidence(store):
    ds = store.create_dataset("A")
    first = record()
    first.evidence = [Evidence("bookkeeping", Provenance.CATALOGUE), Evidence("old measurement text")]
    first.extra = {"catalogue": {"service": {}}}
    cid = store.save_candidates(ds, store.start_run(ds, "discovery", "1", {}), "discovery", [first])[0]
    store.save_candidates(ds, store.start_run(ds, "discovery", "1", {}), "discovery", [record()])
    c = store.candidate(cid)
    assert [e.text for e in c.evidence] == ["bookkeeping"] and "catalogue" in c.extra


def line(x1, y1, x2, y2):
    shape = {"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": 3}
    return Sighting(1, (x1 + x2) / 2, (y1 + y2) / 2, shape=shape)


def test_a_piece_of_a_line_is_the_same_thing_but_a_parallel_line_is_not():
    whole = record("satellite", sightings=[line(0, 0, 4000, 3000)])
    assert same_thing(whole, record(sightings=[line(900, 675, 700, 525)]))  # on it, drawn the other way round
    assert not same_thing(whole, record(sightings=[line(712, 509, 912, 659)]))  # parallel, 20 px beside it
    assert not same_thing(whole, record(sightings=[line(800, 500, 800, 700)]))  # crosses it at an angle
    assert not same_thing(whole, record(sightings=[line(4400, 3300, 4800, 3600)]))  # beyond its end


def test_a_map_of_many_places_is_not_one_position():
    defects = record("sensor_defect", sightings=[Sighting(1, 10, 10), Sighting(1, 900, 900)])
    assert not same_thing(defects, record("cosmic_ray", sightings=[Sighting(1, 902, 900)]))


def test_two_findings_of_one_run_with_the_same_key_are_both_kept(store):
    ds = store.create_dataset("A")
    first = store.save_candidates(ds, store.start_run(ds, "satellite", "1", {}), "satellite", [record(), record()])
    assert len(set(first)) == 2
    again = store.save_candidates(ds, store.start_run(ds, "satellite", "1", {}), "satellite", [record(), record()])
    assert again == first


def test_a_merged_finding_returns_when_its_primary_is_not_found_again(store):
    ds = store.create_dataset("A")
    here = [Sighting(1, 100, 100)]

    def analyse(*engines):
        parent = store.start_run(ds, "combined", "1", {})
        for engine, category in engines:
            run = store.start_run(ds, engine, "1", {}, parent_id=parent)
            store.save_candidates(ds, run, engine, [record(category, sightings=here)])
        merge_duplicates(store, ds, parent)
        return [c.engine for c in store.candidates(ds, run_id=parent)]

    both = ("transient", "transient"), ("discovery", "anomaly")
    assert analyse(*both) == ["transient"]
    assert analyse(*both) == ["transient"]  # an unchanged second run changes nothing
    assert analyse(both[1]) == ["discovery"]
    assert analyse(*both) == ["transient"]


# ---- the same finding in a later run -----------------------------------------------------------------
def star(key, at, **sky):
    c = record("variable_star", key, [Sighting(i, x, y) for i, (x, y) in at.items()])
    c.ra_deg, c.dec_deg = sky.get("ra"), sky.get("dec")
    return c


def analyse(store, ds, *found):
    return store.save_candidates(ds, store.start_run(ds, "variable_star", "1", {}), "variable_star", list(found))


def test_a_star_keeps_its_number_when_the_reference_frame_changes(store):
    ds = store.create_dataset("A")
    (a,) = analyse(store, ds, star("star:G:100:200", {1: (100, 200), 2: (110, 205)}))
    store.set_status(a, Status.FOLLOW_UP)
    uid = store.candidate(a).uid
    # Exposures were added: another reference, so another key, but the same pixels in the old exposures.
    (b,) = analyse(store, ds, star("star:G:155:240", {1: (100.4, 200), 2: (110, 205.3), 3: (155, 240), 4: (150, 238), 5: (1, 1)}))
    assert b == a and store.candidate(a).uid == uid and store.candidate(a).status == "follow_up"
    assert len(store.candidate(a).sightings) == 5  # the measurements are the new ones


def test_another_star_never_inherits_a_review(store):
    ds = store.create_dataset("A")
    (a,) = analyse(store, ds, star("star:G:100:200", {1: (100, 200), 2: (110, 205)}))
    store.set_status(a, Status.DISMISSED, "hot pixel")
    # With the new reference a different star lands on the old key.
    (b,) = analyse(store, ds, star("star:G:100:200", {1: (45, 160), 2: (55, 165), 3: (100, 200)}))
    assert b != a and store.candidate(b).status == "new"
    # Both are recognised again, whatever their order and keys.
    both = star("star:G:100:200", {1: (45, 160), 2: (55, 165)}), star("star:G:155:240", {1: (100, 200), 2: (110, 205)})
    assert analyse(store, ds, *both) == [b, a] and analyse(store, ds, *both[::-1]) == [a, b]
    assert len(store.candidates(ds)) == 2


def test_the_sky_position_decides_when_no_exposure_is_shared(store):
    ds = store.create_dataset("A")
    (a,) = analyse(store, ds, star("star:G:100:200", {1: (100, 200)}, ra=0.0001, dec=60.0))
    (b,) = analyse(store, ds, star("star:G:300:400", {9: (300, 400)}, ra=359.9999, dec=60.0))  # 0.36 arcsec, across 0 h
    (c,) = analyse(store, ds, star("star:G:100:200", {8: (100, 200)}, ra=0.01, dec=60.0))
    assert a == b != c


def test_two_paths_that_cross_once_stay_apart():
    a = record("moving_object", "moving:x:1:1", [Sighting(i, 100 * i, 500) for i in range(1, 6)])
    b = record("moving_object", "moving:y:1:1", [Sighting(3, 300, 500), *(Sighting(i, 300, 100 * i) for i in range(6, 10))])
    assert separation(a, b) is None and recognise([b], [a]) == {}
    assert recognise([a], [a]) == {0: 0}


def test_hits_are_listed_from_most_pixels_to_fewest(store):
    ds = store.create_dataset("A")

    def hit(n, quality):
        c = record("cosmic_ray", f"cosmic:{n}")
        c.quality, c.measurements = quality, [Measurement("Pixels", n, "px")]
        return c

    run = store.start_run(ds, "cosmic_ray", "1", {})
    other = record("satellite", "trail")
    other.quality = "medium"
    store.save_candidates(ds, run, "cosmic_ray", [hit(3, "high"), hit(15, "medium"), other, hit(9, "high"), hit(1, "low")])
    listed = store.candidates(ds)
    assert [c.measurements[0].value for c in listed if c.measurements] == [15, 9, 3, 1]
    assert [c.category for c in listed].index("satellite") == 2  # where its rating and age put it before


def test_picture_problems_of_older_versions_stay_stored_but_unseen(store):
    ds = store.create_dataset("A")
    run = store.start_run(ds, "forensics", "1", {})
    old, other = store.save_candidates(ds, run, "forensics", [record("image_quality", "a"), record("sensor_defect", "b")])
    assert [c.id for c in store.candidates(ds)] == [c.id for c in store.candidates(ds, run_id=run)] == [other]
    assert store.candidate(old).category == "image_quality"


def test_one_asteroid_in_three_pointings_is_one_finding():
    """Real places of 1998 OR2: the telescope was pointed anew twice during the night."""
    import json
    from pathlib import Path

    from jbvbs.engines.combine import same_motion

    tracks = json.loads((Path(__file__).with_name("data") / "or2_tracks.json").read_text("utf8"))["tracks"]

    def candidate(track, n, later=0.0, extra=None):
        rows = [Sighting(100 * n + i, 5.0, 5.0, t + later, {"ra_deg": ra, "dec_deg": dec}) for i, (t, ra, dec) in enumerate(track)]
        return Candidate(Category.MOVING_OBJECT, "real places", "none", "high", [], rows, f"track {n}", extra=extra or {})

    a, b, c = (candidate(t, n) for n, t in enumerate(tracks))
    assert same_motion(a, b) and same_motion(b, c) and same_motion(a, c)
    assert not same_motion(a, candidate(tracks[1], 1, later=0.01))  # a quarter of an hour late: not on the path
    assert not same_motion(a, a)  # in the same exposures there are two objects, not one
    assert same_motion(a, candidate(tracks[1], 1, extra={"added_up": 9}))  # also if it was too faint for single exposures
