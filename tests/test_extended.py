"""Places on the sky compared with the real sizes and angles in the list inside the program."""

from jbvbs.catalogues.extended import inside


def test_the_far_end_of_an_edge_on_galaxy():
    # NGC 891: 13.0 x 3.0 arcmin, its long side 22 degrees from north towards east.
    found = inside(35.6392 + 0.0455, 42.3491 + 0.0835, 22.0)  # 5.4 arcmin from the middle, along it
    assert found is not None and found.target.name == "NGC 891" and found.same_way is True
    assert "NGC 891" in found.what and "galaxy" in found.what


def test_beside_it_is_not_inside():
    assert inside(35.6392 - 0.0455, 42.3491 + 0.0835) is None  # as far away, but to the other side


def test_something_else_in_front_of_it():
    found = inside(35.6392, 42.3491, 112.0)
    assert found is not None and found.same_way is False


def test_round_objects_and_star_clusters():
    assert inside(202.4696, 47.1952, 10.0).same_way is None  # M 51 is too round to have a direction
    assert inside(250.4235, 36.4613) is None  # M 13 is made of stars
