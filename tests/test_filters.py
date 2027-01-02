"""Which filter names count as narrowband."""

import pytest

from jbvbs.core.filters import is_narrowband


@pytest.mark.parametrize("name", ["Ha", "H-Alpha", "Hα", "Ha 7nm", "Ha7nm", "Baader Ha 7nm", "OIII", "O-III", "O III", "O3", "SII", "S II", "S2",
                                  "Hb", "NII", "L-eXtreme", "Optolong L-Ultimate", "Duo-Band", "Dual band", "ALP-T", "HA"])  # fmt: skip
def test_narrowband_names(name):
    assert is_narrowband(name)


@pytest.mark.parametrize("name", [None, "", "L", "R", "G", "B", "V", "I", "H", "Clear", "Lum", "Luminance", "w", "gp", "rp", "ip", "zs", "UV/IR cut",
                                  "L-Pro", "IRCUT", "LP", "r'", "Green", "Red", "Blue", "N"])  # fmt: skip
def test_other_names(name):
    assert not is_narrowband(name)
