import numpy as np
import pytest

from dpnegf.band.solver_utils import choose_hints


SPECTRUM = {
    1: (-4.0, 0.0), 2: (-1.0, 0.0),
    3: (2.0, 0.0), 4: (8.0, 0.0),
}


def test_window_center():
    first, second = choose_hints(SPECTRUM, [1, 2, 3, 4], 2, "bandgap", "gap_window")
    assert first == pytest.approx(2.0)
    assert second == pytest.approx(0.5)


@pytest.mark.parametrize(
    "source", ["effective_mass", "effective_mass_edge", "effective_mass_five_point"],
)
def test_mass_keeps_midgap(source):
    assert choose_hints(SPECTRUM, [1, 2, 3, 4], 2, source, "gap_window") == (0.5, None)


def test_midgap_policy_is_unchanged():
    assert choose_hints(SPECTRUM, [1, 2, 3, 4], 2, "bandgap", "midgap") == (0.5, None)


def test_two_bands_keep_midgap():
    assert choose_hints(SPECTRUM, [2, 3], 2, "bandgap", "gap_window") == (0.5, None)


def test_missing_outer_band():
    spectrum = {2: (-1.0, 0.0), 3: (2.0, 0.0), 4: (8.0, 0.0)}
    assert choose_hints(spectrum, [1, 2, 3, 4], 2, "bandgap", "gap_window") == (0.5, None)


def test_nonfinite_outer_band():
    spectrum = dict(SPECTRUM)
    spectrum[1] = (np.nan, 0.0)
    assert choose_hints(spectrum, [1, 2, 3, 4], 2, "bandgap", "gap_window") == (0.5, None)


def test_equal_window_and_midgap_has_no_secondary():
    spectrum = {1: (-2.0, 0.0), 2: (-1.0, 0.0), 3: (2.0, 0.0), 4: (3.0, 0.0)}
    assert choose_hints(spectrum, [1, 2, 3, 4], 2, "bandgap", "gap_window") == (0.5, None)
