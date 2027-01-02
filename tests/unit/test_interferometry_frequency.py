"""Unit tests for frequency utilities."""

import astropy.units as U
import pytest

from almasim.services.interferometry.frequency import (
    freq_supp_extractor,
    freq_supp_windows,
    remove_non_numeric,
)


def test_remove_non_numeric():
    """Test removing non-numeric characters."""
    assert remove_non_numeric("123.45") == "123.45"
    assert remove_non_numeric("abc123.45def") == "123.45"
    assert remove_non_numeric("12.34.56") == "12.34.56"
    assert remove_non_numeric("") == ""


def test_freq_supp_extractor():
    """Test frequency support extraction."""
    # Use a valid frequency support format: U[freq_min..freq_max,delta_freq]
    freq_sup = "U[100.0..200.0,0.1]"
    obs_freq = 150.0 * U.GHz
    band_range, central_freq, n_channels, delta_freq = freq_supp_extractor(freq_sup, obs_freq)
    assert band_range.value == pytest.approx(100.0, rel=1e-1)
    assert central_freq.value == pytest.approx(150.0, rel=1e-1)
    assert n_channels > 0
    assert delta_freq.value > 0


def test_freq_supp_extractor_multiple_windows():
    """Test frequency support extraction with multiple windows."""
    freq_sup = "U[100.0..200.0,0.1]U[200.0..300.0,0.2]"
    obs_freq = 250.0 * U.GHz
    band_range, central_freq, n_channels, delta_freq = freq_supp_extractor(freq_sup, obs_freq)
    assert central_freq.value == pytest.approx(250.0, rel=1e-1)


def test_freq_supp_windows_lists_every_window_in_order():
    """Each window of the support comes out as lowest GHz, highest GHz, resolution kHz."""
    support = (
        "[229.50..230.50GHz,564.45kHz,1mJy/beam@10km/s,70uJy/beam@native, XX YY] U "
        "[216.00..218.00GHz,31250.00kHz,1mJy/beam@10km/s,70uJy/beam@native, XX YY]"
    )
    assert freq_supp_windows(support) == [(229.5, 230.5, 564.45), (216.0, 218.0, 31250.0)]


@pytest.mark.parametrize(
    "part",
    [
        "229.50..230.50GHz,564.45kHz",  # no brackets
        "[229.50..230.50GHz]",  # no resolution
        "[229.50GHz,564.45kHz]",  # no range
        "[low..highGHz,564.45kHz]",  # no numbers
        "[229.50..230.50GHz,0kHz]",  # a resolution that is not positive
    ],
)
def test_freq_supp_windows_leaves_out_a_part_it_cannot_read(part):
    """A part that does not parse is skipped; the windows around it are kept."""
    good = "[216.00..218.00GHz,31250.00kHz, XX YY]"
    assert freq_supp_windows(f"{part} U {good}") == [(216.0, 218.0, 31250.0)]
    assert freq_supp_windows("") == []
