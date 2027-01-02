"""One cube-geometry resolver for the estimate and the run (MADIV-28 T5.3)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import astropy.units as U
import pandas as pd
import pytest

from almasim.services.simulation import (
    SimulationParams,
    estimate_simulation_footprint,
    resolve_cube_geometry,
)
from almasim.services.simulation.geometry import _cube_window

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DIR = REPO_ROOT / "src" / "almasim"


def _params(tmp_path, **values):
    row = pd.read_csv(REPO_ROOT / "data" / "qso_metadata.csv").iloc[0]
    dirs = {name: tmp_path for name in ("output_dir", "tng_dir", "galaxy_zoo_dir", "hubble_dir")}
    return SimulationParams.from_metadata_row(
        row, idx=0, project_name="t", main_dir=MAIN_DIR, **dirs, **values
    )


def test_default_cell_is_a_fifth_of_the_beam(tmp_path):
    geometry = resolve_cube_geometry(_params(tmp_path))
    assert geometry.cell_size.to_value(U.arcsec) == pytest.approx(
        geometry.beam_size.to_value(U.arcsec) / 5
    )
    assert geometry.n_pix & (geometry.n_pix - 1) == 0, "a power of two"


def test_a_given_size_sets_the_cell_from_the_field_and_the_estimate_agrees(tmp_path):
    params = _params(tmp_path, n_pix=100, n_channels=8)
    geometry = resolve_cube_geometry(params)
    assert geometry.n_pix == 128 and geometry.n_channels == 8
    assert geometry.cell_size.to_value(U.arcsec) == pytest.approx(
        geometry.fov.to_value(U.arcsec) / 128
    )
    assert geometry.band_range.to_value(U.GHz) == pytest.approx(
        8 * geometry.delta_freq.to_value(U.GHz)
    )
    estimate = estimate_simulation_footprint(params)
    assert estimate["cube_shape"] == [8, 128, 128]
    assert estimate["cell_size_arcsec"] == pytest.approx(geometry.cell_size.to_value(U.arcsec))


def test_planner_geometry_uses_the_primary_beam_and_eight_cells_per_beam(tmp_path):
    """instrument_geometry="planner" shares the imaging planner's model (MADIV-28 T2.11)."""
    from almasim.services.instrument.geometry import (
        primary_beam_fov_arcsec,
        synthesized_beam_arcsec,
    )

    legacy = resolve_cube_geometry(_params(tmp_path))
    planner = resolve_cube_geometry(_params(tmp_path, instrument_geometry="planner"))
    frequency_hz = planner.central_freq.to_value(U.Hz)
    dish = min(c.antenna_diameter_m for c in planner.observation_plan.configs)
    assert planner.fov.to_value(U.arcsec) == pytest.approx(
        primary_beam_fov_arcsec(dish, frequency_hz)
    )
    assert planner.beam_size.to_value(U.arcsec) == pytest.approx(
        synthesized_beam_arcsec(frequency_hz, planner.max_baseline.to_value(U.m))
    )
    assert planner.beam_size.to_value(U.arcsec) == pytest.approx(
        legacy.beam_size.to_value(U.arcsec), rel=1e-9
    ), "the same lambda / B_max as the legacy estimate"
    assert planner.cell_size.to_value(U.arcsec) == pytest.approx(
        planner.beam_size.to_value(U.arcsec) / 8
    )
    assert planner.n_pix & (planner.n_pix - 1) == 0


def test_channels_are_the_windows_not_its_resolution(tmp_path):
    """The archive's 1938.48 kHz is the resolution of four averaged 488 kHz channels."""
    geometry = resolve_cube_geometry(_params(tmp_path))
    assert geometry.delta_freq.to_value(U.kHz) == pytest.approx(1953.125)
    assert geometry.channel_averaging == 4
    assert geometry.noise_bandwidth_hz == pytest.approx(1953.125e3 * 1.231, rel=1e-3)
    assert geometry.n_channels == int(geometry.band_range / geometry.delta_freq)


def test_an_input_cube_sets_its_own_grid(tmp_path):
    """Size, pixel and frequency axis from the cube's header; n_pix and n_channels ignored."""
    import numpy as np
    from astropy.io import fits

    header = fits.Header()
    header.update(
        CTYPE1="RA---SIN", CDELT1=-0.3 / 3600, CTYPE2="DEC--SIN", CDELT2=0.3 / 3600,
        CTYPE3="FREQ", CRPIX3=1.0, CRVAL3=230e9, CDELT3=5e6, CTYPE4="STOKES",
    )  # fmt: skip
    path = tmp_path / "model.fits"
    fits.PrimaryHDU(np.zeros((1, 6, 48, 48), dtype=np.float32), header=header).writeto(path)
    params = _params(
        tmp_path,
        source_type="external-fits-cube",
        external_skymodel_path=path,
        n_pix=128,
        n_channels=32,
    )
    geometry = resolve_cube_geometry(params)
    assert (geometry.n_pix, geometry.n_channels) == (48, 6)
    assert geometry.cell_size.to_value(U.arcsec) == pytest.approx(0.3)
    # The interferometer's pixel is 3 fields of view over twice the cube's
    # pixels: the field of view that makes it the cube's own 0.3 arcsec.
    assert geometry.fov.to_value(U.arcsec) == pytest.approx(48 * 0.3 / 1.5)
    assert 3 * geometry.fov.to_value(U.arcsec) / (2 * 48) == pytest.approx(0.3)
    assert geometry.channel_width_hz == pytest.approx(5e6)
    assert geometry.central_freq.to_value(U.Hz) == pytest.approx(230e9 + 2.5 * 5e6)
    assert geometry.band_range.to_value(U.Hz) == pytest.approx(6 * 5e6)
    estimate = estimate_simulation_footprint(params)
    assert estimate["cube_shape"] == [6, 48, 48]


def _cube(path, width_hz, channels=6):
    import numpy as np
    from astropy.io import fits

    header = fits.Header()
    header.update(
        CTYPE1="RA---SIN", CDELT1=-0.3 / 3600, CTYPE2="DEC--SIN", CDELT2=0.3 / 3600,
        CTYPE3="FREQ", CRPIX3=1.0, CRVAL3=230e9, CDELT3=width_hz, CTYPE4="STOKES",
    )  # fmt: skip
    fits.PrimaryHDU(np.zeros((1, channels, 8, 8), dtype=np.float32), header=header).writeto(path)
    return path


def test_an_input_cube_in_lsrk_keeps_the_windows_noise_bandwidth(tmp_path):
    """An image's channels are the window's, 1e-4 wider or narrower in LSRK."""
    window = resolve_cube_geometry(_params(tmp_path))
    ratio = window.noise_bandwidth_hz / window.channel_width_hz
    assert ratio > 1.2, "the window's noise bandwidth is wider than its channels"

    def geometry(width_hz, name):
        return resolve_cube_geometry(
            _params(
                tmp_path,
                source_type="external-fits-cube",
                external_skymodel_path=_cube(tmp_path / name, width_hz),
            )
        )

    lsrk = geometry(window.channel_width_hz * (1 + 1.07e-4), "lsrk.fits")
    assert lsrk.channel_width_hz == pytest.approx(window.channel_width_hz * (1 + 1.07e-4))
    assert lsrk.noise_bandwidth_hz / lsrk.channel_width_hz == pytest.approx(ratio)
    assert lsrk.channel_averaging == window.channel_averaging

    other = geometry(window.channel_width_hz * 1.5, "other.fits")
    assert other.noise_bandwidth_hz == pytest.approx(other.channel_width_hz)
    assert other.channel_averaging == 1


def test_an_input_cube_takes_the_channels_of_the_window_that_holds_it(tmp_path):
    """A member's windows differ in resolution: a cube's noise bandwidth and averaging are those
    of the window its centre lies in, not of the window the row's frequency falls in."""
    base = _params(tmp_path)
    # Two windows: the row's frequency in the first (31250 kHz: 15.625 MHz channels, none
    # averaged), the cube in the second (564.45 kHz: two 244 kHz channels averaged into 488 kHz).
    low = float(base.freq) - 1.0
    support = (
        f"[{low:.2f}..{low + 2:.2f}GHz,31250.00kHz,1mJy/beam@10km/s,70uJy/beam@native, XX YY] U "
        "[229.50..230.50GHz,564.45kHz,1mJy/beam@10km/s,70uJy/beam@native, XX YY]"
    )

    def geometry(width_hz, name):
        params = _params(
            tmp_path,
            source_type="external-fits-cube",
            external_skymodel_path=_cube(tmp_path / name, width_hz),
        )
        return resolve_cube_geometry(replace(params, freq_support=support))

    row_window = resolve_cube_geometry(replace(base, freq_support=support))
    assert row_window.channel_averaging == 1
    assert row_window.channel_width_hz == pytest.approx(15.625e6)

    cube = geometry(488281.25 * (1 - 6e-5), "second.fits")
    assert cube.channel_averaging == 2, "the second window's, which holds 230 GHz"
    assert cube.noise_bandwidth_hz / cube.channel_width_hz == pytest.approx(1.6)
    assert not cube.tdm

    # The pipeline grids a narrow window's cube on channels 0.2% wider than the window's.
    regridded = geometry(488281.25 * 1.002, "regridded.fits")
    assert regridded.channel_averaging == 2
    assert regridded.noise_bandwidth_hz / regridded.channel_width_hz == pytest.approx(1.6)

    # A cube in a window whose channels are not the cube's: nothing known of its averaging.
    other = geometry(1e6, "other.fits")
    assert other.channel_averaging == 1
    assert other.noise_bandwidth_hz == pytest.approx(other.channel_width_hz)


def test_of_overlapping_windows_a_cube_takes_the_one_with_its_channels():
    """Windows may overlap: the cube's is the first that holds its centre with channels as wide
    as its own; when none has them, the first that holds it; none when no window does."""
    support = (
        "[229.00..231.00GHz,31250.00kHz, XX YY] U "
        "[229.50..230.50GHz,564.45kHz, XX YY] U "
        "[229.80..230.20GHz,282.23kHz, XX YY]"
    )
    narrow = _cube_window(support, 230e9, 488281.25)
    assert narrow is not None and narrow.averaged == 2
    assert narrow.width_hz == pytest.approx(488281.25)

    # No window has 1 MHz channels: the first that holds 230 GHz, the wide one.
    first = _cube_window(support, 230e9, 1e6)
    assert first is not None and first.width_hz == pytest.approx(15.625e6)

    assert _cube_window(support, 240e9, 488281.25) is None
    assert _cube_window("", 230e9, 488281.25) is None
