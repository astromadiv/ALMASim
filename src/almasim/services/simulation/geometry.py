"""The model cube a run simulates: frequencies, beam, cell and size (MADIV-28 T5.7)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import astropy.units as U
import numpy as np

from ..external_skymodel import CubeWcs, is_external_source_type, read_cube_wcs
from ..instrument.channels import Channels, channels_from_resolution
from ..instrument.geometry import (
    cell_arcsec,
    image_size,
    primary_beam_fov_arcsec,
    synthesized_beam_arcsec,
)
from ..instrument.spectral_window import SpectralWindow
from ..interferometry import antenna as ual_antenna
from ..interferometry.frequency import freq_supp_extractor, freq_supp_windows
from ..interferometry.utils import closest_power_of_2
from ..observation_plan import build_single_pointing_observation_plan
from .params import SimulationParams, _clean

# Cells per synthesised beam in the planner geometry (the imaging planner's default).
PLANNER_BEAM_SAMPLING = 8


@dataclass(frozen=True)
class CubeGeometry:
    """The model cube a run simulates, and the observation values that set it.

    One resolver (:func:`resolve_cube_geometry`) serves the footprint estimate
    and the run, so ``/estimate`` reports the cube a run would make.
    """

    central_freq: U.Quantity
    band_range: U.Quantity
    delta_freq: U.Quantity
    observation_plan: Any
    max_baseline: U.Quantity
    fov: U.Quantity
    beam_size: U.Quantity
    cell_size: U.Quantity
    n_pix: int
    n_channels: int
    # The window's channels as ALMA makes them (instrument.channels): the native
    # channels each averages and the radiometer's bandwidth. None: as given.
    channels: Channels | None = None

    @property
    def channel_width_hz(self) -> float:
        return self.delta_freq.to(U.Hz).value

    @property
    def channel_averaging(self) -> int:
        return self.channels.averaged if self.channels is not None else 1

    @property
    def tdm(self) -> bool:
        """Whether ALMA's correlator makes these channels in TDM (Channels.tdm)."""
        return self.channels is not None and self.channels.tdm

    @property
    def noise_bandwidth_hz(self) -> float:
        """The bandwidth of each channel's radiometer noise."""
        if self.channels is not None and self.channels.noise_bandwidth_hz is not None:
            return self.channels.noise_bandwidth_hz
        return self.channel_width_hz

    def channel_frequencies_hz(self) -> np.ndarray:
        """The centre frequency of every channel, symmetric about ``central_freq``."""
        return self.spectral_window().frequencies_hz()

    def spectral_window(self) -> SpectralWindow:
        """The cube's channels: the one grid the uv sampling and the MS use too (T5.4)."""
        return SpectralWindow.centred(
            self.central_freq.to(U.Hz).value, self.channel_width_hz, self.n_channels
        )


# How many fields of view a cube spans (``image_size(1.5 * fov, cell)``): the
# interferometer's grid is twice that, 3 fields of view over 2 n_pix pixels.
INPUT_FIELDS_OF_VIEW = 1.5
# An input cube whose channel width is the window's within this share has the
# window's channels: an image's axis is the window's in the frame of the image
# (LSRK), wider or narrower by the observatory's velocity over c (1e-4 at most),
# and the pipeline grids the cubes of its narrowest windows on channels up to
# 2e-3 wider than the window's. Channels averaged together are twice as wide.
SAME_CHANNELS_RTOL = 1e-2


def resolve_cube_geometry(params: SimulationParams, *, strict: bool = True) -> CubeGeometry:
    """Frequencies, beam, cell and cube size for a run.

    The cell is a fifth of the synthesised beam unless ``n_pix`` is given, in
    which case the field of view sets it; the channel count is the spectral
    window's unless ``n_channels`` is given.

    An input cube (an external FITS model) sets all of that itself, from its
    header: its size, its pixel, and its frequency axis (centre, channel width,
    channels); ``n_pix`` and ``n_channels`` are then ignored. Its channels are
    the window's when their width is, within ``SAME_CHANNELS_RTOL``, and then
    keep the window's averaging and noise bandwidth; the window is the one of
    the frequency support that holds the cube's centre (:func:`_cube_window`),
    which need not be the one the row's frequency falls in. A 2D input image
    sets the size and pixel, the metadata the channels. With ``strict=False``
    (the estimate) an unreadable input falls back to the computed geometry.
    """
    source_freq = params.freq * U.GHz
    band_range, central_freq, t_channels, delta_freq = freq_supp_extractor(
        params.freq_support, source_freq
    )
    # The archive gives the window's resolution; its channels are narrower.
    channels = channels_from_resolution(delta_freq.to(U.Hz).value, band_range.to(U.Hz).value)
    delta_freq = (channels.width_hz * U.Hz).to(U.GHz)
    t_channels = int((band_range / delta_freq).decompose().value + 1e-6)
    cube = _input_cube(params, strict=strict)
    axis = _spectral_axis(cube)
    if axis is not None:
        centre_hz, width_hz, cube_channels = axis
        channels = _cube_window(params.freq_support, centre_hz, width_hz) or channels
        central_freq = (centre_hz * U.Hz).to(central_freq.unit)
        delta_freq = (width_hz * U.Hz).to(delta_freq.unit)
        band_range = (cube_channels * width_hz * U.Hz).to(band_range.unit)
        if np.isclose(width_hz, channels.width_hz, rtol=SAME_CHANNELS_RTOL):
            # The window's channels in another frame (an image's LSRK axis):
            # their averaging and, in proportion, their noise bandwidth.
            scale = width_hz / channels.width_hz
            noise = channels.noise_bandwidth_hz
            channels = replace(
                channels,
                width_hz=width_hz,
                noise_bandwidth_hz=None if noise is None else noise * scale,
            )
        else:
            # Not the window's channels: nothing known of their averaging.
            channels = Channels(width_hz)
    observation_plan = build_single_pointing_observation_plan(params)
    max_baseline_km = max(
        ual_antenna.get_max_baseline_from_antenna_array(config.antenna_array, params.main_dir)
        for config in observation_plan.configs
    )
    max_baseline = max_baseline_km * U.km
    planner = str(params.instrument_geometry).lower() == "planner"
    if planner:
        # The imaging planner's geometry (MADIV-28 T2.11): the primary beam of
        # the smallest dish as the FOV, PLANNER_BEAM_SAMPLING cells per beam.
        frequency_hz = central_freq.to(U.Hz).value
        dish = min(config.antenna_diameter_m for config in observation_plan.configs)
        fov = primary_beam_fov_arcsec(dish, frequency_hz) * U.arcsec
        beam_size = synthesized_beam_arcsec(frequency_hz, max_baseline.to(U.m).value) * U.arcsec
        cell_size = cell_arcsec(beam_size, PLANNER_BEAM_SAMPLING)
    else:
        fov = params.fov * 3600 * U.arcsec
        beam_size = ual_antenna.estimate_alma_beam_size(
            central_freq, max_baseline, return_value=False
        )
        cell_size = beam_size / 5

    n_pix = _clean(params.n_pix)
    if cube is not None:
        n_pix = cube.n_pix
        if cube.cell_arcsec:
            cell_size = cube.cell_arcsec * U.arcsec
            # The interferometer grids a cube over 1.5 fields of view: the field
            # of view that makes its pixel the cube's own.
            fov = n_pix * cell_size / INPUT_FIELDS_OF_VIEW
    elif n_pix is None:
        n_pix = image_size(1.5 * fov.value, cell_size.value, rounding="pow2")
    else:
        n_pix = closest_power_of_2(int(n_pix))
        cell_size = fov / n_pix

    n_channels = _clean(params.n_channels)
    if axis is not None:
        n_channels = axis[2]
    elif n_channels is None:
        n_channels = t_channels
    else:
        band_range = n_channels * delta_freq

    return CubeGeometry(
        central_freq=central_freq,
        band_range=band_range,
        delta_freq=delta_freq,
        observation_plan=observation_plan,
        max_baseline=max_baseline,
        fov=fov,
        beam_size=beam_size,
        cell_size=cell_size,
        n_pix=n_pix,
        n_channels=n_channels,
        channels=channels,
    )


def _cube_window(freq_support: str, centre_hz: float, width_hz: float) -> Channels | None:
    """The channels of the window an input cube was made from: the window of the
    frequency support that holds the cube's centre, and of several that do (windows
    may overlap) the first whose channels are as wide as the cube's. A member's
    windows differ in resolution and averaging, and with them in noise bandwidth
    and in the correlation of neighbouring channels. None when no window holds
    the centre."""
    held = None
    for low_ghz, high_ghz, resolution_khz in freq_supp_windows(freq_support):
        if not low_ghz * 1e9 <= centre_hz <= high_ghz * 1e9:
            continue
        channels = channels_from_resolution(resolution_khz * 1e3, (high_ghz - low_ghz) * 1e9)
        if np.isclose(width_hz, channels.width_hz, rtol=SAME_CHANNELS_RTOL):
            return channels
        held = held or channels
    return held


def _spectral_axis(cube: CubeWcs | None) -> tuple[float, float, int] | None:
    """An input cube's frequency axis: centre and channel width (Hz), channels."""
    if cube is None or cube.central_freq_hz is None or cube.channel_width_hz is None:
        return None
    if not cube.n_channels:
        return None
    return cube.central_freq_hz, cube.channel_width_hz, cube.n_channels


def _input_cube(params: SimulationParams, *, strict: bool) -> CubeWcs | None:
    """The grid of the run's input cube or image, if it has one."""
    source_type = str(params.source_type).lower()
    if not is_external_source_type(source_type) or source_type == "external-components":
        return None
    if params.external_skymodel_path is None:
        return None
    try:
        wcs = read_cube_wcs(params.external_skymodel_path)
    except (OSError, ValueError, KeyError):
        if strict:
            raise
        return None
    if source_type == "external-fits-image":  # one plane: the metadata gives the channels
        return CubeWcs(
            n_pix_x=wcs.n_pix_x,
            n_pix_y=wcs.n_pix_y,
            n_channels=None,
            central_freq_hz=None,
            channel_width_hz=None,
            descending=False,
            cell_arcsec=wcs.cell_arcsec,
        )
    return wcs


def estimate_simulation_footprint(params: SimulationParams) -> dict[str, Any]:
    """Estimate cube dimensions and raw storage footprint before running a simulation."""
    geometry = resolve_cube_geometry(params, strict=False)
    n_pix, n_channels = int(geometry.n_pix), int(geometry.n_channels)
    cell_size, beam_size = geometry.cell_size, geometry.beam_size
    voxels = int(n_channels) * int(n_pix) * int(n_pix)
    float32_gb = (voxels * np.dtype(np.float32).itemsize) / float(1024**3)
    complex64_gb = (voxels * np.dtype(np.complex64).itemsize) / float(1024**3)
    # Approximate raw footprint for the standard persisted image/cube products.
    estimated_standard_output_gb = 6.0 * float32_gb + complex64_gb

    return {
        "n_pix": int(n_pix),
        "n_channels": int(n_channels),
        "cube_shape": [int(n_channels), int(n_pix), int(n_pix)],
        "cube_voxels": voxels,
        "cell_size_arcsec": float(cell_size.to(U.arcsec).value),
        "beam_size_arcsec": float(beam_size.to(U.arcsec).value),
        "raw_single_cube_gb": float(float32_gb),
        "raw_complex_cube_gb": float(complex64_gb),
        "estimated_standard_output_gb": float(estimated_standard_output_gb),
        "note": (
            "Raw uncompressed estimate. Actual NPZ/HDF5 output can be smaller due to compression."
        ),
    }


def resolve_source_pixel_position(
    *,
    wcs: Any,
    ra: U.Quantity,
    dec: U.Quantity,
    central_freq: U.Quantity,
    n_pix: int,
    cell_size_arcsec: float,
    offset_x_arcsec: float = 0.0,
    offset_y_arcsec: float = 0.0,
) -> tuple[float, float]:
    """Resolve the source pixel position from phase center plus explicit offsets."""
    pos_x, pos_y, _ = wcs.sub(3).wcs_world2pix(ra, dec, central_freq, 0)
    pos_x += float(offset_x_arcsec) / max(float(cell_size_arcsec), 1e-12)
    pos_y += float(offset_y_arcsec) / max(float(cell_size_arcsec), 1e-12)
    pos_x = float(np.clip(pos_x, 0, n_pix - 1))
    pos_y = float(np.clip(pos_y, 0, n_pix - 1))
    return pos_x, pos_y
