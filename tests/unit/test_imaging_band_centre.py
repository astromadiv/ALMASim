"""The continuum of several windows at the middle of its band."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from almasim.services.imaging import band_centre
from almasim.services.imaging.products import (
    ALPHA_FILENAME,
    IMAGE_FILENAME,
    TT0_IMAGE_FILENAME,
    TT0_MODEL_FILENAME,
)

pytestmark = pytest.mark.unit

REFERENCE = 100e9
SIZE = 64


def _header(frequency: float, unit: str, weight: float | None = None) -> fits.Header:
    header = fits.Header()
    for card, value in (
        ("CTYPE1", "RA---SIN"), ("CRVAL1", 10.0), ("CRPIX1", SIZE / 2 + 1), ("CDELT1", -1e-4),
        ("CTYPE2", "DEC--SIN"), ("CRVAL2", -30.0), ("CRPIX2", SIZE / 2 + 1), ("CDELT2", 1e-4),
        ("CTYPE3", "FREQ"), ("CRVAL3", frequency), ("CRPIX3", 1.0), ("CDELT3", 16e9),
        ("CTYPE4", "STOKES"), ("CRVAL4", 1.0), ("CRPIX4", 1.0), ("CDELT4", 1.0),
        ("BMAJ", 6e-4), ("BMIN", 4e-4), ("BPA", 30.0), ("BUNIT", unit),
    ):  # fmt: skip
        header[card] = value
    if weight is not None:
        header["WSCIMGWG"] = weight
    return header


def _write(path: Path, plane: np.ndarray, header: fits.Header) -> Path:
    fits.PrimaryHDU(plane.astype(np.float32)[None, None], header=header).writeto(path)
    return path


def _joint_image(folder: Path, spectra: dict[tuple[int, int], tuple[float, float]], noise=0.0):
    """A joint image as WSClean leaves it: components (pixel -> flux at the
    reference, spectral index there) with a spectrum linear in frequency, three
    output channels of weights 1, 1 and 4, their average and its restored image."""
    frequencies, weights = [92e9, 100e9, 108e9], np.array([1.0, 1.0, 4.0])
    kernel = band_centre.restoring_kernel(_header(REFERENCE, "JY/BEAM"))
    rng = np.random.default_rng(3)
    residual = noise * rng.normal(size=(SIZE, SIZE))
    models = []
    for channel, frequency in enumerate(frequencies):
        model = np.zeros((SIZE, SIZE))
        for (y, x), (flux, alpha) in spectra.items():
            model[y, x] = flux * (1.0 + alpha * (frequency / REFERENCE - 1.0))
        models.append(model)
        _write(
            folder / f"wsclean-{channel:04d}-model.fits",
            model,
            _header(frequency, "JY/PIXEL", weights[channel]),
        )
    average = sum(w * m for w, m in zip(weights / weights.sum(), models, strict=True))
    _write(folder / "wsclean-model.fits", average, _header(REFERENCE, "JY/PIXEL"))
    _write(folder / "wsclean-residual.fits", residual, _header(REFERENCE, "JY/BEAM"))
    restored = band_centre.restore(average, kernel) + residual
    _write(folder / IMAGE_FILENAME, restored, _header(REFERENCE, "JY/BEAM"))
    return sorted(folder.glob("wsclean-0*-model.fits")), restored


def test_the_channel_weights_give_the_value_and_the_slope_at_the_reference():
    frequencies = np.array([92e9, 100e9, 108e9])
    spectrum = 2.0 * (1.0 + 3.0 * (frequencies / REFERENCE - 1.0))  # 2 Jy, index 3
    value, slope = band_centre.channel_weights(frequencies, REFERENCE, 2)
    assert value @ spectrum == pytest.approx(2.0) and slope @ spectrum == pytest.approx(6.0)
    # The reference need not be a channel's frequency, nor the channels evenly spread.
    value, slope = band_centre.channel_weights([93e9, 96e9, 107e9], 101e9, 2)
    line = 1.0 + 2.0 * (np.array([93e9, 96e9, 107e9]) / 101e9 - 1.0)
    assert value @ line == pytest.approx(1.0) and slope @ line == pytest.approx(2.0)
    # One term is the plain mean, with no slope.
    value, slope = band_centre.channel_weights(frequencies, REFERENCE, 1)
    assert value == pytest.approx([1 / 3] * 3) and not slope.any()
    with pytest.raises(ValueError, match="3 terms cannot be fitted through 2"):
        band_centre.channel_weights([1.0, 2.0], 1.5, 3)


def test_the_restoring_kernel_is_the_headers_beam_with_a_peak_of_one():
    header = _header(REFERENCE, "JY/BEAM")
    kernel = band_centre.restoring_kernel(header)
    half = kernel.shape[0] // 2
    assert kernel.shape[0] == kernel.shape[1] and kernel[half, half] == 1.0
    # Its sum is the beam's area in pixels.
    area = math.pi * 6e-4 * 4e-4 / (4 * math.log(2)) / 1e-4**2
    assert kernel.sum() == pytest.approx(area, rel=1e-3)
    # The major axis points 30 degrees east of north: up and to the left, RA growing leftwards.
    step = 3
    towards = kernel[half + round(step * math.cos(math.radians(30))), half - round(step * 0.5)]
    mirrored = kernel[half + round(step * math.cos(math.radians(30))), half + round(step * 0.5)]
    assert towards > mirrored
    header["BPA"] = 0.0
    upright = band_centre.restoring_kernel(header)
    assert upright[half + 3, half] == pytest.approx(math.exp(-4 * math.log(2) * (3e-4 / 6e-4) ** 2))
    assert upright[half, half + 2] == pytest.approx(math.exp(-4 * math.log(2) * (2e-4 / 4e-4) ** 2))
    header["BMAJ"] = 0.0
    with pytest.raises(ValueError, match="no restoring beam"):
        band_centre.restoring_kernel(header)


def test_the_image_at_the_middle_of_the_band_moves_the_cleaned_flux_there(tmp_path):
    # A steep source and a flat one: only the steep one changes.
    planes, averaged = _joint_image(tmp_path, {(20, 20): (1.0, 3.0), (44, 40): (0.5, 0.0)}, 1e-3)
    info = band_centre.write_band_centre_products(tmp_path, planes, terms=2)

    centred = fits.getdata(tmp_path / TT0_IMAGE_FILENAME)
    assert centred.shape == (1, 1, SIZE, SIZE)
    # The average sits at (92 + 100 + 4 * 108) / 6 = 104 GHz: the steep source is 12 % up there.
    assert averaged[20, 20] == pytest.approx(1.12, abs=5e-3)
    assert centred[0, 0, 20, 20] == pytest.approx(1.0, abs=5e-3)
    assert centred[0, 0, 44, 40] == pytest.approx(averaged[44, 40], abs=1e-6)
    model = fits.getdata(tmp_path / TT0_MODEL_FILENAME)[0, 0]
    assert model[20, 20] == pytest.approx(1.0) and model[44, 40] == pytest.approx(0.5)
    alpha = fits.getdata(tmp_path / ALPHA_FILENAME)[0, 0]
    assert alpha[20, 20] == pytest.approx(3.0, abs=1e-4)
    assert alpha[44, 40] == pytest.approx(0.0, abs=1e-4)
    assert np.isnan(alpha[2, 2]), "blank away from the model"
    assert info["reference_hz"] == REFERENCE and info["terms"] == 2 and info["channels"] == 3
    assert info["cleaned_flux_ratio"] == pytest.approx(1.5 / 1.62)
    assert info["alpha_pixels"] == np.isfinite(alpha).sum() > 0

    for name in (TT0_IMAGE_FILENAME, TT0_MODEL_FILENAME, ALPHA_FILENAME):
        header = fits.getheader(tmp_path / name)
        assert header["EFFFREQ"] == REFERENCE
        assert "clean model at 100.000000 GHz" in " ".join(header["HISTORY"])
    assert fits.getheader(tmp_path / TT0_IMAGE_FILENAME)["BUNIT"] == "JY/BEAM"
    assert fits.getheader(tmp_path / TT0_MODEL_FILENAME)["BUNIT"] == "JY/PIXEL"
    assert fits.getheader(tmp_path / ALPHA_FILENAME)["BTYPE"] == "Spectral Index"
    assert "cleaned flux 0.9259 of the averaged model's" in band_centre.band_centre_note(info)


def test_one_channel_or_one_term_leaves_nothing_to_move(tmp_path):
    planes, _ = _joint_image(tmp_path, {(20, 20): (1.0, 3.0)})
    assert band_centre.write_band_centre_products(tmp_path, planes[:1], terms=2) is None
    assert band_centre.write_band_centre_products(tmp_path, planes, terms=1) is None
    assert not (tmp_path / TT0_IMAGE_FILENAME).exists()


def test_models_off_the_images_grid_or_without_a_plane_are_refused(tmp_path):
    planes, _ = _joint_image(tmp_path, {(20, 20): (1.0, 3.0)})
    small = tmp_path / "small.fits"
    fits.PrimaryHDU(np.zeros((1, 1, 8, 8), np.float32), header=_header(92e9, "JY/PIXEL")).writeto(
        small
    )
    with pytest.raises(ValueError, match="not on the image's grid"):
        band_centre.write_band_centre_products(tmp_path, [small, planes[1]], terms=2)
    cube = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.zeros((2, 8, 8), np.float32)).writeto(cube)
    with pytest.raises(ValueError, match="not one image plane"):
        band_centre.write_band_centre_products(tmp_path, [cube, planes[1]], terms=2)


def test_an_empty_model_and_no_residual_give_a_blank_spectral_index(tmp_path):
    planes, _ = _joint_image(tmp_path, {})
    (tmp_path / "wsclean-residual.fits").unlink()
    info = band_centre.write_band_centre_products(tmp_path, planes, terms=2)
    assert info["cleaned_flux_ratio"] is None and info["alpha_pixels"] == 0
    assert "cleaned flux" not in band_centre.band_centre_note(info)
