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
    TT0_RESIDUAL_FILENAME,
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


FREQUENCIES, WEIGHTS = [92e9, 100e9, 108e9], np.array([1.0, 1.0, 4.0])


def _joint_image(
    folder: Path,
    spectra: dict[tuple[int, int], tuple[float, float]],
    noise=0.0,
    uncleaned: dict[tuple[int, int], tuple[float, float]] | None = None,
):
    """A joint image as WSClean leaves it: components (pixel -> flux at the
    reference, spectral index there) with a spectrum linear in frequency, three
    output channels of weights 1, 1 and 4, their average and its restored image.

    Each channel's residual is noise of variance ``noise**2 / weight`` plus the
    ``uncleaned`` emission, given as the components are. Returns the channels'
    models, their residuals and the averaged image.
    """
    kernel = band_centre.restoring_kernel(_header(REFERENCE, "JY/BEAM"))
    rng = np.random.default_rng(3)
    models, residuals = [], []
    for channel, frequency in enumerate(FREQUENCIES):
        model = np.zeros((SIZE, SIZE))
        for (y, x), (flux, alpha) in spectra.items():
            model[y, x] = flux * (1.0 + alpha * (frequency / REFERENCE - 1.0))
        models.append(model)
        residual = noise / math.sqrt(WEIGHTS[channel]) * rng.normal(size=(SIZE, SIZE))
        for (y, x), (flux, alpha) in (uncleaned or {}).items():
            residual[y, x] += flux * (1.0 + alpha * (frequency / REFERENCE - 1.0))
        residuals.append(residual)
        header = _header(frequency, "JY/PIXEL", WEIGHTS[channel])
        _write(folder / f"wsclean-{channel:04d}-model.fits", model, header)
        header["BUNIT"] = "JY/BEAM"
        _write(folder / f"wsclean-{channel:04d}-residual.fits", residual, header)
    share = WEIGHTS / WEIGHTS.sum()
    average = sum(w * m for w, m in zip(share, models, strict=True))
    residual = sum(w * r for w, r in zip(share, residuals, strict=True))
    _write(folder / "wsclean-model.fits", average, _header(REFERENCE, "JY/PIXEL"))
    _write(folder / "wsclean-residual.fits", residual, _header(REFERENCE, "JY/BEAM"))
    restored = band_centre.restore(average, kernel) + residual
    _write(folder / IMAGE_FILENAME, restored, _header(REFERENCE, "JY/BEAM"))
    return (
        sorted(folder.glob("wsclean-0*-model.fits")),
        sorted(folder.glob("wsclean-0*-residual.fits")),
        restored,
    )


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


def test_weighted_channels_fit_the_same_line_with_the_noise_of_the_fit():
    frequencies = np.array(FREQUENCIES)
    line = 2.0 * (1.0 + 3.0 * (frequencies / REFERENCE - 1.0))
    value, slope = band_centre.channel_weights(frequencies, REFERENCE, 2, WEIGHTS)
    assert value @ line == pytest.approx(2.0) and slope @ line == pytest.approx(6.0)
    # Off a line the weights matter: the fit is not the unweighted one.
    plain, _ = band_centre.channel_weights(frequencies, REFERENCE, 2)
    assert plain == pytest.approx([1 / 3] * 3) and value == pytest.approx([8 / 21, 5 / 21, 8 / 21])
    # The mean by the weights has the least noise; the fit at 100 GHz, 4 GHz
    # below the weighted mean of 104 GHz, has sqrt(1 + 4**2 / variance) of it,
    # with the weighted variance of the frequencies (224 / 6 GHz**2).
    mean, _ = band_centre.channel_weights(frequencies, REFERENCE, 1, WEIGHTS)
    assert mean == pytest.approx(WEIGHTS / WEIGHTS.sum())
    assert band_centre.noise_ratio(mean, WEIGHTS) == pytest.approx(1.0)
    expected = math.sqrt(1.0 + 16.0 / (224.0 / 6.0))
    assert band_centre.noise_ratio(value, WEIGHTS) == pytest.approx(expected)
    # A channel of no weight takes no part; too few weighted channels is an error.
    value, _ = band_centre.channel_weights(frequencies, REFERENCE, 2, [1.0, 0.0, 4.0])
    assert value[1] == pytest.approx(0.0) and value @ line == pytest.approx(2.0)
    with pytest.raises(ValueError, match="weights do not allow the fit"):
        band_centre.channel_weights(frequencies, REFERENCE, 2, [0.0, 0.0, 4.0])


def test_the_fractional_bandwidth_decides_what_the_pipeline_images():
    fraction = band_centre.fractional_bandwidth([(93.1e9, 93.2e9), (107.2e9, 109.0e9)])
    assert fraction == pytest.approx(15.9 / 101.05)
    assert "with two terms: its image is a tt0" in band_centre.two_term_note(fraction)
    narrow = band_centre.fractional_bandwidth([(250e9, 252e9), (266e9, 268e9)])
    assert narrow == pytest.approx(18.0 / 259.0)
    assert "with one term: its image is the counterpart of the averaged image" in (
        band_centre.two_term_note(narrow)
    )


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
    planes, residuals, averaged = _joint_image(
        tmp_path, {(20, 20): (1.0, 3.0), (44, 40): (0.5, 0.0)}, 1e-5
    )
    info = band_centre.write_band_centre_products(tmp_path, planes, residuals, terms=2)

    centred = fits.getdata(tmp_path / TT0_IMAGE_FILENAME)
    assert centred.shape == (1, 1, SIZE, SIZE)
    # The average sits at (92 + 100 + 4 * 108) / 6 = 104 GHz: the steep source is 12 % up there.
    assert averaged[20, 20] == pytest.approx(1.12, abs=5e-3)
    assert centred[0, 0, 20, 20] == pytest.approx(1.0, abs=5e-3)
    assert centred[0, 0, 44, 40] == pytest.approx(averaged[44, 40], abs=1e-4)
    model = fits.getdata(tmp_path / TT0_MODEL_FILENAME)[0, 0]
    assert model[20, 20] == pytest.approx(1.0) and model[44, 40] == pytest.approx(0.5)
    alpha = fits.getdata(tmp_path / ALPHA_FILENAME)[0, 0]
    assert alpha[20, 20] == pytest.approx(3.0, abs=1e-2)
    assert alpha[44, 40] == pytest.approx(0.0, abs=1e-2)
    assert np.isnan(alpha[2, 2]), "blank away from the model"
    assert info["reference_hz"] == REFERENCE and info["terms"] == 2 and info["channels"] == 3
    assert info["cleaned_flux_ratio"] == pytest.approx(1.5 / 1.62)
    assert info["alpha_pixels"] == np.isfinite(alpha).sum() > 0

    for name in (TT0_IMAGE_FILENAME, TT0_MODEL_FILENAME, TT0_RESIDUAL_FILENAME, ALPHA_FILENAME):
        header = fits.getheader(tmp_path / name)
        assert header["EFFFREQ"] == REFERENCE
        assert "ALMASim: at 100.000000 GHz, a polynomial of 2 terms" in "".join(header["HISTORY"])
    assert fits.getheader(tmp_path / TT0_IMAGE_FILENAME)["BUNIT"] == "JY/BEAM"
    assert fits.getheader(tmp_path / TT0_RESIDUAL_FILENAME)["BUNIT"] == "JY/BEAM"
    assert fits.getheader(tmp_path / TT0_MODEL_FILENAME)["BUNIT"] == "JY/PIXEL"
    assert fits.getheader(tmp_path / ALPHA_FILENAME)["BTYPE"] == "Spectral Index"
    note = band_centre.band_centre_note(info)
    assert "cleaned flux 0.9259 of the averaged model's" in note
    assert "noise 1.195 of the averaged image's" in note


def test_the_residual_moves_to_the_middle_of_the_band_with_the_fits_noise(tmp_path):
    # Nothing cleaned: a steep source left in the residual, and noise.
    planes, residuals, averaged = _joint_image(tmp_path, {}, 1e-2, uncleaned={(30, 30): (1.0, 3.0)})
    info = band_centre.write_band_centre_products(tmp_path, planes, residuals, terms=2)

    residual = fits.getdata(tmp_path / TT0_RESIDUAL_FILENAME)[0, 0]
    centred = fits.getdata(tmp_path / TT0_IMAGE_FILENAME)[0, 0]
    # With no model the image is its residual, and the source in it is at 100 GHz.
    assert centred == pytest.approx(residual, abs=1e-6)
    assert averaged[30, 30] == pytest.approx(1.12, abs=3e-2)
    assert centred[30, 30] == pytest.approx(1.0, abs=4e-2)
    # The noise is the fit's: sqrt(1 + 16 / (224 / 6)) of the average's.
    away = np.ones((SIZE, SIZE), bool)
    away[30, 30] = False
    ratio = (
        residual[away].std() / fits.getdata(tmp_path / "wsclean-residual.fits")[0, 0][away].std()
    )
    assert info["noise_ratio"] == pytest.approx(math.sqrt(1.0 + 16.0 / (224.0 / 6.0)))
    assert ratio == pytest.approx(info["noise_ratio"], rel=0.05)
    # The spectral index comes from the residual's slope there: model and residual together.
    alpha = fits.getdata(tmp_path / ALPHA_FILENAME)[0, 0]
    assert alpha[30, 30] == pytest.approx(3.0, abs=0.5)


def test_one_channel_or_one_term_leaves_nothing_to_move(tmp_path):
    planes, residuals, _ = _joint_image(tmp_path, {(20, 20): (1.0, 3.0)})
    assert (
        band_centre.write_band_centre_products(tmp_path, planes[:1], residuals[:1], terms=2) is None
    )
    assert band_centre.write_band_centre_products(tmp_path, planes, residuals, terms=1) is None
    assert not (tmp_path / TT0_IMAGE_FILENAME).exists()


def test_models_off_the_images_grid_or_without_a_plane_are_refused(tmp_path):
    planes, residuals, _ = _joint_image(tmp_path, {(20, 20): (1.0, 3.0)})
    small = tmp_path / "small.fits"
    fits.PrimaryHDU(np.zeros((1, 1, 8, 8), np.float32), header=_header(92e9, "JY/PIXEL")).writeto(
        small
    )
    with pytest.raises(ValueError, match="not on the image's grid"):
        band_centre.write_band_centre_products(tmp_path, [small, planes[1]], residuals[:2], terms=2)
    cube = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.zeros((2, 8, 8), np.float32)).writeto(cube)
    with pytest.raises(ValueError, match="not one image plane"):
        band_centre.write_band_centre_products(tmp_path, [cube, planes[1]], residuals[:2], terms=2)
    # A residual for every model, each with its channel's weight.
    with pytest.raises(ValueError, match=r"3 channel model\(s\) and 2 residual\(s\)"):
        band_centre.write_band_centre_products(tmp_path, planes, residuals[:2], terms=2)
    with fits.open(residuals[0], mode="update") as hdus:
        del hdus[0].header["WSCIMGWG"]
    with pytest.raises(KeyError, match="WSCIMGWG"):
        band_centre.write_band_centre_products(tmp_path, planes, residuals, terms=2)


def test_an_empty_model_and_an_empty_residual_give_a_blank_spectral_index(tmp_path):
    planes, residuals, _ = _joint_image(tmp_path, {})
    info = band_centre.write_band_centre_products(tmp_path, planes, residuals, terms=2)
    assert info["cleaned_flux_ratio"] is None and info["alpha_pixels"] == 0
    assert "cleaned flux" not in band_centre.band_centre_note(info)
