"""The continuum of several windows at the middle of its band (MADIV-28).

WSClean's image of the output channels together is their weighted average,
so its flux is the source's at the weighted mean of their frequencies
(``EFFFREQ``). The clean model holds more: every component is fitted with a
polynomial over frequency (``-fit-spectral-pol``), and each output channel's
model image is that polynomial at the channel's frequency. A polynomial of
the same number of terms through the channels' models, pixel by pixel, is
therefore the model's spectrum, and evaluated at the frequency of the image's
axis (``CRVAL3``, the middle of the band) it is the model there: what a
multi-term clean of the ALMA pipeline calls ``tt0``. Its slope is the
spectral index, the pipeline's ``alpha``.

The image at the middle of the band is the averaged image with the cleaned
flux moved there: the difference of the two models, restored with the
image's beam, is added to it. The residual is untouched, so what was not
cleaned stays at the weighted mean frequency.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from almasim.services.imaging.products import (
    ALPHA_FILENAME,
    IMAGE_FILENAME,
    TT0_IMAGE_FILENAME,
    TT0_MODEL_FILENAME,
)

MODEL_FILENAME = "wsclean-model.fits"
RESIDUAL_FILENAME = "wsclean-residual.fits"
# The header card with the frequency an image's flux refers to.
EFFECTIVE_FREQUENCY_KEY = "EFFFREQ"
# The spectral index is kept where the restored model stands this many times
# above the residual's noise: below, it is the ratio of two noisy numbers.
ALPHA_MIN_SNR = 5.0
# ... and never below this fraction of the restored model's peak, where the
# convolution's rounding is all there is.
_ALPHA_MIN_FRACTION = 1e-3
# Half-width of the restoring kernel, in standard deviations of its major axis.
_KERNEL_SIGMAS = 5.0
_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def channel_weights(
    frequencies: Sequence[float], reference: float, terms: int
) -> tuple[np.ndarray, np.ndarray]:
    """What to multiply the channels' values by to get the value, and the
    spectral index times the value, of their polynomial at ``reference``.

    The polynomial has ``terms`` coefficients in ``x = frequency / reference
    - 1`` and is the least-squares one through the channels: ``a0 + a1 x +
    ...``. At the reference ``x`` is 0, so the value is ``a0`` and the
    spectral index ``d ln S / d ln frequency`` is ``a1 / a0``. Both
    coefficients are linear in the channels' values, hence the two rows of
    weights. One term gives the plain mean and no slope.
    """
    x = np.asarray(frequencies, dtype=float) / float(reference) - 1.0
    if not 1 <= terms <= x.size:
        raise ValueError(f"{terms} terms cannot be fitted through {x.size} channel(s)")
    solve = np.linalg.pinv(np.vander(x, terms, increasing=True))
    slope = solve[1] if terms > 1 else np.zeros(x.size)
    return solve[0], slope


def restoring_kernel(header: Any) -> np.ndarray:
    """The restoring beam of ``header`` (``BMAJ``, ``BMIN``, ``BPA``) on its
    pixel grid: an elliptical Gaussian of peak 1, so a model in Jy/pixel
    convolved with it is in Jy/beam."""
    scale_x, scale_y = float(header["CDELT1"]), float(header["CDELT2"])
    major = float(header["BMAJ"]) * _FWHM_TO_SIGMA
    minor = float(header["BMIN"]) * _FWHM_TO_SIGMA
    if major <= 0 or minor <= 0:
        raise ValueError("the image has no restoring beam")
    angle = math.radians(float(header.get("BPA", 0.0)))
    half = int(math.ceil(_KERNEL_SIGMAS * major / min(abs(scale_x), abs(scale_y))))
    offsets = np.arange(-half, half + 1)
    # Offsets on the sky, east and north, in degrees: RA grows to the left
    # when CDELT1 is negative, and the position angle runs from north to east.
    east = offsets[np.newaxis, :] * scale_x
    north = offsets[:, np.newaxis] * scale_y
    along = east * math.sin(angle) + north * math.cos(angle)
    across = east * math.cos(angle) - north * math.sin(angle)
    return np.exp(-0.5 * ((along / major) ** 2 + (across / minor) ** 2))


def restore(model: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """``model`` convolved with ``kernel``, on the model's grid."""
    from scipy.signal import fftconvolve

    return fftconvolve(model, kernel, mode="same")


def _plane(path: str | os.PathLike[str]) -> tuple[np.ndarray, Any]:
    """The one image plane of a FITS file (float64, blanks as 0) and its header."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdus:
        data, header = hdus[0].data, hdus[0].header.copy()
    if data is None or np.squeeze(data).ndim != 2:
        raise ValueError(f"{Path(path).name} is not one image plane")
    return np.nan_to_num(np.squeeze(data).astype(float)), header


def _robust_rms(values: np.ndarray) -> float:
    """The noise of ``values`` from their median absolute deviation."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(finite - np.median(finite))))


def write_band_centre_products(
    output_dir: str | os.PathLike[str],
    channel_models: Sequence[str | os.PathLike[str]],
    *,
    terms: int,
    effective_frequency: float | None = None,
) -> dict[str, Any] | None:
    """Write the image, the model and the spectral index at the middle of the band.

    ``channel_models`` are WSClean's model images of the output channels of
    the joint image in ``output_dir`` (``wsclean-image.fits``,
    ``wsclean-model.fits``, ``wsclean-residual.fits``), ``terms`` the number
    of terms its components were fitted with. Returns what was done, or None
    when there is nothing to do: fewer than two channels, or one term.

    The spectral index is the ratio of the restored slope to the restored
    model, blank where the restored model is below ``ALPHA_MIN_SNR`` times
    the residual's noise (or a thousandth of its own peak, if that is more).
    """
    from astropy.io import fits

    from .fits_io import write_fits_atomic

    out = Path(output_dir)
    terms = min(int(terms), len(channel_models))
    if len(channel_models) < 2 or terms < 2:
        return None
    image, header = _plane(out / IMAGE_FILENAME)
    average_model, model_header = _plane(out / MODEL_FILENAME)
    reference = float(header["CRVAL3"])
    planes, frequencies = [], []
    for path in channel_models:
        plane, plane_header = _plane(path)
        if plane.shape != image.shape:
            raise ValueError(f"{Path(path).name} is not on the image's grid")
        planes.append(plane)
        frequencies.append(float(plane_header["CRVAL3"]))
    value, slope = channel_weights(frequencies, reference, terms)
    model = sum(weight * plane for weight, plane in zip(value, planes, strict=True))
    model_slope = sum(weight * plane for weight, plane in zip(slope, planes, strict=True))
    kernel = restoring_kernel(header)
    centred = image + restore(model - average_model, kernel)
    restored = restore(model, kernel)
    residual_path = out / RESIDUAL_FILENAME
    noise = _robust_rms(_plane(residual_path)[0]) if residual_path.is_file() else 0.0
    floor = max(ALPHA_MIN_SNR * noise, _ALPHA_MIN_FRACTION * float(restored.max()), 0.0)
    bright = restored > floor
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(bright, restore(model_slope, kernel) / restored, np.nan)

    shape = tuple(int(header[f"NAXIS{axis}"]) for axis in range(int(header["NAXIS"]), 0, -1))
    note = (
        f"ALMASim: clean model at {reference / 1e9:.6f} GHz, a polynomial of {terms} terms "
        f"through {len(planes)} output channels"
    )
    for name, values, base, unit, extra in (
        (TT0_IMAGE_FILENAME, centred, header, header.get("BUNIT", ""), "; residual as averaged"),
        (TT0_MODEL_FILENAME, model, model_header, model_header.get("BUNIT", ""), ""),
        (ALPHA_FILENAME, alpha, header, "", "; spectral index of it"),
    ):
        product_header = base.copy()
        product_header["BUNIT"] = unit
        product_header[EFFECTIVE_FREQUENCY_KEY] = (reference, "[Hz] frequency of the cleaned flux")
        if name == ALPHA_FILENAME:
            product_header["BTYPE"] = "Spectral Index"
            product_header["ALPHASNR"] = (ALPHA_MIN_SNR, "blank below this restored model / noise")
        product_header.add_history(note + extra)
        data = values.astype(np.float32).reshape(shape)
        write_fits_atomic(out / name, [fits.PrimaryHDU(data, header=product_header)])
    cleaned, averaged = float(model.sum()), float(average_model.sum())
    return {
        "reference_hz": reference,
        "effective_hz": effective_frequency,
        "terms": terms,
        "channels": len(planes),
        "cleaned_flux_ratio": cleaned / averaged if averaged else None,
        "alpha_pixels": int(np.isfinite(alpha).sum()),
    }


def band_centre_note(info: Mapping[str, Any]) -> str:
    """One line for the task log on what ``write_band_centre_products`` did."""
    ratio = info.get("cleaned_flux_ratio")
    flux = "" if ratio is None else f"; cleaned flux {ratio:.4f} of the averaged model's"
    return (
        f"image at the middle of the band: the clean model at "
        f"{info['reference_hz'] / 1e9:.6f} GHz, {info['terms']} terms through "
        f"{info['channels']} output channels{flux}; spectral index in "
        f"{info['alpha_pixels']} pixels"
    )
