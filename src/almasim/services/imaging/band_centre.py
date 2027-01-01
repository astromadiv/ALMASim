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

The residual gets the same treatment. Each output channel has its own
residual image, and the averaged residual is their mean by the channels'
imaging weights. The polynomial of the same number of terms through the
channels' residuals, fitted with those weights and evaluated at ``CRVAL3``,
is the residual at the middle of the band: the pipeline's ``tt0`` residual.
Its noise is the fit's there, higher than the average's the further
``CRVAL3`` is from the weighted mean frequency.

The image at the middle of the band is the averaged image with its model and
its residual both moved there: the differences of the two models (restored
with the image's beam) and of the two residuals are added to it.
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
    TT0_RESIDUAL_FILENAME,
)

MODEL_FILENAME = "wsclean-model.fits"
RESIDUAL_FILENAME = "wsclean-residual.fits"
# The header card with the frequency an image's flux refers to.
EFFECTIVE_FREQUENCY_KEY = "EFFFREQ"
# WSClean's card with an output channel's imaging weight: the weight of its
# image in the image of the channels together.
CHANNEL_WEIGHT_KEY = "WSCIMGWG"
# The fractional bandwidth above which the ALMA pipeline images a continuum
# with two terms, and delivers a ``tt0`` image in place of a single-term one.
TWO_TERM_FRACTIONAL_BANDWIDTH = 0.1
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
    frequencies: Sequence[float],
    reference: float,
    terms: int,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """What to multiply the channels' values by to get the value, and the
    spectral index times the value, of their polynomial at ``reference``.

    The polynomial has ``terms`` coefficients in ``x = frequency / reference
    - 1`` and is the least-squares one through the channels: ``a0 + a1 x +
    ...``. At the reference ``x`` is 0, so the value is ``a0`` and the
    spectral index ``d ln S / d ln frequency`` is ``a1 / a0``. Both
    coefficients are linear in the channels' values, hence the two rows of
    weights. One term gives the mean and no slope.

    ``weights`` are the channels' weights in the fit (their imaging weights,
    the inverse of their noise variances); without them every channel counts
    the same.
    """
    x = np.asarray(frequencies, dtype=float) / float(reference) - 1.0
    if not 1 <= terms <= x.size:
        raise ValueError(f"{terms} terms cannot be fitted through {x.size} channel(s)")
    root = np.ones(x.size) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
    if root.shape != x.shape or not np.all(np.isfinite(root)) or np.count_nonzero(root) < terms:
        raise ValueError("the channels' weights do not allow the fit")
    # Weighted least squares: the unweighted solution of the rows scaled by
    # the square roots of their weights.
    solve = np.linalg.pinv(np.vander(x, terms, increasing=True) * root[:, np.newaxis]) * root
    slope = solve[1] if terms > 1 else np.zeros(x.size)
    return solve[0], slope


def noise_ratio(value_weights: Sequence[float] | np.ndarray, weights: Sequence[float]) -> float:
    """The noise of a combination of the channels (``value_weights``) over
    the noise of their mean by ``weights``, the inverse of their variances."""
    combine = np.asarray(value_weights, dtype=float)
    inverse_variance = np.asarray(weights, dtype=float)
    used = inverse_variance > 0
    variance = float(np.sum(combine[used] ** 2 / inverse_variance[used]))
    return math.sqrt(variance * float(inverse_variance[used].sum()))


def fractional_bandwidth(edges: Sequence[tuple[float, float]]) -> float:
    """The span of the windows' frequency ranges over its middle frequency."""
    low = min(min(pair) for pair in edges)
    high = max(max(pair) for pair in edges)
    return 2.0 * (high - low) / (high + low)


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
    channel_residuals: Sequence[str | os.PathLike[str]],
    *,
    terms: int,
    effective_frequency: float | None = None,
) -> dict[str, Any] | None:
    """Write the image, the model, the residual and the spectral index at the
    middle of the band.

    ``channel_models`` and ``channel_residuals`` are WSClean's model and
    residual images of the output channels of the joint image in
    ``output_dir`` (``wsclean-image.fits``, ``wsclean-model.fits``,
    ``wsclean-residual.fits``), channel by channel in the same order;
    ``terms`` is the number of terms its components were fitted with. Returns
    what was done, or None when there is nothing to do: fewer than two
    channels, or one term.

    The spectral index is the slope of the image over the image, model and
    residual together as in the pipeline's ``alpha``, blank where the image
    is below ``ALPHA_MIN_SNR`` times the noise of its residual (or a
    thousandth of the restored model's peak, if that is more).
    """
    from astropy.io import fits

    from .fits_io import write_fits_atomic

    out = Path(output_dir)
    terms = min(int(terms), len(channel_models))
    if len(channel_models) < 2 or terms < 2:
        return None
    if len(channel_residuals) != len(channel_models):
        raise ValueError(
            f"{len(channel_models)} channel model(s) and {len(channel_residuals)} residual(s)"
        )
    image, header = _plane(out / IMAGE_FILENAME)
    average_model, model_header = _plane(out / MODEL_FILENAME)
    average_residual, residual_header = _plane(out / RESIDUAL_FILENAME)
    reference = float(header["CRVAL3"])

    def channels(paths: Sequence[str | os.PathLike[str]]) -> tuple[list[np.ndarray], list[Any]]:
        planes, headers = [], []
        for path in paths:
            plane, plane_header = _plane(path)
            if plane.shape != image.shape:
                raise ValueError(f"{Path(path).name} is not on the image's grid")
            planes.append(plane)
            headers.append(plane_header)
        return planes, headers

    def combine(weights: np.ndarray, planes: list[np.ndarray]) -> np.ndarray:
        return sum(weight * plane for weight, plane in zip(weights, planes, strict=True))

    # The model: its channels lie on the components' polynomials, so the
    # polynomial through them is theirs whatever the channels' weights.
    models, model_headers = channels(channel_models)
    frequencies = [float(each["CRVAL3"]) for each in model_headers]
    value, slope = channel_weights(frequencies, reference, terms)
    model, model_slope = combine(value, models), combine(slope, models)
    del models
    # The residual: noise and what was not cleaned, fitted with the weights
    # the channels have in the averaged image.
    residuals, residual_headers = channels(channel_residuals)
    weights = [float(each[CHANNEL_WEIGHT_KEY]) for each in residual_headers]
    residual_frequencies = [float(each["CRVAL3"]) for each in residual_headers]
    fit_value, fit_slope = channel_weights(residual_frequencies, reference, terms, weights)
    residual, residual_slope = combine(fit_value, residuals), combine(fit_slope, residuals)
    del residuals

    kernel = restoring_kernel(header)
    restored = restore(model, kernel)
    # The averaged image is WSClean's restoration; only the differences are ours.
    centred = image + restore(model - average_model, kernel) + (residual - average_residual)
    noise = _robust_rms(residual)
    floor = max(ALPHA_MIN_SNR * noise, _ALPHA_MIN_FRACTION * float(restored.max()), 0.0)
    bright = centred > floor
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(bright, (restore(model_slope, kernel) + residual_slope) / centred, np.nan)

    shape = tuple(int(header[f"NAXIS{axis}"]) for axis in range(int(header["NAXIS"]), 0, -1))
    note = (
        f"ALMASim: at {reference / 1e9:.6f} GHz, a polynomial of {terms} terms "
        f"through {len(frequencies)} output channels"
    )
    for name, values, base, extra in (
        (TT0_IMAGE_FILENAME, centred, header, "; clean model and residual"),
        (TT0_MODEL_FILENAME, model, model_header, "; clean model"),
        (TT0_RESIDUAL_FILENAME, residual, residual_header, "; residual, by the channels' weights"),
        (ALPHA_FILENAME, alpha, header, "; spectral index of model and residual"),
    ):
        product_header = base.copy()
        product_header["BUNIT"] = "" if name == ALPHA_FILENAME else base.get("BUNIT", "")
        product_header[EFFECTIVE_FREQUENCY_KEY] = (reference, "[Hz] frequency of the flux")
        if name == ALPHA_FILENAME:
            product_header["BTYPE"] = "Spectral Index"
            product_header["ALPHASNR"] = (ALPHA_MIN_SNR, "blank below this image / noise")
        product_header.add_history(note + extra)
        data = values.astype(np.float32).reshape(shape)
        write_fits_atomic(out / name, [fits.PrimaryHDU(data, header=product_header)])
    cleaned, averaged = float(model.sum()), float(average_model.sum())
    return {
        "reference_hz": reference,
        "effective_hz": effective_frequency,
        "terms": terms,
        "channels": len(frequencies),
        "cleaned_flux_ratio": cleaned / averaged if averaged else None,
        "noise_ratio": noise_ratio(fit_value, weights),
        "alpha_pixels": int(np.isfinite(alpha).sum()),
    }


def band_centre_note(info: Mapping[str, Any]) -> str:
    """One line for the task log on what ``write_band_centre_products`` did."""
    ratio = info.get("cleaned_flux_ratio")
    flux = "" if ratio is None else f"; cleaned flux {ratio:.4f} of the averaged model's"
    return (
        f"image at the middle of the band: the clean model and the residual at "
        f"{info['reference_hz'] / 1e9:.6f} GHz, {info['terms']} terms through "
        f"{info['channels']} output channels{flux}; noise {info['noise_ratio']:.3f} of the "
        f"averaged image's; spectral index in {info['alpha_pixels']} pixels"
    )


def two_term_note(fraction: float) -> str:
    """One line for the task log on which image the ALMA pipeline makes of this band."""
    if fraction > TWO_TERM_FRACTIONAL_BANDWIDTH:
        which = (
            "two terms: its image is a tt0, the counterpart of the image at the middle of the band"
        )
    else:
        which = "one term: its image is the counterpart of the averaged image"
    return (
        f"fractional bandwidth {fraction:.3f}: the ALMA pipeline images it with {which} "
        f"(two terms above {TWO_TERM_FRACTIONAL_BANDWIDTH})"
    )
