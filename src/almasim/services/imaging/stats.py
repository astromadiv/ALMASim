"""Image statistics shared by imaging, quality reports and self-calibration (MADIV-28 T2.8)."""

from __future__ import annotations

import math

import numpy as np


def robust_sigma(values: np.ndarray) -> float:
    """1.4826 x the median absolute deviation of the finite values (nan if none)."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return math.nan
    return float(1.4826 * np.median(np.abs(finite - np.median(finite))))


def moment_mask(
    moment: np.ndarray,
    beam_pixels: float,
    sigma: float = 3.0,
    *,
    seed_sigma: float | None = None,
    core: np.ndarray | None = None,
) -> np.ndarray:
    """``moment`` above ``sigma`` times its robust noise, grown by one beam (a disk).

    With ``seed_sigma`` or ``core`` only the islands holding a seed are kept: a
    pixel of ``moment`` above ``seed_sigma`` times the noise, or one of
    ``core`` (which is in the mask whatever ``moment`` is there). A map of many
    beams has noise peaks above 3 sigma by the hundred; an island of them has
    no seed."""
    noise = robust_sigma(moment)
    mask = moment > sigma * noise if noise > 0 else np.zeros(moment.shape, bool)
    if seed_sigma is not None or core is not None:
        from scipy import ndimage

        seeds = np.zeros(moment.shape, bool) if core is None else np.asarray(core, bool)
        mask = mask | seeds
        if seed_sigma is not None and noise > 0:
            seeds = seeds | (moment > seed_sigma * noise)
        islands, _ = ndimage.label(mask)
        mask = np.isin(islands, np.unique(islands[seeds & mask])) & mask
    if mask.any() and np.isfinite(beam_pixels) and beam_pixels > 0:
        from scipy import ndimage

        radius = int(np.ceil(beam_pixels))
        yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        mask = ndimage.binary_dilation(mask, structure=np.hypot(yy, xx) <= beam_pixels)
    return mask
