"""Frequency support and utility functions for interferometry."""

import astropy.units as U
import numpy as np


def remove_non_numeric(text: str) -> str:
    """
    Strip characters that are not digits or decimal points.

    Parameters
    ----------
    text : str
        Input text string

    Returns
    -------
    str
        Text with only digits and decimal points
    """
    if not text:
        return ""
    numbers = "0123456789."
    return "".join(char for char in text if char in numbers)


def freq_supp_windows(freq_sup: str) -> list[tuple[float, float, float]]:
    """Every window of a frequency support string
    ("[freq_min..freq_maxGHz,resolutionkHz,...] U [...]") as (lowest GHz,
    highest GHz, resolution kHz), in the string's order. A part that does not
    parse, or whose resolution is not positive, is left out."""
    windows = []
    for part in (freq_sup or "").split("U"):
        part = part.strip()
        if not (part.startswith("[") and part.endswith("]")):
            continue
        sup = part[1:-1].split(",")
        freq_range = sup[0].split("..")
        if len(sup) < 2 or len(freq_range) < 2:
            continue
        try:
            low = float(remove_non_numeric(freq_range[0]))
            high = float(remove_non_numeric(freq_range[1]))
            resolution = float(remove_non_numeric(sup[1]))
        except ValueError:
            continue
        if resolution > 0:
            windows.append((low, high, resolution))
    return windows


def freq_supp_extractor(
    freq_sup: str, obs_freq: U.Quantity
) -> tuple[U.Quantity, U.Quantity, int, U.Quantity]:
    """
    Extract frequency support parameters from a formatted string.

    Parameters
    ----------
    freq_sup : str
        Frequency support string in the form
        "[freq_min..freq_maxGHz,delta_freqkHz,...] U [...]"
    obs_freq : U.Quantity
        Observed frequency to match against frequency ranges

    Returns
    -------
    tuple
        (band_range, central_freq, n_channels, freq_delta) in GHz, GHz, int, GHz.
        freq_delta is the window's resolution as the archive gives it, and
        n_channels the band over it; instrument.channels gives the channels.

    Raises
    ------
    ValueError
        If no valid frequency range is found or obs_freq doesn't match any range
    """
    if not freq_sup or not freq_sup.strip():
        raise ValueError("Frequency support string cannot be empty")

    freq_band, n_channels, freq_mins, freq_maxs, freq_ds = [], [], [], [], []
    for low, high, resolution_khz in freq_supp_windows(freq_sup):
        freq_min, freq_max = low * U.GHz, high * U.GHz
        freq_d = (resolution_khz * U.kHz).to(U.GHz)
        freq_b = freq_max - freq_min
        n_chan = int(freq_b / freq_d)
        if n_chan <= 0:
            continue

        freq_band.append(freq_b)
        n_channels.append(n_chan)
        freq_mins.append(freq_min)
        freq_maxs.append(freq_max)
        freq_ds.append(freq_d)

    if not freq_mins:
        raise ValueError("No valid frequency ranges found in frequency support string")

    freq_ranges = np.array(
        [[freq_mins[i].value, freq_maxs[i].value] for i in range(len(freq_mins))]
    )

    # Find matching frequency range
    matches = np.argwhere(
        (obs_freq.value >= freq_ranges[:, 0]) & (obs_freq.value <= freq_ranges[:, 1])
    )

    if len(matches) == 0:
        raise ValueError(
            f"Observed frequency {obs_freq.value} GHz does not match any frequency range"
        )

    idx_ = matches[0][0]
    freq_range = freq_ranges[idx_]
    band_range = freq_range[1] - freq_range[0]
    n_channels_val = n_channels[idx_]
    central_freq = freq_range[0] + band_range / 2
    freq_d = freq_ds[idx_]

    return band_range * U.GHz, central_freq * U.GHz, n_channels_val, freq_d
