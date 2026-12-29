"""Fit a real window's calibration residuals: the errors the noise model's
slow_phase, fast_phase, antenna_gains and baseline_errors components draw
(MADIV-28).

The data over the window's clean model, per (baseline, scan), where the model
is bright (S/N above 10 in the group): their phase scatter beyond what the
thermal noise alone gives, by baseline length, is the per-scan atmospheric
phase (a power law in baseline length). The phase that varies within a scan
is measured in time: each row's data over the model, x(t), against the same
baseline's x one, two, ... integrations later in the scan, |x(t') - x(t)|^2
less their known thermal part, pooled by baseline length and time apart over
the groups' |<x>|^2 (a structure function, which the per-scan phase, the gains
and the model's flux all leave alone); the engine's in-scan screen on the same
rows gives the same, for its strength, slope and coherence time. Split per
scan into antenna terms, the amplitude scatter beyond what the screens give
is the antenna gains' error, and what does not close beyond the screens and
gains is the baselines' own.

One pass over the data. The references are built from it without reading it
again: a group's sum over its rows of w V M* (w = WEIGHT / scale) is, for data
G M plus thermal noise, sum G w |M|^2 plus a complex Gaussian of variance
kappa sum w |M|^2 per component, with kappa = 1 + 2 rho1 + 2 rho2 the noise's
correlation over neighbouring channels (window.json). The screens and gains
are drawn per real scan by the simulator's own engine
(interferometry.corruptions), so the fit and the simulation agree on what the
parameters mean. The statistics are research/noise_realism's (uvcompare,
fit_screen), which set the alma model's values.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..imaging.ms_geometry import import_casacore_tables
from ..imaging.products import product_path
from ..interferometry.corruptions import CorruptionModel
from .bandpass_fit import BandpassSums, fit_bandpass
from .extract import PARALLEL, _correlations, _data_descriptions, _fields, _window
from .measurements import FitBin, LineNonClosing, PhaseFit, WindowFit, WindowNoise

C_M_S = 299_792_458.0
NBINS = 10
MIN_DEN = 100.0  # S/N 10 in a (baseline, scan) group
MIN_GROUPS = 20  # groups a uv bin needs to count in a fit
SLOPES = (0.05, 0.95)  # the screens' slopes; outside them the strength is refitted at the edge
# The in-scan phase's structure function: row pairs up to MAX_LAG integrations
# apart, pooled in these bins of the lag; a (baseline-length, lag) cell needs
# MIN_PAIRS pairs. Its coherence time is searched over COHERENCES_S.
MAX_LAG = 20
LAG_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 14), (15, 20))
MIN_PAIRS = 50
COHERENCES_S = (5.0, 10.0, 20.0, 40.0, 80.0)
# The frozen-flow screen's speeds tried (m/s): the same cells, the screen moving past.
WINDS_MPS = (2.0, 4.0, 7.0, 10.0, 15.0)
FAST_SLOPES = (0.25, 0.5, 0.75)
FAST_START_UM = 100.0
# Above this continuum share of the line channels' model, the two terms cannot be told apart.
MAX_LINE_CONTINUUM_SHARE = 0.7
MODEL_SCANS = 8  # scans the engine draws the in-scan screen on, at most
OUTER_SCALE_KM = CorruptionModel().outer_scale_km  # the engine's, as the fast screen draws it


@dataclass
class _Rows:
    """Per row (one baseline at one time): its group, time, antennas and sums."""

    group: list[np.ndarray] = field(default_factory=list)
    time: list[np.ndarray] = field(default_factory=list)
    scan: list[np.ndarray] = field(default_factory=list)
    a1: list[np.ndarray] = field(default_factory=list)
    a2: list[np.ndarray] = field(default_factory=list)
    den: list[np.ndarray] = field(default_factory=list)
    num: list[np.ndarray] = field(default_factory=list)
    # The same over the line channels alone, and sum w M_c M* there (M_c the
    # continuum's model): how much of their model is continuum.
    den_line: list[np.ndarray] = field(default_factory=list)
    num_line: list[np.ndarray] = field(default_factory=list)
    cross_line: list[np.ndarray] = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        keys = ("group", "time", "scan", "a1", "a2", "den", "num")
        lines = ("den_line", "num_line", "cross_line")
        return {k: np.concatenate(getattr(self, k)) for k in keys + lines if getattr(self, k)}


def fit_window(
    ms: str | Path,
    spw: int,
    field_selection: str | int | None,
    task_dir: str | Path,
    window: WindowNoise,
    *,
    continuum: str = "masked",
    line: str = "masked",
    realizations: int = 3,
    seed: int = 0,
    max_rows: int | None = None,
) -> WindowFit:
    """Fit one window's calibration residuals against its clean model
    (``task_dir``: an ALMASim imaging task, wsclean-model.fits and
    quality.json, and for lines wsclean-cube-model.fits and its line mask)."""
    table = import_casacore_tables()
    ms, task_dir = Path(ms), Path(task_dir)
    meta = _window(table, ms, spw)
    freq = meta["freq"]
    ddids = _data_descriptions(table, ms, spw)
    fields = _fields(table, ms, field_selection)
    planes, plane_of, px, py = model_planes(task_dir, freq, continuum=continuum, line=line)
    corr = _correlations(table, ms, ddids[0])
    hands = [k for k, c in enumerate(corr) if c in PARALLEL][:2] or [0]
    scale = window.thermal.scale
    kappa = max(1.0, 1.0 + 2.0 * window.thermal.rho1 + 2.0 * window.thermal.rho2)
    query = f"DATA_DESC_ID IN [{','.join(map(str, ddids))}] AND ANTENNA1 != ANTENNA2"
    if fields is not None:
        query += f" AND FIELD_ID IN [{','.join(map(str, fields))}]"

    rows, bandpass, xy, group_bin, sampled, edges = _read_rows(
        table, ms, query, freq, (planes, plane_of, px, py), hands, scale, max_rows
    )
    r = rows.arrays()
    groups, inverse = np.unique(r["group"], return_inverse=True)
    den = np.bincount(inverse, r["den"], groups.size)
    num = np.bincount(inverse, r["num"].real, groups.size) + 1j * np.bincount(
        inverse, r["num"].imag, groups.size
    )
    first_row = np.zeros(groups.size, dtype=int)
    first_row[inverse[::-1]] = np.arange(inverse.size)[::-1]
    sampled_rows = sampled[: inverse.size]
    uvbin = group_bin[sampled_rows][first_row]
    group_scan = r["scan"][first_row]
    group_a1, group_a2 = r["a1"][first_row], r["a2"][first_row]
    bright = den > MIN_DEN
    notes: list[str] = []
    if bright.sum() < MIN_GROUPS:
        notes.append(f"{int(bright.sum())} bright (baseline, scan) groups: too faint to fit")

    freq_hz = float(np.mean(freq))
    baseline_m = np.sqrt(edges[:-1] * edges[1:]) * C_M_S / freq_hz
    keys = (group_scan[bright], group_a1[bright], group_a2[bright])
    real = _group_stats(num[bright], den[bright], uvbin[bright])
    real_solve = _antenna_solve(num[bright] / den[bright], *keys)
    ref = _Reference(
        rows=r,
        inverse=inverse,
        den=den,
        bright=bright,
        uvbin=uvbin[bright],
        keys=keys,
        xy=xy,
        wavelength_m=C_M_S / freq_hz,
        kappa=kappa,
        realizations=realizations,
        rng=np.random.default_rng(seed),
    )
    # In turn, each against a reference holding what was found before it: the
    # per-scan phase against the noise alone; the gains against that phase;
    # the in-scan phase against both (gain amplitude errors also lower the
    # mean ln|A|, on every baseline alike); the gains again with the in-scan
    # phase (its decorrelation also scatters the antennas' amplitudes); and
    # what does not close against all of them.
    thermal, _ = ref.stats(CorruptionModel())
    slow = _engine_fit(
        ref, real, thermal, CorruptionModel(), _power_law_fit(baseline_m, real, thermal, freq_hz)
    )
    gain_amp = None
    if real_solve:
        gain_amp = _gain_excess(real_solve, ref.stats(_screens(slow, None, None))[1])
    elif bright.sum() >= MIN_GROUPS:
        notes.append("antenna terms: too few bright groups per scan to solve")
    fast = _temporal_fit(ref, notes) if bright.sum() >= MIN_GROUPS else None
    baselines = None
    if real_solve:
        if fast is not None:
            gain_amp = _gain_excess(real_solve, ref.stats(_screens(slow, fast, None))[1])
        _, everything = ref.stats(_screens(slow, fast, gain_amp))
        baselines = {
            name: float(np.sqrt(max(real_solve[key] ** 2 - everything[key] ** 2, 0.0)))
            for key, name in (
                ("nonclosing_lnamp_rms", "amp_rms"),
                ("nonclosing_phase_rms_deg", "phase_rms_deg"),
            )
        }
    gains = gain_amp
    instrumental = None
    if baselines is not None and "num_line" in r:
        instrumental = _instrumental(
            ref, r, inverse, keys_of=(group_scan, group_a1, group_a2),
            model=_screens(slow, fast, gain_amp), baselines=baselines, notes=notes,
        )  # fmt: skip
    ripple, why = fit_bandpass(bandpass, kappa, np.random.default_rng(seed + 1), realizations)
    if why:
        notes.append(why)
    return WindowFit(
        name=window.name,
        bright_groups=int(bright.sum()),
        continuum_snr=_continuum_snr(task_dir),
        realizations=int(realizations),
        kappa=float(kappa),
        bins=[
            FitBin(
                baseline_m=float(b),
                groups=int(n),
                phase_rms_deg=pr,
                thermal_phase_rms_deg=pt,
                lnamp_mean=ar,
                thermal_lnamp_mean=at,
            )
            for b, n, pr, pt, ar, at in zip(
                baseline_m,
                real["n"],
                real["phase_rms_deg"],
                thermal["phase_rms_deg"],
                real["lnamp_mean"],
                thermal["lnamp_mean"],
                strict=True,
            )
        ],
        slow_phase=slow,
        fast_phase=fast,
        gain_amp_rms=gains,
        baseline_amp_rms=None if baselines is None else baselines["amp_rms"],
        baseline_phase_rms_deg=None if baselines is None else baselines["phase_rms_deg"],
        antenna_solve=real_solve or None,
        bandpass=ripple,
        line_nonclosing=instrumental,
        notes=notes,
    )


def _continuum_snr(task_dir: Path) -> float | None:
    """The task's cleaned continuum peak over its noise (quality.json), which
    tells how well the window measures gain and baseline errors."""
    try:
        snr = json.loads((task_dir / "quality.json").read_text())["continuum"]["snr"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return float(snr) if snr is not None and np.isfinite(snr) else None


def _read_rows(
    table: Any,
    ms: Path,
    query: str,
    freq: np.ndarray,
    sky: tuple[np.ndarray, np.ndarray, float, float],
    hands: list[int],
    scale: float,
    max_rows: int | None,
) -> tuple[_Rows, BandpassSums, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The one pass over the data: each row's sums (and over the line channels
    alone), each baseline's per chunk of channels, the antennas' positions,
    each row's baseline-length bin, the rows read and the bins' edges."""
    planes, plane_of, px, py = sky
    rows = _Rows()
    line_chans = plane_of > 0  # channels whose model holds a line plane
    with table(str(ms / "ANTENNA"), ack=False) as ant:
        bandpass = BandpassSums(ant.nrows(), freq)
        xy = _enu(np.asarray(ant.getcol("POSITION"), dtype=np.float64))
    with table(str(ms), ack=False) as main, main.query(query) as sel:
        nrow = sel.nrows()
        if nrow == 0:
            raise ValueError(f"{ms}: no cross-correlation rows in the window")
        uvw = sel.getcol("UVW")
        uvdist = np.hypot(uvw[:, 0], uvw[:, 1]) * float(np.mean(freq)) / C_M_S
        lo, hi = np.percentile(uvdist[uvdist > 0], [0.5, 99.5])
        edges = np.geomspace(lo, hi, NBINS + 1)
        step = 1 if not max_rows else max(1, int(np.ceil(nrow / max_rows)))
        chunk = max(16, 20_000_000 // max(1, freq.size * len(hands)))
        sampled = np.arange(0, nrow, step)
        for start in range(0, sampled.size, chunk):
            first, count = int(sampled[start]), int(min(chunk, sampled.size - start))
            take = slice(first, first + count * step, step)
            model = _predict(uvw[take], freq, planes, plane_of, px, py)
            continuum_model = None
            if line_chans.any():
                continuum_model = _predict(
                    uvw[take], freq[line_chans], planes[:1], plane_of[line_chans] * 0, px, py
                )
            _accumulate(
                rows,
                data=sel.getcol("DATA", first, count, step)[..., hands],
                flag=sel.getcol("FLAG", first, count, step)[..., hands],
                weight=_weights(sel.getcol("WEIGHT", first, count, step), hands),
                model=model,
                scale=scale,
                time=sel.getcol("TIME", first, count, step),
                scan=sel.getcol("SCAN_NUMBER", first, count, step),
                a1=sel.getcol("ANTENNA1", first, count, step),
                a2=sel.getcol("ANTENNA2", first, count, step),
                bandpass=bandpass,
                line_chans=line_chans if continuum_model is not None else None,
                continuum=continuum_model,
            )
        group_bin = np.clip(np.searchsorted(edges, uvdist) - 1, 0, NBINS - 1)
    return rows, bandpass, xy, group_bin, sampled, edges


# -- the model ----------------------------------------------------------------


def model_planes(
    task_dir: Path, chan_freq: np.ndarray, *, continuum: str = "masked", line: str = "masked"
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The distinct sky planes (FITS order, even sizes) and each channel's plane:
    the continuum model plus the line plane at its frequency.

    ``continuum``: "all" the whole clean model; "masked" only where the real
    continuum image is above 5 sigma (widened by the beam): outside it the
    model is mostly noise peaks cleaning took for sources. ``line``: "all"
    the cube model; "masked" only in the line channels (the task log's) and
    inside the line mask; "none"."""
    from astropy.io import fits

    def planes(path: Path) -> tuple[np.ndarray, Any]:
        with fits.open(path) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float64)
            header = hdul[0].header
        while data.ndim > 3:
            data = data[0]
        return np.nan_to_num(data.reshape((-1,) + data.shape[-2:])), header

    cont, header = planes(task_dir / "wsclean-model.fits")
    if continuum == "masked":
        cont = cont * _emission_mask(task_dir)[None]
    distinct = [cont[0]]
    plane_of = np.zeros(len(chan_freq), dtype=int)
    cube_path = product_path(task_dir, "wsclean-cube-model.fits")
    if line != "none" and cube_path.exists():
        cube, lh = planes(cube_path)
        if cont.shape[-2:] != cube.shape[-2:]:
            raise ValueError("the continuum and cube models are on different grids")
        centres = lh["CRVAL3"] + (np.arange(cube.shape[0]) + 1 - lh["CRPIX3"]) * lh["CDELT3"]
        idx = np.abs(chan_freq[:, None] - centres[None, :]).argmin(axis=1)
        inside = np.abs(chan_freq - centres[idx]) <= abs(lh["CDELT3"]) / 2 + 1.0
        if line == "masked":
            from .extract import line_channels_from_log

            log = task_dir.parent / f"{task_dir.name}.log"
            lines = (
                line_channels_from_log(log, len(chan_freq))
                if log.exists()
                else np.zeros(len(chan_freq), bool)
            )
            mask_path = task_dir / "wsclean-cube-linemask.fits"
            inside &= lines & mask_path.exists()
            if mask_path.exists():
                cube = cube * (planes(mask_path)[0][:1] > 0)
        for k in np.unique(idx[inside]):
            if np.any(cube[k]):
                distinct.append(cont[0] + cube[k])
                plane_of[inside & (idx == k)] = len(distinct) - 1
    sky = _even(np.stack(distinct), header)
    deg = np.pi / 180
    return sky, plane_of, abs(header["CDELT1"]) * deg, abs(header["CDELT2"]) * deg


def _even(sky: np.ndarray, header: Any) -> np.ndarray:
    """Planes padded to even sizes with the reference pixel at n // 2, as the
    predictor takes them (an odd WSClean image has it at n // 2: one pixel
    before it keeps it there)."""
    pad = []
    for axis, key in ((1, "CRPIX2"), (2, "CRPIX1")):
        n = sky.shape[axis]
        ref = int(round(float(header.get(key, n // 2 + 1)))) - 1
        if n % 2 == 0 and ref == n // 2:
            pad.append((0, 0))
        elif n % 2 and ref == n // 2:
            pad.append((1, 0))
        elif n % 2 and ref == n // 2 + 1:
            pad.append((0, 1))
        else:
            raise ValueError(f"model image: reference pixel {ref} of {n} is not at its centre")
    return np.pad(sky, ((0, 0), pad[0], pad[1]))


def _emission_mask(task_dir: Path, sigma: float = 5.0) -> np.ndarray:
    """Where the real continuum image has emission above ``sigma`` times its
    noise (quality.json), widened by the beam's major axis."""
    from astropy.io import fits
    from scipy.ndimage import binary_dilation

    with fits.open(task_dir / "wsclean-image.fits") as hdul:
        image = np.asarray(hdul[0].data, dtype=np.float64)
        cell_arcsec = abs(hdul[0].header["CDELT2"]) * 3600
    while image.ndim > 2:
        image = image[0]
    quality = json.loads((task_dir / "quality.json").read_text())["continuum"]
    radius = max(1, int(round(quality["beam_arcsec"][0] / cell_arcsec)))
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return binary_dilation(
        np.nan_to_num(image) > sigma * quality["noise_jy_beam"], x**2 + y**2 <= radius**2
    )


def _predict(uvw, freq, planes, plane_of, px, py) -> np.ndarray:
    """Model visibilities (nrows, nchan): each group of channels from its plane."""
    from ..interferometry.predict import predict_visibilities

    vis = np.zeros((len(uvw), len(freq)), dtype=np.complex128)
    for k in np.unique(plane_of):
        chans = np.flatnonzero(plane_of == k)
        chans = chans[np.argsort(freq[chans])]  # ducc0 takes rising frequencies
        if np.any(planes[k]):
            vis[:, chans] = predict_visibilities(uvw, freq[chans], planes[k], px, py)
    return vis


def _weights(weight: np.ndarray, hands: list[int]) -> np.ndarray:
    if weight.shape[1] <= max(hands):
        return np.repeat(weight.mean(axis=1, keepdims=True), len(hands), axis=1)
    return weight[:, hands]


def _enu(positions_itrf: np.ndarray) -> np.ndarray:
    """Antenna positions in a local east-north plane (m)."""
    centre = positions_itrf.mean(axis=0)
    lon = np.arctan2(centre[1], centre[0])
    lat = np.arctan2(centre[2], np.hypot(centre[0], centre[1]))
    d = positions_itrf - centre
    east = -np.sin(lon) * d[:, 0] + np.cos(lon) * d[:, 1]
    north = (
        -np.sin(lat) * np.cos(lon) * d[:, 0]
        - np.sin(lat) * np.sin(lon) * d[:, 1]
        + np.cos(lat) * d[:, 2]
    )
    return np.stack([east, north], axis=1)


def _accumulate(
    rows: _Rows,
    *,
    data,
    flag,
    weight,
    model,
    scale,
    time,
    scan,
    a1,
    a2,
    bandpass=None,
    line_chans=None,
    continuum=None,
) -> None:
    """One chunk's rows: sum over channels and hands of w V M* and w |M|^2
    (each baseline's per chunk of channels into ``bandpass``; over the
    ``line_chans`` alone too, with the ``continuum``'s model there)."""
    w = np.where(~flag & (weight[:, None, :] > 0), weight[:, None, :] / scale, 0.0)
    if bandpass is not None:
        bandpass.add(w, data, model, a1, a2)
    if line_chans is not None:
        wl, ml = w[:, line_chans], model[:, line_chans, None]
        rows.num_line.append((wl * data[:, line_chans] * np.conj(ml)).sum(axis=(1, 2)))
        rows.den_line.append((wl * np.abs(ml) ** 2).sum(axis=(1, 2)))
        rows.cross_line.append((wl * continuum[:, :, None] * np.conj(ml)).sum(axis=(1, 2)).real)
    m = model[:, :, None]
    rows.num.append((w * data * np.conj(m)).sum(axis=(1, 2)))
    rows.den.append((w * np.abs(m) ** 2).sum(axis=(1, 2)))
    rows.group.append((a1.astype(np.int64) * 10_000 + a2) * 1_000_000 + scan.astype(np.int64))
    rows.time.append(np.asarray(time, dtype=np.float64))
    rows.scan.append(np.asarray(scan, dtype=np.int64))
    rows.a1.append(np.asarray(a1, dtype=np.int64))
    rows.a2.append(np.asarray(a2, dtype=np.int64))


# -- statistics ---------------------------------------------------------------


def _with_noise(signal: np.ndarray, den: np.ndarray, kappa: float, rng) -> np.ndarray:
    """``signal`` (sum G w|M|^2 over a group) plus its thermal noise."""
    sigma = np.sqrt(kappa * den)
    return signal + sigma * (rng.standard_normal(den.size) + 1j * rng.standard_normal(den.size))


def _group_stats(num: np.ndarray, den: np.ndarray, uvbin: np.ndarray) -> dict[str, list]:
    """Per uv bin: the groups, their phase rms (deg) and mean ln|A|."""
    ratio = num / den
    out: dict[str, list] = {"n": [], "phase_rms_deg": [], "lnamp_mean": []}
    for b in range(NBINS):
        x = ratio[uvbin == b]
        out["n"].append(int(x.size))
        enough = x.size > 5
        out["phase_rms_deg"].append(
            float(np.degrees(np.sqrt(np.mean(np.angle(x) ** 2)))) if enough else None
        )
        out["lnamp_mean"].append(float(np.mean(np.log(np.abs(x)))) if enough else None)
    return out


def _mean_stats(runs: list[dict[str, list]]) -> dict[str, list]:
    """Realisations averaged: rms in quadrature, means as means."""
    out: dict[str, list] = {"n": runs[0]["n"]}
    for key, quadrature in (("phase_rms_deg", True), ("lnamp_mean", False)):
        values: list[float | None] = []
        for b in range(NBINS):
            xs = [r[key][b] for r in runs if r[key][b] is not None]
            if not xs:
                values.append(None)
            elif quadrature:
                values.append(float(np.sqrt(np.mean(np.square(xs)))))
            else:
                values.append(float(np.mean(xs)))
        out[key] = values
    return out


def _power_law_fit(
    baseline_m: np.ndarray, real: dict, reference: dict, freq_hz: float
) -> PhaseFit | None:
    """A screen sigma(b) = sigma_1km (b / 1 km)^slope from the bins with enough
    groups: the phase rms beyond the reference's, in quadrature, fitted in
    log-log."""
    b, y = [], []
    for k in range(NBINS):
        if real["n"][k] < MIN_GROUPS:
            continue
        pr, pt = real["phase_rms_deg"][k], reference["phase_rms_deg"][k]
        if pr is None or pt is None or pr <= pt:
            continue
        b.append(baseline_m[k])
        y.append(np.radians(np.sqrt(pr**2 - pt**2)))
    if len(b) < 3:
        return None
    x, logs = np.log(np.asarray(b) / 1_000), np.log(y)
    slope, intercept = np.polyfit(x, logs, 1)
    if not SLOPES[0] <= slope <= SLOPES[1]:
        slope = min(max(slope, SLOPES[0]), SLOPES[1])
        intercept = float(np.mean(logs - slope * x))
    sigma_1km = float(np.exp(intercept))
    wavelength = C_M_S / freq_hz
    return PhaseFit(
        bins=len(b),
        slope=float(slope),
        phase_1km_deg=float(np.degrees(sigma_1km)),
        path_um_1km=float(sigma_1km * wavelength / (2 * np.pi) * 1e6),
    )


ENGINE_SLOPES = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)


def _engine_fit(
    ref: _Reference,
    real: dict,
    base: dict,
    base_model: CorruptionModel,
    initial: PhaseFit | None,
) -> PhaseFit | None:
    """The per-scan screen the simulator's engine must draw to reproduce the
    real data: for each slope, the engine's screen at the initial strength P0
    (on top of ``base_model``) gives each bin's phase variance over ``base``,
    which grows as the strength squared; the strength is the least-squares
    scale of that to the real excess, at the slope that fits best. None
    without an initial screen or a positive scale."""
    from dataclasses import replace

    if initial is None:
        return None
    p0 = initial.path_um_1km
    best: tuple[float, float, float, int] | None = None
    for slope in ENGINE_SLOPES:
        sim, _ = ref.stats(replace(base_model, slow_path_um_1km=p0, slow_slope=slope))
        y, x = _excess(real, base, sim)
        if y.size < 3:
            continue
        a = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        if a <= 0:
            continue
        sse = float(np.sum((y - a * x) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(slope), a, int(y.size))
    if best is None:
        return None
    _, slope, a, bins = best
    path = p0 * np.sqrt(a)
    return PhaseFit(
        bins=bins,
        slope=slope,
        phase_1km_deg=float(np.degrees(2 * np.pi * path * 1e-6 / ref.wavelength_m)),
        path_um_1km=float(path),
    )


def _excess(real: dict, base: dict, sim: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per bin with enough groups: the real data's phase variance (rad^2) over
    ``base``'s, and the simulated screen's."""
    y, x = [], []
    for k in range(NBINS):
        if real["n"][k] < MIN_GROUPS:
            continue
        values = (real["phase_rms_deg"][k], base["phase_rms_deg"][k], sim["phase_rms_deg"][k])
        if None in values:
            continue
        r, b, m = (np.radians(v) for v in values)
        y.append(r**2 - b**2)
        x.append(m**2 - b**2)
    return np.asarray(y, dtype=float), np.asarray(x, dtype=float)


def _antenna_solve(ratio: np.ndarray, scan, a1, a2) -> dict[str, float]:
    """Per scan, ln of each bright group's data over model split into antenna
    terms by least squares, ln A_ij = ln g_i + conj(ln g_j): the rms of the
    antennas' amplitude and of what does not close (amplitude and phase)."""
    amp, res_a, res_p = [], [], []
    for s in np.unique(scan):
        on = scan == s
        ants = np.union1d(a1[on], a2[on])
        if on.sum() < 2 * ants.size:
            continue
        index = {a: k for k, a in enumerate(ants.tolist())}
        design = np.zeros((on.sum(), ants.size))
        dphase = np.zeros((on.sum(), ants.size))
        for k, (i, j) in enumerate(zip(a1[on].tolist(), a2[on].tolist(), strict=True)):
            design[k, index[i]] = design[k, index[j]] = 1
            dphase[k, index[i]], dphase[k, index[j]] = 1, -1
        la, lp = np.log(np.abs(ratio[on])), np.angle(ratio[on])
        ga = np.linalg.lstsq(design, la, rcond=None)[0]
        gp = np.linalg.lstsq(dphase, lp, rcond=None)[0]
        amp.extend(ga - ga.mean())
        res_a.extend(la - design @ ga)
        res_p.extend(np.angle(np.exp(1j * (lp - dphase @ gp))))
    if not amp:
        return {}
    return {
        "ant_lnamp_rms": float(np.std(amp)),
        "nonclosing_lnamp_rms": float(np.std(res_a)),
        "nonclosing_phase_rms_deg": float(np.degrees(np.std(res_p))),
    }


def _instrumental(
    ref: _Reference,
    r: dict[str, np.ndarray],
    inverse: np.ndarray,
    *,
    keys_of: tuple[np.ndarray, np.ndarray, np.ndarray],
    model: CorruptionModel,
    baselines: dict[str, float],
    notes: list[str],
) -> LineNonClosing | None:
    """What does not close on the line channels alone, beyond what the screens,
    gains and thermal noise give there, and the instrument's own share of the
    non-closing errors it implies.

    The continuum term (baseline_errors amp_rms, phase_rms_deg) acts on the
    continuum's share of the signal, the instrumental term on all of it: with
    f the continuum's share of the line channels' model (sum w Re(M_c M*) over
    sum w |M|^2), their non-closing variance is f^2 c^2 + i^2, the whole
    window's (continuum-dominated) c^2 + i^2, so i^2 = (line^2 - f^2 all^2) /
    (1 - f^2)."""
    size = ref.den.size
    den = np.bincount(inverse, r["den_line"], size)
    num = np.bincount(inverse, r["num_line"].real, size) + 1j * np.bincount(
        inverse, r["num_line"].imag, size
    )
    cross = np.bincount(inverse, r["cross_line"], size)
    bright = den > MIN_DEN
    if bright.sum() < MIN_GROUPS:
        notes.append(f"line channels: {int(bright.sum())} bright groups, too few to split")
        return None
    keys = (keys_of[0][bright], keys_of[1][bright], keys_of[2][bright])
    real = _antenna_solve(num[bright] / den[bright], *keys)
    if not real:
        notes.append("line channels: too few bright groups per scan to solve")
        return None
    line_ref = replace(
        ref,
        rows={**r, "den": r["den_line"], "num": r["num_line"]},
        den=den,
        bright=bright,
        keys=keys,
        uvbin=np.zeros(int(bright.sum()), dtype=int),
    )
    _, expected = line_ref.stats(model)
    share = float(np.clip(cross[bright].sum() / den[bright].sum(), 0.0, 1.0))
    line = {
        name: float(np.sqrt(max(real[key] ** 2 - expected[key] ** 2, 0.0)))
        for key, name in (
            ("nonclosing_lnamp_rms", "amp_rms"),
            ("nonclosing_phase_rms_deg", "phase_rms_deg"),
        )
    }
    own = {
        name: float(
            np.sqrt(max(line[name] ** 2 - share**2 * baselines[name] ** 2, 0.0) / (1 - share**2))
        )
        if share < MAX_LINE_CONTINUUM_SHARE
        else None
        for name in ("amp_rms", "phase_rms_deg")
    }
    return LineNonClosing(
        groups=int(bright.sum()),
        continuum_share=share,
        amp_rms=line["amp_rms"],
        phase_rms_deg=line["phase_rms_deg"],
        instrumental_amp_rms=own["amp_rms"],
        instrumental_phase_rms_deg=own["phase_rms_deg"],
    )


def _screens(
    slow: PhaseFit | None, fast: PhaseFit | None, gain_amp: float | None
) -> CorruptionModel:
    """The simulator's corruption model of what was fitted so far."""
    return CorruptionModel(
        slow_path_um_1km=slow.path_um_1km if slow else 0.0,
        slow_slope=slow.slope if slow else 5 / 6,
        fast_path_um_1km=fast.path_um_1km if fast else 0.0,
        fast_slope=fast.slope if fast else 5 / 6,
        gain_amp_rms=gain_amp or 0.0,
    )


def _gain_excess(real: dict[str, float], reference: dict[str, float]) -> float:
    """The antennas' amplitude scatter beyond the reference's, in quadrature."""
    excess = real["ant_lnamp_rms"] ** 2 - reference.get("ant_lnamp_rms", 0.0) ** 2
    return float(np.sqrt(excess)) if excess > 0 else 0.0


@dataclass
class _Reference:
    """The bright groups of the model times a corruption model's errors plus
    thermal noise, without reading the data again."""

    rows: dict[str, np.ndarray]
    inverse: np.ndarray
    den: np.ndarray
    bright: np.ndarray
    uvbin: np.ndarray
    keys: tuple[np.ndarray, np.ndarray, np.ndarray]
    xy: np.ndarray
    wavelength_m: float
    kappa: float
    realizations: int
    rng: np.random.Generator

    def stats(self, model: Any) -> tuple[dict[str, list], dict[str, float]]:
        """The per-bin statistics and the antenna solve, over the realisations
        (rms in quadrature, means as means)."""
        bins, solves = [], []
        for _ in range(self.realizations):
            num = _with_noise(self._signal(model), self.den[self.bright], self.kappa, self.rng)
            ratio = num / self.den[self.bright]
            bins.append(_group_stats(num, self.den[self.bright], self.uvbin))
            solves.append(_antenna_solve(ratio, *self.keys))
        solve = (
            {k: float(np.sqrt(np.mean([s[k] ** 2 for s in solves]))) for k in solves[0]}
            if solves[0]
            else {}
        )
        return _mean_stats(bins), solve

    def row_gains(self, model: Any, rng: np.random.Generator | None = None) -> np.ndarray:
        """Each row's baseline gain G under ``model``'s errors, drawn per scan
        on the rows of the bright groups (1 elsewhere)."""
        from ..interferometry.corruptions import draw_antenna_corruptions

        r, bright_rows = self.rows, self.bright[self.inverse]
        gain = np.ones(self.inverse.size, dtype=np.complex128)
        for s in np.unique(r["scan"][bright_rows]):
            on = bright_rows & (r["scan"] == s)
            times, t_index = np.unique(r["time"][on], return_inverse=True)
            errors = draw_antenna_corruptions(model, self.xy, times - times[0], rng or self.rng)
            phase = errors.phase + 2 * np.pi * errors.path_m / self.wavelength_m
            g = errors.amplitude * np.exp(1j * phase)
            gain[on] = g[r["a1"][on], t_index] * np.conj(g[r["a2"][on], t_index])
        return gain

    def _signal(self, model: Any) -> np.ndarray:
        """Each bright group's sum over its rows of G w |M|^2."""
        r = self.rows
        if not model.has_antenna_errors:
            return self.den[self.bright].astype(np.complex128)
        weighted = self.row_gains(model) * r["den"]
        size = self.den.size
        signal = np.bincount(self.inverse, weighted.real, size) + 1j * np.bincount(
            self.inverse, weighted.imag, size
        )
        return signal[self.bright]


# -- the in-scan phase, in time ----------------------------------------------


@dataclass
class _Pairs:
    """Pairs of rows (i, j) of one bright group, j up to MAX_LAG integrations
    after i: each pair's (baseline-length bin, lag bin) cell, the thermal part
    of |x_j - x_i|^2 and its weight, and each group's |<x>|^2 normalisation."""

    i: np.ndarray
    j: np.ndarray
    cell: np.ndarray
    noise: np.ndarray
    weight: np.ndarray
    group: np.ndarray
    cells: int


def _row_pairs(ref: _Reference) -> _Pairs | None:
    """The bright groups' row pairs, from the rows' times (the integration is
    the median step between a group's rows)."""
    r = ref.rows
    rows = np.flatnonzero(ref.bright[ref.inverse] & (r["den"] > 0))
    if rows.size < 2:
        return None
    group = ref.inverse[rows]
    rows = rows[np.lexsort((r["time"][rows], group))]
    group = ref.inverse[rows]
    time = r["time"][rows]
    same = group[1:] == group[:-1]
    steps = np.diff(time)[same]
    if not np.any(steps > 0):
        return None
    dt = float(np.median(steps[steps > 0]))
    # The bright groups' baseline-length bins (ref.uvbin follows the bright groups).
    bright_index = np.cumsum(ref.bright) - 1
    uvbin = ref.uvbin[bright_index[group]]
    lag_bin = np.full(MAX_LAG + 1, -1)
    for k, (lo, hi) in enumerate(LAG_BINS):
        lag_bin[lo : hi + 1] = k
    i_all, j_all = [], []
    for offset in range(1, MAX_LAG + 1):
        a, b = np.arange(rows.size - offset), np.arange(offset, rows.size)
        keep = group[a] == group[b]
        lag = np.round((time[b] - time[a]) / dt).astype(int)
        keep &= (lag >= 1) & (lag <= MAX_LAG)
        i_all.append(a[keep])
        j_all.append(b[keep])
    i, j = np.concatenate(i_all), np.concatenate(j_all)
    if i.size == 0:
        return None
    lag = np.round((time[j] - time[i]) / dt).astype(int)
    cell = uvbin[i] * len(LAG_BINS) + lag_bin[lag]
    den = r["den"][rows]
    noise = 2.0 * ref.kappa * (1.0 / den[i] + 1.0 / den[j])
    return _Pairs(
        i=rows[i],
        j=rows[j],
        cell=cell,
        noise=noise,
        weight=1.0 / noise**2,
        group=group[i],
        cells=NBINS * len(LAG_BINS),
    )


def _structure(pairs: _Pairs, ref: _Reference, x: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Per cell, the weighted sum over its pairs of |x_j - x_i|^2 less their
    thermal part (``pairs.noise``, which noiseless ``x`` lack: pass zeros) over
    the weighted sum of their group's |<x>|^2 (``power``); NaN where a cell has
    too few pairs."""
    diff = np.abs(x[pairs.j] - x[pairs.i]) ** 2 - pairs.noise
    num = np.bincount(pairs.cell, pairs.weight * diff, pairs.cells)
    den = np.bincount(pairs.cell, pairs.weight * power[pairs.group], pairs.cells)
    count = np.bincount(pairs.cell, minlength=pairs.cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[(count < MIN_PAIRS) | (den <= 0)] = np.nan
    return out


def _group_power(ref: _Reference, x: np.ndarray, noisy: bool) -> np.ndarray:
    """Each group's |sum w x |M|^2 / sum w |M|^2|^2: its mean ratio's power,
    less the thermal part when ``noisy``."""
    r = ref.rows
    size = ref.den.size
    weighted = x * r["den"]
    total = np.bincount(ref.inverse, weighted.real, size) + 1j * np.bincount(
        ref.inverse, weighted.imag, size
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        power = np.abs(total / ref.den) ** 2
        if noisy:
            power -= 2.0 * ref.kappa / ref.den
    return np.nan_to_num(power)


class _FastScreens:
    """The engine's in-scan screen on the bright rows of ``ref``, as the
    structure function's cells (:func:`_structure`). Its fresh draws are made
    once per slope, per scan: the coherence time only blends them
    (corruptions.in_scan_path). The cells are expectations normalised by the
    groups' power, so ``MODEL_SCANS`` scans spread over the observation give
    them; the pairs are those scans'."""

    def __init__(self, ref: _Reference, pairs: _Pairs):
        r = ref.rows
        self.ref = ref
        bright_rows = ref.bright[ref.inverse]
        scans = np.unique(r["scan"][bright_rows])
        if scans.size > MODEL_SCANS:
            scans = scans[np.round(np.linspace(0, scans.size - 1, MODEL_SCANS)).astype(int)]
        keep = np.isin(r["scan"][pairs.i], scans)
        self.pairs = _Pairs(
            i=pairs.i[keep],
            j=pairs.j[keep],
            cell=pairs.cell[keep],
            noise=np.zeros(int(keep.sum())),
            weight=pairs.weight[keep],
            group=pairs.group[keep],
            cells=pairs.cells,
        )
        self.scans = []
        for s in scans:
            on = bright_rows & (r["scan"] == s)
            times, t_index = np.unique(r["time"][on], return_inverse=True)
            self.scans.append((on, times - times[0], t_index))
        self.seed = int(ref.rng.integers(2**31))
        self.draws: dict[float, list[np.ndarray]] = {}
        self.frozen: dict[tuple[float, float], list[np.ndarray]] = {}

    def cells(self, path: float, slope: float, coherence: float) -> np.ndarray:
        from ..interferometry.corruptions import fast_screen_draws, in_scan_path

        ref, r = self.ref, self.ref.rows
        if slope not in self.draws:
            rng = np.random.default_rng(self.seed)
            self.draws[slope] = [
                fast_screen_draws(rng, ref.xy, times.size, OUTER_SCALE_KM, slope)
                for _, times, _ in self.scans
            ]
        model = CorruptionModel(fast_path_um_1km=path, fast_slope=slope, fast_coherence_s=coherence)
        g = np.ones(ref.inverse.size, dtype=np.complex128)
        for (on, times, t_index), fresh in zip(self.scans, self.draws[slope], strict=True):
            one_scan = np.zeros(times.size, dtype=int)
            phase = (
                2 * np.pi * in_scan_path(model, ref.xy, times, one_scan, fresh) / ref.wavelength_m
            )
            g[on] = np.exp(1j * (phase[r["a1"][on], t_index] - phase[r["a2"][on], t_index]))
        return _structure(self.pairs, ref, g, _group_power(ref, g, noisy=False))

    def frozen_cells(self, path: float, slope: float, wind: float) -> np.ndarray:
        """The cells of the engine's frozen-flow screen moving at ``wind`` m/s
        (corruptions.frozen_flow_path): each scan's screen drawn once per slope
        and speed, its path the integration's mean."""
        from ..interferometry.corruptions import frozen_flow_path, frozen_flow_samples

        ref, r = self.ref, self.ref.rows
        model = CorruptionModel(fast_path_um_1km=path, fast_slope=slope, fast_wind_mps=wind)
        if (slope, wind) not in self.frozen:
            rng = np.random.default_rng(self.seed)
            self.frozen[(slope, wind)] = [
                frozen_flow_samples(model, ref.xy, times, np.zeros(times.size, dtype=int), rng)
                for _, times, _ in self.scans
            ]
        g = np.ones(ref.inverse.size, dtype=np.complex128)
        for (on, times, t_index), samples in zip(
            self.scans, self.frozen[(slope, wind)], strict=True
        ):
            one_scan = np.zeros(times.size, dtype=int)
            fast, _ = frozen_flow_path(model, ref.xy, samples, one_scan)
            phase = 2 * np.pi * fast / ref.wavelength_m
            g[on] = np.exp(1j * (phase[r["a1"][on], t_index] - phase[r["a2"][on], t_index]))
        return _structure(self.pairs, ref, g, _group_power(ref, g, noisy=False))


def _frozen_fit(
    screens: _FastScreens, real: np.ndarray, slope: float
) -> tuple[float, float, float] | None:
    """The frozen-flow screen of ``slope`` that fits ``real`` best: its speed,
    strength and misfit (strength error over strength), refined once at the
    strength found; None when none fits."""
    trials = [
        (_scale(real, screens.frozen_cells(FAST_START_UM, slope, wind)), wind) for wind in WINDS_MPS
    ]
    fitted = [t for t in trials if t[0][0] > 0]
    if not fitted:
        return None
    (a, _, _), wind = min(fitted, key=lambda t: t[0][1] / t[0][0])
    path = FAST_START_UM * np.sqrt(a)
    a, error, _ = _scale(real, screens.frozen_cells(path, slope, wind))
    if a <= 0:
        return None
    return wind, float(path * np.sqrt(a)), float(error / a)


def _scale(real: np.ndarray, cells: np.ndarray) -> tuple[float, float, int]:
    """The least-squares scale of ``cells`` to ``real`` over the cells both
    have, its error and how many cells."""
    ok = np.isfinite(real) & np.isfinite(cells)
    y, m = real[ok], cells[ok]
    norm = float(np.dot(m, m))
    if y.size < 3 or norm <= 0:
        return 0.0, np.inf, 0
    a = float(np.dot(m, y) / norm)
    sse = float(np.sum((y - a * m) ** 2))
    return a, float(np.sqrt(sse / max(y.size - 1, 1) / norm)), int(y.size)


def _temporal_fit(ref: _Reference, notes: list[str]) -> PhaseFit | None:
    """The in-scan screen the engine must draw for the real data's structure
    function in time (:func:`_structure`): for each slope and coherence time,
    the engine's screen at a starting strength on the same rows gives each
    (baseline-length, lag) cell's, which grows about as the strength squared;
    the strength is the least-squares scale of that to the real cells, at the
    slope and coherence that fit best, refined once at the strength found.
    None, with a note, unless the scale exceeds three times its error."""
    pairs = _row_pairs(ref)
    if pairs is None:
        notes.append("fast_phase: no bright rows an integration or more apart")
        return None
    r = ref.rows
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(r["den"] > 0, r["num"] / r["den"], 0.0)
    real = _structure(pairs, ref, x, _group_power(ref, x, noisy=True))
    screens = _FastScreens(ref, pairs)
    trials = [
        (_scale(real, screens.cells(FAST_START_UM, slope, coherence)), slope, coherence)
        for slope in FAST_SLOPES
        for coherence in COHERENCES_S
    ]
    fitted = [t for t in trials if t[0][0] > 0]
    if not fitted:
        notes.append("fast_phase: the data show no in-scan phase")
        return None
    # The best fit: the smallest error relative to its scale, at that scale.
    (a, _, _), slope, coherence = min(fitted, key=lambda t: t[0][1] / t[0][0])
    path = FAST_START_UM * np.sqrt(a)
    a, error, n = _scale(real, screens.cells(path, slope, coherence))
    if a <= 3 * error:
        notes.append("fast_phase: the data show no in-scan phase above their noise")
        return None
    path *= np.sqrt(a)
    frozen = _frozen_fit(screens, real, slope)
    return PhaseFit(
        bins=n,
        slope=float(slope),
        phase_1km_deg=float(np.degrees(2 * np.pi * path * 1e-6 / ref.wavelength_m)),
        path_um_1km=float(path),
        coherence_s=float(coherence),
        misfit=float(error / a),
        wind_mps=None if frozen is None else frozen[0],
        wind_path_um_1km=None if frozen is None else frozen[1],
        wind_misfit=None if frozen is None else frozen[2],
    )
