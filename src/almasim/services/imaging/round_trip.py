"""A member's round trip: simulate each imaged window's clean model and image the result.

``image-from-ms --by-member --cube --uv-contsub`` leaves, for each window of a
member, a task folder ``SPW-<n>_<field>`` holding the cube's clean model (the
lines) and the continuum image's clean model. :func:`run_member` takes each of
those windows through three steps:

1. *The sky model* (:func:`write_sky_model`): the two clean models summed, the
   continuum in every channel, in Jy/pixel, with what the cube's clean left of
   the line (:func:`add_residual`). It is the sky as the antennas saw
   it, under the primary beam.
2. *The simulation*: ``almasim simulation --visibilities-only --apparent-input``
   observes that cube with the member's metadata row and a noise model, and
   writes a MeasurementSet.
3. *The image*: ``almasim image image-from-ms --cube`` images that MS on the
   grid, clean limits, weighting and beam of the real window's delivered image
   (:func:`simulated_parameters`), with the continuum fit the real window had
   (:func:`real_line_channels`): the same line channels left out of it, or no
   subtraction where the real cube keeps its continuum.

The windows run several at a time, each step in a child process with its own
cores. :func:`name_products` then names every product after the delivered image
it replicates and flattens the folders.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from almasim.services.imaging.member_plan import member_task_name
from almasim.services.imaging.products import (
    ALPHA_FILENAME,
    COMPRESSED_SUFFIX,
    TT0_IMAGE_FILENAME,
    TT0_MODEL_FILENAME,
    TT0_PB_FILENAME,
    TT0_PBCOR_FILENAME,
    TT0_RESIDUAL_FILENAME,
    product_path,
)

CUBE_MODEL = "wsclean-cube-model.fits"
CONTINUUM_MODEL = "wsclean-model.fits"
CUBE_RESIDUAL = "wsclean-cube-residual.fits"
LINE_MASK = "wsclean-cube-linemask.fits"
RESIDUAL_SIGMA = 5.0
"""A channel takes the residual when its flux inside the line mask is above this
many times the noise of that spectrum."""
RESIDUAL_GROW = 2
"""Channels each side of such a channel that take it too: the line's wings."""
NAMES_FILE = "names.json"
"""In a folder whose products are renamed: the WSClean name each file had."""

_TIMED_OUT = 124
"""The exit code ``_run`` gives a command stopped at its timeout, as ``timeout(1)`` does."""

Runner = Callable[[Sequence[str], Path, float | None], int]
"""Runs a command with its output appended to a log file; returns the exit
code, ``124`` on a timeout."""


@dataclass(frozen=True)
class Window:
    """One imaged window of a member: its task folder and the delivered image it replicates."""

    task: Path
    spw: int
    field_name: str
    stem: str
    """The delivered image's name up to its kind: ``member.uid___A001_X1_X2.NGC1_sci.spw25``."""

    @property
    def name(self) -> str:
        return self.task.name


@dataclass(frozen=True)
class RoundTripOptions:
    """How a member's windows are simulated and imaged."""

    metadata: Path
    member: str
    noise_model: str
    noise_without: str | None = None
    seed: int = 0
    cores: int = 16
    parallel: int = 4
    task_memory_gb: float = 48.0
    task_timeout: float = 86400.0
    simulation_timeout: float = 6 * 3600.0
    sky_residual: bool = True
    """The sky model also holds what the cube's clean left of the line."""
    casa_data_root: Path | None = None
    wsclean_bin: Path | None = None
    executable: Sequence[str] = field(default_factory=lambda: (sys.executable, "-m", "almasim.cli"))


@dataclass(frozen=True)
class WindowResult:
    name: str
    state: str
    """``done``, ``skipped`` or ``failed``."""
    detail: str = ""


def task_product(task: Path, wsclean_name: str) -> Path:
    """A task's product by its WSClean name, under that name or the one
    :func:`name_products` gave it."""
    if product_path(task, wsclean_name).is_file():
        return product_path(task, wsclean_name)
    names_path = task / NAMES_FILE
    names = json.loads(names_path.read_text()) if names_path.is_file() else {}
    for new, old in names.items():
        if old in (wsclean_name, wsclean_name + COMPRESSED_SUFFIX) and (task / new).is_file():
            return task / new
    raise FileNotFoundError(f"{task}: no {wsclean_name}")


def _beam_pixels(header: Any) -> float:
    """The restoring beam's area in pixels: Jy/beam over it is Jy/pixel."""
    cell = abs(float(header["CDELT1"])) * abs(float(header["CDELT2"]))
    return math.pi * float(header["BMAJ"]) * float(header["BMIN"]) / (4 * math.log(2)) / cell


def _optional_product(task: Path, wsclean_name: str) -> Path | None:
    try:
        return task_product(task, wsclean_name)
    except FileNotFoundError:
        return None


def add_residual(task: Path, lines: np.ndarray) -> tuple[float, int]:
    """Add to ``lines`` (the cube's clean model, Jy/pixel) what the cube's clean
    left of the line: the residual cube inside the line mask, over the restoring
    beam's area, in the channels where the line is. Returns the flux added,
    summed over the channels, and the number of channels it went into.

    A clean stops at its threshold, so the model holds less than the restored
    cube shows: the cube is the model convolved with the restoring beam plus the
    residual, and the flux it shows in an aperture is the model's plus the
    residual's over the beam area. With this term the sky holds that flux too.

    The line's channels are those whose residual, summed inside the mask, is
    above ``RESIDUAL_SIGMA`` times the robust noise of that spectrum (about its
    median), with ``RESIDUAL_GROW`` channels each side. The other channels'
    residual in the mask is noise, which the noise model gives the simulation,
    and stays out. A task without a line mask or a residual cube adds nothing.
    """
    from astropy.io import fits

    mask_path = _optional_product(task, LINE_MASK)
    residual_path = _optional_product(task, CUBE_RESIDUAL)
    if mask_path is None or residual_path is None:
        return 0.0, 0
    mask = np.squeeze(fits.getdata(mask_path)) > 0
    if mask.shape != lines.shape[-2:]:
        raise ValueError(f"{task}: line mask {mask.shape} and cube {lines.shape} grids differ")
    if not mask.any():
        return 0.0, 0
    # The mask's bounding box: a channel is read there only, not as a whole plane.
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    box = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
    inside = mask[box]
    with fits.open(residual_path, memmap=True) as residual:
        data = residual[0].data
        if data.shape != lines.shape:
            raise ValueError(f"{task}: residual {data.shape} and cube {lines.shape} differ")
        area = np.float32(_beam_pixels(residual[0].header))

        def left(channel: int) -> np.ndarray:
            plane = np.nan_to_num(np.asarray(data[0, channel][box], dtype=np.float32))
            return np.where(inside, plane / area, np.float32(0.0))

        spectrum = np.array([left(c).sum(dtype=np.float64) for c in range(data.shape[1])])
        spectrum -= np.median(spectrum)
        noise = 1.4826 * float(np.median(np.abs(spectrum)))
        if noise <= 0:
            return 0.0, 0
        line = np.convolve(
            spectrum > RESIDUAL_SIGMA * noise, np.ones(2 * RESIDUAL_GROW + 1), "same"
        )
        added = 0.0
        channels = np.flatnonzero(line > 0)
        for channel in channels:
            term = left(int(channel))
            lines[0, channel][box] += term
            added += float(term.sum(dtype=np.float64))
    return added, len(channels)


def write_sky_model(task: Path, out: Path, *, residual: bool = True) -> str:
    """Write a window's sky model, its cube's clean model plus its continuum
    image's in every channel, in Jy/pixel; returns a line saying what it holds.
    With ``residual`` the lines also take what the cube's clean left of them
    (:func:`add_residual`).

    The cube's model gives only its departure from its own mean over the
    channels the continuum was fitted over (:func:`fitted_channels`), so each
    pixel's mean over those channels is the continuum image's model and nothing
    is counted twice. The fit leaves those channels of the cube without a mean,
    but not of its clean model: a clean reaches the peaks of emission the fit
    ran over (a line as broad as the window, which the fit takes for continuum)
    before the shallow negative the fit leaves beside them, and that mean is
    flux the continuum image's model holds already. Where the real cube keeps
    the continuum (:func:`real_line_channels` is None) both models were made
    from the same visibilities, the cube's holds the part of the continuum each
    channel's clean reached, and the mean is over all the channels."""
    from astropy.io import fits

    with fits.open(task_product(task, CUBE_MODEL)) as cube:
        header = cube[0].header.copy()
        lines = np.nan_to_num(cube[0].data.astype(np.float32))
    left, left_channels = add_residual(task, lines) if residual else (0.0, 0)
    continuum = np.nan_to_num(fits.getdata(task_product(task, CONTINUUM_MODEL)).astype(np.float32))
    if continuum.shape[-2:] != lines.shape[-2:]:
        raise ValueError(f"{task}: continuum {continuum.shape} and cube {lines.shape} grids differ")
    channels = real_line_channels(task)
    kept = channels is None
    fitted = fitted_channels(channels, lines.shape[-3])
    mean = 0.0
    if fitted.any():
        # where= reads the fitted channels in place: no copy of a large cube.
        offset = lines.mean(
            axis=-3, keepdims=True, dtype=np.float64, where=fitted[:, None, None]
        ).astype(np.float32)
        mean = float(offset.sum(dtype=np.float64))
        lines -= offset
    sky = lines + continuum.reshape(1, 1, *continuum.shape[-2:])
    header["BUNIT"] = "JY/PIXEL"
    header["HISTORY"] = "ALMASim round trip: wsclean-cube-model (lines) + wsclean-model (continuum)"
    if left_channels:
        header["HISTORY"] = "ALMASim round trip: + wsclean-cube-residual in the line mask / beam"
    header["HISTORY"] = (
        "ALMASim round trip: the cube model less its mean over the "
        f"{int(fitted.sum())} channel(s) of the continuum's fit"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(out, sky, header, overwrite=True)
    took = f" ({left:.4g} Jy of them the residual of {left_channels} channels)" * bool(
        left_channels
    )
    return (
        f"{out.name}: {sky.shape}; lines {float(lines.sum()):.4g} Jy summed over channels"
        f"{took}"
        f" (less their mean over the {int(fitted.sum())} channel(s) the continuum was fitted "
        f"over, {mean:.4g} Jy per channel{'; the cube keeps the continuum' if kept else ''}), "
        f"continuum {float(continuum.sum()):.4g} Jy per channel"
    )


def label_spectral_frame(
    task: Path,
    clean: Path,
    *,
    product: str = "wsclean-cube-image.fits",
    images: str = "*/SPW-*/*.fits",
) -> str:
    """Give the simulated window's images under ``clean`` the spectral frame
    (``SPECSYS``) of the real window's cube; returns a line saying what was done.
    For the windows together, ``product`` is the real continuum image and
    ``images`` the simulated one's files.

    The simulated MS's channels are the sky model's, which are the real cube's,
    but the simulator calls every MS topocentric and WSClean writes
    ``TOPOCENT`` whatever the MS says."""
    from astropy.io import fits

    try:
        frame = str(fits.getheader(task_product(task, product))["SPECSYS"])
    except (OSError, KeyError, ValueError) as exc:
        return f"# spectral frame NOT taken from the real cube: {exc}"
    labelled = 0
    for path in sorted(clean.glob(images)):
        try:
            with fits.open(path, mode="update", memmap=True) as hdus:
                if hdus[0].header.get("SPECSYS") != frame:
                    hdus[0].header["SPECSYS"] = (frame, "frame of the real window's cube")
                    labelled += 1
        except (OSError, ValueError):  # not an image
            continue
    return f"# spectral frame {frame}, the real cube's, written into {labelled} image(s)"


def simulated_parameters(
    simulated: pd.DataFrame, real: pd.DataFrame, window: Window
) -> pd.DataFrame:
    """The simulated MS's parameter rows with the grid, clean limits, weighting
    and beams of the real window's delivered images. The phase centre stays the
    simulated MS's: the sky model is centred on the simulated pointing."""
    rows = real[
        (real["spectral_window_id"] == window.spw)
        & (real["field_name"].astype(str) == window.field_name)
    ]
    if rows.empty:
        raise ValueError(f"no delivered image of window {window.spw}, field {window.field_name}")
    row = rows.iloc[0]
    out = simulated.copy()
    for column in real.columns:
        if column.startswith(("image_", "continuum_", "aggregate_")):
            out[column] = row[column]
    return out


def product_stem(row: pd.Series) -> str:
    """A window's product stem, from its delivered image's name: the name up to
    its kind. A delivered image of several windows together (``…spw17_19_21``)
    gives each of them the stem of its own window (``…spw17``)."""
    stem = re.split(r"\.(?:cube|mfs)\.", str(row["image_filename"]))[0]
    return re.sub(r"\.spw\d+(?:_\d+)+$", f".spw{int(row['spectral_window_id'])}", stem)


_LINE_CHANNELS = re.compile(r"continuum subtracted from .*lines in channels (\S+)")


def real_line_channels(task: Path) -> str | None:
    """The line channels of the real window's continuum fit (``0~34;129~203``,
    or ``none``), from its task log ``<task>.log``; None when the continuum was
    not subtracted from its visibilities (the log's last word on it counts)."""
    log = task.with_name(task.name + ".log")
    channels: str | None = None
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if "continuum NOT subtracted" in line:
                channels = None
            elif match := _LINE_CHANNELS.search(line):
                channels = match.group(1)
    return channels


def fitted_channels(line_channels: str | None, n_channels: int) -> np.ndarray:
    """The channels of a window's cube its continuum was fitted over, as a mask:
    all but ``line_channels`` (:func:`real_line_channels`: ``0~34;129~203``,
    ``none``), and every channel where the cube keeps the continuum (None),
    whose continuum image is the mean of them all."""
    fitted = np.ones(n_channels, dtype=bool)
    if line_channels not in (None, "none"):
        for part in filter(None, line_channels.split(";")):
            first, _, last = part.partition("~")
            fitted[int(first) : int(last or first) + 1] = False
    return fitted


_AGGREGATE_WINDOWS = re.compile(r"^# aggregate continuum of windows ([\d, ]+)", re.MULTILINE)


def aggregate_windows(task: Path) -> set[int]:
    """The windows an aggregate continuum task imaged, from its task log
    ``<task>.log`` ("aggregate continuum of windows 25, 27, 29"): a window with
    too few line-free channels is left out of the image, and of its name. Empty
    when the log does not say."""
    log = task.with_name(task.name + ".log")
    if not log.is_file():
        return set()
    found = _AGGREGATE_WINDOWS.findall(log.read_text(errors="replace"))
    return {int(spw) for spw in found[-1].replace(",", " ").split()} if found else set()


_FITTED = re.compile(r"^# window (\d+): continuum fitted .*lines in channels (\S+)", re.MULTILINE)


def aggregate_line_channels(task: Path) -> dict[int, str]:
    """Each window's line channels in an aggregate continuum task's fit, from its
    task log ("window 25: continuum fitted ... lines in channels 0~2;243~319")."""
    log = task.with_name(task.name + ".log")
    if not log.is_file():
        return {}
    return {int(spw): ranges for spw, ranges in _FITTED.findall(log.read_text(errors="replace"))}


def is_imaged(task: Path) -> bool:
    """Whether a window's task ended and left the cube's clean model."""
    if not task.with_name(task.name + ".done").is_file():
        return False
    try:
        task_product(task, CUBE_MODEL)
    except FileNotFoundError:
        return False
    return True


def member_windows(real: Path, parameters: pd.DataFrame) -> list[Window]:
    """The window task folders under ``real`` (at most one folder down) that a
    delivered image's row names, in name order. Where a name has two folders
    (one level apart), the imaged one is the window."""
    by_name: dict[str, pd.Series] = {}
    for _, row in parameters.iterrows():
        by_name.setdefault(member_task_name(row), row)
    tasks: dict[str, Path] = {}
    for task in sorted(p for p in (*real.glob("SPW-*"), *real.glob("*/SPW-*")) if p.is_dir()):
        if task.name not in by_name:
            continue
        kept = tasks.get(task.name)
        if kept is None or (is_imaged(task) and not is_imaged(kept)):
            tasks[task.name] = task
    windows = []
    for name, task in sorted(tasks.items()):
        row = by_name[name]
        windows.append(
            Window(task, int(row["spectral_window_id"]), str(row["field_name"]), product_stem(row))
        )
    return windows


def _run(command: Sequence[str], log: Path, timeout: float | None) -> int:
    """Run ``command`` with its output appended to ``log``.

    The command runs in a process group of its own. When it ends, or is stopped
    at ``timeout``, every process left in that group is killed: a simulation's
    worker pool would otherwise keep its cores and memory after its parent is
    gone, and starve the windows that run next.
    """
    with log.open("a") as out:
        out.write(f"$ {' '.join(command)}\n")
        out.flush()
        process = subprocess.Popen(
            list(command), stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return _TIMED_OUT
        finally:
            # The group id is the leader's pid; it stays valid while any member lives.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _metadata_row(metadata: Path, member: str) -> int:
    uids = pd.read_csv(metadata, usecols=["member_ous_uid"])["member_ous_uid"].astype(str)
    hits = uids.index[uids == member]
    if len(hits) == 0:
        raise ValueError(f"{metadata}: no row of member {member}")
    return int(hits[0])


def window_seed(seed: int, window: Window) -> int:
    """The seed of a window's simulation: the run's plus a number of the window's
    name. The windows of a member share a metadata row, and a simulation's noise
    follows from its seed and its row, so one seed for all of them would give
    every window the same noise, channel for channel, and their image together
    the noise of one window. A window simulated again takes the same seed."""
    return seed + zlib.crc32(window.name.encode()) % 1_000_000


def simulation_command(window: Window, folder: Path, row: int, o: RoundTripOptions) -> list[str]:
    """``almasim simulation`` observing ``folder``'s sky model as it is, visibilities only,
    with the window's own seed (:func:`window_seed`)."""
    command = [
        *o.executable,
        "simulation",
        *("--metadata-path", str(o.metadata)),
        *("--row-idx", str(row)),
        *("--input", str(folder / f"{window.stem}.skymodel.fits")),
        *("--project-name", f"{window.stem}.sim"),
        *("--output-dir", str(folder)),
        *("--noise-model", o.noise_model),
        "--ms-export",
        "--visibilities-only",
        "--apparent-input",
        *("--seed", str(window_seed(o.seed, window))),
        *("--backend", "local"),
        *("--n-workers", str(o.cores)),
    ]
    if o.noise_without:
        command += ["--noise-without", o.noise_without]
    if o.casa_data_root is not None:
        command += ["--casa-data-root", str(o.casa_data_root)]
    return command


def imaging_command(folder: Path, o: RoundTripOptions, line_channels: str | None) -> list[str]:
    """``almasim image image-from-ms`` on ``folder``'s simulated MS, as the real window was:
    its continuum fitted without ``line_channels`` and subtracted, or left in (None)."""
    command = [
        *o.executable,
        "image",
        "image-from-ms",
        str(folder / "sim_parameters.csv"),
        str(folder / "clean"),
        "--cube",
        *("--max-cube-gb", "100000"),
        *(
            ("--no-uv-contsub",)
            if line_channels is None
            else ("--uv-contsub", "--line-channels", line_channels)
        ),
        "--pbcor",
        "--header-beam",
        *("--num-cores", str(o.cores)),
        *("--max-cores-per-node", str(o.cores)),
        *("--task-memory-gb", str(o.task_memory_gb)),
        *("--task-timeout", f"{o.task_timeout:g}"),
        *("--backend", "sync"),
        "--overwrite-outputs",
    ]
    if o.wsclean_bin is not None:
        command += ["--wsclean-bin", str(o.wsclean_bin)]
    return command


def _simulate(
    window: Window, folder: Path, o: RoundTripOptions, log: Path, run: Runner
) -> str | None:
    """The window's sky model and simulated MS in ``folder``; what went wrong, if anything."""
    row = _metadata_row(o.metadata, o.member)
    with log.open("a") as out:
        sky = folder / f"{window.stem}.skymodel.fits"
        out.write(write_sky_model(window.task, sky, residual=o.sky_residual) + "\n")
    code = _TIMED_OUT
    for _attempt in (1, 2):
        code = run(simulation_command(window, folder, row, o), log, o.simulation_timeout)
        if code != _TIMED_OUT:
            break
        for ms in folder.glob(f"{window.stem}.sim_*.ms"):
            shutil.rmtree(ms, ignore_errors=True)
    if code == _TIMED_OUT:
        return "the simulation timed out twice"
    if code != 0 or not list(folder.glob("*.ms")):
        return f"the simulation exited with code {code}"
    for leftover in folder.glob("*.sim.h5"):
        leftover.unlink()
    shutil.rmtree(folder / ".casa-work", ignore_errors=True)
    return None


def _image(
    window: Window,
    folder: Path,
    real_parameters: pd.DataFrame,
    o: RoundTripOptions,
    log: Path,
    run: Runner,
) -> str | None:
    """The image of ``folder``'s simulated MS in ``folder/clean``; what went wrong, if anything."""
    rows_csv = folder / "sim_ms_rows.csv"
    command = [*o.executable, "image", "compute-parameters", str(folder), str(rows_csv)]
    code = run([*command, "--pattern", "*.ms", "--no-require-done-marker"], log, None)
    if code != 0:
        return f"compute-parameters exited with code {code}"
    simulated_parameters(pd.read_csv(rows_csv), real_parameters, window).to_csv(
        folder / "sim_parameters.csv", index=False
    )
    code = run(imaging_command(folder, o, real_line_channels(window.task)), log, None)
    if code != 0 or not list(folder.glob("clean/*/SPW-*.done")):
        return f"imaging exited with code {code}"
    with log.open("a") as out:
        out.write(label_spectral_frame(window.task, folder / "clean") + "\n")
    return None


def run_window(
    window: Window,
    sim_root: Path,
    real_parameters: pd.DataFrame,
    o: RoundTripOptions,
    *,
    run: Runner | None = None,
) -> WindowResult:
    """One window's sky model, simulation and image, in ``sim_root/<window>``;
    its log is ``sim_root/<window>.log``.

    A folder that is already there is left, with one exception: one holding a
    finished simulation (its MS and ``sim_parameters.csv``) and no image is
    imaged, so a window's image can be made again from the MS it has."""
    folder = sim_root / window.name
    if not is_imaged(window.task):
        return WindowResult(window.name, "skipped", "not imaged (no marker or clean model)")
    simulated = folder.exists()
    if simulated and (_has_image(folder) or not _has_simulation(folder)):
        return WindowResult(window.name, "skipped", f"{folder} exists; remove it to redo")
    sim_root.mkdir(parents=True, exist_ok=True)
    log = sim_root / f"{window.name}.log"
    try:
        folder.mkdir(exist_ok=True)
        runner = run or _run
        error = (None if simulated else _simulate(window, folder, o, log, runner)) or _image(
            window, folder, real_parameters, o, log, runner
        )
    except (OSError, ValueError, KeyError) as exc:
        error = str(exc)
    return WindowResult(window.name, "failed" if error else "done", error or "")


def _has_simulation(folder: Path) -> bool:
    """Whether ``folder`` holds a simulation that ended: its MS and the rows written after it."""
    return (folder / "sim_parameters.csv").is_file() and any(folder.glob("*.ms"))


def _has_image(folder: Path) -> bool:
    return (folder / "clean.done").is_file() or any(folder.glob("clean/*/SPW-*.done"))


def continuum_command(folder: Path, o: RoundTripOptions) -> list[str]:
    """``almasim image image-from-ms`` imaging the continuum of the simulated
    windows listed in ``folder``'s ``sim_parameters.csv`` together, and nothing else."""
    command = [
        *o.executable,
        "image",
        "image-from-ms",
        str(folder / "sim_parameters.csv"),
        str(folder / "clean"),
        "--aggregate-continuum",
        "--aggregate-only",
        "--pbcor",
        "--header-beam",
        *("--num-cores", str(o.cores)),
        *("--max-cores-per-node", str(o.cores)),
        *("--task-memory-gb", str(o.task_memory_gb)),
        *("--task-timeout", f"{o.task_timeout:g}"),
        *("--backend", "sync"),
        "--overwrite-outputs",
    ]
    if o.wsclean_bin is not None:
        command += ["--wsclean-bin", str(o.wsclean_bin)]
    return command


def run_continuum(
    cont: Path,
    windows: Sequence[Window],
    sim_root: Path,
    o: RoundTripOptions,
    *,
    run: Runner | None = None,
) -> WindowResult:
    """The continuum of a field's simulated windows together, in
    ``sim_root/CONT_<field>``, as the real one in ``cont`` was made: of the
    windows it imaged (:func:`aggregate_windows`), each fitted without the
    line channels the real window's fit left out (its own task's, the ones the
    simulated cube was made with, or else the real aggregate's).

    Skipped where the real image is of fewer than two windows, a window has no
    simulated MS, or the folder is already there."""
    name = cont.name
    field = name.removeprefix("CONT_")
    imaged = aggregate_windows(cont)
    if len(imaged) < 2 or not cont.with_name(name + ".done").is_file():
        return WindowResult(name, "skipped", "no real continuum of two or more windows")
    mine = [w for w in windows if w.spw in imaged and w.name == f"SPW-{w.spw}_{field}"]
    missing = sorted(imaged - {w.spw for w in mine if _has_simulation(sim_root / w.name)})
    if missing:
        return WindowResult(name, "skipped", f"no simulated MS of window(s) {missing}")
    folder = sim_root / name
    if folder.exists():
        return WindowResult(name, "skipped", f"{folder} exists; remove it to redo")
    fitted = aggregate_line_channels(cont)
    log = sim_root / f"{name}.log"
    try:
        rows = []
        for window in sorted(mine, key=lambda w: w.spw):
            row = pd.read_csv(sim_root / window.name / "sim_parameters.csv")
            # The window's own fit is on the cube's channels, which are the simulated MS's.
            row["line_channels"] = real_line_channels(window.task) or fitted.get(window.spw, "")
            row["aggregate_group"] = field
            rows.append(row)
        folder.mkdir(parents=True)
        pd.concat(rows, ignore_index=True).to_csv(folder / "sim_parameters.csv", index=False)
        code = (run or _run)(continuum_command(folder, o), log, None)
        done = (folder / "clean" / f"{name}.done").is_file()
        error = None if code == 0 and done else f"imaging exited with code {code}"
        if error is None:
            with log.open("a") as out:
                note = label_spectral_frame(
                    cont, folder / "clean", product="wsclean-image.fits", images="CONT_*/*.fits"
                )
                out.write(note + "\n")
    except (OSError, ValueError, KeyError) as exc:
        error = str(exc)
    return WindowResult(name, "failed" if error else "done", error or "")


def run_member(
    real: Path,
    sim_root: Path,
    real_parameters: pd.DataFrame,
    o: RoundTripOptions,
    *,
    run: Runner | None = None,
    report: Callable[[str], None] = print,
) -> list[WindowResult]:
    """Every window of ``real`` through :func:`run_window`, ``o.parallel`` at a
    time, then each field's simulated windows together (:func:`run_continuum`)."""
    windows = member_windows(real, real_parameters)

    def one(window: Window) -> WindowResult:
        result = run_window(window, sim_root, real_parameters, o, run=run)
        report(f"{result.name}: {result.state}" + (f" ({result.detail})" if result.detail else ""))
        return result

    with ThreadPoolExecutor(max_workers=max(1, o.parallel)) as pool:
        results = list(pool.map(one, windows))
    for cont in sorted(p for p in real.glob("**/CONT_*") if p.is_dir()):
        result = run_continuum(cont, windows, sim_root, o, run=run)
        report(f"{result.name}: {result.state}" + (f" ({result.detail})" if result.detail else ""))
        results.append(result)
    return results


def _product_names(stem: str, kind: str, tag: str, contsub: bool) -> dict[str, str]:
    """WSClean file → product name, for a cube (``wsclean-cube-*``) or a plane (``wsclean-*``)."""
    prefix = "wsclean-cube-" if kind == "cube" else "wsclean-"
    base = f"{stem}.{kind}.I{tag}" + (".contsub" if contsub else "")
    names = {
        f"{prefix}image.fits": f"{base}.fits",
        f"{prefix}image.pbcor.fits": f"{base}.pbcor.fits",
    }
    for part in ("model", "residual", "psf", "dirty", "pb", "linemask"):
        names[f"{prefix}{part}.fits"] = f"{base}.{part}.fits"
    if kind == "cube":
        # A cube the run compressed keeps its suffix under its product name.
        names |= {
            old + COMPRESSED_SUFFIX: new + COMPRESSED_SUFFIX for old, new in list(names.items())
        }
    else:
        # Several windows together: the image at the middle of the band, as ALMA names it.
        names[TT0_IMAGE_FILENAME] = f"{base}.tt0.fits"
        names[TT0_PBCOR_FILENAME] = f"{base}.tt0.pbcor.fits"
        names[TT0_PB_FILENAME] = f"{base}.tt0.pb.fits"
        names[TT0_MODEL_FILENAME] = f"{base}.tt0.model.fits"
        names[TT0_RESIDUAL_FILENAME] = f"{base}.tt0.residual.fits"
        names[ALPHA_FILENAME] = f"{base}.alpha.fits"
    return names


def _subtracted(log: Path) -> bool:
    return log.is_file() and "continuum subtracted from" in log.read_text(errors="replace")


def _rename(folder: Path, mapping: dict[str, str], dry_run: bool) -> list[tuple[str, str]]:
    """Give ``folder``'s products the names in ``mapping`` (WSClean name → product
    name): a file still under its WSClean name, or under another product name
    ``names.json`` recorded for it. Returns (present name, product name) pairs."""
    names_path = folder / NAMES_FILE
    names = json.loads(names_path.read_text()) if names_path.is_file() else {}
    named = {old: new for new, old in names.items() if (folder / new).is_file()}
    moves = []
    for wsclean, new in mapping.items():
        present = wsclean if (folder / wsclean).is_file() else named.get(wsclean)
        if present is not None and present != new:
            moves.append((wsclean, present, new))
    if moves and not dry_run:
        for wsclean, present, new in moves:
            (folder / present).rename(folder / new)
            names.pop(present, None)
            names[new] = wsclean
        names_path.write_text(json.dumps(names, indent=1))
    return [(present, new) for _, present, new in moves]


def _name_continua(
    real: Path,
    sim_root: Path,
    fields: dict[str, list[tuple[int, str]]],
    rename: Callable[..., None],
) -> None:
    """Name each field's continuum of its windows together, the real one and
    the simulated one, after the windows the real image was made of."""
    together: dict[str, str] = {}
    for task in sorted(p for p in real.glob("**/CONT_*") if p.is_dir()):
        windows = sorted(fields.get(task.name.removeprefix("CONT_"), []))
        if windows:
            member_field = re.sub(r"\.spw[\d_]+$", "", windows[0][1])
            imaged = aggregate_windows(task) or {spw for spw, _ in windows}
            spws = "_".join(str(s) for s in sorted(imaged))
            together[task.name] = f"{member_field}.spw{spws}"
            rename(task, together[task.name], ("cont",))
    for folder in sorted(p for p in sim_root.glob("CONT_*") if p.is_dir() and p.name in together):
        tasks = sorted(p for p in folder.glob("clean/CONT_*") if p.is_dir())
        for task in tasks:
            rename(task, together[folder.name], ("cont",), ".sim")
        if not tasks:
            rename(folder, together[folder.name], ("cont",), ".sim", folder / "clean.log")


def name_products(
    real: Path, sim_root: Path, parameters: pd.DataFrame, *, dry_run: bool = False
) -> list[tuple[Path, str, str]]:
    """Name a member's products after its delivered images, and flatten the folders.

    A cube made from the continuum-subtracted visibilities becomes
    ``<stem>.cube.I.contsub.fits`` (``.contsub.pbcor.fits``, ``.contsub.model.fits``
    and so on), a window's continuum ``<stem>.mfs.I.fits`` and the continuum of
    a field's windows together ``<member>.<field>_sci.spw<list>.cont.I.fits``,
    its list the windows the image was made of (:func:`aggregate_windows`); a
    simulated window's, and the simulated windows' continuum together, carry
    ``.sim`` after ``.I``. Each folder's ``names.json``
    maps the new names to the WSClean ones. A simulated window's image moves up
    from ``clean/<ms>/SPW-0_FIELD-0/`` into the window's folder, and the real
    tasks from ``real/member.<uid>/`` into ``real``.

    A product that already has a name takes the one its window's stem gives
    it, when the two differ; a simulated window already flattened is named in
    its own folder, from its ``clean.log``.

    Returns ``(folder, present name, product name)`` for each file renamed, or,
    with ``dry_run``, that would be.
    """
    stems, fields = _stems(parameters)
    renamed: list[tuple[Path, str, str]] = []

    def rename(
        folder: Path, stem: str, kinds: Sequence[str], tag: str = "", log: Path | None = None
    ) -> None:
        contsub = _subtracted(log or folder.with_name(folder.name + ".log"))
        mapping: dict[str, str] = {}
        for kind in kinds:
            mapping.update(_product_names(stem, kind, tag, contsub and kind == "cube"))
        renamed.extend((folder, old, new) for old, new in _rename(folder, mapping, dry_run))

    for task in sorted(p for p in real.glob("**/SPW-*") if p.is_dir() and p.name in stems):
        rename(task, stems[task.name], ("cube", "mfs"))
    _name_continua(real, sim_root, fields, rename)
    for window in sorted(p for p in sim_root.glob("SPW-*") if p.is_dir() and p.name in stems):
        tasks = sorted(p for p in window.glob("clean/*/SPW-*") if p.is_dir())
        for task in tasks:
            rename(task, stems[window.name], ("cube", "mfs"), ".sim")
        if not tasks:
            rename(window, stems[window.name], ("cube", "mfs"), ".sim", window / "clean.log")
    if not dry_run:
        _flatten(real, sim_root, stems)
    return renamed


def _stems(parameters: pd.DataFrame) -> tuple[dict[str, str], dict[str, list[tuple[int, str]]]]:
    """Each window task's product stem, and each field's (window, stem) pairs."""
    stems: dict[str, str] = {}
    fields: dict[str, list[tuple[int, str]]] = {}
    for _, row in parameters.iterrows():
        name = member_task_name(row)
        stem = product_stem(row)
        stems.setdefault(name, stem)
        fields.setdefault(name.split("_", 1)[1], []).append((int(row["spectral_window_id"]), stem))
    return stems, fields


def _flatten(real: Path, sim_root: Path, stems: dict[str, str]) -> None:
    """Simulated images up into their window's folder; ``real/member.<uid>/`` up into ``real``."""
    for window in sorted(p for p in sim_root.glob("SPW-*") if p.is_dir() and p.name in stems):
        for task in sorted(p for p in window.glob("clean/*/SPW-*") if p.is_dir()):
            _move_up(task, window)
        shutil.rmtree(window / "clean", ignore_errors=True)
    for together in sorted(p for p in sim_root.glob("CONT_*") if p.is_dir()):
        for task in sorted(p for p in together.glob("clean/CONT_*") if p.is_dir()):
            _move_up(task, together)
        shutil.rmtree(together / "clean", ignore_errors=True)
    for nested in [p for p in real.glob("member.uid___*") if p.is_dir()]:
        for item in list(nested.iterdir()):
            _merge(item, real / item.name)
        nested.rmdir()
    _drop_stale_failures(real)


def _move_up(task: Path, window: Path) -> None:
    """A simulated window's image, log and marker from ``clean/<ms>/SPW-…`` into ``window``."""
    for item in list(task.iterdir()):
        _merge(item, window / item.name)
    for marker in (".log", ".done"):
        source = task.with_name(task.name + marker)
        if source.is_file():
            _merge(source, window / f"clean{marker}")
    _drop_stale_failures(window)


def _merge(source: Path, target: Path) -> None:
    """Move ``source`` to ``target``; a folder that is already there takes in
    ``source``'s items (a file of the same name is replaced) instead of
    receiving ``source`` as a subfolder, which ``shutil.move`` would do."""
    if source.is_dir() and target.is_dir():
        for item in list(source.iterdir()):
            _merge(item, target / item.name)
        source.rmdir()
    else:
        shutil.move(str(source), str(target))


def _drop_stale_failures(folder: Path) -> None:
    """A ``<task>.failed`` marker beside a ``<task>.done`` is an earlier
    attempt's; it would make the finished task look failed, so it goes."""
    for done in folder.glob("*.done"):
        done.with_suffix(".failed").unlink(missing_ok=True)
