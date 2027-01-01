"""One imaging task: extraction, uv-contsub, self-cal, WSClean, cubes and pbcor.

Moved out of archive_imaging.py (MADIV-28 module split).
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from almasim.services.imaging.cont_dat import cont_dat_log
from almasim.services.imaging.continuum import (
    subtract_continuum,
)
from almasim.services.imaging.cube import (
    _line_mask_pass,
    stack_channel_images,
)
from almasim.services.imaging.markers import (
    imaging_failure_marker_path,
    imaging_log_path,
    imaging_marker_path,
    write_imaging_failure_marker,
    write_imaging_marker,
)
from almasim.services.imaging.ms.member_window import build_member_window_ms
from almasim.services.imaging.ms.single_window import (
    DEFAULT_MAX_WEIGHT,
    extract_single_window_ms_subprocess,
)
from almasim.services.imaging.products import (
    COMPRESSED_SUFFIX,
    CONTINUUM_COLUMN,
    CONTSUB_FILENAME,
    CUBE_FILES,
    CUBE_IMAGE_FILENAME,
    CUBE_NAME,
    CUBE_PB_FILENAME,
    CUBE_PBCOR_FILENAME,
    CUBE_SELFCAL_CORRECTION_FILENAME,
    CUBE_TOTAL_RESIDUAL_FILENAME,
    IMAGE_FILENAME,
    LINE_COLUMN,
    PB_FILENAME,
    PBCOR_FILENAME,
    SCRATCH_PLACEHOLDER,
    SELFCAL_CORRECTION_FILENAME,
    SELFCAL_GAINS_DIRNAME,
    SINGLE_WINDOW_PLACEHOLDER,
    TOTAL_RESIDUAL_FILENAME,
    TT0_IMAGE_FILENAME,
    TT0_PB_FILENAME,
    TT0_PBCOR_FILENAME,
    finish_cube_products,
    product_path,
)
from almasim.services.imaging.provenance import Provenance, stamp_fits
from almasim.services.imaging.selfcal.loop import _selfcal_noise_products, self_calibrate
from almasim.services.imaging.task_run import TaskRun
from almasim.services.imaging.uv_contsub import (
    subtract_uv_continuum_subprocess,
)
from almasim.services.imaging.wsclean.command import (
    WSCleanCommand,
    _with_data_column,
    continuum_restart_commands,
)
from almasim.services.imaging.wsclean.runner import _remove_reorder_files
from almasim.services.runtime.env import (
    wsclean_environment,
)


def run_wsclean_task(  # noqa: C901
    *,
    command: Sequence[str],
    output_dir: str,
    ms_path: str,
    spw: int,
    threads: int,
    timeout: float | None = None,
    scratch_root: str | None = None,
    retries: int = 3,
    single_window: bool = False,
    field_ids: Sequence[int] | None = None,
    max_weight: float | None = DEFAULT_MAX_WEIGHT,
    cube_command: Sequence[str] | None = None,
    cube_products: Sequence[str] | None = None,
    cube_remove: Sequence[str] = (),
    cube_compress: Sequence[str] = (),
    contsub_order: int | None = None,
    uv_contsub_order: int | None = None,
    pipeline_line_free: bool = False,
    ous_index: str | None = None,
    line_channels: str | None = None,
    selfcal_solints: Sequence[str] | None = None,
    selfcal_min_snr: float = 20.0,
    casa_data: str | None = None,
    continuum_restart: bool = False,
    cube_line_mask: bool = False,
    noise_products: bool = False,
    pb_dish_diameter: float | None = None,
    provenance: Provenance | None = None,
    member_windows: Sequence[tuple[str, int, Sequence[int]]] | None = None,
    spectral_grid: Sequence[float] | None = None,
    selfcal: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    rest_frequency_hz: float | None = None,
) -> dict[str, object]:
    """Run one WSClean task in a subprocess and leave a marker whatever happens.

    Runs on the worker. Output is streamed to ``SPW-<n>.log`` as it arrives.
    A non-zero exit, a signal, a timeout, a binary that cannot start, or a
    clean exit that produced no ``wsclean-image.fits`` all end in a ``.failed``
    marker and a ``RuntimeError`` so the driver counts the task as failed;
    success ends in a ``.done`` marker.

    A death by signal (a segfault, say) is retried up to ``retries`` times
    before the task is declared failed: WSClean 3.7's multi-threaded
    reordering crashes non-deterministically on some inputs and passes on the
    next run, and a crash costs seconds while the task costs minutes. Exits
    with an error status are WSClean's own diagnostics and are not retried.

    ``command`` makes the continuum image (empty: none); ``cube_command``,
    run after it on the same single-window MS, the spectral cube. The cube
    run leaves one FITS per channel; they are stacked into
    ``wsclean-cube-<product>.fits`` (only ``cube_products`` kept, all when
    None) and, with ``contsub_order``, the image cube is also written
    continuum-subtracted (``subtract_continuum``) before the task counts as
    done. Only the images this task makes are removed beforehand, so a cube
    task leaves an existing continuum image alone.

    ``cube_remove`` and ``cube_compress`` name cubes (``CUBE_FILES``) to delete
    and to gzip as the task's last step, after the line mask, the continuum
    subtraction and the primary-beam correction have read them; the marker
    lists the files the task is left with.

    With ``uv_contsub_order`` (needs ``single_window`` and a cube) the
    continuum is subtracted from the visibilities of the single-window MS
    first (``subtract_uv_continuum``): the continuum image is made from the
    fitted continuum and the cube from what is left, the lines. When too few
    channels are line-free the subtraction is skipped and noted in the log.

    With ``pipeline_line_free`` the line-free channels of the continuum fit
    and of self-calibration also leave out the channels the ALMA pipeline's
    ``cont.dat`` calls line: the cont.dat of the member ``ms_path``'s
    execution block belongs to in ``ous_index`` (default: the
    ``ous_index.csv`` nearest above the MS). The log says how many line
    channels it added, or why it was not used.

    With ``line_channels`` (``0~10;20~30`` or ``none``) the continuum fit of
    ``uv_contsub_order`` takes those channels as the lines and searches for
    none itself.

    With ``selfcal_solints`` (needs ``single_window`` and a continuum
    command) the single-window MS is phase self-calibrated first, one round
    per solution interval (``self_calibrate``); everything after it, the
    continuum subtraction included, reads the corrected data.

    With ``noise_products``, where self-calibration was applied, what it
    removed is imaged too (``_selfcal_noise_products``): the correction and
    the total residual (kept residual + correction) of the continuum and the
    cube; its gain tables are kept in ``selfcal_gains/``.

    With ``pb_dish_diameter`` (the antennas' diameter in metres) the
    continuum image and the image cube are primary-beam corrected
    (``pb_correct_task``): ``wsclean[-cube]-pb.fits`` and
    ``wsclean[-cube]-image.pbcor.fits``.

    With ``rest_frequency_hz`` (the delivered image's ``RESTFRQ``) every image
    carries it: WSClean writes none.

    With ``member_windows`` ((MS, window, field ids) of each execution block
    of a member, earliest first; needs ``single_window`` and ``casa_data``)
    the single-window MS combines them all, regridded onto one LSRK grid
    (``build_member_window_ms``); ``ms_path`` and ``spw`` name the earliest.
    With ``spectral_grid`` (first channel's centre in Hz, channel width in Hz,
    channel count: a delivered cube's) that grid is the delivered cube's, as
    far as every execution block covers it, and the cube has its channels.

    Every FITS the task leaves carries ``provenance`` (by default the MS's
    execution block and the window) and its steps, each WSClean command among
    them (see :mod:`almasim.services.imaging.provenance`).
    """
    out = Path(output_dir)
    log_path = imaging_log_path(out)
    commands = [[str(part) for part in c] for c in (command, cube_command or []) if c]
    if not commands:
        raise ValueError("run_wsclean_task needs a continuum or a cube command")
    if uv_contsub_order is not None and not (single_window and cube_command):
        raise ValueError("uv_contsub_order needs single_window and a cube_command")
    if member_windows and not (single_window and casa_data):
        raise ValueError("member_windows needs single_window and casa_data")
    if selfcal_solints and not (single_window and command and casa_data):
        raise ValueError("selfcal_solints needs single_window, a continuum command and casa_data")
    if continuum_restart and command:
        if not single_window:
            raise ValueError("continuum_restart writes MODEL_DATA: it needs single_window")
        commands[:1] = continuum_restart_commands(commands[0])
    if cube_line_mask and cube_command:
        if not single_window:
            raise ValueError("cube_line_mask writes MODEL_DATA: it needs single_window")
        # The second pass continues from this one's model visibilities.
        commands[-1] = WSCleanCommand.parse(commands[-1]).with_model_update(True).argv()
    required = [IMAGE_FILENAME] * bool(command) + [CUBE_IMAGE_FILENAME] * bool(cube_command)
    if cube_command and contsub_order is not None:
        required.append(CONTSUB_FILENAME)
    # Only after the arguments are checked, so a rejected call leaves no directory.
    out.mkdir(parents=True, exist_ok=True)
    imaging_marker_path(out).unlink(missing_ok=True)
    imaging_failure_marker_path(out).unlink(missing_ok=True)
    for name in required:
        (out / name).unlink(missing_ok=True)
    # The noise products of what this task regenerates: a rerun whose
    # self-calibration is skipped or rejected must not leave the previous
    # run's beside the new images. Self-calibration runs with the continuum.
    stale_products = [SELFCAL_CORRECTION_FILENAME, TOTAL_RESIDUAL_FILENAME] * bool(command)
    stale_products += [CUBE_SELFCAL_CORRECTION_FILENAME, CUBE_TOTAL_RESIDUAL_FILENAME] * bool(
        cube_command
    )
    stale_products += [PB_FILENAME, PBCOR_FILENAME] * bool(command)
    stale_products += [CUBE_PB_FILENAME, CUBE_PBCOR_FILENAME] * bool(cube_command)
    # A cube an earlier run compressed would stand beside this run's own.
    stale_products += [name + COMPRESSED_SUFFIX for name in CUBE_FILES.values()] * bool(
        cube_command
    )
    for name in stale_products:
        (out / name).unlink(missing_ok=True)
    if command:
        shutil.rmtree(out / SELFCAL_GAINS_DIRNAME, ignore_errors=True)
    log_path.write_text("", encoding="utf-8")
    # A previous attempt that crashed or was killed with its worker leaves
    # WSClean's reorder files (hundreds of GB across a run) and the
    # single-window copy behind; nothing else ever removes them.
    _remove_reorder_files(out)
    member_copies = ("*.spw*.single.ms", "*.spw*.single.lsrk.ms", "*.spw*.single.probe.ms")
    for pattern in ("spw*.single.ms", *member_copies):
        for stale in out.glob(pattern):
            shutil.rmtree(stale, ignore_errors=True)
    for stale in out.glob(f"{CUBE_NAME}-[0-9][0-9][0-9][0-9]-*.fits"):
        stale.unlink(missing_ok=True)

    single_window_ms: Path | None = None
    extraction_note = ""
    if single_window:
        # Extract the window (and fields) into a per-task MS so WSClean never
        # reorders; ``SINGLE_WINDOW_PLACEHOLDER`` in the command is replaced.
        single_window_ms = out / f"spw{int(spw)}.single.ms"
        try:
            if member_windows:
                planned = WSCleanCommand.parse(commands[-1]).value("-channels-out")
                extracted = build_member_window_ms(
                    member_windows,
                    single_window_ms,
                    casa_data=str(casa_data),
                    timeout=timeout,
                    log_path=log_path,
                    max_weight=max_weight,
                    channels_out=int(planned) if cube_command and planned else None,
                    grid=spectral_grid if cube_command else None,
                    selfcal=selfcal,
                )
            else:
                extracted = extract_single_window_ms_subprocess(
                    ms_path,
                    spw,
                    field_ids,
                    single_window_ms,
                    timeout=timeout,
                    log_path=log_path,
                    max_weight=max_weight,
                )
        except Exception as exc:
            error = f"Could not extract spectral window {spw} into a single-window MS: {exc}"
            write_imaging_failure_marker(out, ms_path=ms_path, spw=spw, error=error)
            raise RuntimeError(error) from exc
        fields_note = list(field_ids) if field_ids else "all"
        size_gb = float(extracted.get("bytes", 0) or 0) / 1e9
        kept = int(extracted.get("rows") or 0)
        dropped = int(extracted.get("dropped_rows") or 0)
        drop_note = (
            f", dropped {dropped} rows ({100.0 * dropped / max(kept + dropped, 1):.1f} %) "
            f"with WEIGHT > {float(extracted.get('max_weight') or 0):g}"
            if extracted.get("max_weight")
            else ""
        )
        extraction_note = (
            f"extracted spectral window {int(spw)} fields {fields_note} into "
            f"{single_window_ms.name}: {kept} rows{drop_note}"
        )
        if member_windows:
            extraction_note = (
                f"combined spectral window {int(spw)} of {len(member_windows)} execution "
                f"blocks into {single_window_ms.name}: {kept} rows{drop_note}, on an LSRK grid "
                f"of {extracted['channels']} channels from "
                f"{float(extracted['start_hz']) / 1e9:.6f} GHz, "
                f"{float(extracted['width_hz']) / 1e3:.3f} kHz wide"
            )
            if extracted.get("grid_note"):
                extraction_note += f"; {extracted['grid_note']}"
            if selfcal is not None:
                applied = list(extracted.get("selfcal_applied") or [])  # type: ignore[call-overload]
                extraction_note += (
                    f"; ALMA's self-calibration applied to {len(applied)} of "
                    f"{len(member_windows)} execution blocks"
                    + (f" ({', '.join(applied)})" if applied else "")
                )
            if cube_command and extracted.get("channels_out"):
                # The plan counted the first EB's channels; the grid has fewer.
                commands[-1] = (
                    WSCleanCommand.parse(commands[-1])
                    .with_option("-channels-out", extracted["channels_out"])
                    .argv()
                )
                extraction_note += f"; the cube has {extracted['channels_out']} channels"
        with log_path.open("a", encoding="utf-8") as log:
            if member_windows:
                shifts = ", ".join(f"{float(s) / 1e3:+.1f}" for s in extracted["shifts_hz"])
                log.write(
                    f"# {extraction_note}, {size_gb:.1f} GB, {extracted.get('seconds')} s\n"
                    f"# the execution blocks' own LSRK starts, in kHz: {shifts}\n"
                )
            else:
                log.write(
                    f"# extracted spectral window {int(spw)} fields {fields_note} into "
                    f"{single_window_ms.name}: {kept} rows, {size_gb:.1f} GB, "
                    f"{extracted.get('seconds')} s{drop_note}\n"
                )
        commands = [
            WSCleanCommand.parse(c).substituted(SINGLE_WINDOW_PLACEHOLDER, single_window_ms).argv()
            for c in commands
        ]
    scratch_dir: Path | None = None
    if scratch_root:
        # Per-task scratch for WSClean's reordered visibilities, created here
        # on the worker and removed whatever happens. ``__SCRATCH__`` in the
        # command (the -temp-dir value) is replaced by it.
        import tempfile

        Path(scratch_root).mkdir(parents=True, exist_ok=True)
        scratch_dir = Path(tempfile.mkdtemp(prefix=f"{out.name}-", dir=scratch_root))
        commands = [
            WSCleanCommand.parse(c).substituted(SCRATCH_PLACEHOLDER, scratch_dir).argv()
            for c in commands
        ]
    task = TaskRun(
        out=out,
        log_path=log_path,
        ms_path=ms_path,
        spw=spw,
        env=wsclean_environment(threads),
        timeout=timeout,
        retries=retries,
        provenance=provenance,
    )
    if extraction_note:
        task.note(extraction_note)
    started = time.time()

    try:
        selfcal: dict[str, object] = {}
        fit: dict[str, object] | None = None
        # The MS whose execution block names the member with the cont.dat.
        pipeline_ms = str(ms_path) if pipeline_line_free else None
        if single_window_ms is not None and (selfcal_solints or uv_contsub_order is not None):
            with log_path.open("a", encoding="utf-8") as log:
                if selfcal_solints:
                    selfcal = self_calibrate(
                        single_window_ms,
                        commands[0],
                        task=task,
                        log=log,
                        solints=selfcal_solints,
                        min_snr=selfcal_min_snr,
                        casa_data=str(casa_data),
                        restart=continuum_restart,
                        keep_gains=noise_products,
                        pipeline_ms=pipeline_ms,
                        ous_index=ous_index,
                    )
                if uv_contsub_order is not None:
                    commands, fit = _subtract_uv_continuum_step(
                        single_window_ms,
                        commands,
                        has_continuum=bool(command),
                        order=uv_contsub_order,
                        task=task,
                        log=log,
                        pipeline_ms=pipeline_ms,
                        ous_index=ous_index,
                        line_channels=line_channels,
                    )
        after_images = None
        if noise_products and selfcal.get("applied") and single_window_ms is not None:
            sw_ms, final_commands, final_fit = single_window_ms, list(commands), fit

            def after_images() -> None:
                with log_path.open("a", encoding="utf-8") as log:
                    _selfcal_noise_products(
                        sw_ms,
                        continuum_command=final_commands[0] if command else None,
                        cube_command=final_commands[-1] if cube_command else None,
                        fit=final_fit,
                        task=task,
                        log=log,
                    )

        return _run_and_mark(
            task,
            commands=commands,
            required=required,
            started=started,
            cube_products=cube_products,
            cube_remove=cube_remove,
            cube_compress=cube_compress,
            contsub_order=contsub_order,
            cube_line_mask=bool(cube_line_mask and cube_command),
            after_images=after_images,
            pb_dish_diameter=pb_dish_diameter,
            # A member's window is regridded onto an LSRK grid; one EB's own
            # MS keeps its topocentric channels, which is what WSClean writes.
            spectral_frame="LSRK" if member_windows else None,
            rest_frequency_hz=rest_frequency_hz,
        )
    finally:
        if scratch_dir is not None:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        if single_window_ms is not None:
            shutil.rmtree(single_window_ms, ignore_errors=True)


def _run_and_mark(  # noqa: C901
    task: TaskRun,
    *,
    commands: list[list[str]],
    required: Sequence[str],
    started: float,
    cube_products: Sequence[str] | None = None,
    cube_remove: Sequence[str] = (),
    cube_compress: Sequence[str] = (),
    contsub_order: int | None = None,
    cube_line_mask: bool = False,
    after_images: Callable[[], None] | None = None,
    pb_dish_diameter: float | None = None,
    spectral_frame: str | None = None,
    rest_frequency_hz: float | None = None,
) -> dict[str, object]:
    out, log_path, fail = task.out, task.log_path, task.fail
    attempts = 0
    commands = list(commands)
    # run_wsclean_task truncated the log; for a single-window task it already
    # holds the extraction notes, so append.
    with log_path.open("a", encoding="utf-8") as log:
        for cmd in list(commands):
            attempts = task.run(cmd, log)
        if cube_line_mask:
            second = _line_mask_pass(commands[-1], out, log)
            if second:
                commands.append(second)
                attempts = task.run(second, log)
    cube_channels: dict[str, int] = {}
    if CUBE_IMAGE_FILENAME in required:
        try:
            cube_channels = stack_channel_images(
                out, prefix=CUBE_NAME, keep=cube_products, provenance=task.header()
            )
        except Exception as exc:
            raise fail(f"Could not stack the channel images into cubes: {exc}") from exc
        # WSClean also writes a <name>-MFS-<product>.fits for a -channels-out
        # run: a copy of the continuum the continuum run already made.
        for duplicate in out.glob(f"{CUBE_NAME}-MFS-*.fits"):
            duplicate.unlink(missing_ok=True)
        notes = ", ".join(f"{product} ({n} channels)" for product, n in cube_channels.items())
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"# stacked channel images into cubes: {notes or 'none'}\n")
        if contsub_order is not None and (out / CUBE_IMAGE_FILENAME).is_file():
            try:
                fit = subtract_continuum(
                    out / CUBE_IMAGE_FILENAME, out / CONTSUB_FILENAME, order=contsub_order
                )
            except Exception as exc:
                raise fail(f"Could not subtract the continuum from the cube: {exc}") from exc
            with log_path.open("a", encoding="utf-8") as log:
                log.write(
                    f"# continuum-subtracted cube (order {contsub_order}): "
                    f"{fit['line_fraction']:.1%} of the fitted pixels' channels clipped as line\n"
                )
    if after_images is not None:
        after_images()
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise fail(f"WSClean exited 0 but wrote no {', '.join(missing)} under {out}", 0)
    # The cubes got the cards as they were stacked, and what was made from them
    # copied them; WSClean's own images (the continuum's) get them here, before
    # the primary-beam correction copies them on. ``spectral_frame`` corrects
    # WSClean's SPECSYS on every image, the cubes included, and
    # ``rest_frequency_hz`` gives each the RESTFRQ WSClean leaves out.
    provenance = task.header()
    for path in sorted(out.glob("*.fits")):
        try:
            stamp_fits(
                path,
                provenance,
                spectral_frame=spectral_frame,
                rest_frequency_hz=rest_frequency_hz,
            )
        except (OSError, ValueError) as exc:  # the images stand without it
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"# provenance NOT written into {path.name}: {exc}\n")
    if pb_dish_diameter:
        try:
            corrected = pb_correct_task(out, pb_dish_diameter)
        except Exception as exc:
            raise fail(f"Could not primary-beam correct the images: {exc}") from exc
        with log_path.open("a", encoding="utf-8") as log:
            for name, info in corrected.items():
                log.write(f"# primary-beam corrected {name}: {pb_note(info)}\n")
    # Last, once nothing more reads the cubes: the marker lists what is left.
    kept = list(required)
    if CUBE_IMAGE_FILENAME in required and (cube_remove or cube_compress):
        try:
            finished = finish_cube_products(out, cube_remove, cube_compress)
        except OSError as exc:
            raise fail(f"Could not remove or compress the cubes: {exc}") from exc
        with log_path.open("a", encoding="utf-8") as log:
            for name, note in finished.items():
                log.write(
                    f"# {name}: {note}\n" if note == "removed" else f"# {name} compressed: {note}\n"
                )
        gone = {CUBE_FILES[product] for product in cube_remove}
        packed = {CUBE_FILES[product] for product in cube_compress}
        kept = [
            name + COMPRESSED_SUFFIX * (name in packed) for name in required if name not in gone
        ]
        # A cube-only task whose image cube is removed: its first cube left.
        kept = kept or sorted(p.name for p in out.glob(f"{CUBE_NAME}-*.fits*"))[:1]

    elapsed = time.time() - started
    write_imaging_marker(
        out,
        ms_path=task.ms_path,
        spw=task.spw,
        command=commands[0] if len(commands) == 1 else None,
        commands=commands if len(commands) > 1 else None,
        seconds=elapsed,
        images=kept,
    )
    first = out / (kept or required)[0]
    return {
        "ms": task.ms_path,
        "spw": int(task.spw),
        "output": str(out),
        "image": str(first),
        "seconds": round(elapsed, 1),
        "attempts": attempts,
        **({"channels": max(cube_channels.values())} if cube_channels else {}),
    }


def pb_correct_task(
    output_dir: str | os.PathLike[str], dish_diameter: float, cutoff: float | None = None
) -> dict[str, dict[str, Any]]:
    """Primary-beam correct a task's continuum image, its image at the middle of
    the band and its image cube, where present.

    Returns ``{image file name: primary_beam_correct's summary}``.
    """
    from .primary_beam import PB_CUTOFF, primary_beam_correct

    out = Path(output_dir)
    corrected: dict[str, dict[str, Any]] = {}
    for image, pb, pbcor in (
        (IMAGE_FILENAME, PB_FILENAME, PBCOR_FILENAME),
        (TT0_IMAGE_FILENAME, TT0_PB_FILENAME, TT0_PBCOR_FILENAME),
        (CUBE_IMAGE_FILENAME, CUBE_PB_FILENAME, CUBE_PBCOR_FILENAME),
    ):
        # An image cube the run compressed is corrected from its compressed copy.
        if product_path(out, image).is_file():
            corrected[image] = primary_beam_correct(
                product_path(out, image),
                out / pb,
                out / pbcor,
                dish_diameter,
                cutoff=PB_CUTOFF if cutoff is None else cutoff,
            )
    return corrected


def pb_note(info: Mapping[str, Any]) -> str:
    averaged = int(info.get("averaged_over", 0))
    where = (
        f"of the mean of the beams of its {averaged} output channels by their weights"
        if averaged
        else "at the middle channel"
    )
    return (
        f"{info['model']} ({float(info['dish_diameter']):g} m dish), FWHM "
        f'{info["fwhm_arcsec"]}" {where}, {info["channels"]} channel(s), '
        f"{100 * float(info['blanked_fraction']):.1f} % blanked below {info['cutoff']}"
    )


def _subtract_uv_continuum_step(
    ms_path: Path,
    commands: list[list[str]],
    *,
    has_continuum: bool,
    order: int,
    task: TaskRun,
    log,
    pipeline_ms: str | None = None,
    ous_index: str | None = None,
    line_channels: str | None = None,
) -> tuple[list[list[str]], dict[str, object] | None]:
    """Run ``subtract_uv_continuum`` and point the commands at its columns.

    Returns the commands and the fit's result (None when it was skipped).
    With ``pipeline_ms`` the fit also leaves out the pipeline's cont.dat line
    channels; the log says how many that added, or why it was not used.
    """
    try:
        fit = subtract_uv_continuum_subprocess(
            ms_path,
            order=order,
            timeout=task.timeout,
            log_path=log.name,
            pipeline_ms=pipeline_ms,
            ous_index=ous_index,
            line_channels=line_channels,
        )
    except Exception as exc:
        raise task.fail(f"Could not subtract the continuum from the visibilities: {exc}") from exc
    if line_channels is not None:
        log.write(f"# continuum fit: line channels given ({line_channels})\n")
        task.note(f"continuum fit: line channels given ({line_channels})")
    if "cont_dat" in fit:
        log.write(f"# continuum fit: {cont_dat_log(fit)}\n")
        task.note(f"continuum fit: {cont_dat_log(fit)}")
    if fit.get("skipped"):
        log.write(
            f"# continuum NOT subtracted from the visibilities: {fit['skipped']}; "
            "the cube keeps the continuum\n"
        )
        log.flush()
        return commands, None
    log.write(
        f"# continuum subtracted from {fit['source_column']} (order "
        f"{fit['order']}, {fit['seconds']} s): {fit['line_free_channels']} of "
        f"{fit['usable_channels']} channels line-free ({fit['channels']} in the window), "
        "lines in channels "
        f"{fit['line_ranges'] or 'none'}\n"
    )
    log.flush()
    task.note(
        f"continuum subtracted from the visibilities' {fit['source_column']} (order "
        f"{fit['order']}): {fit['line_free_channels']} of {fit['usable_channels']} "
        f"channels line-free, lines in channels {fit['line_ranges'] or 'none'}"
    )
    # Every continuum pass (two with continuum_restart), then the cube.
    continuum = (
        [_with_data_column(c, CONTINUUM_COLUMN) for c in commands[:-1]] if has_continuum else []
    )
    return [*continuum, _with_data_column(commands[-1], LINE_COLUMN)], fit
