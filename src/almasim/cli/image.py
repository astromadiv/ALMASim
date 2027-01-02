"""Batch imaging commands for the ALMASim CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import typer
from tqdm import tqdm

from almasim.services.compute.progress import (
    TaskFailure,
    report_failures,
)
from almasim.services.imaging.batch_runner import (
    ImagingRunAborted,
    WorkersUnavailableError,
    run_imaging_tasks,
)
from almasim.services.imaging.image_headers import (
    FAILED_FILENAME,
    IMAGE_KINDS,
    collect_headers,
    headers_folder,
    listed_mss,
    read_parameters,
)
from almasim.services.imaging.image_headers import (
    parse_headers as rewrite_parameter_csvs,
)
from almasim.services.imaging.ms_geometry import (  # noqa: F401  (moved; re-exported)
    MIN_IMAGE_PIXELS,
    SPECTRAL_COLUMNS,
    MissingDependencyError,
    _field_scan,
    add_spectral_columns,
    compute_imaging_parameters,
    image_pixels,
    import_casacore_tables,
    science_selection,
    spectral_window_properties,
)
from almasim.services.imaging.options import ExecOptions, ImagingOptions, SelfcalOptions
from almasim.services.imaging.provenance import eb_uid_from_ms
from almasim.services.imaging.wsclean_plan import (  # noqa: F401  (moved; re-exported)
    CUBE_PRODUCTS,
    CubeOptions,
    ImagingTask,
    _field_arguments,
    build_imaging_tasks,
    cube_channels,
    cube_plan,
    imaging_parameter_to_command_arg,
    row_dish_diameter,
    task_directory,
)
from almasim.services.instrument.constants import DEFAULT_MAX_WEIGHT
from almasim.services.ms.tables import (
    open_table,
    polarization_of_data_description,
    spw_of_data_description,
)

from ._options import (
    Backend,
    MaxCoresPerNode,
    PostprocessBackend,
    SchedulerHost,
    SchedulerInterface,
    SlurmMemory,
    SlurmProject,
    SlurmQueue,
    SlurmWalltime,
    TaskTimeout,
)
from ._shared import fail

image_app = typer.Typer(
    help="Visibility-to-image and image-to-visibility commands.",
    no_args_is_help=True,
)


_MS_SUFFIXES = (".ms", ".ms.split.cal")  # simulated or raw, and calibrated


def _iter_ms_inputs(input_path: Path) -> list[Path]:
    """The MeasurementSets of ``input_path``: itself, or those found under a folder."""
    if input_path.is_dir() and input_path.name.endswith(_MS_SUFFIXES):
        return [input_path]
    if input_path.is_dir():
        found = sorted(
            path
            for suffix in _MS_SUFFIXES
            for path in input_path.rglob(f"*{suffix}")
            if path.is_dir()
        )
        if not found:
            raise typer.BadParameter(f"No MeasurementSet (*.ms, *.ms.split.cal) under {input_path}")
        return found
    raise typer.BadParameter(f"Input path is not a MeasurementSet or MS folder: {input_path}")


def _discover_models_for_ms(input_ms: Path, output_directory: Path) -> list[Path]:
    model_root = output_directory / input_ms.stem
    return sorted(model_root.glob("SPW-*/wsclean-model.fits"))


def _predict_all_models_for_ms(input_ms: Path, output_directory: Path) -> list[Path]:
    model_paths = _discover_models_for_ms(input_ms, output_directory)
    output_mss: list[Path] = []
    if not model_paths:
        typer.echo(
            f"[debug] missing model FITS, skipping MS: {input_ms}",
            err=False,
        )
        return output_mss

    for model_path in model_paths:
        output_ms = model_path.parent / f"{input_ms.name}.predicted"
        predict_from_model(input_ms=input_ms, model=model_path, output_ms=output_ms)
        output_mss.append(output_ms)

    return output_mss


def _run_commands_with_slurm_cluster(
    commands: list[tuple[str, list[str]]],
    *,
    cores_per_task: int,
    node_cores: int,
    queue: str,
    project: str | None,
    walltime: str,
    memory: str,
    n_jobs: int,
    scheduler_host: str | None,
    scheduler_interface: str | None,
    task_timeout: float | None,
) -> None:
    from almasim.services.compute import create_backend

    if not commands:
        return

    with create_backend(
        "slurm",
        queue=queue,
        node_cores=node_cores,
        memory=memory,
        walltime=walltime,
        n_workers=n_jobs,
        project=project,
        scheduler_host=scheduler_host,
        scheduler_interface=scheduler_interface,
    ) as backend:
        futures: list[tuple[str, Any]] = []
        for label, cmd in commands:
            future = backend.submit_subcommand(
                command=cmd,
                cores=cores_per_task,
                timeout=task_timeout,
            )
            futures.append((label, future))

        for label, future in tqdm(futures, total=len(futures), desc="SLURM tasks"):
            result = future.result()
            if result.returncode != 0:
                typer.echo(f"Task failed: {label}", err=True)
                typer.echo(result.stderr.rstrip(), err=True)
                raise typer.Exit(code=result.returncode)


@image_app.command("ms-overview", hidden=True)
def derive_parameters(
    input_ms: Path = typer.Argument(
        ...,
        help="Source of the measurement set",
    ),
):
    """Print the spectral-window summary for one MeasurementSet."""
    try:
        derived_parameters = compute_imaging_parameters(input_ms)
    except MissingDependencyError as exc:
        fail(str(exc))

    typer.echo(derived_parameters.to_string(index=False))


@image_app.command("compute-parameters")
def compute_parameters(
    archive_folder: Path = typer.Argument(
        default=Path("."),
        help=(
            "Processed MSs folder (default: current directory). In an ALMA delivery tree the "
            "--pattern is matched in the members' calibrated/ folders."
        ),
    ),
    output_metadata_file: Path = typer.Argument(
        default=Path("imaging_parameters.csv"),
        help="Parameters CSV file (default: imaging_parameters.csv)",
    ),
    pattern: str = typer.Option(
        "*.cal",
        "--pattern",
        help="Glob for the MeasurementSets inside the folder.",
    ),
    science_only: bool = typer.Option(
        True,
        "--science-only/--all-spws",
        help=(
            "One row per spectral window and per field observed with the selected intent "
            "(OBSERVE_TARGET by default). --all-spws gives a row per field, calibrators "
            "included. Only (window, field) pairs with visibilities are listed."
        ),
    ),
    intent: list[str] | None = typer.Option(
        None,
        "--intent",
        help=(
            "Scan intent selecting the fields, e.g. CALIBRATE_PHASE#ON_SOURCE, or "
            "CALIBRATE_PHASE for any sub-intent. Repeat for several. Default: "
            "OBSERVE_TARGET. Not with --all-spws."
        ),
    ),
    require_done_marker: bool = typer.Option(
        True,
        "--require-done-marker/--no-require-done-marker",
        help=(
            "Skip an MS whose <ms>.done calibration marker is missing. Only applies when "
            "the folder holds at least one such marker, so plain folders still work."
        ),
    ),
    fail_fast: bool = typer.Option(
        False,
        "--fail-fast",
        help="Abort on the first MS that cannot be read (default: record it and continue).",
    ),
):
    """Derive per-spectral-window imaging geometry for every MS in a folder.

    An MS that cannot be read (a truncated table, say) is reported and listed
    in ``<output>.failed.tsv`` instead of aborting the whole scan; the command
    then exits with status 1 once every MS has been attempted.
    """
    if intent and not science_only:
        raise typer.BadParameter("--intent selects fields; it cannot be combined with --all-spws")
    mss = _find_mss(archive_folder, pattern)
    if len(mss) == 0:
        typer.echo(f"Cannot find any MS in {archive_folder}")
        raise typer.Exit(code=1)

    if require_done_marker:
        with_marker = [ms for ms in mss if ms.with_name(ms.name + ".done").is_file()]
        if with_marker and len(with_marker) < len(mss):
            typer.echo(
                f"Skipping {len(mss) - len(with_marker)} MS(s) without a .done calibration marker."
            )
            mss = with_marker

    frames: list[pd.DataFrame] = []
    failures: list[tuple[Path, str]] = []
    for ms in tqdm(mss):
        try:
            frames.append(compute_imaging_parameters(ms, science_only=science_only, intents=intent))
        except Exception as exc:
            if fail_fast:
                raise
            failures.append((ms, f"{type(exc).__name__}: {exc}"))
            typer.echo(f"FAILED {ms.name}: {type(exc).__name__}: {exc}", err=True)

    if frames:
        main_output = pd.concat(frames, axis=0, ignore_index=True)
        main_output.to_csv(output_metadata_file, index=False)
        typer.echo(
            f"Wrote {len(main_output)} (spectral window, field) row(s) for {len(frames)} MS(s) "
            f"to {output_metadata_file}"
        )
    if failures:
        failed_path = output_metadata_file.with_name(output_metadata_file.name + ".failed.tsv")
        failed_path.write_text(
            "".join(f"{ms}\t{error}\n" for ms, error in failures), encoding="utf-8"
        )
        fail(f"{len(failures)} MS(s) could not be read; listed in {failed_path}")


def _header_index(
    mss: Sequence[Path], ous_index: Path | None, delivery_root: Path | None
) -> tuple[dict[str, dict[str, str]], Path]:
    """The delivery tree's ``ous_index.csv`` and its root, from the options or above the MSs."""
    from almasim.services.archive.delivery import INDEX_FILENAME, read_ous_index
    from almasim.services.imaging.provenance import find_ous_index

    index_path = ous_index
    if index_path is None and delivery_root is not None:
        candidate = delivery_root / INDEX_FILENAME
        if candidate.is_file():
            index_path = candidate
    if index_path is None and mss:
        index_path = find_ous_index(mss[0])
    if index_path is None:
        raise typer.BadParameter(
            "No ous_index.csv found: pass --ous-index, or --delivery-root with one at its root."
        )
    root = delivery_root if delivery_root is not None else Path(index_path).parent
    return read_ous_index(index_path), root


def _run_fetch_headers(
    mss: Sequence[Path],
    output: Path | None,
    index: dict[str, dict[str, str]],
    root: Path,
    image_kinds: tuple[str, ...],
    include: tuple[str, ...],
    exclude: tuple[str, ...],
    source: str,
    fail_fast: bool,
    overwrite: bool,
    resume: bool,
    grid: tuple[float, float, float],
) -> None:
    pending = list(mss)
    if resume and not overwrite:
        pending = [ms for ms in mss if not _headers_listed(ms, index, root, output)]
        if len(pending) < len(mss):
            typer.echo(f"Resuming: {len(mss) - len(pending)} MS(s) already have their CSVs")
    if not pending:
        typer.echo(f"Nothing to do: all {len(mss)} MS(s) already have their parameter CSVs")
        return

    rows: list[dict[str, object]] = []
    failures: list[tuple[Path, str]] = []
    for ms in tqdm(pending, desc="Image headers"):
        try:
            collected, failed = collect_headers(
                [ms],
                index=index,
                delivery_root=root,
                output=output,
                kinds=image_kinds,
                include=include,
                exclude=exclude,
                source=source,
                overwrite=overwrite,
                fov_fraction=grid[0],
                beam_sampling=grid[1],
                min_beams_across=grid[2],
            )
        except Exception as exc:
            if fail_fast:
                raise
            failures.append((ms, f"{type(exc).__name__}: {exc}"))
            continue
        rows.extend(collected)
        failures.extend(failed)

    images = {str(row["header_path"]) for row in rows}
    typer.echo(
        f"Wrote the header and parameter CSV of {len(images)} image(s), "
        f"{len(rows)} row(s) of {len({row['filename'] for row in rows})} MS(s)"
    )
    if failures:
        failed_path = (output if output is not None else root) / FAILED_FILENAME
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(
            "".join(f"{ms}\t{error}\n" for ms, error in failures), encoding="utf-8"
        )
        fail(f"{len(failures)} MS row(s) had no readable header; listed in {failed_path}")


def _headers_listed(
    ms: Path, index: dict[str, dict[str, str]], root: Path, output: Path | None
) -> bool:
    """Whether a parameter CSV of the MS's member already has rows of it."""
    member = index.get(eb_uid_from_ms(ms) or "", {})
    try:
        folder = headers_folder(
            str(member.get("member_folder", "")),
            str(member.get("member_ous_uid", "")),
            delivery_root=root,
            output=output,
        )
    except ValueError:
        return False
    listed = listed_mss(folder)
    return str(ms.resolve()) in listed or str(ms) in listed


def _read_parameters(path: Path) -> pd.DataFrame:
    """The imaging parameter rows: a CSV, or the per-image CSVs of
    ``image fetch-headers`` under a delivery tree, a member or a folder."""
    path = Path(path)
    if not path.is_dir():
        return pd.read_csv(str(path))
    try:
        return read_parameters(path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@image_app.command("fetch-headers")
def fetch_headers(
    archive_folder: Path = typer.Argument(
        default=Path("."),
        help="Processed MSs folder (default: current directory)",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=(
            "Folder for the headers and parameter CSVs, one sub-folder per member "
            "(default: each member's own images/headers/ in the delivery tree)."
        ),
    ),
    pattern: str = typer.Option(
        "*.cal",
        "--pattern",
        help="Glob for the MeasurementSets inside the folder.",
    ),
    fov_fraction: float = typer.Option(
        1.5,
        "--fov-fraction",
        min=1e-6,
        help="MS-derived size check: fraction of the FOV to image.",
    ),
    beam_sampling: float = typer.Option(
        8.0,
        "--beam-sampling",
        min=1e-6,
        help="MS-derived size check: pixels per synthesized beam.",
    ),
    min_beams_across: float = typer.Option(
        32.0,
        "--min-beams-across",
        min=0.0,
        help="MS-derived size check: minimum beams across.",
    ),
    delivery_root: Path | None = typer.Option(
        None,
        "--delivery-root",
        help="Root of the ALMA delivery tree holding the member product folders.",
    ),
    ous_index: Path | None = typer.Option(
        None,
        "--ous-index",
        help="The delivery tree's ous_index.csv (default: nearest above the MSs).",
    ),
    source: str = typer.Option(
        "auto",
        "--source",
        help="Where the tclean images are read: local, archive, or auto (local first).",
    ),
    kinds: str = typer.Option(
        "mfs,cube",
        "--kinds",
        help=(
            "Image kinds to read, comma-separated: mfs and cube (a window's own images), "
            "cont (the image of a field's windows together, whose beam "
            "--aggregate-continuum with --header-beam restores with)."
        ),
    ),
    include: list[str] | None = typer.Option(
        None,
        "--include",
        help="Glob picking image files, e.g. '*_sci.*.pbcor.fits'. Repeatable.",
    ),
    exclude: list[str] | None = typer.Option(
        None,
        "--exclude",
        help="Glob dropping image files. Repeatable.",
    ),
    require_done_marker: bool = typer.Option(
        True,
        "--require-done-marker/--no-require-done-marker",
        help="Skip an MS whose <ms>.done calibration marker is missing.",
    ),
    fail_fast: bool = typer.Option(
        False,
        "--fail-fast",
        help="Abort on the first MS that cannot be read (default: record it and continue).",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Skip an MS its member's parameter CSVs already list (default: on).",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite/--no-overwrite",
        help="Read every header again even when it is already saved (default: keep it).",
    ),
) -> None:
    """Save the FITS header of every (MS, window, field)'s tclean image, with
    the image's imaging parameter CSV beside it.

    In a delivery tree each image of a member's ``product/`` folder gets
    ``<member>/images/headers/<image>.hdr`` and ``<image>.csv``; no output
    folder is given. The header is read a block at a time and stops at the END
    card, so a multi-gigabyte cube costs a few tens of kilobytes.
    ``image image-from-ms`` given the tree (or a member) images from the CSVs.
    """
    if source not in {"local", "archive", "auto"}:
        raise typer.BadParameter("--source must be local, archive or auto")
    image_kinds = tuple(part.strip() for part in kinds.split(",") if part.strip())
    if not image_kinds or any(kind not in IMAGE_KINDS for kind in image_kinds):
        raise typer.BadParameter("--kinds must be a comma-separated subset of mfs, cube, cont")

    mss = _find_mss(archive_folder, pattern)
    if len(mss) == 0:
        typer.echo(f"Cannot find any MS in {archive_folder}")
        raise typer.Exit(code=1)
    if require_done_marker:
        with_marker = [ms for ms in mss if ms.with_name(ms.name + ".done").is_file()]
        if with_marker and len(with_marker) < len(mss):
            typer.echo(
                f"Skipping {len(mss) - len(with_marker)} MS(s) without a .done calibration marker."
            )
            mss = with_marker

    try:
        index, root = _header_index(mss, ous_index, delivery_root)
    except Exception as exc:
        raise typer.BadParameter(str(exc)) from exc

    _run_fetch_headers(
        mss,
        None if output is None else Path(output),
        index,
        root,
        image_kinds,
        tuple(include or ()),
        tuple(exclude or ()),
        source,
        fail_fast,
        overwrite,
        resume,
        (fov_fraction, beam_sampling, min_beams_across),
    )


@image_app.command("check-parameters", hidden=True)
@image_app.command("parse-parameters", hidden=True)
@image_app.command("parse-headers")
def parse_headers(
    folder: Path = typer.Argument(
        default=Path("."),
        help=(
            "A delivery tree, one member's folder, or the --output folder of "
            "image fetch-headers (default: current directory)"
        ),
    ),
    fov_fraction: float = typer.Option(
        1.5,
        "--fov-fraction",
        min=1e-6,
        help="MS-derived size check: fraction of the FOV to image.",
    ),
    beam_sampling: float = typer.Option(
        8.0,
        "--beam-sampling",
        min=1e-6,
        help="MS-derived size check: pixels per synthesized beam.",
    ),
    min_beams_across: float = typer.Option(
        32.0,
        "--min-beams-across",
        min=0.0,
        help="MS-derived size check: minimum beams across.",
    ),
) -> None:
    """Read the saved tclean headers again and rewrite each image's parameter CSV.

    ``image fetch-headers`` already writes the CSVs; this renews their image
    columns (size, cell, phase centre, channels) and the check against the
    MS-derived geometry from the ``.hdr`` beside each, without reading an MS
    or the archive. It prints one row per (MS, window, field and image).
    """
    result = rewrite_parameter_csvs(
        Path(folder),
        fov_fraction=fov_fraction,
        beam_sampling=beam_sampling,
        min_beams_across=min_beams_across,
    )
    if result.empty:
        fail(f"No per-image parameter CSV under {folder}. Run `image fetch-headers` first.")
    columns = [
        "filename",
        "spectral_window_id",
        "field_name",
        "image_kind",
        "image_n_pixels",
        "image_cell_arcsec",
        "ms_n_pixels",
        "ms_cell_arcsec",
        "image_n_channels",
        "phasecenter_ra_deg",
        "phasecenter_dec_deg",
        "image_check",
    ]
    columns = [column for column in columns if column in result.columns]
    typer.echo(result[columns].to_string(index=False))
    images = result["header_path"].nunique()
    typer.echo(f"Rewrote the parameter CSV of {images} image(s), {len(result)} row(s)")


def _echo_cube_plan(
    parameters: pd.DataFrame,
    fov_fraction: float,
    beam_sampling: float,
    options: CubeOptions,
    products: Sequence[str],
    min_beams_across: float = 0.0,
) -> None:
    plan = cube_plan(parameters, fov_fraction, beam_sampling, options, min_beams_across)
    if plan.empty:
        return
    averaged = int((plan["cube_channels"] < plan["n_channels"]).sum())
    capped = plan["size_limited"]
    typer.echo(
        f"Cube plan for {len(plan)} task(s): channels per cube "
        f"min {plan['cube_channels'].min()}, median {int(plan['cube_channels'].median())}, "
        f"max {plan['cube_channels'].max()}; {averaged} window(s) averaged below their "
        f"native channels; {int(capped.sum())} given fewer channels by the "
        f"{options.max_cube_gb:g} GB cap."
    )
    typer.echo(
        f"Projected volume: {plan['cube_gb'].sum() / 1e3:.1f} TB per product, "
        f"{len(products) * plan['cube_gb'].sum() / 1e3:.1f} TB for {', '.join(products)}."
    )


def _report_imaging_failures(failures: list[TaskFailure]) -> None:
    report_failures("Image", failures, echo=lambda t: typer.echo(t, err=True))


@image_app.command("alma-selfcal")
def alma_selfcal_replay(
    root: Path = typer.Argument(help="An ALMA delivery tree's root (it holds ous_index.csv)"),
    ous_index: Path | None = typer.Option(
        None, "--ous-index", help="The tree's ous_index.csv (default: <root>/ous_index.csv)."
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help=(
            "Write each replay to <output>/member.<uid>/alma-selfcal/ instead of the "
            "member's own images/alma-selfcal/."
        ),
    ),
    members: list[str] | None = typer.Option(
        None, "--member", help="Only this member OUS (uid://A001/X.../X...); repeatable."
    ),
    casa_data_root: Path | None = typer.Option(
        None,
        "--casa-data-root",
        help="CASA runtime data (default <output or root>/.casa-data, downloaded once).",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replay a member that already has a replay again."
    ),
    keep_work: bool = typer.Option(
        False, "--keep-work", help="Keep the replay's working folder (its MSs and images)."
    ),
    timeout: float = typer.Option(
        86400.0, "--timeout", min=60, help="Seconds a member's replay may take."
    ),
) -> None:
    """Replay the ALMA pipeline's self-calibration of each member.

    A delivery has the execution blocks' calibration tables but not those of
    the imaging pipeline's self-calibration (hif_selfcal). For every complete
    member whose log/*casa_commands.log has a hif_selfcal stage, its calls are
    run again on the member's calibrated MSs, and the gain tables the pipeline
    applied to its targets are kept, with apply.json saying how they were
    applied. image-from-ms --by-member --alma-selfcal applies them.
    """
    from ..services.archive.delivery import member_status, read_ous_index
    from ..services.imaging.selfcal.alma_replay import (
        APPLY_FILE,
        FOLDER,
        casa_commands_log,
    )
    from ..services.runtime.child import call_in_child
    from ..services.runtime.env import casa_environment

    root = Path(root).expanduser().absolute()
    index_path = Path(ous_index).expanduser() if ous_index else root / "ous_index.csv"
    if not index_path.is_file():
        raise typer.BadParameter(f"no ous_index.csv at {index_path}: pass --ous-index")
    tree = index_path.parent.absolute()
    out_root = Path(output).expanduser().absolute() if output else None
    casa_data = str(_prepare_selfcal_casa_data(out_root or root, casa_data_root))
    wanted = set(members or ())
    replayed = failed = skipped = 0
    for member, status in sorted(member_status(read_ous_index(index_path)).items()):
        if wanted and member not in wanted:
            continue
        folder = tree / status.member_folder
        if not status.complete:
            typer.echo(f"{member}: not every execution block has a calibrated MS; skipped")
            skipped += 1
            continue
        if casa_commands_log(folder) is None:
            continue  # the pipeline did not self-calibrate it
        name = "member." + member.replace("uid://", "uid___").replace("/", "_")
        out = (out_root / name if out_root else folder / "images") / FOLDER
        if (out / APPLY_FILE).is_file() and not overwrite:
            typer.echo(f"{member}: already replayed ({out}); --overwrite replays it again")
            skipped += 1
            continue
        out.mkdir(parents=True, exist_ok=True)
        calibrated = {eb: ms for eb, ms in zip(status.needed, status.calibrated_ms, strict=True)}
        log_file = out / "alma-selfcal.log"
        typer.echo(f"{member}: replaying hif_selfcal into {out} (log {log_file})")
        try:
            result = call_in_child(
                "almasim.services.imaging.selfcal.alma_replay:replay_member",
                {
                    "member_folder": str(folder),
                    "calibrated": calibrated,
                    "out_dir": str(out),
                    "casa_data": casa_data,
                    "log_file": str(log_file),
                    "keep_work": keep_work,
                },
                what=f"the self-calibration replay of {member}",
                env=casa_environment(),
                timeout=timeout,
                log_path=log_file,
            )
        except Exception as exc:  # noqa: BLE001 - one member must not stop the others
            failed += 1
            typer.echo(f"{member}: FAILED: {exc}", err=True)
            continue
        recipe = cast(dict[str, list[dict[str, Any]]], result["execution_blocks"])
        tables = sorted({t for entries in recipe.values() for e in entries for t in e["gaintable"]})
        typer.echo(
            f"{member}: {len(recipe)} of {len(calibrated)} execution blocks self-calibrated, "
            f"{len(tables)} table(s)"
        )
        replayed += 1
    typer.echo(f"Replayed {replayed} member(s); {skipped} skipped, {failed} failed.")
    if failed:
        raise typer.Exit(code=1)


def _prepare_selfcal_casa_data(output_directory: Path, casa_data_root: Path | None) -> Path:
    """CASA runtime data for the workers' CASA steps, populated here once if missing.

    Self-calibration's gaincal and a member's LSRK regridding need it. The
    calibration stage's preflight: the tasks would otherwise each try to
    download it, or fail to import casatools without it.
    """
    from ..services.casa.environment import configure_casa_environment
    from ..services.casa.runtime_data import ensure_casa_runtime_data

    output_directory = Path(output_directory).expanduser().absolute()
    casa_data = (
        Path(casa_data_root).expanduser().absolute()
        if casa_data_root is not None
        else output_directory / ".casa-data"
    )
    workspace = output_directory / ".casa-work"
    configure_casa_environment(workspace, casa_data, workspace_root=workspace)
    typer.echo(f"CASA runtime data: {casa_data}")
    ensure_casa_runtime_data(casa_data, logger_fn=typer.echo)
    return casa_data


@dataclass(frozen=True)
class ImageFromMsOptions:
    """Every option of ``image image-from-ms`` (MADIV-28 T3.8)."""

    imaging_parameters: Path
    output_directory: Path
    fov_fraction: float
    beam_sampling: float
    min_beams_across: float
    multiscale: bool
    num_cores: int
    max_cores_per_node: MaxCoresPerNode
    wsclean_bin: str
    auto_threshold: float
    auto_mask: float
    task_memory_gb: float
    single_window: bool
    task_retries: int
    max_weight: float
    scratch_dir: Path | None
    continuum_restart: bool
    update_model: bool
    postprocess_backend: PostprocessBackend
    slurm_queue: SlurmQueue
    slurm_project: SlurmProject
    slurm_walltime: SlurmWalltime
    slurm_memory: SlurmMemory
    slurm_n_jobs: int
    scheduler_host: SchedulerHost
    scheduler_interface: SchedulerInterface
    task_timeout: TaskTimeout
    skip_existing: bool
    overwrite_outputs: bool
    continue_on_error: bool
    continuum: bool
    cube: bool
    contsub: bool
    selfcal: str
    selfcal_min_snr: float
    noise_products: bool
    pbcor: bool
    casa_data_root: Path | None
    uv_contsub: bool | None
    contsub_order: int
    pipeline_line_free: bool
    line_channels: str | None
    spectral_sampling: float
    velocity_resolution: float
    max_cube_gb: float
    cube_products: str
    cube_remove: str
    cube_compress: str
    join_channels: bool
    cube_line_mask: bool
    cube_reorder: bool
    plan_only: bool
    ous_index: Path | None
    by_member: bool
    aggregate_continuum: bool = False
    aggregate_line_free: bool = True
    aggregate_only: bool = False
    header_beam: bool = False
    header_channels: bool = False
    alma_selfcal: bool | None = None


@image_app.command("round-trip")
def round_trip(
    real: Path = typer.Argument(
        help=(
            "A member's imaged windows: the folder holding its SPW-<n>_<field> task "
            "folders (image-from-ms --by-member --cube --uv-contsub), or the folder above it"
        )
    ),
    output: Path = typer.Argument(
        help="Where each window's sky model, simulated MS and image go: <output>/SPW-<n>_<field>/"
    ),
    headers: Path = typer.Option(
        ..., "--headers", help="The member's per-image parameter CSVs (image fetch-headers)."
    ),
    member: str = typer.Option(..., "--member", help="The member OUS (uid://A001/X.../X...)."),
    metadata: Path = typer.Option(
        ..., "--metadata", help="The metadata CSV whose row of the member sets the observation."
    ),
    noise_model: str = typer.Option(
        "alma", "--noise-model", help="The noise model of the simulation (as simulation's)."
    ),
    noise_without: str | None = typer.Option(
        None,
        "--noise-without",
        help=(
            "Noise components or groups left out, comma separated (as simulation's). A "
            "clean model of real data holds the real calibration errors: 'calibration' "
            "leaves the model's own out."
        ),
    ),
    seed: int = typer.Option(
        0,
        "--seed",
        help=(
            "The run's random seed. Each window's simulation takes its own from it and "
            "from the window's name, so the windows' noise is independent."
        ),
    ),
    parallel: int = typer.Option(4, "--parallel", help="Windows run at a time."),
    cores: int = typer.Option(16, "--cores", help="Cores of each window's simulation and imaging."),
    task_memory_gb: float = typer.Option(
        48.0, "--task-memory-gb", help="Memory of each window's imaging (as image-from-ms's)."
    ),
    task_timeout: float = typer.Option(
        86400.0,
        "--task-timeout",
        min=1.0,
        help=(
            "Seconds a window's WSClean may run before it is stopped and the window "
            "fails (as image-from-ms's). A cube of a few thousand channels on 16 cores "
            "can take more than a day."
        ),
    ),
    simulation_timeout: float = typer.Option(
        21600.0,
        "--simulation-timeout",
        min=1.0,
        help=(
            "Seconds a window's simulation may run before it is stopped and started "
            "once more; a second overrun fails the window."
        ),
    ),
    sky_residual: bool = typer.Option(
        True,
        "--sky-residual/--no-sky-residual",
        help=(
            "The sky model also holds what the real cube's clean left of the line: its "
            "residual inside the line mask, over the restoring beam's area, in the channels "
            "where that residual stands out. The sky then holds the line flux the restored "
            "cube shows, not only what the clean reached."
        ),
    ),
    casa_data_root: Path | None = typer.Option(
        None, "--casa-data-root", help="CASA runtime data (as simulation's)."
    ),
    wsclean_bin: Path | None = typer.Option(
        None, "--wsclean-bin", help="The WSClean binary (as image-from-ms's)."
    ),
    name_products: bool = typer.Option(
        True,
        "--name-products/--keep-wsclean-names",
        help=(
            "Name the real and simulated products after the delivered images "
            "(<stem>.cube.I.contsub.fits; a simulated one's carries .sim) and flatten "
            "their folders (REAL/member.<uid>/ moves up into REAL); names.json in each "
            "folder maps the names back."
        ),
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List the windows and the product names; run and rename nothing."
    ),
) -> None:
    """Simulate each imaged window's clean model and image the result as the real data.

    For every window of a member imaged with --cube --uv-contsub: its sky model
    (the cube's clean model plus the continuum image's, in Jy/pixel, as the
    antennas saw it), the simulated MS of that model (simulation
    --visibilities-only --apparent-input) and the image of that MS on the
    delivered image's grid, clean limits and beam, its continuum fitted
    without the line channels of the real window's fit, or left in where the
    real cube keeps it. A window whose folder exists in OUTPUT is left as it
    is, unless it holds the simulated MS and no image: that one is imaged. A
    window's log is OUTPUT/SPW-<n>_<field>.log. Exits 1 when a window fails.
    """
    from ..services.imaging import round_trip as trip
    from ..services.imaging.image_headers import read_parameters

    try:
        parameters = read_parameters(headers)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    windows = trip.member_windows(real, parameters)
    if not windows:
        raise typer.BadParameter(f"{real}: no SPW-<n>_<field> folder of a delivered image")
    typer.echo(f"{len(windows)} window(s), {parallel} at a time on {cores} cores each")
    if dry_run:
        for window in windows:
            state = "imaged" if trip.is_imaged(window.task) else "not imaged"
            typer.echo(f"  {window.name}: {window.stem} ({state})")
        results = []
    else:
        options = trip.RoundTripOptions(
            metadata=metadata,
            member=member,
            noise_model=noise_model,
            noise_without=noise_without,
            seed=seed,
            cores=cores,
            parallel=parallel,
            task_memory_gb=task_memory_gb,
            task_timeout=task_timeout,
            simulation_timeout=simulation_timeout,
            sky_residual=sky_residual,
            casa_data_root=casa_data_root,
            wsclean_bin=wsclean_bin,
        )
        results = trip.run_member(real, output, parameters, options, report=typer.echo)
    if name_products:
        for folder, old, new in trip.name_products(real, output, parameters, dry_run=dry_run):
            typer.echo(f"  {folder.name}/{old} -> {new}")
    failed = [r for r in results if r.state == "failed"]
    done = sum(r.state == "done" for r in results)
    skipped = len(results) - done - len(failed)
    typer.echo(f"Round trip: {done} done, {skipped} skipped, {len(failed)} failed.")
    if failed:
        raise typer.Exit(1)


@image_app.command("image-from-ms")
def image_from_ms(
    imaging_parameters: Path = typer.Argument(
        help=(
            "Imaging parameter file, or a delivery tree or member folder holding the "
            "per-image CSVs of image fetch-headers"
        )
    ),
    output_directory: Path = typer.Argument(help="Output directory path"),
    fov_fraction: float = typer.Option(
        help="Fraction of the FOV to image",
        default=1.5,
        min=1e-6,
        rich_help_panel="Imaging",
    ),
    beam_sampling: float = typer.Option(
        help="Number of pixels to use to sample the synthetized beam. Could be fractional.",
        default=8,
        min=1e-6,
        rich_help_panel="Imaging",
    ),
    # Compact-configuration images were ~12 beams wide: the source's sidelobes
    # filled them, inflated the noise WSClean cleaned to and left more source
    # in the residual. At 32 beams the line-free residual share of four
    # cycle11 cubes fell from 7-25 % to 6-21 % and their S/N rose 1.4-4x, for
    # ~13 % more run time; multi-scale changed nothing on these compact
    # sources and diverged on a 6.6 Jy one in a 94 px image (2026-10-17).
    min_beams_across: float = typer.Option(
        32.0,
        "--min-beams-across",
        min=0.0,
        help=(
            "Make every image at least this many synthesized beams wide, whatever "
            "--fov-fraction gives (default 32; 0: no minimum)."
        ),
        rich_help_panel="Imaging",
    ),
    multiscale: bool = typer.Option(
        False,
        "--multiscale/--no-multiscale",
        help=(
            "Clean with WSClean's multi-scale algorithm (-multiscale) for extended emission. "
            "Off by default: it can diverge on bright sources in small images."
        ),
        rich_help_panel="Imaging",
    ),
    num_cores: int = typer.Option(
        help="Number of cores per imaging task", default=10, min=1, rich_help_panel="Cluster"
    ),
    max_cores_per_node: MaxCoresPerNode = 95,
    wsclean_bin: str = typer.Option(
        "wsclean",
        "--wsclean-bin",
        help="Path or executable name of the WSClean binary the workers run.",
        rich_help_panel="Advanced",
    ),
    auto_threshold: float = typer.Option(
        1.0,
        "--auto-threshold",
        min=0.0,
        help=(
            "Stop cleaning when the residual peak drops below this many sigma of the "
            "residual noise (WSClean -auto-threshold; default 1, inside the --auto-mask "
            "mask). 0 disables it and cleaning runs to -niter."
        ),
        rich_help_panel="Imaging",
    ),
    auto_mask: float = typer.Option(
        3.0,
        "--auto-mask",
        min=0.0,
        help=(
            "WSClean -auto-mask level in sigma (default 3): clean to this level everywhere, "
            "then only inside the mask it found down to --auto-threshold. Must be above "
            "--auto-threshold; 0 disables masking."
        ),
        rich_help_panel="Imaging",
    ),
    task_memory_gb: float = typer.Option(
        0.0,
        "--task-memory-gb",
        min=0.0,
        help=(
            "Absolute memory limit per WSClean task in GB (WSClean -abs-mem). Use the "
            "worker's Slurm allocation divided by the tasks per node. 0 (default) falls back "
            "to -mem <num-cores/max-cores-per-node> percent of the node."
        ),
        rich_help_panel="Cluster",
    ),
    single_window: bool = typer.Option(
        True,
        "--single-window-ms/--no-single-window-ms",
        help=(
            "Extract each task's spectral window (and target fields) into a per-task MS on "
            "the worker and image it with -no-reorder (default). WSClean 3.7's reordering "
            "reads out of bounds on multi-window ALMA sets and crashes about half the tasks; "
            "--no-single-window-ms images the original MS with -spws/-field instead."
        ),
        rich_help_panel="Advanced",
    ),
    task_retries: int = typer.Option(
        3,
        "--task-retries",
        min=0,
        help=(
            "Retry a task whose WSClean died by a signal (segfault) this many times before "
            "marking it failed. WSClean 3.7's multi-threaded reordering crashes "
            "non-deterministically on some inputs; a crash costs seconds."
        ),
        rich_help_panel="Advanced",
    ),
    max_weight: float = typer.Option(
        DEFAULT_MAX_WEIGHT,
        "--max-weight",
        min=0.0,
        help=(
            "Leave visibility rows whose WEIGHT exceeds this out of the single-window MS "
            "(0 keeps every row). Calibrated ALMA rows the pipeline had flagged but that "
            "were never re-flagged carry WEIGHT ~1e5-1e8 with garbage amplitudes and would "
            "dominate the image; physical weights stay below ~1e3."
        ),
        rich_help_panel="Advanced",
    ),
    scratch_dir: Path | None = typer.Option(
        None,
        "--scratch-dir",
        help=(
            "Directory for WSClean's reordered visibilities (one sub-directory per task, "
            "removed afterwards). Default: the task's output directory."
        ),
        rich_help_panel="Advanced",
    ),
    continuum_restart: bool = typer.Option(
        True,
        "--continuum-restart/--no-continuum-restart",
        help=(
            "Clean the continuum in two passes, the second (-continue) from the true residual "
            "with a mask rebuilt at the true noise: the first pass's auto-mask, built while "
            "a bright source's sidelobes inflate the noise, misses its fainter parts "
            "(default; only with --single-window-ms, whose per-task copy gets MODEL_DATA)."
        ),
        rich_help_panel="Imaging",
    ),
    update_model: bool = typer.Option(
        False,
        "--update-model/--no-update-model",
        help=(
            "Write the CLEAN model back into the MS MODEL_DATA column (WSClean "
            "-update-model-required). Off by default: concurrent spectral-window tasks "
            "would write the same MS and every calibrated MS would grow."
        ),
        rich_help_panel="Advanced",
    ),
    postprocess_backend: PostprocessBackend = Backend.slurm,
    slurm_queue: SlurmQueue = "normal",
    slurm_project: SlurmProject = None,
    slurm_walltime: SlurmWalltime = "02:00:00",
    slurm_memory: SlurmMemory = "16GB",
    slurm_n_jobs: int = typer.Option(
        1,
        "--slurm-workers",
        "--slurm-n-jobs",
        min=1,
        help="Number of Slurm workers (jobs).",
        rich_help_panel="Cluster",
    ),
    scheduler_host: SchedulerHost = None,
    scheduler_interface: SchedulerInterface = None,
    task_timeout: TaskTimeout = 3600,
    skip_existing: bool = typer.Option(
        False,
        "--skip-existing",
        help=(
            "Also trust an existing wsclean-image.fits that has no .done marker (an output "
            "from before markers existed) and write its marker. Tasks with a marker are "
            "always skipped."
        ),
        rich_help_panel="Outputs",
    ),
    overwrite_outputs: bool = typer.Option(
        True,
        "--overwrite-outputs/--skip-done",
        help=(
            "Redo every task, including the ones with a .done marker (default). "
            "--skip-done skips them and retries the rest, to resume an interrupted run."
        ),
        rich_help_panel="Outputs",
    ),
    continue_on_error: bool = typer.Option(
        True,
        "--continue-on-error/--fail-fast",
        help=(
            "Keep imaging the rest of the batch when a task fails (default); the failed "
            "tasks are listed at the end and the command exits 1. --fail-fast stops at the "
            "first failure."
        ),
        rich_help_panel="Outputs",
    ),
    continuum: bool = typer.Option(
        True,
        "--continuum/--no-continuum",
        help=(
            "Make the continuum image of every window (wsclean-image.fits; default). "
            "--no-continuum with --cube adds cubes next to existing continuum images."
        ),
        rich_help_panel="Imaging",
    ),
    cube: bool = typer.Option(
        False,
        "--cube/--no-cube",
        help=(
            "Also image every window as a spectral cube (WSClean -channels-out, the channel "
            "count chosen per window by --spectral-sampling, --velocity-resolution and "
            "--max-cube-gb), stacked into wsclean-cube-<product>.fits."
        ),
        rich_help_panel="Spectral cube",
    ),
    contsub: bool = typer.Option(
        False,
        "--contsub/--no-contsub",
        help=(
            "Also write the image cube continuum-subtracted (wsclean-cube-image.contsub.fits): "
            "a polynomial fitted along frequency per pixel, line channels found by 3-sigma "
            "clipping. Off by default. Needs --cube."
        ),
        rich_help_panel="Continuum subtraction",
    ),
    selfcal: str = typer.Option(
        "",
        "--selfcal",
        help=(
            "Self-calibrate each window with CASA gaincal before imaging, one round per "
            "comma-separated solution interval: inf (per scan), int (per integration) or "
            "<seconds>s for phase; ap:<interval> for amplitude and phase on top of the "
            "phase solution, e.g. 'inf,30s,ap:inf'. A round is kept only if the continuum "
            "S/N rises. Empty (default): off. Needs --continuum and --single-window-ms."
        ),
        rich_help_panel="Self-calibration",
    ),
    selfcal_min_snr: float = typer.Option(
        20.0,
        "--selfcal-min-snr",
        min=0.0,
        help="Skip self-calibration when the initial continuum S/N is below this.",
        rich_help_panel="Self-calibration",
    ),
    noise_products: bool = typer.Option(
        True,
        "--noise-products/--no-noise-products",
        help=(
            "Where self-calibration was applied, also image what it removed and keep it: "
            "wsclean[-cube]-selfcal-correction.fits, wsclean[-cube]-residual-total.fits "
            "(residual + correction: all the data the model does not explain) and the gain "
            "tables in selfcal_gains/ (default)."
        ),
        rich_help_panel="Quality products",
    ),
    pbcor: bool = typer.Option(
        False,
        "--pbcor/--no-pbcor",
        help=(
            "Also primary-beam correct the continuum image and the image cube: "
            "wsclean[-cube]-pb.fits (the beam, CASA's ALMA Airy model, per channel) and "
            "wsclean[-cube]-image.pbcor.fits (blanked below 0.2). Off by default; "
            "'image pb-correct' adds them to an existing run."
        ),
        rich_help_panel="Quality products",
    ),
    casa_data_root: Path | None = typer.Option(
        None,
        "--casa-data-root",
        help=(
            "CASA runtime data for --selfcal and --by-member (default <output>/.casa-data, "
            "downloaded once by the driver when missing, as the calibration stage does)."
        ),
        rich_help_panel="Self-calibration",
    ),
    uv_contsub: bool | None = typer.Option(
        None,
        "--uv-contsub/--no-uv-contsub",
        help=(
            "Subtract the continuum from the visibilities before imaging (CASA uvcontsub): "
            "line channels are found on the source spectrum, the continuum is fitted per "
            "visibility over the others. The continuum image is made from the fitted "
            "continuum and every cube product holds only the lines. Needs --cube and "
            "--single-window-ms; replaces --contsub. On by default whenever --cube and "
            "--single-window-ms are given without --contsub."
        ),
        rich_help_panel="Continuum subtraction",
    ),
    contsub_order: int = typer.Option(
        1,
        "--contsub-order",
        min=0,
        max=1,
        help=(
            "Continuum polynomial order for --contsub and --uv-contsub: 0 (constant) or 1 "
            "(linear, default)."
        ),
        rich_help_panel="Continuum subtraction",
    ),
    pipeline_line_free: bool = typer.Option(
        False,
        "--pipeline-line-free/--no-pipeline-line-free",
        help=(
            "Take as the line-free channels of --uv-contsub and --selfcal the channels the "
            "ALMA pipeline's cont.dat calls continuum (read from the member's "
            "calibration/*auxproducts.tgz, found through the ous_index.csv), the channels "
            "the archive's own continuum uses; ALMASim's own search decides only where "
            "cont.dat cannot be used. Off by default."
        ),
        rich_help_panel="Continuum subtraction",
    ),
    line_channels: str | None = typer.Option(
        None,
        "--line-channels",
        help=(
            "The line channels of --uv-contsub's continuum fit, as ranges of the window's "
            "channels (0~34;129~203, or none): every other usable channel is line-free and "
            "no line is searched for. It applies to every task of the run. A task log's "
            "'lines in channels' gives the ranges another image of the window used."
        ),
        rich_help_panel="Continuum subtraction",
    ),
    spectral_sampling: float = typer.Option(
        2.0,
        "--spectral-sampling",
        min=1e-6,
        help=(
            "Cube channels per spectral resolution element (the spectral counterpart of "
            "--beam-sampling). 2 keeps the native channels of ALMA's Hanning-smoothed "
            "windows; 1 halves them."
        ),
        rich_help_panel="Spectral cube",
    ),
    velocity_resolution: float = typer.Option(
        0.0,
        "--velocity-resolution",
        min=0.0,
        help="Narrowest cube channel in km/s at the window's reference frequency (0: no limit).",
        rich_help_panel="Spectral cube",
    ),
    max_cube_gb: float = typer.Option(
        4.0,
        "--max-cube-gb",
        min=1e-3,
        help=(
            "Largest cube per product in GB (32-bit pixels): windows imaged on large grids "
            "get fewer, wider channels. Channel counts are divisors of the native count, so "
            "every cube channel averages the same number of native channels."
        ),
        rich_help_panel="Spectral cube",
    ),
    cube_products: str = typer.Option(
        ",".join(CUBE_PRODUCTS),
        "--cube-products",
        help=(
            "Comma-separated cube products to keep: image, residual, psf, model, dirty "
            "(default: all five). The others are removed (dirty is not even made)."
        ),
        rich_help_panel="Spectral cube",
    ),
    cube_remove: str = typer.Option(
        "",
        "--cube-remove",
        help=(
            "Comma-separated cubes to delete once each task has finished with them: image, "
            "pbcor, model, residual, contsub, psf, pb, dirty (pbcor and pb are those of "
            "--pbcor, contsub that of --contsub). The image cube can go once the line mask "
            "and the primary-beam correction have read it; at least one cube must remain."
        ),
        rich_help_panel="Spectral cube",
    ),
    cube_compress: str = typer.Option(
        "",
        "--cube-compress",
        help=(
            "Comma-separated cubes to gzip once each task has finished with them (the same "
            "names): <cube>.fits becomes <cube>.fits.gz. A clean model, mostly zeros, "
            "shrinks some two hundred times; an image cube by less than half."
        ),
        rich_help_panel="Spectral cube",
    ),
    # On uid___A002_X10ded83_X6af4 SPW 16 joining cut the stacked line-free
    # residual from 12 % to 8 % of the image but raised the line channels'
    # from 11 % to 30 % (2026-10-17), so it stays opt-in.
    join_channels: bool = typer.Option(
        False,
        "--join-channels/--no-join-channels",
        help=(
            "Clean the cube on the sum of its channels (WSClean -join-channels): "
            "continuum too faint to clean channel by channel is cleaned too, but narrow "
            "lines are cleaned worse. Off by default. Needs --cube."
        ),
        rich_help_panel="Spectral cube",
    ),
    cube_line_mask: bool = typer.Option(
        True,
        "--cube-line-mask/--no-cube-line-mask",
        help=(
            "Clean the cube a second time (-continue) inside the line mask of the first pass: "
            "where the channels' sum is above 3 sigma, in the islands that are above 5 sigma "
            "in the sum or in 3 channels or more. A line's faint parts, below each channel's "
            "own auto-mask but clear in the sum, are cleaned too (default; with --cube and "
            "--single-window-ms; ~2x the cube time)."
        ),
        rich_help_panel="Spectral cube",
    ),
    cube_reorder: bool = typer.Option(
        True,
        "--cube-reorder/--cube-no-reorder",
        help=(
            "Let WSClean reorder the single-window MS per channel for the cube (default). "
            "Without it WSClean re-reads the whole MS for every cube channel: ~25x slower."
        ),
        rich_help_panel="Advanced",
    ),
    plan_only: bool = typer.Option(
        False,
        "--plan-only",
        help="Print the channel plan and the projected cube volume, then exit without imaging.",
        rich_help_panel="Spectral cube",
    ),
    ous_index: Path | None = typer.Option(
        None,
        "--ous-index",
        help=(
            "The delivery tree's ous_index.csv, for the project, science goal, group and "
            "member OUS in every FITS header (default: the ous_index.csv nearest above each MS)."
        ),
        rich_help_panel="Imaging",
    ),
    by_member: bool = typer.Option(
        False,
        "--by-member/--by-ms",
        help=(
            "Image each member OUS from all its execution blocks: one task per window and "
            "field, the EBs' visibilities regridded onto one LSRK grid (CASA mstransform) "
            "and combined. Only complete members are imaged: every EB ALMA calibrated for "
            "the member has a calibrated MS (the ous_index.csv) and a row in the CSV. "
            "Needs --single-window-ms. Default --by-ms: one task per MS."
        ),
        rich_help_panel="Imaging",
    ),
    aggregate_continuum: bool = typer.Option(
        False,
        "--aggregate-continuum/--no-aggregate-continuum",
        help=(
            "Also image the continuum of all the windows of each field together, in "
            "CONT[_<field>] beside the windows' SPW-<n>[_<field>]: one multi-frequency "
            "image, one output channel per window, a spectral slope fitted per component. "
            "Needs the continuum and --single-window-ms. Off by default."
        ),
        rich_help_panel="Imaging",
    ),
    aggregate_line_free: bool = typer.Option(
        True,
        "--aggregate-line-free/--aggregate-all-channels",
        help=(
            "Make the --aggregate-continuum image from each window's continuum fitted over "
            "its line-free channels (order --contsub-order), so the windows' lines stay out "
            "of it; a window with too few line-free channels is left out. "
            "--aggregate-all-channels images every channel, lines included."
        ),
        rich_help_panel="Imaging",
    ),
    aggregate_only: bool = typer.Option(
        False,
        "--aggregate-only/--aggregate-and-windows",
        help=(
            "With --aggregate-continuum, make only the image of the windows together, "
            "not each window's own images. Rows of the CSV that share an aggregate_group "
            "are imaged together whatever MS each is of, in CONT_<group>."
        ),
        rich_help_panel="Imaging",
    ),
    header_beam: bool = typer.Option(
        True,
        "--header-beam/--fitted-beam",
        help=(
            "Restore every image with the beam of its delivered image (BMAJ, BMIN and BPA "
            "of the header image fetch-headers saved; WSClean -beam-shape): a cube with its "
            "cube's, a continuum with its mfs image's, an aggregate continuum with that of "
            "the image of the windows together (default). A row without a beam keeps the "
            "fitted one. --fitted-beam: the Gaussian WSClean fits to its own PSF."
        ),
        rich_help_panel="Imaging",
    ),
    header_channels: bool = typer.Option(
        True,
        "--header-channels/--window-channels",
        help=(
            "With --by-member and --cube, make each cube on the channels of its delivered "
            "cube (first channel, channel width and count of the header image fetch-headers "
            "saved, in LSRK): the execution blocks are regridded onto them, so channel n of "
            "the cube is channel n of the delivered one, whatever --spectral-sampling and "
            "--max-cube-gb say. Channels the execution blocks do not all cover are left out "
            "(the log names those made). On by default; a row without the delivered "
            "cube's LSRK axis takes its window's own channels. --window-channels: the "
            "window's own for every row."
        ),
        rich_help_panel="Imaging",
    ),
    alma_selfcal: bool | None = typer.Option(
        None,
        "--alma-selfcal/--no-alma-selfcal",
        help=(
            "With --by-member, self-calibrate each execution block with the ALMA pipeline's "
            "own self-calibration, replayed by 'almasim image alma-selfcal' (its "
            "alma-selfcal/ folder in the member's images/, or in the output's member "
            "folder), before the blocks are combined. A member without a replay is "
            "combined as it is; the task's log says which blocks were self-calibrated. On "
            "by default with --by-member."
        ),
        rich_help_panel="Self-calibration",
    ),
):
    """Image every (MS, spectral window) row of a parameter CSV with WSClean.

    Each task leaves ``SPW-<n>.done`` or ``SPW-<n>.failed`` (with the error and
    the log path) next to its output directory, and ``SPW-<n>.log`` with the
    full WSClean output. A rerun redoes every task; with --skip-done it skips
    the tasks with a ``.done`` marker and retries the rest, so an interrupted
    batch can be resumed.

    An output directory that is the root of an ALMA delivery tree (it holds
    ``ous_index.csv``) puts each task in its member's folder:
    ``<member>/images/SPW-<n>_<field>`` with --by-member, and
    ``<member>/images/<ms>/SPW-<n>`` for one EB's MS.
    """
    o = _with_defaults(ImageFromMsOptions(**locals()))
    imaging, execution = _image_from_ms_options(o)
    tasks = _image_from_ms_tasks(o, imaging)
    if tasks:
        _run_image_from_ms(o, imaging, execution, tasks)


def _with_defaults(o: ImageFromMsOptions) -> ImageFromMsOptions:
    """``o`` with the options left unset decided: --uv-contsub wherever it can run (a
    cube from single-window copies, no image-plane --contsub), --alma-selfcal with
    --by-member."""
    uv_contsub = o.uv_contsub
    if uv_contsub is None:
        uv_contsub = o.cube and o.single_window and not o.contsub
    alma_selfcal = o.by_member if o.alma_selfcal is None else o.alma_selfcal
    return replace(o, uv_contsub=uv_contsub, alma_selfcal=alma_selfcal)


def _image_from_ms_options(o: ImageFromMsOptions) -> tuple[ImagingOptions, ExecOptions]:
    """What every task makes and where the tasks run, validated."""
    # A 3-sigma stop without a mask left ~3 sigma of source in every channel's
    # residual: stacked over the 3537 line-free channels of uid___A002_X10ded83_X6af4
    # SPW 16 that was 7.9 sigma and 39 % of the image; masking to 3 and cleaning
    # to 1 sigma left 4.1 sigma and 16 % (2026-10-17).
    if 0 < o.auto_mask <= o.auto_threshold:
        raise typer.BadParameter("--auto-mask must be above --auto-threshold (or 0 to disable it)")
    if o.alma_selfcal and not o.by_member:
        raise typer.BadParameter("--alma-selfcal needs --by-member")
    if o.plan_only and not o.cube:
        raise typer.BadParameter(
            "Options that need --cube: --plan-only, --contsub, --uv-contsub, --join-channels"
        )
    imaging = ImagingOptions(
        continuum=o.continuum,
        cube=(
            CubeOptions(
                spectral_sampling=o.spectral_sampling,
                velocity_resolution_km_s=o.velocity_resolution,
                max_cube_gb=o.max_cube_gb,
            )
            if o.cube
            else None
        ),
        cube_products=(
            tuple(p.strip().lower() for p in o.cube_products.split(",") if p.strip())
            if o.cube
            else None
        ),
        cube_remove=tuple(p.strip().lower() for p in o.cube_remove.split(",") if p.strip()),
        cube_compress=tuple(p.strip().lower() for p in o.cube_compress.split(",") if p.strip()),
        single_window=o.single_window,
        max_weight=o.max_weight if o.max_weight > 0 else None,
        contsub=o.contsub,
        uv_contsub=bool(o.uv_contsub),
        contsub_order=o.contsub_order,
        pipeline_line_free=o.pipeline_line_free,
        line_channels=o.line_channels,
        ous_index=str(o.ous_index) if o.ous_index is not None else None,
        join_channels=o.join_channels,
        continuum_restart=o.continuum_restart,
        cube_line_mask=o.cube_line_mask,
        pbcor=o.pbcor,
        aggregate_continuum=o.aggregate_continuum,
        aggregate_line_free=o.aggregate_line_free,
        aggregate_only=o.aggregate_only,
        selfcal=SelfcalOptions(
            solints=tuple(part.strip() for part in o.selfcal.split(",") if part.strip()),
            min_snr=o.selfcal_min_snr,
            noise_products=o.noise_products,
        ),
    )
    execution = ExecOptions(
        backend=o.postprocess_backend.lower(),
        cores_per_task=o.num_cores,
        node_cores=o.max_cores_per_node,
        queue=o.slurm_queue,
        project=o.slurm_project,
        walltime=o.slurm_walltime,
        memory=o.slurm_memory,
        n_jobs=o.slurm_n_jobs,
        scheduler_host=o.scheduler_host,
        scheduler_interface=o.scheduler_interface,
        task_timeout=o.task_timeout,
        task_retries=o.task_retries,
        continue_on_error=o.continue_on_error,
        scratch_root=str(o.scratch_dir) if o.scratch_dir is not None else None,
    )
    try:
        imaging.validate()
        execution.validate()
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return imaging, execution


def _image_from_ms_tasks(o: ImageFromMsOptions, imaging: ImagingOptions) -> list[ImagingTask]:
    """The tasks still to image (none with --plan-only), after the cube plan is shown."""
    parameters = _read_parameters(o.imaging_parameters)
    if o.by_member:
        parameters = _member_rows(o, parameters)
    if imaging.cube is not None:
        parameters = add_spectral_columns(parameters)
        _echo_cube_plan(
            parameters,
            o.fov_fraction,
            o.beam_sampling,
            imaging.cube,
            imaging.cube_products or (),
            o.min_beams_across,
        )
    if o.plan_only:
        return []
    tasks, skipped = build_imaging_tasks(
        parameters,
        o.output_directory,
        fov_fraction=o.fov_fraction,
        beam_sampling=o.beam_sampling,
        num_cores=o.num_cores,
        max_cores_per_node=o.max_cores_per_node,
        wsclean_bin=o.wsclean_bin,
        overwrite_outputs=o.overwrite_outputs,
        trust_existing_images=o.skip_existing,
        auto_threshold=o.auto_threshold if o.auto_threshold > 0 else None,
        auto_mask=o.auto_mask if o.auto_mask > 0 else None,
        update_model=o.update_model,
        task_memory_gb=o.task_memory_gb if o.task_memory_gb > 0 else None,
        scratch_dir=str(o.scratch_dir) if o.scratch_dir is not None else None,
        single_window=imaging.single_window,
        continuum=imaging.continuum,
        cube=imaging.cube,
        cube_products=imaging.cube_products,
        cube_marker=imaging.cube_marker_file(),
        cube_reorder=o.cube_reorder,
        min_beams_across=o.min_beams_across,
        multiscale=o.multiscale,
        join_channels=o.join_channels,
        ous_index_csv=o.ous_index,
        aggregate_continuum=imaging.aggregate_continuum,
        aggregate_only=imaging.aggregate_only,
        header_beam=o.header_beam,
        header_channels=o.header_channels,
        alma_selfcal=bool(o.alma_selfcal),
    )
    if o.alma_selfcal:
        without = sorted(
            {
                (t.provenance.member_ous_uid if t.provenance else "") or t.label
                for t in tasks
                if t.member_windows and t.selfcal is None
            }
        )
        for member in without:
            typer.echo(f"No replay of ALMA's self-calibration for {member}: imaged without it")
    if skipped:
        typer.echo(f"Skipped {skipped} already-imaged SPW(s).")
    if not tasks:
        typer.echo("All requested tasks are already imaged; nothing to do.")
        return []
    return tasks


def _find_mss(folder: Path, pattern: str) -> list[Path]:
    """The MSs in ``folder`` matching ``pattern`` (in a tree: its members' calibrated/)."""
    from ..services.archive.delivery import CALIBRATED_FOLDER, is_delivery_root

    if is_delivery_root(folder):
        pattern = f"*/science_goal.*/group.*/member.*/{CALIBRATED_FOLDER}/{pattern}"
    return sorted(folder.glob(pattern))


def _member_rows(o: ImageFromMsOptions, parameters: pd.DataFrame) -> pd.DataFrame:
    """The CSV's rows merged per member, window and field (``member_parameters``)."""
    from ..services.archive.delivery import read_ous_index
    from ..services.imaging.member_plan import member_parameters
    from ..services.imaging.provenance import find_ous_index

    if not o.single_window:
        raise typer.BadParameter("--by-member needs --single-window-ms")
    index_path = o.ous_index
    if index_path is None and len(parameters):
        index_path = find_ous_index(Path(str(parameters["filename"].iloc[0])).expanduser())
    if index_path is None:
        raise typer.BadParameter(
            "--by-member needs the delivery tree's ous_index.csv: pass --ous-index "
            "(none was found above the MSs)"
        )
    rows, skipped = member_parameters(parameters, read_ous_index(index_path))
    for member, reason in skipped:
        typer.echo(f"Not imaging member {member}: {reason}")
    members = rows["member_ous_uid"].nunique() if len(rows) else 0
    typer.echo(f"{members} complete member(s), {len(rows)} (window, field) task(s)")
    return rows


def _run_image_from_ms(
    o: ImageFromMsOptions,
    imaging: ImagingOptions,
    execution: ExecOptions,
    tasks: list[ImagingTask],
) -> None:
    """Run the tasks and report them; exit 1 when any failed."""
    casa_data: str | None = None
    if imaging.selfcal.solints or o.by_member:
        casa_data = str(_prepare_selfcal_casa_data(o.output_directory, o.casa_data_root))
    typer.echo(
        f"Imaging {len(tasks)} (MS, SPW, field) task(s); "
        "per-task logs: SPW-<n>[_FIELD-<id>].log next to each task's folder"
    )

    failures: list[TaskFailure] = []
    try:
        run_imaging_tasks(
            tasks,
            imaging,
            execution,
            casa_data=casa_data,
            failures=failures,
            echo=typer.echo,
        )
    except ImagingRunAborted as exc:
        raise typer.Exit(code=1) from exc
    except WorkersUnavailableError as exc:
        fail(str(exc))
    typer.echo(f"Imaged {len(tasks) - len(failures)}/{len(tasks)} task(s), {len(failures)} failed.")
    if failures:
        _report_imaging_failures(failures)
        raise typer.Exit(code=1)


@image_app.command("clean-quality")
def clean_quality(
    output_root: Path = typer.Argument(
        help="An image-from-ms output directory (or one task directory) to assess."
    ),
    moments: bool = typer.Option(
        True,
        "--moments/--no-moments",
        help="Write the cube moment maps (quality/cube-*.fits) next to each task's images.",
    ),
    summary: Path | None = typer.Option(
        None,
        "--summary",
        help="Summary CSV path (default <output_root>/clean-quality.csv).",
    ),
):
    """Measure how much source signal the clean left in the residuals, task by task.

    For every task under OUTPUT_ROOT writes quality.json (continuum and cube
    statistics: S/N, the residual's share and profile at the source, the
    noise WSClean measured when it built its mask, line and line-free
    residuals, model fluxes) and, for cubes, moment maps of the line and of
    the residual; prints one row per task and writes them to a CSV. See
    almasim.services.imaging.quality for each statistic.
    """
    from ..services.imaging.quality import (
        SUMMARY_FILENAME,
        assess_task,
        find_task_dirs,
        summary_rows,
        write_summary,
    )

    root = Path(output_root).expanduser().absolute()
    tasks = find_task_dirs(root)
    if not tasks:
        typer.echo(f"No imaged tasks (wsclean-image.fits or wsclean-cube-image.fits) under {root}")
        raise typer.Exit(code=1)
    results = []
    for task in tqdm(tasks, desc="clean quality", unit="task"):
        try:
            results.append(assess_task(task, write_moments=moments))
        except Exception as exc:  # noqa: BLE001 - one broken task must not hide the others
            typer.echo(f"  {task}: {type(exc).__name__}: {exc}", err=True)
    if not results:
        fail(f"None of the {len(tasks)} task(s) under {root} could be assessed")
    rows = summary_rows(results, root)
    summary_path = summary or root / SUMMARY_FILENAME
    write_summary(rows, summary_path)
    frame = pd.DataFrame(rows).set_index("task")
    frame.columns = [column.replace("continuum.", "cont.") for column in frame.columns]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        typer.echo(frame.to_string(float_format=lambda value: f"{value:.3g}"))
    typer.echo(f"Wrote {len(results)} quality.json file(s) and {summary_path}")


@image_app.command("pb-correct")
def pb_correct(
    imaging_parameters: Path = typer.Argument(help="Parameter CSV the outputs were imaged from"),
    output_directory: Path = typer.Argument(help="The image-from-ms output directory"),
    cutoff: float = typer.Option(
        0.2,
        "--cutoff",
        min=1e-3,
        max=0.999,
        help="Blank the corrected images where the beam's response is below this.",
    ),
):
    """Primary-beam correct the images of an existing image-from-ms run.

    For every row of IMAGING_PARAMETERS whose task finished (a .done marker)
    writes wsclean[-cube]-pb.fits and wsclean[-cube]-image.pbcor.fits next to
    its continuum image and image cube, as image-from-ms --pbcor does, without
    imaging again. The dish diameter comes from the row's fov_per_frequency.
    """
    from ..services.imaging.markers import imaging_log_path, imaging_marker_path
    from ..services.imaging.task import pb_correct_task, pb_note

    parameters = _read_parameters(imaging_parameters)
    root = Path(output_directory).expanduser().absolute()
    corrected = failed = skipped = 0
    for _, row in tqdm(list(parameters.iterrows()), desc="pb-correct", unit="task"):
        outdir, _ = task_directory(root, row)
        if not imaging_marker_path(outdir).is_file():
            skipped += 1
            continue
        dish_diameter = row_dish_diameter(row)
        try:
            if dish_diameter is None:
                raise ValueError("the row has no fov_per_frequency/reference_frequency")
            done = pb_correct_task(outdir, dish_diameter, cutoff)
        except Exception as exc:  # noqa: BLE001 - one broken task must not stop the others
            failed += 1
            typer.echo(f"  {outdir}: {type(exc).__name__}: {exc}", err=True)
            continue
        with imaging_log_path(outdir).open("a", encoding="utf-8") as log:
            for name, info in done.items():
                log.write(f"# primary-beam corrected {name} (pb-correct): {pb_note(info)}\n")
        corrected += 1
    typer.echo(
        f"Primary-beam corrected {corrected} task(s); {skipped} not imaged, {failed} failed."
    )
    if failed or not corrected:
        raise typer.Exit(code=1)


def _pack_cubes(
    folder: Path, cubes: str, include: list[str], jobs: int, dry_run: bool, *, restore: bool
) -> None:
    """Compress, or with ``restore`` decompress, the cubes under ``folder``."""
    from concurrent.futures import ThreadPoolExecutor

    from ..services.imaging.products import (
        CUBE_FILES,
        compress_file,
        find_cube_files,
        restore_file,
    )

    names = tuple(p.strip().lower() for p in cubes.split(",") if p.strip()) or tuple(CUBE_FILES)
    unknown = sorted(set(names) - set(CUBE_FILES))
    if unknown:
        raise typer.BadParameter(
            f"unknown cube(s) {', '.join(unknown)}: choose among {', '.join(CUBE_FILES)}",
            param_hint="--cubes",
        )
    files = find_cube_files(
        folder.expanduser().resolve(), names, compressed=restore, include=include
    )
    verb = "restore" if restore else "compress"
    if not files:
        typer.echo(f"No cube to {verb} under {folder}")
        raise typer.Exit(code=1)
    before = sum(path.stat().st_size for path in files)
    if dry_run:
        for path in files:
            typer.echo(f"{path}  {path.stat().st_size / 1e9:.2f} GB")
        typer.echo(f"Would {verb} {len(files)} cube(s), {before / 1e9:.1f} GB")
        return

    def one(path: Path) -> int:
        return (restore_file if restore else compress_file)(path).stat().st_size

    after = failed = 0
    # gzip releases the interpreter lock, so threads compress side by side.
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(one, path): path for path in files}
        for future in tqdm(futures, desc=verb, unit="cube"):
            try:
                after += future.result()
            except OSError as exc:  # one unreadable cube must not stop the others
                failed += 1
                typer.echo(f"  {futures[future]}: {type(exc).__name__}: {exc}", err=True)
    typer.echo(
        f"{'Restored' if restore else 'Compressed'} {len(files) - failed} cube(s): "
        f"{before / 1e9:.1f} GB -> "
        f"{after / 1e9:.1f} GB; {failed} failed."
    )
    if failed:
        raise typer.Exit(code=1)


_CUBES_OPTION = typer.Option(
    "",
    "--cubes",
    help=(
        "Comma-separated cubes to act on: image, pbcor, model, residual, contsub, psf, pb, "
        "dirty (default: all of them)."
    ),
)
_INCLUDE_OPTION = typer.Option(
    [],
    "--include",
    help=(
        "Glob of other file names to act on as well, such as '*.cube.I*.fits' for products "
        "under their delivered names. Repeatable."
    ),
)
_JOBS_OPTION = typer.Option(4, "--jobs", min=1, help="Cubes handled at a time.")
_DRY_RUN_OPTION = typer.Option(
    False, "--dry-run", help="List the cubes and their sizes; change nothing."
)


@image_app.command("compress")
def compress_cubes(
    folder: Path = typer.Argument(
        help="A cube, a task's folder, an image-from-ms output directory or a delivery tree"
    ),
    cubes: str = _CUBES_OPTION,
    include: list[str] = _INCLUDE_OPTION,
    jobs: int = _JOBS_OPTION,
    dry_run: bool = _DRY_RUN_OPTION,
):
    """Compress the cubes of finished tasks: <cube>.fits becomes <cube>.fits.gz.

    gzip, lossless: 'image restore' gives the same file back. A clean model,
    mostly zeros, shrinks some two hundred times and an image cube by less
    than half. Every almasim command reads the compressed cubes; it then
    holds a whole cube in memory. image-from-ms --cube-compress does the same
    as each task finishes.
    """
    _pack_cubes(folder, cubes, include, jobs, dry_run, restore=False)


@image_app.command("restore")
def restore_cubes(
    folder: Path = typer.Argument(
        help="A compressed cube, a task's folder, an image-from-ms output directory or a "
        "delivery tree"
    ),
    cubes: str = _CUBES_OPTION,
    include: list[str] = _INCLUDE_OPTION,
    jobs: int = _JOBS_OPTION,
    dry_run: bool = _DRY_RUN_OPTION,
):
    """Restore the cubes 'image compress' or --cube-compress compressed.

    <cube>.fits.gz becomes <cube>.fits again, byte for byte.
    """
    _pack_cubes(folder, cubes, include, jobs, dry_run, restore=True)


@image_app.command("batch-image", hidden=True)
def image_set(
    imaging_parameters: Path = typer.Argument(help="Imaging parameter file"),
    output_directory: Path = typer.Argument(help="Output directory path"),
    fov_fraction: float = typer.Option(
        help="Fraction of the FOV to image",
        default=1.5,
        min=1e-6,
        rich_help_panel="Imaging",
    ),
    beam_sampling: float = typer.Option(
        help="Number of pixels to use to sample the synthetized beam. Could be fractional.",
        default=8,
        min=1e-6,
        rich_help_panel="Imaging",
    ),
    num_cores: int = typer.Option(
        help="Number of cores per imaging task", default=10, min=1, rich_help_panel="Cluster"
    ),
    max_cores_per_node: MaxCoresPerNode = 95,
    wsclean_bin: str = typer.Option("wsclean", "--wsclean-bin", rich_help_panel="Advanced"),
    auto_threshold: float = typer.Option(
        1.0, "--auto-threshold", min=0.0, rich_help_panel="Imaging"
    ),
    auto_mask: float = typer.Option(3.0, "--auto-mask", min=0.0, rich_help_panel="Imaging"),
    update_model: bool = typer.Option(
        False, "--update-model/--no-update-model", rich_help_panel="Advanced"
    ),
    task_memory_gb: float = typer.Option(
        0.0, "--task-memory-gb", min=0.0, rich_help_panel="Cluster"
    ),
    task_retries: int = typer.Option(3, "--task-retries", min=0, rich_help_panel="Advanced"),
    single_window: bool = typer.Option(
        True, "--single-window-ms/--no-single-window-ms", rich_help_panel="Advanced"
    ),
    max_weight: float = typer.Option(10000.0, "--max-weight", min=0.0, rich_help_panel="Advanced"),
    scratch_dir: Path | None = typer.Option(None, "--scratch-dir", rich_help_panel="Advanced"),
    postprocess_backend: PostprocessBackend = Backend.slurm,
    slurm_queue: SlurmQueue = "normal",
    slurm_project: SlurmProject = None,
    slurm_walltime: SlurmWalltime = "02:00:00",
    slurm_memory: SlurmMemory = "16GB",
    slurm_n_jobs: int = typer.Option(
        1,
        "--slurm-workers",
        "--slurm-n-jobs",
        min=1,
        help="Number of Slurm workers (jobs).",
        rich_help_panel="Cluster",
    ),
    scheduler_host: SchedulerHost = None,
    scheduler_interface: SchedulerInterface = None,
    task_timeout: TaskTimeout = 3600,
    skip_existing: bool = typer.Option(False, "--skip-existing", rich_help_panel="Outputs"),
    overwrite_outputs: bool = typer.Option(False, "--overwrite-outputs", rich_help_panel="Outputs"),
    continue_on_error: bool = typer.Option(
        True, "--continue-on-error/--fail-fast", rich_help_panel="Outputs"
    ),
):
    """Alias of ``image-from-ms``."""
    image_from_ms(
        imaging_parameters=imaging_parameters,
        output_directory=output_directory,
        fov_fraction=fov_fraction,
        beam_sampling=beam_sampling,
        min_beams_across=32.0,
        multiscale=False,
        num_cores=num_cores,
        max_cores_per_node=max_cores_per_node,
        wsclean_bin=wsclean_bin,
        auto_threshold=auto_threshold,
        auto_mask=auto_mask,
        update_model=update_model,
        continuum_restart=True,
        task_memory_gb=task_memory_gb,
        task_retries=task_retries,
        single_window=single_window,
        max_weight=max_weight,
        scratch_dir=scratch_dir,
        continuum=True,
        cube=False,
        contsub=False,
        uv_contsub=False,
        selfcal="",
        selfcal_min_snr=20.0,
        noise_products=True,
        pbcor=False,
        casa_data_root=None,
        contsub_order=1,
        pipeline_line_free=False,
        line_channels=None,
        spectral_sampling=2.0,
        velocity_resolution=0.0,
        max_cube_gb=4.0,
        cube_products=",".join(CUBE_PRODUCTS),
        cube_remove="",
        cube_compress="",
        join_channels=False,
        cube_line_mask=True,
        cube_reorder=True,
        plan_only=False,
        ous_index=None,
        by_member=False,
        aggregate_continuum=False,
        aggregate_line_free=True,
        aggregate_only=False,
        header_beam=False,
        header_channels=False,
        alma_selfcal=False,
        postprocess_backend=postprocess_backend,
        slurm_queue=slurm_queue,
        slurm_project=slurm_project,
        slurm_walltime=slurm_walltime,
        slurm_memory=slurm_memory,
        slurm_n_jobs=slurm_n_jobs,
        scheduler_host=scheduler_host,
        scheduler_interface=scheduler_interface,
        task_timeout=task_timeout,
        skip_existing=skip_existing,
        overwrite_outputs=overwrite_outputs,
        continue_on_error=continue_on_error,
    )


@image_app.command("ms-from-image", hidden=True)
def ms_from_image(
    input_ms_or_folder: Path = typer.Argument(help="Single MS directory or folder of MSs"),
    output_directory: Path = typer.Argument(help="Directory containing model FITS products"),
    use_slurm: bool = typer.Option(
        help="Whether or not to use slurm or not", default=True, rich_help_panel="Cluster"
    ),
    num_cores: int = typer.Option(
        help="Number of cores per predict task", default=1, min=1, rich_help_panel="Cluster"
    ),
    max_cores_per_node: MaxCoresPerNode = 95,
    slurm_queue: SlurmQueue = "normal",
    slurm_project: SlurmProject = None,
    slurm_walltime: SlurmWalltime = "02:00:00",
    slurm_memory: SlurmMemory = "16GB",
    slurm_n_jobs: int = typer.Option(
        1,
        "--slurm-workers",
        "--slurm-n-jobs",
        min=1,
        help="Number of Slurm workers (jobs).",
        rich_help_panel="Cluster",
    ),
    scheduler_host: SchedulerHost = None,
    scheduler_interface: SchedulerInterface = None,
    task_timeout: TaskTimeout = 3600,
):
    from .predict import ms_from_image as _predict_ms_from_image

    _predict_ms_from_image(
        input_ms_or_folder=input_ms_or_folder,
        output_directory=output_directory,
        use_slurm=use_slurm,
        num_cores=num_cores,
        max_cores_per_node=max_cores_per_node,
        slurm_queue=slurm_queue,
        slurm_project=slurm_project,
        slurm_walltime=slurm_walltime,
        slurm_memory=slurm_memory,
        slurm_n_jobs=slurm_n_jobs,
        scheduler_host=scheduler_host,
        scheduler_interface=scheduler_interface,
        task_timeout=task_timeout,
    )


@image_app.command("predict-single", hidden=True)
def predict_single(
    input_ms: Path = typer.Argument(..., help="Input MS"),
    model: Path = typer.Argument(..., help="FITS model path"),
    output_ms: Path = typer.Argument(..., help="Output MS"),
):
    predict_from_model(input_ms=input_ms, model=model, output_ms=output_ms)


# CORR_TYPE codes (casacore Stokes enum) of the parallel hands, where a Stokes I
# model appears: XX = YY = I and RR = LL = I, since I = (XX + YY) / 2.
_PARALLEL_HANDS = {5, 8, 9, 12}  # RR, LL, XX, YY


def _model_planes(model: Path) -> tuple[np.ndarray, float, float]:
    """Stokes I planes (nplane, ny, nx) of a FITS model, and its pixel sizes in radians."""
    from astropy.io import fits

    with fits.open(model) as hdul:
        hdu = cast(fits.PrimaryHDU, hdul[0])
        if hdu.data is None:
            raise ValueError(f"FITS primary HDU of {model} contains no image data")
        header = hdu.header
        data = np.asarray(hdu.data, dtype=np.float64)
    # FITS axes (numpy order) are [stokes, freq, y, x]; keep Stokes I.
    while data.ndim > 3:
        data = data[0]
    planes = data.reshape((-1,) + data.shape[-2:])
    deg2rad = np.pi / 180.0
    pixsize_x = abs(cast(float, header["CDELT1"])) * deg2rad
    pixsize_y = abs(cast(float, header["CDELT2"])) * deg2rad
    return np.ascontiguousarray(planes), pixsize_x, pixsize_y


def predict_from_model(input_ms: Path, model: Path, output_ms: Path) -> None:
    """Copy ``input_ms`` to ``output_ms`` and write the model's visibilities to MODEL_DATA.

    The visibilities are predicted with ducc0 (``interferometry.predict``) at
    each spectral window's channel frequencies (from the MS). A single-plane
    model (e.g. WSClean's MFS model) is used for every channel; a cube model
    must have one plane per channel and each channel is predicted from its
    own plane. The Stokes I model goes to the parallel hands (XX = YY = I, or
    RR = LL = I); cross hands are zero.
    """
    from ..services.interferometry.predict import predict_visibilities

    typer.echo(f"Predicting visibilities from model: {model}")
    typer.echo(f"Copying measurement set: {input_ms} -> {output_ms}")

    if output_ms.exists():
        fail(f"Output MS already exists: {output_ms}")

    planes, pixsize_x, pixsize_y = _model_planes(model)
    try:
        casacore_table = import_casacore_tables()
    except MissingDependencyError as exc:
        fail(str(exc))
    shutil.copytree(input_ms, output_ms)
    nthreads = int(os.environ.get("SLURM_CPUS_PER_TASK") or (os.cpu_count() or 1))

    with open_table(output_ms / "DATA_DESCRIPTION", opener=casacore_table) as data_description:
        spw_of_dd = spw_of_data_description(data_description)
        pol_of_dd = polarization_of_data_description(data_description)
    with open_table(output_ms / "SPECTRAL_WINDOW", opener=casacore_table) as spectral_window:
        chan_freq = [
            np.asarray(spectral_window.getcell("CHAN_FREQ", i), dtype=np.float64)
            for i in range(spectral_window.nrows())
        ]
    with open_table(output_ms / "POLARIZATION", opener=casacore_table) as polarization:
        corr_types = [
            np.asarray(polarization.getcell("CORR_TYPE", i)) for i in range(polarization.nrows())
        ]

    main_table = casacore_table(str(output_ms), readonly=False, ack=False)
    try:
        if "MODEL_DATA" not in main_table.colnames():
            from casacore.tables import makearrcoldesc, maketabdesc

            main_table.addcols(
                maketabdesc(makearrcoldesc("MODEL_DATA", 0j, ndim=2, valuetype="complex"))
            )
        ddids = main_table.getcol("DATA_DESC_ID")
        for dd in np.unique(ddids):
            freq = chan_freq[int(spw_of_dd[dd])]
            hands = np.isin(corr_types[int(pol_of_dd[dd])], list(_PARALLEL_HANDS))
            if len(planes) not in (1, len(freq)):
                raise ValueError(
                    f"model {model} has {len(planes)} planes; spectral window "
                    f"{int(spw_of_dd[dd])} has {len(freq)} channels (need 1 or {len(freq)})"
                )
            rows = np.flatnonzero(ddids == dd)
            selection = main_table.selectrows(rows.tolist())
            uvw = selection.getcol("UVW").astype(np.float64)
            vis = predict_visibilities(uvw, freq, planes, pixsize_x, pixsize_y, nthreads=nthreads)
            model_data = np.zeros(vis.shape + (len(hands),), dtype=np.complex64)
            model_data[:, :, hands] = vis[:, :, None]
            selection.putcol("MODEL_DATA", model_data)  # (nrows, nchan, ncorr)
            typer.echo(f"DATA_DESC_ID {int(dd)}: predicted {len(rows)} rows x {len(freq)} channels")
    finally:
        main_table.close()

    typer.echo(f"Wrote MODEL_DATA to: {output_ms}")


@image_app.command("predict-batch", hidden=True)
def predict_batch(
    imaging_parameters: Path = typer.Argument(..., help="Imaging parameter file"),
    output_directory: Path = typer.Argument(..., help="Output directory path"),
    num_cores: int = typer.Option(
        help="Number of cores per predict task", default=1, min=1, rich_help_panel="Cluster"
    ),
    use_slurm: bool = typer.Option(
        help="Whether or not to use slurm or not", default=True, rich_help_panel="Cluster"
    ),
    max_cores_per_node: MaxCoresPerNode = 95,
    slurm_queue: SlurmQueue = "normal",
    slurm_project: SlurmProject = None,
    slurm_walltime: SlurmWalltime = "02:00:00",
    slurm_memory: SlurmMemory = "16GB",
    slurm_n_jobs: int = typer.Option(
        1,
        "--slurm-workers",
        "--slurm-n-jobs",
        min=1,
        help="Number of Slurm workers (jobs).",
        rich_help_panel="Cluster",
    ),
    scheduler_host: SchedulerHost = None,
    scheduler_interface: SchedulerInterface = None,
    task_timeout: TaskTimeout = 3600,
):
    parameters = _read_parameters(imaging_parameters)
    slurm_commands: list[tuple[str, list[str]]] = []
    for _, dset_parameter in tqdm(parameters.iterrows(), total=len(parameters)):
        input_filename = Path(dset_parameter["filename"])
        spw_id = int(dset_parameter["spectral_window_id"])
        # The directory image-from-ms wrote this row's products to (SPW-<n>_FIELD-<f>).
        model_path = task_directory(output_directory, dset_parameter)[0] / "wsclean-model.fits"
        if not model_path.exists():
            typer.echo(
                f"Missing model FITS, skipping row: ms={input_filename} spw={spw_id} "
                f"path={model_path}",
                err=True,
            )
            continue

        output_ms = model_path.parent / f"{input_filename.name}.predicted"
        predict_cmd = [
            "almasim",
            "image",
            "predict-single",
            str(input_filename.absolute()),
            str(model_path),
            str(output_ms),
        ]
        if use_slurm:
            label = input_filename.stem + f"_{spw_id}_predict"
            slurm_commands.append((label, predict_cmd))
        else:
            # Set up environment to prioritize system libraries for compatibility.
            cmd_env = os.environ.copy()
            ld_library_path = "/lib64:/usr/lib64:/usr/local/lib64:/lib:/usr/lib:/usr/local/lib"
            existing_ld = cmd_env.get("LD_LIBRARY_PATH", "")
            if existing_ld:
                ld_library_path = f"{ld_library_path}:{existing_ld}"
            cmd_env["LD_LIBRARY_PATH"] = ld_library_path
            subprocess.run(predict_cmd, check=True, env=cmd_env)

    if use_slurm:
        _run_commands_with_slurm_cluster(
            slurm_commands,
            cores_per_task=num_cores,
            node_cores=max_cores_per_node,
            queue=slurm_queue,
            project=slurm_project,
            walltime=slurm_walltime,
            memory=slurm_memory,
            n_jobs=slurm_n_jobs,
            scheduler_host=scheduler_host,
            scheduler_interface=scheduler_interface,
            task_timeout=task_timeout,
        )
