"""Product file names and MeasurementSet column names written by archive imaging.

Moved out of archive_imaging.py (MADIV-28 module split).
"""

from __future__ import annotations

import gzip
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

# WSClean is invoked with ``-name <output_dir>/wsclean`` and a single SPW, so
# the restored image is always this file.
IMAGE_FILENAME = "wsclean-image.fits"


# A cube run uses ``-name <output_dir>/wsclean-cube``; its per-channel images
# are stacked into ``wsclean-cube-<product>.fits`` (see stack_channel_images).
CUBE_NAME = "wsclean-cube"


CUBE_IMAGE_FILENAME = f"{CUBE_NAME}-image.fits"


CONTSUB_FILENAME = f"{CUBE_NAME}-image.contsub.fits"


# The line mask the cube's second pass cleans in (``line_mask_from_channels``).
LINE_MASK_FILENAME = f"{CUBE_NAME}-linemask.fits"


# The primary beam and the primary-beam corrected image, continuum and cube
# (``primary_beam.primary_beam_correct``).
PB_FILENAME = "wsclean-pb.fits"


# The output channels an averaged image is made of, in its header: the
# frequency (Hz) and the imaging weight of channel n (1-based). The image's
# primary beam is the mean of the beams at those frequencies by those weights.
CHANNEL_FREQUENCY_CARD = "CHFRQ{:03d}"
CHANNEL_WEIGHT_CARD = "CHWGT{:03d}"


PBCOR_FILENAME = "wsclean-image.pbcor.fits"


CUBE_PB_FILENAME = f"{CUBE_NAME}-pb.fits"


CUBE_PBCOR_FILENAME = f"{CUBE_NAME}-image.pbcor.fits"


# Every cube a task may hold, by the name ``--cube-remove`` and
# ``--cube-compress`` give it. The order is the one in which a kept cube stands
# for the task's cube (``kept_cube_file``).
CUBE_FILES = {
    "image": CUBE_IMAGE_FILENAME,
    "pbcor": CUBE_PBCOR_FILENAME,
    "model": f"{CUBE_NAME}-model.fits",
    "residual": f"{CUBE_NAME}-residual.fits",
    "contsub": CONTSUB_FILENAME,
    "psf": f"{CUBE_NAME}-psf.fits",
    "pb": CUBE_PB_FILENAME,
    "dirty": f"{CUBE_NAME}-dirty.fits",
}


# A compressed cube is ``<name>.gz``: astropy and CARTA open it as they do the FITS.
COMPRESSED_SUFFIX = ".gz"


def product_path(folder: str | os.PathLike[str], name: str) -> Path:
    """A task's product ``name``: the file, or its compressed copy when only that exists."""
    plain = Path(folder) / name
    packed = plain.with_name(name + COMPRESSED_SUFFIX)
    return packed if packed.is_file() and not plain.is_file() else plain


def kept_cube_file(
    made: Sequence[str], remove: Sequence[str] = (), compress: Sequence[str] = ()
) -> str | None:
    """The file that shows a task's cube was made: the first of ``CUBE_FILES``
    the task makes (``made``) and keeps, under the name it is left with."""
    for product, name in CUBE_FILES.items():
        if product in made and product not in remove:
            return name + COMPRESSED_SUFFIX * (product in compress)
    return None


def compress_file(path: Path) -> Path:
    """Replace ``path`` with ``<path>.gz``; the original goes once the copy is whole."""
    target = path.with_name(path.name + COMPRESSED_SUFFIX)
    partial = target.with_name(target.name + ".part")
    # Level 1: a clean model, mostly zeros, shrinks two hundred times at it,
    # and an image cube gains little from a higher one.
    with path.open("rb") as source, gzip.open(partial, "wb", compresslevel=1) as packed:
        shutil.copyfileobj(source, packed, 16 * 1024 * 1024)
    partial.replace(target)
    path.unlink()
    return target


def restore_file(path: Path) -> Path:
    """Replace ``<name>.gz`` with ``<name>``; the compressed copy goes once the file is whole."""
    target = path.with_name(path.name.removesuffix(COMPRESSED_SUFFIX))
    partial = target.with_name(target.name + ".part")
    with gzip.open(path, "rb") as packed, partial.open("wb") as plain:
        shutil.copyfileobj(packed, plain, 16 * 1024 * 1024)
    partial.replace(target)
    path.unlink()
    return target


def find_cube_files(
    root: str | os.PathLike[str],
    cubes: Sequence[str] = tuple(CUBE_FILES),
    *,
    compressed: bool = False,
    include: Sequence[str] = (),
) -> list[Path]:
    """The cubes under ``root`` to compress, or with ``compressed`` to restore.

    ``root`` is a file (taken as it is), a task's folder, a run's, or a
    delivery tree, where only the members' ``images/`` folders are searched.
    ``cubes`` are ``CUBE_FILES`` names; ``include`` adds globs of other file
    names, such as ``*.cube.I*.fits`` for products under their delivered
    names. A file whose other form is being written (``.part``) is left out.
    """
    from almasim.services.archive.delivery import IMAGES_FOLDER, INDEX_FILENAME

    root = Path(root)
    suffix = COMPRESSED_SUFFIX if compressed else ""
    if root.is_file():
        return [root] if root.name.endswith(COMPRESSED_SUFFIX) == compressed else []
    tops = [root]
    if (root / INDEX_FILENAME).is_file():
        tops = sorted(root.glob(f"*/science_goal.*/group.*/member.*/{IMAGES_FOLDER}"))
    patterns = [CUBE_FILES[name] + suffix for name in cubes]
    patterns += [glob.removesuffix(COMPRESSED_SUFFIX) + suffix for glob in include]
    found = {path for top in tops for pattern in patterns for path in top.rglob(pattern)}
    return sorted(path for path in found if path.is_file())


def finish_cube_products(
    output_dir: str | os.PathLike[str],
    remove: Sequence[str] = (),
    compress: Sequence[str] = (),
) -> dict[str, str]:
    """Remove and compress a finished task's cubes, by their ``CUBE_FILES`` names.

    Returns ``{file name: "removed" | "<bytes before> -> <bytes after>"}`` for
    the cubes that were there.
    """
    out = Path(output_dir)
    done: dict[str, str] = {}
    for product in remove:
        path = out / CUBE_FILES[product]
        if path.is_file():
            path.unlink()
            done[path.name] = "removed"
    for product in compress:
        path = out / CUBE_FILES[product]
        if path.is_file():
            before = path.stat().st_size
            done[path.name] = f"{before} -> {compress_file(path).stat().st_size} bytes"
    return done


# The continuum of several windows at the middle of its band, from the clean
# model's and the residual's spectra (``band_centre.write_band_centre_products``):
# the image, its primary-beam corrected copy, the model, the residual and the
# spectral index. The names follow the ALMA pipeline's ``tt0`` and ``alpha``
# images.
TT0_IMAGE_FILENAME = "wsclean-image.tt0.fits"


TT0_PBCOR_FILENAME = "wsclean-image.tt0.pbcor.fits"


TT0_PB_FILENAME = "wsclean-pb.tt0.fits"


TT0_MODEL_FILENAME = "wsclean-model.tt0.fits"


TT0_RESIDUAL_FILENAME = "wsclean-residual.tt0.fits"


ALPHA_FILENAME = "wsclean-alpha.fits"


# Columns ``subtract_uv_continuum`` adds to the per-task single-window MS: the
# continuum fitted per visibility over the line-free channels, and the data
# minus it (the lines). The continuum image is made from the first, the cube
# from the second.
CONTINUUM_COLUMN = "CONTINUUM_DATA"


LINE_COLUMN = "LINE_DATA"


# What self-calibration removed (DATA - CORRECTED_DATA), whole or split into
# continuum and lines like the data (``selfcal_correction_columns``), and the
# images made from it: the dirty image of the correction and the total
# residual, the kept residual plus the correction (``_selfcal_noise_products``).
SELFCAL_COLUMN = "SELFCAL_DATA"


SELFCAL_CONTINUUM_COLUMN = "SELFCAL_CONTINUUM_DATA"


SELFCAL_LINE_COLUMN = "SELFCAL_LINE_DATA"


SELFCAL_CORRECTION_FILENAME = "wsclean-selfcal-correction.fits"


TOTAL_RESIDUAL_FILENAME = "wsclean-residual-total.fits"


CUBE_SELFCAL_CORRECTION_FILENAME = f"{CUBE_NAME}-selfcal-correction.fits"


CUBE_TOTAL_RESIDUAL_FILENAME = f"{CUBE_NAME}-residual-total.fits"


SELFCAL_GAINS_DIRNAME = "selfcal_gains"


# Placeholder in a task command for the per-task single-window MS that the
# wrapper extracts on the worker (see ``extract_single_window_ms``).
SINGLE_WINDOW_PLACEHOLDER = "__SINGLE_WINDOW_MS__"
# Placeholder for the per-task scratch directory (the -temp-dir value), created
# on the worker when the batch has a scratch root.
SCRATCH_PLACEHOLDER = "__SCRATCH__"


def continuum_product(kind: str) -> str:
    """File name of a continuum WSClean product ("image", "residual", "model", ...)."""
    return f"wsclean-{kind}.fits"


def cube_product(kind: str) -> str:
    """File name of a cube WSClean product ("image", "residual", "model", ...)."""
    return f"{CUBE_NAME}-{kind}.fits"
