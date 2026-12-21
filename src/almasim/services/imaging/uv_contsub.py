"""Subtract the continuum in the uv-plane, in place in the MeasurementSet.

Moved out of archive_imaging.py (MADIV-28 module split).
"""

from __future__ import annotations

import os
import time

import numpy as np

from almasim.services.imaging import cont_dat
from almasim.services.imaging.continuum import (
    _channel_ranges,
    fit_uv_continuum,
    line_channel_mask,
    line_free_channels,
)
from almasim.services.imaging.ms.chunks import (
    _default_rows_per_chunk,
    _has_spectrum_weight,
    _read_rows,
    _source_spectrum,
)
from almasim.services.imaging.products import CONTINUUM_COLUMN, LINE_COLUMN
from almasim.services.runtime.child import call_in_child
from almasim.services.runtime.env import wsclean_environment


def _pipeline_lines_alone(
    line_free: np.ndarray,
    usable: np.ndarray,
    pipeline_line: np.ndarray | None,
    floor: float,
    result: dict[str, object],
) -> np.ndarray:
    """``line_free``, or, for a window ALMASim's own search fills with lines
    (fewer than ``floor`` line-free channels), the pipeline's continuum ranges
    alone when they leave ``floor`` channels (``result`` then says so, in
    ``cont_dat_alone``)."""
    if line_free.sum() >= floor or pipeline_line is None:
        return line_free
    alone = cont_dat.pipeline_lines_alone(usable, pipeline_line)
    if alone is None or alone.sum() < floor:
        return line_free
    result["cont_dat_alone"] = (
        f"with ALMASim's own lines only {int(line_free.sum())} of "
        f"{int(usable.sum())} usable channels are line-free"
    )
    result["line_free_channels"] = int(alone.sum())
    result["line_channels"] = int((usable & ~alone).sum())
    result["line_ranges"] = _channel_ranges(usable & ~alone)
    result["cont_dat_line_channels"] = result["line_channels"]
    return alone


def subtract_uv_continuum(
    ms_path: str | os.PathLike[str],
    *,
    order: int = 1,
    clip_sigma: float = 3.0,
    rows_per_chunk: int | None = None,
    min_line_free_fraction: float = 0.2,
    pipeline_ms: str | os.PathLike[str] | None = None,
    ous_index: str | os.PathLike[str] | None = None,
    line_channels: str | None = None,
) -> dict[str, object]:
    """Split a single-window MS into continuum and line visibilities.

    The line channels are found on the source spectrum: the visibilities of
    every row averaged (vector, weighted, XX and YY) per channel, its
    amplitude fitted by ``line_free_channels``. Each row is then fitted by
    ``fit_uv_continuum`` over the line-free channels, and the fit and the
    data minus the fit are written to ``CONTINUUM_COLUMN`` and
    ``LINE_COLUMN``. The data are CORRECTED_DATA when the MS has it, DATA
    otherwise (WSClean's own choice).

    Channel-by-channel cleaning stops at the threshold in each channel and
    so leaves a faint source's continuum in the residual (uid___A002_
    X10ded83_X6af4 SPW 16: S/N 8 per channel, 12 % of the line-free image
    left); imaged from the fitted continuum, all line-free channels are
    cleaned together, and the cube holds only the lines.

    With ``pipeline_ms`` (the MS this one was extracted from) the channels
    the ALMA pipeline's ``cont.dat`` calls line are left out of the fit too
    (``cont_dat.pipeline_line_channels``; its member from ``ous_index``): a
    channel is line-free only when both call it continuum. The result's
    ``cont_dat`` says which cont.dat window was used, or why none was, and
    ``cont_dat_line_channels`` how many line channels it added.

    With ``line_channels`` (``0~10;20~30``, or ``none``) those channels are
    the lines and every other usable channel is line-free: nothing is
    searched for, on the spectrum or in cont.dat. It gives a second MS of a
    window (a simulation of it, say) the fit the first one had.

    Where both together leave fewer than ``min_line_free_fraction`` of the
    usable channels line-free and cont.dat's line channels alone leave enough,
    the fit takes cont.dat's alone (the ranges the pipeline's own subtraction
    used), and the result's ``cont_dat_alone`` says why.

    Nothing is written when fewer than ``min_line_free_fraction`` of the
    usable channels are line-free (a line forest or a window filled by one
    line); the result then carries ``skipped`` with the reason.

    Rows are read ``rows_per_chunk`` at a time, by default as many as keep a
    chunk near ``_CHUNK_SAMPLES`` samples; rows flagged with FLAG_ROW are
    left out like flagged samples.
    """
    from casacore.tables import makecoldesc, table

    started = time.time()
    if line_channels is not None:
        pipeline_ms = None
    pipeline_line, pipeline_note = (
        cont_dat.pipeline_line_channels(ms_path, pipeline_ms, ous_index)
        if pipeline_ms is not None
        else (None, "")
    )
    ms = table(str(ms_path), readonly=False, ack=False)
    try:
        source = "CORRECTED_DATA" if "CORRECTED_DATA" in ms.colnames() else "DATA"
        n_rows = ms.nrows()
        spectrum_weight = _has_spectrum_weight(ms)
        if rows_per_chunk is None:
            rows_per_chunk = _default_rows_per_chunk(ms, source)
        measured = _source_spectrum(ms, source, rows_per_chunk)
        if measured is None:
            return {"skipped": "the MS has no rows", "source_column": source}
        spectrum, usable = measured
        if line_channels is not None:
            line_free = usable & ~line_channel_mask(line_channels, usable.size)
        else:
            line_free = line_free_channels(spectrum, usable, order=order, clip_sigma=clip_sigma)
        pipeline: dict[str, object] = {}
        if pipeline_ms is not None:
            line_free, pipeline = cont_dat.without_pipeline_lines(
                line_free, pipeline_line, pipeline_note
            )
        result: dict[str, object] = {
            "source_column": source,
            "channels": int(usable.size),
            "usable_channels": int(usable.sum()),
            "line_free_channels": int(line_free.sum()),
            "line_channels": int((usable & ~line_free).sum()),
            "line_ranges": _channel_ranges(usable & ~line_free),
            "order": int(order),
            **pipeline,
        }
        floor = max(order + 2, min_line_free_fraction * usable.sum())
        line_free = _pipeline_lines_alone(line_free, usable, pipeline_line, floor, result)
        if line_free.sum() < floor:
            result["skipped"] = (
                f"only {int(line_free.sum())} of {int(usable.sum())} usable channels are line-free"
            )
            return result
        for name in (CONTINUUM_COLUMN, LINE_COLUMN):
            if name in ms.colnames():
                ms.removecols(name)
            ms.addcols(makecoldesc(name, ms.getcoldesc(source)))
        for start in range(0, n_rows, rows_per_chunk):
            n = min(rows_per_chunk, n_rows - start)
            data, weight, flag = _read_rows(ms, source, start, n, spectrum_weight)
            continuum = fit_uv_continuum(data, weight, flag, line_free, order)
            ms.putcol(CONTINUUM_COLUMN, continuum, startrow=start, nrow=n)
            ms.putcol(LINE_COLUMN, data - continuum, startrow=start, nrow=n)
        result["seconds"] = round(time.time() - started, 1)
        return result
    finally:
        ms.close()


def subtract_uv_continuum_subprocess(
    ms_path: str | os.PathLike[str],
    *,
    order: int = 1,
    timeout: float | None = None,
    log_path: str | os.PathLike[str] | None = None,
    pipeline_ms: str | os.PathLike[str] | None = None,
    ous_index: str | os.PathLike[str] | None = None,
    line_channels: str | None = None,
) -> dict[str, object]:
    """Run ``subtract_uv_continuum`` in a child process, for the reason
    ``extract_single_window_ms_subprocess`` gives: casacore holds the GIL."""
    kwargs: dict[str, object] = {"ms_path": str(ms_path), "order": int(order)}
    if pipeline_ms is not None:
        kwargs["pipeline_ms"] = str(pipeline_ms)
        kwargs["ous_index"] = str(ous_index) if ous_index else None
    if line_channels is not None:
        kwargs["line_channels"] = line_channels
    return call_in_child(
        "almasim.services.imaging.uv_contsub:subtract_uv_continuum",
        kwargs,
        what="continuum subtraction",
        env=wsclean_environment(1),
        timeout=timeout,
        timeout_noun="task timeout",
        log_path=log_path,
    )


def drop_corrected_data(ms_path: str) -> dict[str, object]:
    """Remove CORRECTED_DATA, so imaging reads DATA again (an undone self-calibration)."""
    from casacore.tables import table

    ms = table(str(ms_path), readonly=False, ack=False)
    try:
        dropped = "CORRECTED_DATA" in ms.colnames()
        if dropped:
            ms.removecols("CORRECTED_DATA")
        return {"dropped": dropped}
    finally:
        ms.close()
