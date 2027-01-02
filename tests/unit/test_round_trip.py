"""A member's round trip: clean model → simulated MS → image, and the product names (MADIV-28)."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from typer.testing import CliRunner

from almasim.cli.image import image_app
from almasim.services.imaging import round_trip as trip

STEM = "member.uid___A001_X1_X3.NGC_1_sci.spw25"
MEMBER = "uid://A001/X1/X3"
runner = CliRunner()


def _parameters(spws=(25,)):
    return pd.DataFrame(
        [
            {
                "spectral_window_id": spw,
                "field_name": "NGC 1",
                "image_filename": f"member.uid___A001_X1_X3.NGC_1_sci.spw{spw}.cube.I.pbcor.fits",
                "image_n_pixels": 64,
                "continuum_threshold_jy": 1e-4,
                "aggregate_bmaj_arcsec": 0.5,
                "phasecenter_ra_deg": 10.0,
            }
            for spw in spws
        ]
    )


SUBTRACTED = (
    "# continuum subtracted from DATA (order 1, 9.5 s): 2 of 3 channels line-free "
    "(3 in the window), lines in channels 1~1\n"
)
KEPT = (
    "# continuum NOT subtracted from the visibilities: only 0 of 3 usable channels are "
    "line-free; the cube keeps the continuum\n"
)


def _task(real: Path, spw=25, *, done=True, nested=True, log=SUBTRACTED) -> Path:
    base = real / "member.uid___A001_X1_X3" if nested else real
    task = base / f"SPW-{spw}_NGC_1"
    task.mkdir(parents=True)
    cube = np.zeros((1, 3, 4, 4), dtype=np.float32)
    cube[0, 1, 2, 2] = 2.0
    cube[0, 0, 0, 0] = np.nan
    fits.writeto(task / trip.CUBE_MODEL, cube)
    continuum = np.zeros((1, 1, 4, 4), dtype=np.float32)
    continuum[0, 0, 1, 1] = 0.5
    fits.writeto(task / trip.CONTINUUM_MODEL, continuum)
    for name in ("wsclean-cube-image.fits", "wsclean-cube-image.pbcor.fits", "wsclean-image.fits"):
        (task / name).write_text("x")
    task.with_name(task.name + ".log").write_text(log)
    if done:
        task.with_name(task.name + ".done").write_text("{}")
    return task


def _options(tmp_path, **kwargs):
    metadata = tmp_path / "metadata.csv"
    pd.DataFrame({"member_ous_uid": ["uid://A001/X1/X9", MEMBER]}).to_csv(metadata, index=False)
    return trip.RoundTripOptions(
        metadata=metadata, member=MEMBER, noise_model="alma@8", executable=("almasim",), **kwargs
    )


def _fake_run(calls, *, simulate=0, image=0):
    """A runner that leaves what each command would: the MS, its rows, the task marker."""

    def run(command, log, timeout):
        calls.append(list(command))
        if command[1] == "simulation":
            code = simulate.pop(0) if isinstance(simulate, list) else simulate
            folder = Path(command[command.index("--output-dir") + 1])
            (folder / f"{STEM}.sim_0.ms").mkdir(exist_ok=True)
            (folder / "x.sim.h5").write_text("x")
            return code
        if command[2] == "compute-parameters":
            pd.DataFrame(
                {"filename": ["sim.ms"], "spectral_window_id": [0], "phasecenter_ra_deg": [0.0]}
            ).to_csv(command[4], index=False)
            return 0
        task = Path(command[4]) / "sim_0.ms" / "SPW-0_FIELD-0"
        task.mkdir(parents=True)
        (task / "wsclean-cube-image.fits").write_text("x")
        task.with_name(task.name + ".log").write_text(
            SUBTRACTED if "--uv-contsub" in command else "# imaged\n"
        )
        if image == 0:
            task.with_name(task.name + ".done").write_text("{}")
        return image

    return run


@pytest.mark.unit
def test_the_sky_model_is_the_lines_plus_the_continuum_in_every_channel(tmp_path):
    task = _task(tmp_path)

    said = trip.write_sky_model(task, tmp_path / "out" / "sky.fits")

    sky, header = fits.getdata(tmp_path / "out" / "sky.fits", header=True)
    assert sky.shape == (1, 3, 4, 4) and header["BUNIT"] == "JY/PIXEL"
    assert np.all(sky[0, :, 1, 1] == 0.5), "the continuum in each channel"
    assert sky[0, 1, 2, 2] == 2.0 and sky[0, 0, 0, 0] == 0.0, "the lines; blanks are no flux"
    assert "lines 2 Jy" in said and "continuum 0.5 Jy" in said


@pytest.mark.unit
def test_a_cube_that_keeps_the_continuum_gives_the_sky_only_its_departure_from_its_mean(tmp_path):
    task = _task(tmp_path, log=KEPT)
    # The cube's own clean reached part of the continuum, in every channel.
    cube = fits.getdata(task / trip.CUBE_MODEL)
    cube[0, :, 1, 1] = 0.25
    fits.writeto(task / trip.CUBE_MODEL, cube, overwrite=True)

    said = trip.write_sky_model(task, tmp_path / "out" / "sky.fits")

    sky = fits.getdata(tmp_path / "out" / "sky.fits")
    np.testing.assert_allclose(sky[0, :, 1, 1], 0.5, err_msg="the continuum, counted once")
    np.testing.assert_allclose(sky[0, :, 2, 2], [-2 / 3, 4 / 3, -2 / 3], rtol=1e-6)
    np.testing.assert_allclose(sky.mean(axis=1)[0, 2, 2], 0.0, atol=1e-7)
    assert "less their mean over the 3 channel(s)" in said and "keeps the continuum" in said


@pytest.mark.unit
def test_what_the_cubes_model_holds_where_the_continuum_was_fitted_is_counted_once(tmp_path):
    # The continuum of this window was fitted over channels 0 and 2, so its cube has no mean
    # there; its clean model does (0.3 at one pixel), flux the continuum image's model holds.
    task = _task(tmp_path)
    cube = fits.getdata(task / trip.CUBE_MODEL)
    cube[0, :, 1, 1] = [0.2, 1.0, 0.4]
    fits.writeto(task / trip.CUBE_MODEL, cube, overwrite=True)

    said = trip.write_sky_model(task, tmp_path / "out" / "sky.fits")

    sky = fits.getdata(tmp_path / "out" / "sky.fits")
    np.testing.assert_allclose(sky[0, [0, 2], 1, 1].mean(), 0.5, err_msg="the continuum model")
    np.testing.assert_allclose(sky[0, :, 1, 1], [0.4, 1.2, 0.6], rtol=1e-6)
    np.testing.assert_allclose(sky[0, :, 2, 2], [0.0, 2.0, 0.0], err_msg="a line stays whole")
    assert "less their mean over the 2 channel(s)" in said and "0.3 Jy per channel" in said


@pytest.mark.unit
@pytest.mark.parametrize(
    ("channels", "fitted"),
    [
        ("1~2;4", [True, False, False, True, False]),
        ("none", [True] * 5),
        (None, [True] * 5),
        ("0~4", [False] * 5),
    ],
)
def test_the_continuum_is_fitted_over_all_but_the_line_channels(channels, fitted):
    assert trip.fitted_channels(channels, 5).tolist() == fitted


@pytest.mark.unit
def test_the_continuum_of_the_windows_together_is_named_after_those_imaged(tmp_path):
    real = tmp_path / "real"
    task = _task(real)
    cont = task.with_name("CONT_NGC_1")
    cont.mkdir()
    (cont / "wsclean-image.fits").write_text("x")
    assert trip.aggregate_windows(cont) == set(), "no log"
    cont.with_name("CONT_NGC_1.log").write_text(
        "# window 29 left out of the aggregate continuum: only 1 of 9 usable channels are "
        "line-free\n# aggregate continuum of windows 25, 27 (2 output channel(s), from the "
        "fitted continua)\n"
    )
    assert trip.aggregate_windows(cont) == {25, 27}

    trip.name_products(real, tmp_path / "sim", _parameters((25, 27, 29)))

    assert [p.name for p in (real / "CONT_NGC_1").glob("*.fits")] == [
        "member.uid___A001_X1_X3.NGC_1_sci.spw25_27.cont.I.fits"
    ]


def _real_continuum(real: Path, log: str) -> Path:
    cont = real / "member.uid___A001_X1_X3" / "CONT_NGC_1"
    cont.mkdir(parents=True)
    (cont / "wsclean-image.fits").write_text("x")
    cont.with_name("CONT_NGC_1.log").write_text(log)
    cont.with_name("CONT_NGC_1.done").write_text("{}")
    return cont


TOGETHER = (
    "# window 25: continuum fitted (order 1) over 2 of 3 channels, lines in channels 0~0\n"
    "# window 27: continuum fitted (order 1) over 2 of 3 channels, lines in channels 2~2\n"
    "# window 29 left out of the aggregate continuum: only 0 of 3 usable channels are "
    "line-free\n"
    "# aggregate continuum of windows 25, 27 (2 output channel(s), from the fitted continua)\n"
)


@pytest.mark.unit
def test_the_simulated_windows_are_imaged_together_as_the_real_ones_were(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real, 25)
    _task(real, 27, log=KEPT)
    _task(real, 29)
    cont = _real_continuum(real, TOGETHER)
    parameters = _parameters((25, 27, 29))
    windows = trip.member_windows(real, parameters)
    options = _options(tmp_path, cores=12, wsclean_bin=Path("/opt/wsclean"))
    assert trip.aggregate_line_channels(cont) == {25: "0~0", 27: "2~2"}

    early = trip.run_continuum(cont, windows, sim, options, run=_fake_run([]))
    assert early.state == "skipped" and "[25, 27]" in early.detail, "nothing simulated yet"

    calls: list[list[str]] = []

    def run(command, log, timeout):
        if "--aggregate-only" in command:
            calls.append(list(command))
            task = Path(command[4]) / "CONT_NGC_1"
            task.mkdir(parents=True)
            (task / "wsclean-image.fits").write_text("x")
            task.with_name("CONT_NGC_1.log").write_text("# imaged\n")
            task.with_name("CONT_NGC_1.done").write_text("{}")
            return 0
        return _fake_run([])(command, log, timeout)

    results = trip.run_member(real, sim, parameters, options, run=run)

    assert [(r.name, r.state) for r in results] == [
        ("SPW-25_NGC_1", "done"),
        ("SPW-27_NGC_1", "done"),
        ("SPW-29_NGC_1", "done"),
        ("CONT_NGC_1", "done"),
    ]
    (command,) = calls
    folder = sim / "CONT_NGC_1"
    assert command[1:5] == [
        "image",
        "image-from-ms",
        str(folder / "sim_parameters.csv"),
        str(folder / "clean"),
    ]
    assert {"--aggregate-continuum", "--aggregate-only", "--pbcor", "--header-beam"} <= set(command)
    rows = pd.read_csv(folder / "sim_parameters.csv")
    assert len(rows) == 2, "the window the real image left out is left out"
    assert list(rows["aggregate_group"]) == ["NGC_1", "NGC_1"]
    # window 25: its own task's fit; window 27 keeps its continuum there: the aggregate's fit
    assert list(rows["line_channels"]) == ["1~1", "2~2"]
    again = trip.run_continuum(cont, windows, sim, options, run=run)
    assert again.state == "skipped" and "remove it to redo" in again.detail

    trip.name_products(real, sim, parameters)

    name = "member.uid___A001_X1_X3.NGC_1_sci.spw25_27.cont.I"
    assert (real / "CONT_NGC_1" / f"{name}.fits").is_file()
    assert (folder / f"{name}.sim.fits").is_file() and (folder / "clean.done").is_file()
    assert not (folder / "clean").exists()


@pytest.mark.unit
def test_a_field_without_a_real_continuum_of_several_windows_gets_no_simulated_one(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real, 25)
    cont = _real_continuum(real, "# imaged\n")
    windows = trip.member_windows(real, _parameters())

    result = trip.run_continuum(cont, windows, sim, _options(tmp_path), run=_fake_run([]))

    assert result.state == "skipped" and "two or more windows" in result.detail
    assert not (sim / "CONT_NGC_1").exists()


@pytest.mark.unit
def test_a_product_is_found_under_the_name_it_was_given(tmp_path):
    task = _task(tmp_path)
    (task / trip.CUBE_MODEL).rename(task / f"{STEM}.cube.I.contsub.model.fits")
    (task / trip.NAMES_FILE).write_text(
        json.dumps({f"{STEM}.cube.I.contsub.model.fits": trip.CUBE_MODEL})
    )

    assert trip.task_product(task, trip.CUBE_MODEL).name == f"{STEM}.cube.I.contsub.model.fits"
    assert trip.is_imaged(task)
    with pytest.raises(FileNotFoundError):
        trip.task_product(task, "wsclean-cube-psf.fits")


@pytest.mark.unit
def test_a_compressed_cube_is_found_and_keeps_its_suffix_under_its_name(tmp_path):
    task = _task(tmp_path)
    (task / trip.CUBE_MODEL).rename(task / (trip.CUBE_MODEL + ".gz"))
    assert trip.task_product(task, trip.CUBE_MODEL).name == trip.CUBE_MODEL + ".gz"

    names = trip._product_names(STEM, "cube", "", True)
    assert names[trip.CUBE_MODEL + ".gz"] == f"{STEM}.cube.I.contsub.model.fits.gz"
    assert trip._rename(task, names, False)
    (task / trip.NAMES_FILE).is_file()
    assert trip.task_product(task, trip.CUBE_MODEL).name == f"{STEM}.cube.I.contsub.model.fits.gz"


@pytest.mark.unit
def test_the_simulated_rows_take_the_delivered_images_grid_but_not_its_phase_centre(tmp_path):
    window = trip.Window(tmp_path, 25, "NGC 1", STEM)
    simulated = pd.DataFrame({"filename": ["sim.ms"], "phasecenter_ra_deg": [0.0]})

    out = trip.simulated_parameters(simulated, _parameters(), window)

    assert out["image_n_pixels"].iloc[0] == 64
    assert out["continuum_threshold_jy"].iloc[0] == 1e-4
    assert out["aggregate_bmaj_arcsec"].iloc[0] == 0.5
    assert out["phasecenter_ra_deg"].iloc[0] == 0.0, "the simulated pointing's"
    with pytest.raises(ValueError, match="window 27"):
        trip.simulated_parameters(simulated, _parameters(), trip.Window(tmp_path, 27, "NGC 1", ""))


@pytest.mark.unit
def test_a_members_windows_are_its_task_folders_with_a_delivered_image(tmp_path):
    _task(tmp_path, 25)
    _task(tmp_path, 31)  # no delivered image names it
    (window,) = trip.member_windows(tmp_path, _parameters())
    assert (window.name, window.spw, window.field_name, window.stem) == (
        "SPW-25_NGC_1",
        25,
        "NGC 1",
        STEM,
    )


@pytest.mark.unit
def test_a_window_is_simulated_and_imaged_as_the_real_one(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real)
    (window,) = trip.member_windows(real, _parameters())
    calls: list[list[str]] = []
    options = _options(
        tmp_path,
        noise_without="calibration",
        seed=7,
        cores=12,
        task_timeout=259200,
        wsclean_bin=Path("/opt/wsclean"),
    )

    result = trip.run_window(window, sim, _parameters(), options, run=_fake_run(calls))

    assert result == trip.WindowResult("SPW-25_NGC_1", "done")
    folder = sim / "SPW-25_NGC_1"
    simulation, compute, imaging = calls
    assert simulation[1] == "simulation"
    assert simulation[simulation.index("--row-idx") + 1] == "1", "the member's metadata row"
    assert simulation[simulation.index("--input") + 1] == str(folder / f"{STEM}.skymodel.fits")
    assert {"--visibilities-only", "--apparent-input", "--ms-export"} <= set(simulation)
    assert simulation[simulation.index("--noise-without") + 1] == "calibration"
    assert simulation[simulation.index("--seed") + 1] == str(trip.window_seed(7, window))
    assert simulation[simulation.index("--n-workers") + 1] == "12"
    assert compute[1:3] == ["image", "compute-parameters"]
    assert imaging[1:3] == ["image", "image-from-ms"]
    assert {"--cube", "--uv-contsub", "--pbcor", "--header-beam"} <= set(imaging)
    assert imaging[imaging.index("--line-channels") + 1] == "1~1", "the real fit's line channels"
    assert imaging[imaging.index("--wsclean-bin") + 1] == "/opt/wsclean"
    assert imaging[imaging.index("--task-timeout") + 1] == "259200"
    assert pd.read_csv(folder / "sim_parameters.csv")["image_n_pixels"].iloc[0] == 64
    assert not list(folder.glob("*.sim.h5")), "the simulation's HDF5 is not kept"
    assert "lines 2 Jy" in (sim / "SPW-25_NGC_1.log").read_text()


@pytest.mark.unit
def test_each_window_takes_its_own_seed(tmp_path):
    """The windows of a member share a metadata row: one seed would give them all the same noise."""
    windows = [
        trip.Window(tmp_path / name, spw, "NGC_1", f"{STEM[:-2]}{spw}")
        for spw, name in ((25, "SPW-25_NGC_1"), (27, "SPW-27_NGC_1"), (25, "SPW-25_NGC_2"))
    ]
    seeds = [trip.window_seed(7, window) for window in windows]

    assert len(set(seeds)) == 3, "each window, and each field of a window, its own"
    assert seeds == [trip.window_seed(7, window) for window in windows], "the same on a rerun"
    assert all(7 <= seed < 7 + 1_000_000 for seed in seeds)
    assert trip.window_seed(8, windows[0]) == seeds[0] + 1, "and it follows the run's seed"
    options = _options(tmp_path, seed=7)
    commands = [trip.simulation_command(w, tmp_path, 0, options) for w in windows[:2]]
    assert [c[c.index("--seed") + 1] for c in commands] == [str(s) for s in seeds[:2]]


@pytest.mark.unit
def test_the_simulated_images_take_the_real_cubes_spectral_frame(tmp_path):
    task = _task(tmp_path / "real")
    clean = tmp_path / "sim" / "clean"
    simulated = clean / "sim_0.ms" / "SPW-0_FIELD-0"
    simulated.mkdir(parents=True)
    for name in ("wsclean-cube-image.fits", "wsclean-image.fits"):
        fits.writeto(simulated / name, np.zeros((1, 1, 2, 2), np.float32))
        fits.setval(simulated / name, "SPECSYS", value="TOPOCENT")
    (simulated / "notes.fits").write_text("not an image")

    assert "NOT taken" in trip.label_spectral_frame(task, clean), "the real cube has no header"
    assert fits.getheader(simulated / "wsclean-image.fits")["SPECSYS"] == "TOPOCENT"

    (task / "wsclean-cube-image.fits").unlink()
    fits.writeto(task / "wsclean-cube-image.fits", np.zeros((1, 1, 2, 2), np.float32))
    fits.setval(task / "wsclean-cube-image.fits", "SPECSYS", value="LSRK")
    assert "LSRK" in (note := trip.label_spectral_frame(task, clean)) and "2 image(s)" in note
    for name in ("wsclean-cube-image.fits", "wsclean-image.fits"):
        assert fits.getheader(simulated / name)["SPECSYS"] == "LSRK"


@pytest.mark.unit
def test_the_real_windows_log_says_which_channels_its_fit_left_out(tmp_path):
    task = _task(tmp_path, log="# nothing about the continuum\n")
    log = task.with_name(task.name + ".log")
    assert trip.real_line_channels(task) is None

    log.write_text(SUBTRACTED.replace("1~1", "0~34;129~203"))
    assert trip.real_line_channels(task) == "0~34;129~203"
    log.write_text(SUBTRACTED.replace("1~1", "none"))
    assert trip.real_line_channels(task) == "none"
    log.write_text(SUBTRACTED + KEPT)
    assert trip.real_line_channels(task) is None, "the last attempt's word counts"
    log.write_text(KEPT + SUBTRACTED)
    assert trip.real_line_channels(task) == "1~1"
    log.unlink()
    assert trip.real_line_channels(task) is None


@pytest.mark.unit
def test_a_window_whose_real_cube_keeps_the_continuum_is_imaged_with_it(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real, log=KEPT)
    (window,) = trip.member_windows(real, _parameters())
    calls: list[list[str]] = []

    trip.run_window(window, sim, _parameters(), _options(tmp_path), run=_fake_run(calls))
    trip.name_products(real, sim, _parameters())

    imaging = calls[-1]
    assert "--no-uv-contsub" in imaging
    assert "--uv-contsub" not in imaging and "--line-channels" not in imaging
    assert (real / "SPW-25_NGC_1" / f"{STEM}.cube.I.fits").is_file()
    assert (sim / "SPW-25_NGC_1" / f"{STEM}.cube.I.sim.fits").is_file(), "named as the real one"


@pytest.mark.unit
def test_a_simulated_window_without_an_image_is_imaged_from_the_ms_it_has(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real)
    (window,) = trip.member_windows(real, _parameters())
    calls: list[list[str]] = []
    run = _fake_run(calls)
    trip.run_window(window, sim, _parameters(), _options(tmp_path), run=run)
    trip.name_products(real, sim, _parameters())
    (window,) = trip.member_windows(real, _parameters())  # its folder moved up into real
    folder = sim / "SPW-25_NGC_1"
    assert trip.run_window(window, sim, _parameters(), _options(tmp_path), run=run).state == (
        "skipped"
    ), "it has an image"

    for name in ("clean.done", "clean.log", trip.NAMES_FILE, f"{STEM}.cube.I.sim.contsub.fits"):
        (folder / name).unlink()
    calls.clear()
    again = trip.run_window(window, sim, _parameters(), _options(tmp_path), run=run)

    assert again.state == "done"
    assert [c[1:3] for c in calls] == [
        ["image", "compute-parameters"],
        ["image", "image-from-ms"],
    ], "no second simulation"
    trip.name_products(real, sim, _parameters())
    assert (folder / f"{STEM}.cube.I.sim.contsub.fits").is_file()
    assert (folder / "clean.done").is_file() and not (folder / "clean").exists()

    (folder / "sim_parameters.csv").unlink()
    (folder / "clean.done").unlink()
    left = trip.run_window(window, sim, _parameters(), _options(tmp_path), run=run)
    assert left.state == "skipped", "a simulation that did not end is not imaged"


@pytest.mark.unit
def test_a_window_not_imaged_or_already_there_is_left(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real, 25, done=False)
    _task(real, 27)
    (sim / "SPW-27_NGC_1").mkdir(parents=True)
    calls: list[list[str]] = []

    results = trip.run_member(
        real, sim, _parameters((25, 27)), _options(tmp_path), run=_fake_run(calls), report=str
    )

    assert [(r.name, r.state) for r in results] == [
        ("SPW-25_NGC_1", "skipped"),
        ("SPW-27_NGC_1", "skipped"),
    ]
    assert "not imaged" in results[0].detail and "exists" in results[1].detail
    assert calls == []


@pytest.mark.unit
def test_a_simulation_that_times_out_is_run_once_more(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real)
    (window,) = trip.member_windows(real, _parameters())
    calls: list[list[str]] = []
    limits: list[float] = []
    inner = _fake_run(calls, simulate=[124, 0])

    def run(command, log, timeout):
        limits.append(timeout)
        return inner(command, log, timeout)

    options = _options(tmp_path, simulation_timeout=43200)
    again = trip.run_window(window, sim, _parameters(), options, run=run)
    assert again.state == "done" and [c[1] for c in calls].count("simulation") == 2
    assert limits[:2] == [43200, 43200], "each attempt gets --simulation-timeout"

    calls.clear()
    twice = trip.run_window(
        window,
        tmp_path / "b",
        _parameters(),
        _options(tmp_path),
        run=_fake_run(calls, simulate=124),
    )
    assert (twice.state, twice.detail) == ("failed", "the simulation timed out twice")
    assert len(calls) == 2, "nothing is imaged"


@pytest.mark.unit
def test_a_failed_step_fails_its_window_only(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    _task(real, 25)
    _task(real, 27)
    seen: list[str] = []

    def run(command, log, timeout):
        if command[1] == "simulation" and "spw27" in " ".join(command):
            return 3
        return _fake_run([])(command, log, timeout)

    results = trip.run_member(
        real, sim, _parameters((25, 27)), _options(tmp_path), run=run, report=seen.append
    )

    assert [(r.name, r.state) for r in results] == [
        ("SPW-25_NGC_1", "done"),
        ("SPW-27_NGC_1", "failed"),
    ]
    assert results[1].detail == "the simulation exited with code 3"
    assert sorted(seen) == [
        "SPW-25_NGC_1: done",
        "SPW-27_NGC_1: failed (the simulation exited with code 3)",
    ]


@pytest.mark.unit
def test_windows_run_several_at_a_time(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    for spw in (25, 27, 29):
        _task(real, spw)
    together = threading.Barrier(2, timeout=10)
    inner = _fake_run([])

    def run(command, log, timeout):
        if command[1] == "simulation" and "spw29" not in " ".join(command):
            together.wait()  # two simulations must be in flight at once
        return inner(command, log, timeout)

    results = trip.run_member(
        real, sim, _parameters((25, 27, 29)), _options(tmp_path, parallel=2), run=run, report=str
    )

    assert [r.state for r in results] == ["done"] * 3


@pytest.mark.unit
def test_products_take_the_delivered_images_names_and_the_folders_flatten(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    task = _task(real)
    cont = task.with_name("CONT_NGC_1")
    cont.mkdir()
    (cont / "wsclean-image.fits").write_text("x")
    (window,) = trip.member_windows(real, _parameters((25, 27)))
    trip.run_window(window, sim, _parameters(), _options(tmp_path), run=_fake_run([]))

    listed = trip.name_products(real, sim, _parameters((25, 27)), dry_run=True)
    assert (task / trip.CUBE_MODEL).is_file(), "a dry run renames nothing"

    renamed = trip.name_products(real, sim, _parameters((25, 27)))

    assert renamed == listed
    flat = real / "SPW-25_NGC_1"
    assert sorted(p.name for p in flat.iterdir()) == [
        f"{STEM}.cube.I.contsub.fits",
        f"{STEM}.cube.I.contsub.model.fits",
        f"{STEM}.cube.I.contsub.pbcor.fits",
        f"{STEM}.mfs.I.fits",
        f"{STEM}.mfs.I.model.fits",
        trip.NAMES_FILE,
    ]
    assert json.loads((flat / trip.NAMES_FILE).read_text())[f"{STEM}.mfs.I.model.fits"] == (
        trip.CONTINUUM_MODEL
    )
    assert (real / "SPW-25_NGC_1.done").is_file() and not (real / task.parent.name).exists()
    assert [p.name for p in (real / "CONT_NGC_1").glob("*.fits")] == [
        "member.uid___A001_X1_X3.NGC_1_sci.spw25_27.cont.I.fits"
    ]
    simulated = sim / "SPW-25_NGC_1"
    assert (simulated / f"{STEM}.cube.I.sim.contsub.fits").is_file()
    assert (simulated / "clean.done").is_file() and not (simulated / "clean").exists()
    assert trip.is_imaged(flat), "the renamed window can be simulated again"


@pytest.mark.unit
def test_windows_of_one_delivered_image_take_their_own_stems(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    together = _parameters((25, 27))
    together["image_filename"] = "member.uid___A001_X1_X3.NGC_1_sci.spw25_27.mfs.A.pbcor.fits"
    for spw in (25, 27):
        _task(real, spw)
    windows = trip.member_windows(real, together)
    assert [w.stem for w in windows] == [STEM, STEM.replace("spw25", "spw27")]

    # products named when both windows had the delivered image's stem take their own
    shared = "member.uid___A001_X1_X3.NGC_1_sci.spw25_27"
    trip.run_window(windows[0], sim, together, _options(tmp_path), run=_fake_run([]))
    trip.name_products(real, sim, together)
    for folder, tag in ((real / "SPW-25_NGC_1", ""), (sim / "SPW-25_NGC_1", ".sim")):
        old, new = (f"{s}.cube.I{tag}.contsub.fits" for s in (shared, STEM))
        (folder / new).rename(folder / old)
        names = json.loads((folder / trip.NAMES_FILE).read_text())
        names[old] = names.pop(new)
        (folder / trip.NAMES_FILE).write_text(json.dumps(names))

    renamed = trip.name_products(real, sim, together)

    assert sorted((folder.parent.name, old, new) for folder, old, new in renamed) == [
        ("real", f"{shared}.cube.I.contsub.fits", f"{STEM}.cube.I.contsub.fits"),
        ("sim", f"{shared}.cube.I.sim.contsub.fits", f"{STEM}.cube.I.sim.contsub.fits"),
    ]
    assert (sim / "SPW-25_NGC_1" / f"{STEM}.cube.I.sim.contsub.fits").is_file()
    names = json.loads((real / "SPW-25_NGC_1" / trip.NAMES_FILE).read_text())
    assert names[f"{STEM}.cube.I.contsub.fits"] == "wsclean-cube-image.fits"
    assert f"{shared}.cube.I.contsub.fits" not in names
    assert trip.name_products(real, sim, together) == [], "named once"


@pytest.mark.unit
def test_flattening_merges_into_an_earlier_attempts_folder(tmp_path):
    real, sim = tmp_path / "real", tmp_path / "sim"
    task = _task(real)
    # an earlier failed attempt left an empty task folder and a .failed marker in REAL
    (real / task.name).mkdir()
    (real / f"{task.name}.failed").write_text("{}")
    (window,) = trip.member_windows(real, _parameters())
    assert window.task == task, "the imaged folder is the window, not the empty one"
    trip.run_window(window, sim, _parameters(), _options(tmp_path), run=_fake_run([]))
    (sim / task.name / "clean.failed").write_text("{}")

    trip.name_products(real, sim, _parameters())

    flat = real / task.name
    assert (flat / f"{STEM}.cube.I.contsub.fits").is_file()
    assert not (flat / task.name).exists(), "no folder nested in its namesake"
    assert (real / f"{task.name}.done").is_file()
    assert not (real / f"{task.name}.failed").exists()
    assert not (sim / task.name / "clean.failed").exists()
    assert trip.is_imaged(flat)


@pytest.mark.unit
def test_round_trip_lists_the_windows_and_names_on_a_dry_run(tmp_path, monkeypatch):
    real = tmp_path / "real"
    _task(real)
    monkeypatch.setattr(
        "almasim.services.imaging.image_headers.read_parameters", lambda root: _parameters()
    )

    result = runner.invoke(
        image_app,
        ["round-trip", str(real), str(tmp_path / "sim"), "--dry-run"]
        + ["--headers", str(tmp_path), "--member", MEMBER, "--metadata", str(tmp_path / "m.csv")],
    )

    assert result.exit_code == 0, result.output
    assert "1 window(s), 4 at a time on 16 cores each" in result.output
    assert f"SPW-25_NGC_1: {STEM} (imaged)" in result.output
    assert f"wsclean-cube-model.fits -> {STEM}.cube.I.contsub.model.fits" in result.output
    assert not (tmp_path / "sim").exists()


@pytest.mark.unit
def test_round_trip_exits_1_when_a_window_fails(tmp_path, monkeypatch):
    real = tmp_path / "real"
    _task(real)
    monkeypatch.setattr(
        "almasim.services.imaging.image_headers.read_parameters", lambda root: _parameters()
    )
    monkeypatch.setattr(trip, "_run", lambda command, log, timeout: 2)
    metadata = tmp_path / "m.csv"
    pd.DataFrame({"member_ous_uid": [MEMBER]}).to_csv(metadata, index=False)

    result = runner.invoke(
        image_app,
        ["round-trip", str(real), str(tmp_path / "sim"), "--keep-wsclean-names"]
        + ["--headers", str(tmp_path), "--member", MEMBER, "--metadata", str(metadata)],
    )

    assert result.exit_code == 1, result.output
    assert "SPW-25_NGC_1: failed (the simulation exited with code 2)" in result.output
    assert "Round trip: 0 done, 0 skipped, 1 failed." in result.output


def _alive(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        # The process was reaped before the open or between the open and the read.
        return False


@pytest.mark.parametrize("timeout", [0.5, None])
def test_a_step_leaves_no_process_behind(tmp_path, timeout):
    # The step starts a worker in the background, as a simulation's pool does,
    # and either outlives the timeout or exits at once leaving the worker.
    pidfile = tmp_path / "worker.pid"
    tail = "sleep 60" if timeout else "true"
    command = ["bash", "-c", f"sleep 60 & echo $! > {pidfile}; {tail}"]

    code = trip._run(command, tmp_path / "step.log", timeout)

    assert code == (124 if timeout else 0)
    worker = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while _alive(worker) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(worker)


def test_the_sky_model_holds_what_the_cubes_clean_left_of_the_line(tmp_path):
    """The residual in the line mask, over the beam, in the line's channels only."""
    fit = (
        "# continuum subtracted from DATA (order 1, 9.5 s): 35 of 40 channels line-free "
        "(40 in the window), lines in channels 18~22\n"
    )
    task = _task(tmp_path / "real", nested=False, log=fit)
    cube = np.zeros((1, 40, 4, 4), dtype=np.float32)
    cube[0, 20, 2, 2] = 2.0
    fits.writeto(task / trip.CUBE_MODEL, cube, overwrite=True)
    rng = np.random.default_rng(1)
    left = rng.normal(0.0, 0.01, cube.shape).astype(np.float32)
    left[0, 20] += 4.0  # the line: far above the noise of the mask's spectrum
    left[0, 5, 3, 3] = np.nan
    header = fits.Header()
    # A beam of two pixels' area: 4 Jy/beam is 2 Jy/pixel.
    side = float(np.sqrt(2 * 4 * np.log(2) / np.pi))
    header.update(BMAJ=side, BMIN=side, CDELT1=-1.0, CDELT2=1.0)
    fits.writeto(task / trip.CUBE_RESIDUAL, left, header)
    mask = np.zeros((4, 4), dtype=np.float32)
    mask[2, 1:3] = 1
    fits.writeto(task / trip.LINE_MASK, mask)

    plain = trip.write_sky_model(task, tmp_path / "plain.fits", residual=False)
    said = trip.write_sky_model(task, tmp_path / "sky.fits")

    added = fits.getdata(tmp_path / "sky.fits") - fits.getdata(tmp_path / "plain.fits")
    # The line's channel and two each side, inside the mask; nothing elsewhere.
    assert added[0, 20, 2, 1] == pytest.approx(2.0, abs=0.02)
    assert added[0, 20, 2, 2] == pytest.approx(2.0, abs=0.02)
    assert not added[0, :18].any() and not added[0, 23:].any()
    assert not added[0, :, mask == 0].any()
    assert "the residual of 5 channels" in said and "residual" not in plain
    assert "residual in the line mask" in str(fits.getheader(tmp_path / "sky.fits")["HISTORY"])


def test_a_window_without_a_line_mask_takes_no_residual(tmp_path):
    task = _task(tmp_path / "real", nested=False)

    said = trip.write_sky_model(task, tmp_path / "sky.fits")

    assert "residual" not in said
    assert "residual" not in str(fits.getheader(tmp_path / "sky.fits")["HISTORY"])
