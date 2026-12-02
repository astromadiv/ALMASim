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


def _task(real: Path, spw=25, *, done=True, nested=True) -> Path:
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
    task.with_name(task.name + ".log").write_text("# continuum subtracted from the visibilities\n")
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
        task.with_name(task.name + ".log").write_text("continuum subtracted from the data\n")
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
    assert simulation[simulation.index("--n-workers") + 1] == "12"
    assert compute[1:3] == ["image", "compute-parameters"]
    assert imaging[1:3] == ["image", "image-from-ms"]
    assert {"--cube", "--uv-contsub", "--pbcor", "--header-beam"} <= set(imaging)
    assert imaging[imaging.index("--wsclean-bin") + 1] == "/opt/wsclean"
    assert imaging[imaging.index("--task-timeout") + 1] == "259200"
    assert pd.read_csv(folder / "sim_parameters.csv")["image_n_pixels"].iloc[0] == 64
    assert not list(folder.glob("*.sim.h5")), "the simulation's HDF5 is not kept"
    assert "lines 2 Jy" in (sim / "SPW-25_NGC_1.log").read_text()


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
    except FileNotFoundError:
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
