"""``almasim image alma-selfcal`` and ``image-from-ms --alma-selfcal`` (MADIV-28)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from almasim import cli
from almasim.cli import image as cli_image
from almasim.services.imaging.selfcal import alma_replay as replay
from almasim.services.runtime import child as runtime_child
from almasim.services.runtime import env as runtime_env

runner = CliRunner()

SELFCAL_LOG = "# hif_selfcal()\n#\ngaincal(vis='a_targets.ms', caltable='t.g')\n"


def _output(result) -> str:
    """The CLI's output without Rich's colours and panel borders."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).replace("│", " ").split())


def _uid(number: int) -> str:
    return f"uid://A001/X1/X{number}"


def _folder(number: int) -> str:
    return f"2023.1.00001.S/member.uid___A001_X1_X{number}"


def _tree(root: Path, members: dict[int, dict]) -> Path:
    """A delivery tree: each member's two execution blocks in ``ous_index.csv``, and
    its pipeline log. ``calibrated``: how many of its blocks have a calibrated MS."""
    rows = []
    for number, member in members.items():
        folder = root / _folder(number)
        (folder / "log").mkdir(parents=True)
        (folder / "log" / "pipeline.casa_commands.log").write_text(member.get("log", SELFCAL_LOG))
        for k in range(2):
            eb = f"uid___A002_X{number}_X{k}"
            rows.append(
                {
                    "eb_uid": eb,
                    "member_ous_uid": _uid(number),
                    "member_folder": _folder(number),
                    "alma_calibrated": "yes",
                    "calibrated_ms": f"/cal/{eb}.ms" if k < member.get("calibrated", 2) else "",
                }
            )
    with (root / "ous_index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def _fake_replays(monkeypatch, tmp_path, failing=()):
    """Replays that record their arguments instead of starting CASA."""
    calls = []

    def fake_child(target, kwargs, *, what, env, timeout=None, log_path=None):
        calls.append({"target": target, "timeout": timeout, "log_path": log_path, **kwargs})
        if any(name in kwargs["member_folder"] for name in failing):
            raise RuntimeError("gaincal failed")
        blocks = {
            eb: [{"gaintable": [f"{eb}_p.g", "all_p.g"]}] for eb in list(kwargs["calibrated"])[:1]
        }
        return {"execution_blocks": blocks}

    monkeypatch.setattr(runtime_child, "call_in_child", fake_child)
    monkeypatch.setattr(runtime_env, "casa_environment", lambda: {})
    monkeypatch.setattr(
        cli_image, "_prepare_selfcal_casa_data", lambda out, root: tmp_path / "casa-data"
    )
    return calls


@pytest.mark.unit
def test_alma_selfcal_replays_each_complete_member_the_pipeline_self_calibrated(
    tmp_path, monkeypatch
):
    root = _tree(
        tmp_path / "tree",
        {
            1: {},
            2: {"calibrated": 1},
            3: {"log": "# hif_makeimlist()\n"},
            4: {},
        },
    )
    done = root / _folder(4) / "images" / replay.FOLDER
    done.mkdir(parents=True)
    (done / replay.APPLY_FILE).write_text("{}")
    calls = _fake_replays(monkeypatch, tmp_path)

    result = runner.invoke(cli.app, ["image", "alma-selfcal", str(root), "--timeout", "600"])

    assert result.exit_code == 0, result.output
    output = _output(result)
    out = root / _folder(1) / "images" / replay.FOLDER
    assert f"{_uid(1)}: replaying hif_selfcal into" in output
    assert f"{_uid(1)}: 1 of 2 execution blocks self-calibrated, 2 table(s)" in output
    assert f"{_uid(2)}: not every execution block has a calibrated MS; skipped" in output
    assert _uid(3) not in output, "a member the pipeline did not self-calibrate is not named"
    assert f"{_uid(4)}: already replayed" in output
    assert "Replayed 1 member(s); 2 skipped, 0 failed." in output
    (call,) = calls
    assert call["target"].endswith("alma_replay:replay_member")
    assert call["member_folder"] == str(root / _folder(1)) and call["out_dir"] == str(out)
    assert call["calibrated"] == {
        "uid___A002_X1_X0": "/cal/uid___A002_X1_X0.ms",
        "uid___A002_X1_X1": "/cal/uid___A002_X1_X1.ms",
    }
    assert call["casa_data"] == str(tmp_path / "casa-data") and call["keep_work"] is False
    assert call["timeout"] == 600.0 and call["log_path"] == out / "alma-selfcal.log"


@pytest.mark.unit
def test_alma_selfcal_writes_to_an_output_folder_and_reports_a_failed_member(tmp_path, monkeypatch):
    root = _tree(tmp_path / "tree", {1: {}, 4: {}, 5: {}})
    index = tmp_path / "index" / "ous_index.csv"
    index.parent.mkdir()
    (root / "ous_index.csv").rename(index)
    for number in (1, 4, 5):  # the member folders are relative to the index
        (index.parent / _folder(number)).parent.mkdir(parents=True, exist_ok=True)
        (root / _folder(number)).rename(index.parent / _folder(number))
    done = tmp_path / "out" / "member.uid___A001_X1_X4" / replay.FOLDER
    done.mkdir(parents=True)
    (done / replay.APPLY_FILE).write_text("{}")
    calls = _fake_replays(monkeypatch, tmp_path, failing=("X1_X5",))

    result = runner.invoke(
        cli.app,
        ["image", "alma-selfcal", str(root), "--ous-index", str(index)]
        + ["--output", str(tmp_path / "out"), "--overwrite", "--keep-work"]
        + ["--member", _uid(4), "--member", _uid(5)],
    )

    assert result.exit_code == 1, result.output
    output = _output(result)
    assert _uid(1) not in output, "only the members asked for"
    assert f"{_uid(5)}: FAILED: gaincal failed" in output
    assert "Replayed 1 member(s); 0 skipped, 1 failed." in output
    # --overwrite replays a member that has a replay, into the output's member folder.
    assert [c["out_dir"] for c in calls] == [
        str(done),
        str(tmp_path / "out" / "member.uid___A001_X1_X5" / replay.FOLDER),
    ]
    assert all(c["keep_work"] for c in calls)


@pytest.mark.unit
def test_alma_selfcal_needs_the_trees_index(tmp_path):
    result = runner.invoke(cli.app, ["image", "alma-selfcal", str(tmp_path)])
    assert result.exit_code == 2
    assert "pass --ous-index" in _output(result)


@pytest.mark.unit
def test_selfcal_casa_data_is_the_given_folder_or_the_outputs_own(tmp_path, monkeypatch):
    from almasim.services.casa import environment, runtime_data

    configured, ensured = [], []
    monkeypatch.setattr(
        environment,
        "configure_casa_environment",
        lambda work, data, workspace_root=None: configured.append((work, data)),
    )
    monkeypatch.setattr(
        runtime_data, "ensure_casa_runtime_data", lambda data, logger_fn=None: ensured.append(data)
    )

    assert cli_image._prepare_selfcal_casa_data(tmp_path, None) == tmp_path / ".casa-data"
    assert cli_image._prepare_selfcal_casa_data(tmp_path, tmp_path / "d") == tmp_path / "d"
    assert ensured == [tmp_path / ".casa-data", tmp_path / "d"]
    assert configured[0] == (tmp_path / ".casa-work", tmp_path / ".casa-data")


@pytest.mark.unit
def test_image_from_ms_alma_selfcal_needs_by_member(tmp_path):
    parameters = tmp_path / "params.csv"
    parameters.write_text("filename\n")
    result = runner.invoke(
        cli.app,
        ["image", "image-from-ms", str(parameters), str(tmp_path / "out"), "--alma-selfcal"],
    )
    assert result.exit_code == 2
    assert "--alma-selfcal needs --by-member" in _output(result)


@pytest.mark.unit
def test_an_apply_file_of_a_replay_reads_back(tmp_path):
    # What the command reports is what image-from-ms later reads.
    folder = tmp_path / replay.FOLDER
    folder.mkdir()
    (folder / replay.APPLY_FILE).write_text(
        json.dumps({"execution_blocks": {"eb": [{"field": "A, B", "gaintable": ["t.g"]}]}})
    )
    assert replay.entries_for(folder / replay.APPLY_FILE, "eb", "C") == []
    assert replay.entries_for(folder / replay.APPLY_FILE, "eb", "B")[0]["gaintable"] == [
        str(folder / "t.g")
    ]
