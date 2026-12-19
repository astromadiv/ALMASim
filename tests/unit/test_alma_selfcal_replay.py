"""Replay of the ALMA pipeline's self-calibration from its CASA commands log (MADIV-28)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from almasim.services.imaging.selfcal import alma_replay as replay
from almasim.services.imaging.wsclean_plan import member_selfcal

EB1, EB2 = "uid___A002_X1_X2", "uid___A002_X3_X4"

# The shape of a member's casa_commands.log around hif_selfcal (AS 209,
# uid://A001/X3621/X2b6c), its lines wrapped at 80 columns as the pipeline's are.
LOG = f"""# hif_mstransform()
#
# No comment registered for hif_mstransform
#
mstransform(vis='{EB1}.ms',
            outputvis='{EB1}_targets.ms', field='AS_209',
            spw='25,27', intent='OBSERVE_TARGET#ON_SOURCE',
            datacolumn='corrected', reindex=False)
mstransform(vis='{EB2}.ms', outputvis='{EB2}_targets.ms', field='AS_209',
            spw='25,27', datacolumn='corrected', reindex=False)

# hifa_flagtargets()
#
flagdata(vis='{EB1}_targets.ms', mode='list',
         inpfile='{EB1}.flagtargetscmds.txt', action='apply', flagbackup=False)

# hif_selfcal()
#
# Run self-calibration using the science target visibilities.
#
flagmanager(vis='{EB1}_targets.ms', mode='save',
            versionname='before_hif_selfcal')
flagdata(vis='{EB1}_targets.ms', mode='manual', spw='25:0~18,27:0~64',
         field='AS_209')
mstransform(vis='{EB1}_targets.ms', outputvis='{EB1}_targets.ms',
            field='AS_209', datacolumn='data', chanaverage=True, chanbin=[120, 16])
mstransform(vis='{EB2}_targets.ms', outputvis='{EB2}_targets.ms',
            field='AS_209', datacolumn='data', chanaverage=True, chanbin=[120, 16])
flagmanager(vis='{EB1}_targets.ms', mode='restore',
            versionname='before_hif_selfcal')
flagmanager(vis='{EB1}_targets.ms', mode='save',
            versionname='selfcal_starting_flags')
tclean(vis=['{EB1}_targets.ms',
       '{EB2}_targets.ms'], field='AS_209',
       imagename='Target_AS_209_Band_7_inf_EB_0', phasecenter='ICRS 16:49:15.2906
       -014.22.09.223', usemask='auto-
       multithresh', niter=0, savemodel='modelcolumn', parallel=True)
gaincal(vis='{EB1}_targets.ms',
        caltable='Target_AS_209_{EB1}_targets.ms_Band_7_inf_EB_0_p.g',
        field='AS_209', spw='25,27', solint='inf', combine='scan', calmode='p')
rmtree(path='test_inf_EB.g')
move(src='test_inf_EB.g',
     dst='Target_AS_209_{EB2}_targets.ms_Band_7_inf_EB_0_p.g')
copytree(src='a.image', dst='b.image')
applycal(vis='{EB1}_targets.ms', field='AS_209', spw='25,27',
         gaintable=['Target_AS_209_{EB1}_targets.ms_Band_7_inf_EB_0_p.g'],
         interp=['linearPD'], spwmap=[[]], calwt=[False], applymode='calflag')
applycal(vis='{EB1}_targets.ms', field='AS_209', spw='25,27',
         gaintable=['Target_AS_209_{EB1}_targets.ms_Band_7_inf_EB_0_p.g',
         'Target_AS_209_{EB1}_targets.ms_Band_7_inf_1_p.g'],
         interp=['linearPD', 'linearPD'], spwmap=[[], [0, 1, 25, 25]],
         calwt=[False], applymode='calflag')
applycal(vis='{EB2}_targets.ms', field='AS_209', spw='25,27',
         gaintable=['Target_AS_209_{EB2}_targets.ms_Band_7_inf_EB_0_p.g'],
         applymode='calflag')
tclean(vis=['{EB1}_targets.ms', '{EB2}_targets.ms'],
       imagename='Target_AS_209_Band_7_final', datacolumn='corrected',
       parallel=True)
flagdata(vis='{EB1}_targets.ms', mode='summary')
applycal(vis='{EB1}_targets.ms', field='AS_209', docallib=True,
         callib='{EB1}_targets.ms.s40.1.callibrary', applymode='calflag')
flagdata(vis='{EB1}_targets.ms', mode='summary')
applycal(vis='{EB1}_targets_line.ms', field='AS_209', docallib=True,
         callib='{EB1}_targets_line.ms.s40.2.callibrary', applymode='calflag')

# hif_makeimlist(specmode='mfs', datatype='selfcal')
"""


@pytest.mark.unit
def test_the_log_parses_into_stages_and_rejoins_wrapped_strings():
    stages = replay.parse_casa_commands(LOG)
    assert [s.name for s in stages] == [
        "hif_mstransform",
        "hifa_flagtargets",
        "hif_selfcal",
        "hif_makeimlist",
    ]
    calls = replay.stage_calls(stages, "hif_selfcal")
    tclean = next(c for c in calls if c.task == "tclean")
    # A word broken at its hyphen joins without a space, one broken at a space with one.
    assert tclean.kwargs["usemask"] == "auto-multithresh"
    assert tclean.kwargs["phasecenter"] == "ICRS 16:49:15.2906 -014.22.09.223"
    assert tclean.kwargs["vis"] == [f"{EB1}_targets.ms", f"{EB2}_targets.ms"]
    assert next(c for c in calls if c.task == "rmtree").kwargs == {"path": "test_inf_EB.g"}
    assert (
        tclean.line
        == LOG.splitlines().index(
            next(line for line in LOG.splitlines() if line.startswith("tclean("))
        )
        + 1
    )


@pytest.mark.unit
def test_a_numpy_scalar_argument_is_read_as_its_value():
    # Newer pipelines log a NumPy scalar by its repr (uid://A001/X362b/Xac7).
    stages = replay.parse_casa_commands(
        "# hif_selfcal()\n#\n"
        f"gaincal(vis='{EB1}_targets.ms', caltable='a.g', minsnr=np.float64(2.0),\n"
        "        gaintype=np.str_('G'), spwmap=[numpy.int64(25)])\n"
    )
    (call,) = replay.stage_calls(stages, "hif_selfcal")
    assert call.kwargs["gaintype"] == "G"
    assert call.kwargs["minsnr"] == 2.0
    assert call.kwargs["spwmap"] == [25]


@pytest.mark.unit
def test_the_plan_runs_each_call_where_the_pipeline_did(tmp_path):
    template = tmp_path / f"{EB1}.flagtargetstemplate.txt"
    template.write_text("# none of these\nmode='manual' antenna='DA41'\n")
    calibrated = {EB1: "/cal/a.ms.split.cal", EB2: "/cal/b.ms.split.cal"}
    plan = replay.plan_replay(
        replay.parse_casa_commands(LOG), calibrated, tmp_path / "w", {EB1: str(template)}
    )
    targets, scratch = str(tmp_path / "w" / "targets"), str(tmp_path / "w" / "selfcal")
    first = plan.actions[0]
    # The targets come from the calibrated MS's DATA, the pipeline's CORRECTED_DATA.
    assert first.task == "mstransform" and first.kwargs["vis"] == calibrated[EB1]
    assert first.kwargs["outputvis"] == f"{targets}/{EB1}_targets.ms"
    assert first.kwargs["datacolumn"] == "data"
    flags = plan.actions[2]
    assert flags.task == "flagdata" and flags.kwargs["inpfile"] == ["mode='manual' antenna='DA41'"]
    assert plan.notes == [f"{EB1}: 1 target flagging command(s)"]

    selfcal = plan.actions[3:]
    vis = [(a.task, a.kwargs.get("vis"), a.kwargs.get("versionname")) for a in selfcal]
    # Before the averaging, and the restore of the flags saved then: the full data.
    assert vis[0] == ("flagmanager", f"{targets}/{EB1}_targets.ms", "before_hif_selfcal")
    assert vis[1][1] == f"{targets}/{EB1}_targets.ms"
    assert selfcal[2].kwargs["outputvis"] == f"{scratch}/{EB1}_targets.ms"
    assert vis[4] == ("flagmanager", f"{targets}/{EB1}_targets.ms", "before_hif_selfcal")
    # After it: the averaged copies in the self-calibration's own folder.
    assert vis[5] == ("flagmanager", f"{scratch}/{EB1}_targets.ms", "selfcal_starting_flags")
    tclean = next(a for a in selfcal if a.task == "tclean")
    assert tclean.kwargs["vis"] == [f"{scratch}/{EB1}_targets.ms", f"{scratch}/{EB2}_targets.ms"]
    assert tclean.kwargs["parallel"] is False and tclean.cwd == scratch
    assert next(a for a in selfcal if a.task == "move").kwargs["src"] == "test_inf_EB.g"
    # The final image, the summaries and the final application are not replayed.
    assert not any(str(a.kwargs.get("imagename", "")).endswith("_final") for a in selfcal)
    assert sum(a.task == "flagdata" for a in selfcal) == 1
    assert not any(a.kwargs.get("docallib") for a in selfcal)
    assert plan.finally_applied == [EB1]


@pytest.mark.unit
def test_the_recipe_is_the_last_applycal_of_each_block_the_pipeline_applied(tmp_path):
    plan = replay.plan_replay(replay.parse_casa_commands(LOG), {EB1: "a", EB2: "b"}, tmp_path / "w")
    recipe = replay.apply_recipe(plan)
    # EB2's tables were never applied to its data (no final applycal): no recipe.
    assert list(recipe) == [EB1]
    (entry,) = recipe[EB1]
    assert entry["gaintable"] == [
        f"Target_AS_209_{EB1}_targets.ms_Band_7_inf_EB_0_p.g",
        f"Target_AS_209_{EB1}_targets.ms_Band_7_inf_1_p.g",
    ]
    assert entry["spwmap"] == [[], [0, 1, 25, 25]] and entry["field"] == "AS_209"


@pytest.mark.unit
def test_a_windows_spwmap_points_at_the_table_window_it_took():
    # Window 27 of a table solved over all windows together (combine='spw') takes
    # window 25's solutions; without a map a window takes its own.
    maps = [[], [0, 1, 2, 3] + list(range(4, 25)) + [25, 26, 25]]
    assert replay.window_spwmap(maps, 2, 27) == [[27], [25]]
    assert replay.window_spwmap([], 3, 25) == [[25], [25], [25]]
    # One flat list maps every table's windows (uid://A001/X3621/X149d's).
    flat = list(range(27)) + [25, 28, 25]
    assert replay.window_spwmap(flat, 1, 29) == [[25]]
    assert replay.window_spwmap(flat, 2, 28) == [[28], [28]]


@pytest.mark.unit
def test_a_task_drops_the_arguments_its_casa_does_not_take():
    def tclean(vis, imagename, parallel=False):
        return None

    kept, dropped = replay._known(tclean, {"vis": "a", "imagename": "b", "fullsummary": True})
    assert kept == {"vis": "a", "imagename": "b"} and dropped == ["fullsummary"]


def _replay_folder(root: Path) -> Path:
    folder = root / "images" / replay.FOLDER
    folder.mkdir(parents=True)
    (folder / replay.APPLY_FILE).write_text(
        json.dumps(
            {
                "execution_blocks": {
                    EB1: [{"field": "AS_209", "gaintable": ["t1.g"], "spwmap": []}],
                    EB2: [{"field": "Other", "gaintable": ["t2.g"], "spwmap": []}],
                }
            }
        )
    )
    return folder


@pytest.mark.unit
def test_a_member_row_finds_its_replay_and_each_blocks_entries(tmp_path):
    member = tmp_path / "proj" / "member.uid___A001_X1_X2"
    folder = _replay_folder(member)
    row = pd.Series(
        {
            "member_folder": "proj/member.uid___A001_X1_X2",
            "member_ous_uid": "uid://A001/X1/X2",
            "field_name": "AS_209",
            "member_windows": json.dumps(
                [[f"/cal/{EB1}.ms.split.cal", 25, [3]], [f"/cal/{EB2}.ms.split.cal", 25, [3]]]
            ),
        }
    )
    entries = member_selfcal(row, tmp_path / "out", tmp_path)
    assert entries is not None
    assert entries[EB1][0]["gaintable"] == [str(folder / "t1.g")]
    assert entries[EB2] == []  # its tables are of another field
    # No replay anywhere: None, and the member is combined as it is.
    assert member_selfcal(row, tmp_path / "out", tmp_path / "elsewhere") is None
    # A replay written to an output folder (a member whose images/ is not writable).
    written = tmp_path / "out" / "member.uid___A001_X1_X2" / replay.FOLDER
    written.mkdir(parents=True)
    (written / replay.APPLY_FILE).write_text(json.dumps({"execution_blocks": {}}))
    found = replay.find_apply_file(None, "uid://A001/X1/X2", tmp_path / "out")
    assert found == written / replay.APPLY_FILE


@pytest.mark.unit
def test_a_copy_of_an_image_product_tclean_did_not_write_is_skipped(tmp_path):
    (tmp_path / "test_inf_EB.g").mkdir()
    logged = []
    replay.run_actions(
        [
            replay.Action(
                "copytree", {"src": "a_post.gridwt", "dst": "b.gridwt"}, 1, str(tmp_path)
            ),
            replay.Action("move", {"src": "test_inf_EB.g", "dst": "t.g"}, 2, str(tmp_path)),
        ],
        tasks=None,
        log=logged.append,
    )
    assert (tmp_path / "t.g").is_dir() and not (tmp_path / "b.gridwt").exists()
    assert logged[0] == "line 1 copytree: no a_post.gridwt, skipped"


@pytest.mark.unit
def test_a_log_line_that_is_not_a_plain_call_is_refused():
    with pytest.raises(ValueError, match="line 3: not a call"):
        replay.parse_casa_commands("# hif_selfcal()\n#\nmaker(1)(vis='a.ms')\n")
    with pytest.raises(ValueError, match="line 3: a call that does not end"):
        replay.parse_casa_commands("# hif_selfcal()\n#\ngaincal(vis='a.ms',\n")
    # An argument that is a call of anything but NumPy has no value to read.
    with pytest.raises(ValueError):
        replay.parse_casa_commands("# hif_selfcal()\n#\ngaincal(vis=other('a.ms'))\n")


@pytest.mark.unit
def test_the_plan_takes_only_the_calls_that_make_and_flag_the_targets(tmp_path):
    log = (
        "# hif_mstransform()\n#\n"
        f"listobs(vis='{EB1}.ms')\n"
        f"mstransform(vis='{EB1}.ms', outputvis='{EB1}_targets.ms', datacolumn='data')\n"
        "# hifa_flagtargets()\n#\n"
        f"flagdata(vis='{EB1}_targets.ms', mode='summary')\n"
        f"flagdata(vis='{EB1}_targets.ms', mode='list', inpfile='cmds.txt')\n"
    )
    stages = replay.parse_casa_commands(log)
    plan = replay.plan_replay(stages, {EB1: "/cal/a.ms"}, tmp_path)
    # Without a template there is nothing to flag, and the note says so.
    assert [a.task for a in plan.actions] == ["mstransform"]
    assert plan.actions[0].kwargs["datacolumn"] == "data"
    assert plan.notes == [f"{EB1}: 0 target flagging command(s)"]
    with pytest.raises(ValueError, match=f"no calibrated MS of {EB1}"):
        replay.plan_replay(stages, {EB2: "/cal/b.ms"}, tmp_path)


@pytest.mark.unit
def test_a_task_whose_arguments_cannot_be_read_gets_them_all():
    class Opaque:
        __signature__ = "not a signature"

        def __call__(self, **kwargs):
            return None

    def any_keyword(vis, **kwargs):
        return None

    kwargs = {"vis": "a", "fullsummary": True}
    assert replay._known(Opaque(), kwargs) == (kwargs, [])
    assert replay._known(any_keyword, kwargs) == (kwargs, [])


class _Tasks:
    """CASA tasks that record their calls; gaincal writes its table's folder."""

    def __init__(self, gaincal_result=None):
        self.calls = []
        self.gaincal_result = gaincal_result

    def mstransform(self, vis, outputvis, datacolumn="data"):
        self.calls.append(("mstransform", vis, outputvis))
        Path(outputvis).mkdir()

    def gaincal(self, vis, caltable):
        self.calls.append(("gaincal", vis, caltable))
        Path(caltable).mkdir()
        return self.gaincal_result

    def applycal(self, **kwargs):
        self.calls.append(("applycal", kwargs))


@pytest.mark.unit
def test_actions_run_in_their_folder_with_the_arguments_this_casa_takes(tmp_path):
    scratch = tmp_path / "selfcal"
    stale = tmp_path / "targets" / "a.ms"
    (stale / "old").mkdir(parents=True)
    (scratch / "a.image").mkdir(parents=True)
    (scratch / "b.image" / "stale").mkdir(parents=True)
    (scratch / "gone.g").mkdir()
    tasks, logged = _Tasks(), []
    replay.run_actions(
        [
            # A target MS left by an earlier attempt is made again.
            replay.Action("mstransform", {"vis": "/cal/a.ms", "outputvis": str(stale)}, 1),
            replay.Action(
                "gaincal", {"vis": "a.ms", "caltable": "t.g", "newer": 1}, 2, str(scratch)
            ),
            replay.Action("rmtree", {"path": "gone.g"}, 3, str(scratch)),
            replay.Action("copytree", {"src": "a.image", "dst": "b.image"}, 4, str(scratch)),
        ],
        tasks,
        logged.append,
    )
    assert stale.is_dir() and not (stale / "old").exists()
    assert (scratch / "t.g").is_dir(), "the table is written in the action's folder"
    assert not (scratch / "gone.g").exists()
    assert (scratch / "b.image").is_dir() and not (scratch / "b.image" / "stale").exists()
    assert "line 2 gaincal: not in this CASA: newer" in logged
    assert logged[-1] == "line 4 copytree done"
    assert Path.cwd() != scratch

    with pytest.raises(RuntimeError, match="line 7: gaincal failed"):
        replay.run_actions(
            [replay.Action("gaincal", {"vis": "a.ms", "caltable": "u.g"}, 7, str(scratch))],
            _Tasks(gaincal_result=False),
            logged.append,
        )


def _member_with_log(root: Path, log: str, name: str = "member.uid___A001_X1_X2") -> Path:
    member = root / name
    (member / "log").mkdir(parents=True)
    (member / "log" / "pipeline.casa_commands.log").write_text(log)
    return member


@pytest.mark.unit
def test_the_weblog_gives_each_blocks_target_flagging_template(tmp_path):
    import io
    import tarfile

    member = tmp_path / "member"
    (member / "qa").mkdir(parents=True)
    with tarfile.open(member / "qa" / "member.weblog.tgz", "w:gz") as archive:
        folder = tarfile.TarInfo("pipeline/html")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name, text in (
            (f"pipeline/html/{EB1}.flagtargetstemplate.txt", b"mode='manual' antenna='DA41'\n"),
            ("pipeline/html/index.html", b"<html/>"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(text)
            archive.addfile(info, io.BytesIO(text))

    found = replay.weblog_flag_templates(member, tmp_path / "flags")

    assert found == {EB1: str(tmp_path / "flags" / f"{EB1}.flagtargetstemplate.txt")}
    assert replay._flag_commands(found[EB1]) == ["mode='manual' antenna='DA41'"]


@pytest.mark.unit
def test_a_members_commands_log_is_the_one_with_the_self_calibration(tmp_path):
    member = _member_with_log(tmp_path, "# hif_makeimlist()\n")
    assert replay.casa_commands_log(member) is None
    (member / "log" / "z.casa_commands.log").write_text("# hif_selfcal()\n")
    assert replay.casa_commands_log(member) == member / "log" / "z.casa_commands.log"


SHORT_LOG = f"""# hif_mstransform()
#
mstransform(vis='{EB1}.ms', outputvis='{EB1}_targets.ms', datacolumn='corrected')
# hif_selfcal()
#
mstransform(vis='{EB1}_targets.ms', outputvis='{EB1}_targets.ms', datacolumn='data')
gaincal(vis='{EB1}_targets.ms', caltable='T_{EB1}_p.g')
applycal(vis='{EB1}_targets.ms', field='AS_209', gaintable=['T_{EB1}_p.g'],
         interp=['linearPD'], spwmap=[[]], calwt=[False], applymode='calflag')
applycal(vis='{EB1}_targets.ms', field='AS_209', docallib=True, callib='x.callibrary')
"""


@pytest.mark.unit
@pytest.mark.parametrize("keep_work", [False, True])
def test_a_replay_keeps_the_applied_tables_and_how_they_were_applied(
    tmp_path, monkeypatch, keep_work
):
    from almasim.services import casa as casa_module
    from almasim.services.imaging.selfcal import casa_ops

    tasks = _Tasks()
    configured = []
    monkeypatch.setattr(casa_module, "tasks", lambda: tasks)
    monkeypatch.setattr(casa_ops, "_configure_casa", lambda *a: configured.append(a))
    member = _member_with_log(tmp_path, SHORT_LOG)
    out = tmp_path / "out"
    (out / "work" / "stale").mkdir(parents=True)
    log_file = tmp_path / "replay.log"

    result = replay.replay_member(
        str(member),
        {EB1: "/cal/a.ms", EB2: "/cal/b.ms"},
        str(out),
        "/casa-data",
        str(log_file),
        keep_work=keep_work,
    )

    assert configured == [("/casa-data", str(log_file))]
    assert (out / f"T_{EB1}_p.g").is_dir(), "the applied table is kept"
    assert (out / "work").exists() is keep_work
    assert not (out / "work" / "stale").exists(), "an earlier attempt's work is not reused"
    written = json.loads((out / replay.APPLY_FILE).read_text())
    assert written == result
    (entry,) = result["execution_blocks"][EB1]
    assert entry["gaintable"] == [f"T_{EB1}_p.g"] and entry["interp"] == ["linearPD"]
    assert result["not_applied"] == [EB2]
    assert "[alma-selfcal] line 7 gaincal done" in log_file.read_text()
    # The targets are made from the calibrated MS, the tables in the replay's own folder.
    assert tasks.calls[0][:2] == ("mstransform", "/cal/a.ms")
    assert tasks.calls[2] == (
        "gaincal",
        str(out / "work" / "selfcal" / f"{EB1}_targets.ms"),
        f"T_{EB1}_p.g",
    )


@pytest.mark.unit
def test_a_member_without_self_calibration_has_nothing_to_replay(tmp_path):
    member = _member_with_log(tmp_path, "# hif_makeimlist()\n")
    with pytest.raises(RuntimeError, match="no hif_selfcal in its casa_commands.log"):
        replay.replay_member(str(member), {}, str(tmp_path / "out"), "/casa", "/log")


@pytest.mark.unit
def test_the_entries_are_applied_to_the_one_window_with_its_own_spwmap():
    tasks = _Tasks()
    replay.apply_selfcal(
        tasks,
        "spw27.ms",
        [
            {
                "field": "AS_209",
                "gaintable": ["/r/a.g", "/r/b.g"],
                "interp": ["linearPD", "linearPD"],
                "spwmap": [[], [0] * 27 + [25]],
                "calwt": [False],
                "applymode": "calonly",
            },
            {"gaintable": ["/r/c.g"]},
        ],
        27,
    )
    (_, first), (_, second) = tasks.calls
    assert first["vis"] == "spw27.ms" and first["gaintable"] == ["/r/a.g", "/r/b.g"]
    assert first["spwmap"] == [[27], [25]] and first["applymode"] == "calonly"
    assert first["flagbackup"] is False
    # An entry that says nothing more is applied as CASA would by default.
    assert second["field"] == "" and second["spwmap"] == [[27]]
    assert second["applymode"] == "calflag" and second["calwt"] == [False]


@pytest.mark.unit
def test_a_row_without_a_member_folder_finds_a_replay_in_the_output(tmp_path):
    written = tmp_path / "out" / "member.uid___A001_X1_X2" / replay.FOLDER
    written.mkdir(parents=True)
    (written / replay.APPLY_FILE).write_text(
        json.dumps({"execution_blocks": {EB1: [{"gaintable": ["t.g"]}]}})
    )
    row = pd.Series(
        {
            "member_folder": float("nan"),
            "member_ous_uid": "uid://A001/X1/X2",
            "field_name": "AS_209",
            "member_windows": json.dumps([[f"/cal/{EB1}.ms.split.cal", 25, [3]]]),
        }
    )
    entries = member_selfcal(row, tmp_path / "out", tmp_path)
    # An entry without a field is every field's.
    assert entries == {EB1: [{"gaintable": [str(written / "t.g")]}]}
