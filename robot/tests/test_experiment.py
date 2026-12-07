"""robot/experiment.py and robot/experiment_summary.py: what an experiment writes, and the results."""
from __future__ import annotations

import csv
import dataclasses
import json

import numpy as np
import pytest

from robot import experiment as ex
from robot import experiment_summary as summary
from robot.frame_selection import Snapshot
from robot.pick_sequence import grasp_pose, grasp_z_for, gripper_rz_deg
from synthetic import Intrinsics, ScriptedKeys, make_target

INTR = Intrinsics(width=32, height=24, fx=30.0, fy=31.0, ppx=15.5, ppy=11.5)


def write_gt(path, rows) -> str:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "x_mm", "y_mm", "axis_deg"])
        writer.writerows(rows)
    return str(path)


def snapshot(targets, with_frame=True) -> Snapshot:
    image = np.full((24, 32, 3), 128, np.uint8)
    metres = np.full((24, 32), 0.8) if with_frame else None
    return Snapshot(42, image.copy(), targets, ["paper: no depth"],
                    image=image if with_frame else None, metres=metres,
                    intrinsics=INTR if with_frame else None)


def read(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# =============================================================================
# ground truth
# =============================================================================
def test_ground_truth_reads_with_and_without_an_axis(tmp_path):
    rows = ex.read_ground_truth(write_gt(tmp_path / "gt.csv", [["metal", 400, 100, 30],
                                                                ["glass", 500, -50, ""]]))
    assert rows == [ex.GroundTruth("metal", 400.0, 100.0, 30.0),
                    ex.GroundTruth("glass", 500.0, -50.0, None)]


def test_a_ground_truth_file_without_positions_is_refused(tmp_path):
    path = tmp_path / "gt.csv"
    path.write_text("class,x\nmetal,1\n")
    with pytest.raises(SystemExit, match="missing x_mm, y_mm"):
        ex.read_ground_truth(path)


@pytest.mark.parametrize("measured, truth, error", [(10, 20, 10), (170, 10, 20), (0, 90, 90),
                                                    (None, 10, None), (10, None, None)])
def test_axis_error_is_between_undirected_axes(measured, truth, error):
    assert ex.axis_error_deg(measured, truth) == (None if error is None else pytest.approx(error))


def test_a_target_matches_the_nearest_ground_truth_of_its_own_class():
    truths = [ex.GroundTruth("glass", 400, 100, None), ex.GroundTruth("metal", 450, 100, None),
              ex.GroundTruth("metal", 405, 100, None)]
    found = ex.match(make_target(cls=1, base=(400, 100, 50)), truths, set())
    assert found == (2, truths[2])
    assert ex.match(make_target(cls=1, base=(400, 100, 50)), truths, {1, 2}) is None
    assert ex.match(make_target(cls=1, base=(900, 100, 50)), truths, set()) is None


# =============================================================================
# one experiment on disk
# =============================================================================
def test_an_experiment_writes_the_snapshot_targets_picks_and_cloud(tmp_path):
    gt = write_gt(tmp_path / "gt.csv", [["metal", 410, 100, 40], ["plastic", 600, 0, ""]])
    targets = [make_target(cls=1, base=(400, 100, 50), base_axis_deg=30.0),
               make_target(cls=0, base=(300, 0, 60))]
    log = ex.ExperimentLog("sep2 test", {"source": "camera"}, root=tmp_path / "exp", ground_truth=gt)
    assert log.dir.name.endswith("_sep2_test")
    log.snapshot(snapshot(targets), np.eye(4))
    log.pick(1, targets[0], True, "success")
    log.pick(2, targets[1], False, "not run")
    log.finish(1)

    files = {path.name for path in log.dir.iterdir()}
    assert files == {"meta.json", "snapshot.png", "targets.csv", "picks.csv",
                     "scene_cloud.ply", "scene_cloud.pts", "cycles",
                     # per pick: the detector's picture, and the same with the grasp drawn on it
                     "001_metal_1.png", "001_metal_1_grasping.png",
                     "002_glass_2.png", "002_glass_2_grasping.png"}
    # Cycle 1's own copies live under cycles/, and the root ones are that same first frame.
    assert {path.name for path in (log.dir / "cycles" / "001").iterdir()} == \
        {"snapshot.png", "scene_cloud.ply"}

    rows = read(log.dir / "targets.csv")
    assert [row["class"] for row in rows] == ["metal", "glass"]
    assert float(rows[0]["err_xy_mm"]) == pytest.approx(10.0)
    assert float(rows[0]["err_axis_deg"]) == pytest.approx(10.0)
    assert rows[1]["err_xy_mm"] == ""                                  # no glass in the ground truth
    assert float(rows[0]["grasp_z_mm"]) == grasp_z_for(targets[0])
    assert float(rows[0]["rz_deg"]) == pytest.approx(gripper_rz_deg(30.0))
    pose = grasp_pose(targets[0])                                       # the end effector at the grasp
    for column in ("tcp_q1", "tcp_q2", "tcp_q3", "tcp_q4", "tcp_rz_deg", "tcp_rx_deg"):
        assert float(rows[0][column]) == pytest.approx(pose[column], abs=0.01)
    assert float(rows[0]["approach_z_mm"]) == pytest.approx(pose["approach_z_mm"])
    assert rows[0]["u_px"] != "" and rows[0]["x_cam_mm"] != "" and rows[0]["centroid_on_mask"] in "01"

    picks = read(log.dir / "picks.csv")
    assert [(p["rank"], p["sequence_ran"], p["verdict"]) for p in picks] == \
        [("1", "1", "success"), ("2", "0", "not run")]
    assert float(picks[0]["err_xy_mm"]) == pytest.approx(10.0)

    meta = json.loads((log.dir / "meta.json").read_text())
    assert meta["source"] == "camera" and meta["frame_index"] == 42
    assert meta["n_ground_truth"] == 2 and meta["n_matched"] == 1
    assert meta["unmatched_ground_truth"] == ["plastic"]
    assert meta["completed_sequences"] == 1


def test_no_frame_means_no_cloud(tmp_path):
    log = ex.ExperimentLog("x", {}, root=tmp_path)
    log.snapshot(snapshot([make_target()], with_frame=False), np.eye(4))
    assert not (log.dir / "scene_cloud.ply").exists()


def test_the_verdict_keys():
    assert ex.ask_verdict(ScriptedKeys(waited=["y"])) == "success"
    assert ex.ask_verdict(ScriptedKeys(waited=["n"])) == "fail"
    keys = ScriptedKeys(waited=["x"])
    assert ex.ask_verdict(keys) == "skipped" and keys.asked == ["ynxr"]


def test_recovery_can_be_pressed_at_any_verdict_prompt():
    """'r' is in the allowed set whether or not the run has suggested it: a key that works only
    after three failures is a key an operator cannot rely on."""
    keys = ScriptedKeys(waited=["r"])
    assert ex.ask_verdict(keys) == "recovery" and keys.asked == ["ynxr"]
    suggested = ScriptedKeys(waited=["r"])
    assert ex.ask_verdict(suggested, suggest_recovery=True, tries=3) == "recovery"
    assert suggested.asked == ["ynxr"]


def test_only_the_suggestion_is_gated_on_three_tries(capsys):
    ex.ask_verdict(ScriptedKeys(waited=["n"]))
    assert "NOTE" not in capsys.readouterr().out
    ex.ask_verdict(ScriptedKeys(waited=["n"]), suggest_recovery=True, tries=3)
    out = capsys.readouterr().out
    assert "try 3 at this object" in out and "press 'r'" in out


# =============================================================================
# the summary
# =============================================================================
def run_experiment(root, name, picks, gt_rows=()):
    gt = write_gt(root / f"gt_{name}.csv", gt_rows) if gt_rows else None
    targets = [target for target, _ in picks]
    log = ex.ExperimentLog(name, {"source": "camera"}, root=root / "exp", ground_truth=gt)
    log.snapshot(snapshot(targets, with_frame=False), np.eye(4))
    for rank, (target, verdict) in enumerate(picks, 1):
        log.pick(rank, target, verdict != "not run", verdict)
    log.finish(sum(verdict != "not run" for _, verdict in picks))


def test_the_summary_pools_runs_by_class_and_counts_only_judged_picks(tmp_path):
    metal = lambda x: make_target(cls=1, base=(x, 100, 50))           # noqa: E731
    run_experiment(tmp_path, "a", [(metal(400), "success"), (metal(500), "fail")],
                   gt_rows=[["metal", 403, 104, ""], ["metal", 500, 100, ""], ["glass", 0, 0, ""]])
    run_experiment(tmp_path, "b", [(metal(400), "success"), (make_target(cls=3), "skipped"),
                                   (make_target(cls=0), "not run")])
    runs = summary.load(tmp_path / "exp")
    assert len(runs) == 2

    by_run = {row["experiment"].split("_", 2)[2]: row for row in summary.per_experiment(runs)}
    assert by_run["a"]["success_rate"] == 0.5
    assert by_run["a"]["detection_recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert by_run["b"]["success_rate"] == 1.0 and by_run["b"]["not_run"] == 1

    rows, errors = summary.per_class(runs)
    by_class = {row["class"]: row for row in rows}
    assert by_class["metal"]["success"] == 2 and by_class["metal"]["fail"] == 1
    assert by_class["metal"]["success_rate"] == pytest.approx(0.667, abs=1e-3)
    assert by_class["plastic"]["success_rate"] == ""                  # only a skip: nothing judged
    assert sorted(errors["metal"]) == [0.0, 5.0]
    assert by_class["metal"]["err_xy_max_mm"] == 5.0


def test_the_summary_writes_tables_and_figures(tmp_path):
    run_experiment(tmp_path, "a", [(make_target(cls=1, base=(400, 100, 50)), "success")],
                   gt_rows=[["metal", 403, 104, ""]])
    out = tmp_path / "summary"
    assert summary.main(["--experiments", str(tmp_path / "exp"), "--out", str(out)]) == 0
    assert {path.name for path in out.iterdir()} == {
        "per_experiment.csv", "per_scenario.csv", "per_class.csv", "success_by_class.png",
        "position_error_by_class.png", "all_targets.csv", "all_picks.csv", "statistics.csv"}
    stats = read(out / "statistics.csv")
    conf = [row for row in stats if row["class"] == "all" and row["column"] == "conf"]
    assert len(conf) == 1 and conf[0]["n"] == "1"
    picks = read(out / "all_picks.csv")
    assert picks[0]["experiment"].endswith("_a") and picks[0]["tcp_q3"] != ""


def test_the_summary_refuses_an_empty_folder(tmp_path):
    with pytest.raises(SystemExit, match="no experiments"):
        summary.main(["--experiments", str(tmp_path)])


# =============================================================================
# the hooks in run_picks and robot_trash_picker
# =============================================================================
class StubRobot:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args: self.calls.append((name, args))


def test_run_picks_reports_every_target_to_on_picked():
    from robot.pick_sequence import run_picks
    seen = []
    targets = [make_target(cls=1, base=(400, 100, 50)), make_target(cls=1, base=(450, 100, 50))]
    completed = run_picks(StubRobot(), targets, ScriptedKeys(waited=["c"]),
                          on_picked=lambda rank, target, ran: seen.append((rank, target, ran)))
    assert completed == 2
    assert [(rank, ran) for rank, _, ran in seen] == [(1, True), (2, True)]
    assert seen[1][1] is targets[1]


@pytest.mark.parametrize("argv, message", [
    # --ground-truth no longer needs --experiment: a run is logged either way, and --experiment
    # only names the folder. What is refused now is asking for a folder and for no folder at once.
    (["--no-log", "--ground-truth", "gt.csv"], "contradict each other"),
    (["--no-log", "--experiment", "a"], "contradict each other"),
    (["--no-log", "--experiments-dir", "x"], "contradict each other"),
    (["--mock", "--experiment", "a"], "--experiment means nothing with --mock"),
    (["--mock", "--no-log"], "--no-log means nothing with --mock"),
    (["--mock", "--viz"], "--viz means nothing with --mock"),
    (["--rosbag", "clip", "--keep-stream"], "--keep-stream means nothing with --rosbag"),
])
def test_experiment_flags_that_mean_nothing_are_refused(argv, message, capsys):
    from robot.robot_trash_picker import build_parser, check_args
    parser = build_parser()
    with pytest.raises(SystemExit):
        check_args(parser, parser.parse_args(argv))
    assert message in capsys.readouterr().err


def test_ground_truth_no_longer_needs_an_experiment_name():
    """A run is logged whether or not it was named, so --ground-truth stands on its own."""
    from robot.robot_trash_picker import build_parser, check_args
    parser = build_parser()
    check_args(parser, parser.parse_args(["--ground-truth", "gt.csv"]))     # no SystemExit


# =============================================================================
# the per-grasp record
# =============================================================================
# The sixteen columns picks.csv had before the per-grasp record was added, spelled out so a rename
# or a reorder fails here. experiment_summary.py and any CSV already on disk read by name, and new
# columns go on the end: the append-only contract camera/latency_figures.py names.
OLD_PICK_FIELDS = ["experiment", "rank", "class", "conf", "x_mm", "y_mm", "grasp_z_mm", "rz_deg",
                   "sequence_ran", "verdict", "duration_s",
                   "gt_x_mm", "gt_y_mm", "gt_axis_deg", "err_xy_mm", "err_axis_deg"]


def test_the_first_sixteen_columns_are_untouched_so_an_older_reader_still_parses_the_file():
    assert ex.PICK_FIELDS[:16] == OLD_PICK_FIELDS
    assert len(ex.PICK_FIELDS) > 16, "the per-grasp columns are missing"
    assert len(set(ex.PICK_FIELDS)) == len(ex.PICK_FIELDS), "a column name is repeated"
    assert ex.TARGET_FIELDS[:18] == TARGET_FIELDS_BEFORE


TARGET_FIELDS_BEFORE = ["rank", "class", "conf", "u_px", "v_px", "z_cam_m", "z_source",
                        "x_mm", "y_mm", "z_mm", "axis_deg", "rz_deg", "grasp_z_mm",
                        "gt_x_mm", "gt_y_mm", "gt_axis_deg", "err_xy_mm", "err_axis_deg"]


def logged(tmp_path, targets, picks, intrinsics=None):
    """One run on disk: a snapshot and the given (target, ran, verdict) picks. Returns the log."""
    log = ex.ExperimentLog("rec", {"source": "camera"}, root=tmp_path / "exp")
    log.snapshot(snapshot(targets), np.eye(4))
    for rank, (target, ran, verdict) in enumerate(picks, 1):
        log.pick(rank, target, ran, verdict)
    return log


def test_a_pick_row_carries_the_perceived_centroid_in_pixels_and_millimetres(tmp_path):
    target = make_target(cls=1, base=(400.0, 100.0, 50.0), centroid_px=(17.25, 9.5))
    log = logged(tmp_path, [target], [(target, True, "success")])
    row = read(log.dir / "picks.csv")[0]
    assert (float(row["det_u_px"]), float(row["det_v_px"])) == (17.2, 9.5)
    assert (float(row["det_x_mm"]), float(row["det_y_mm"])) == (400.0, 100.0)
    # Perceived and commanded are the same number today, on purpose: they are different things and
    # the day the planner stops being the identity the two columns diverge.
    assert (float(row["x_mm"]), float(row["y_mm"])) == (400.0, 100.0)


def test_a_pick_row_carries_the_commanded_x_y_z_and_rz(tmp_path):
    target = make_target(cls=1, base=(321.5, -77.2, 123.4), base_axis_deg=30.0)
    log = logged(tmp_path, [target], [(target, True, "success")])
    row = read(log.dir / "picks.csv")[0]
    assert float(row["x_mm"]) == 321.5 and float(row["y_mm"]) == -77.2
    assert float(row["grasp_z_mm"]) == pytest.approx(grasp_z_for(target), abs=0.05)
    assert float(row["rz_deg"]) == pytest.approx(gripper_rz_deg(30.0), abs=0.05)


def test_a_pick_row_carries_the_objects_length_and_width_in_millimetres(tmp_path):
    target = make_target(bbox_length_mm=84.0, bbox_width_mm=31.5)
    log = logged(tmp_path, [target], [(target, True, "success")])
    row = read(log.dir / "picks.csv")[0]
    assert float(row["bbox_length_mm"]) == 84.0 and float(row["bbox_width_mm"]) == 31.5
    # The model's own box, in pixels, is kept too: Detection.xyxy is (0, 0, 10, 10) here.
    assert (int(row["bbox_w_px"]), int(row["bbox_h_px"])) == (10, 10)


def test_a_pick_row_carries_both_fingertips_in_base_millimetres(tmp_path):
    """And they are the ones the overlay draws: same helper, so the picture and the row agree."""
    from robot.pick_sequence import fingertips_base_mm

    target = make_target(base=(400.0, 100.0, 50.0), base_axis_deg=90.0)
    log = logged(tmp_path, [target], [(target, True, "success")])
    row = read(log.dir / "picks.csv")[0]
    expected = fingertips_base_mm(400.0, 100.0, gripper_rz_deg(90.0))
    assert (float(row["finger1_x_mm"]), float(row["finger1_y_mm"])) == \
        (pytest.approx(expected[0][0], abs=0.05), pytest.approx(expected[0][1], abs=0.05))
    assert (float(row["finger2_x_mm"]), float(row["finger2_y_mm"])) == \
        (pytest.approx(expected[1][0], abs=0.05), pytest.approx(expected[1][1], abs=0.05))
    # The two straddle the grasp point, 2 x the half-span apart.
    assert abs(float(row["finger1_y_mm"]) - float(row["finger2_y_mm"])) == pytest.approx(0.0, abs=0.1)


def test_no_axis_means_the_fingertip_columns_are_empty_not_zero(tmp_path):
    """A one-pixel mask keeps pHome's orientation, so there is no closing line to put them on."""
    target = make_target(base_axis_deg=None)
    log = logged(tmp_path, [target], [(target, True, "success")])
    row = read(log.dir / "picks.csv")[0]
    assert [row[name] for name in ("finger1_x_mm", "finger1_y_mm",
                                   "finger2_x_mm", "finger2_y_mm")] == ["", "", "", ""]


def test_a_pick_row_carries_an_absolute_timestamp_and_the_cycle_it_came_from(tmp_path):
    from datetime import datetime

    target = make_target()
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([target]), np.eye(4), cycle=4)
    log.pick(1, target, True, "success", cycle=4)
    row = read(log.dir / "picks.csv")[0]
    assert row["cycle"] == "4"
    assert row["grasp_index"] == "1"
    stamp = datetime.fromisoformat(row["grasp_started"])        # parses, and carries an offset
    assert stamp.tzinfo is not None


def test_the_grasp_index_counts_every_attempt_of_the_run(tmp_path):
    target = make_target()
    log = logged(tmp_path, [target], [(target, True, "fail"), (target, True, "fail"),
                                      (target, True, "success")])
    assert [row["grasp_index"] for row in read(log.dir / "picks.csv")] == ["1", "2", "3"]


# INTR above is 32 x 24 with fx = 30, i.e. 26.7 mm per pixel at 0.8 m, so a 7 mm patch contains no
# pixel at all there. These use a lens with the real rig's pixel pitch (1.3 mm at 0.8 m), which is
# the only scale at which a patch median means anything -- see PATCH_HALF_MM.
FINE = Intrinsics(width=200, height=150, fx=600.0, fy=600.0, ppx=99.5, ppy=74.5)
LOOKING_DOWN = np.array([[1.0, 0, 0, 0.0], [0, -1.0, 0, 0.0], [0, 0, -1.0, 1.0], [0, 0, 0, 1.0]])


def fine_snapshot(targets, depth_m=0.8):
    image = np.full((FINE.height, FINE.width, 3), 128, np.uint8)
    return Snapshot(7, image.copy(), targets, [], image=image,
                    metres=np.full((FINE.height, FINE.width), depth_m), intrinsics=FINE)


def test_a_pick_row_carries_the_cloud_z_under_the_end_effector(tmp_path):
    """The depth the camera measured under the tool, which is not the same number as grasp_z_mm.

    A flat surface 0.8 m from a camera 1 m up looking straight down, so every patch under it reads
    z = 200 mm whatever the target claims its own height is. That difference is the whole reason
    the column exists: grasp_z_mm is what the robot was told, det_z_mm is what was there.
    """
    target = make_target(base=(0.0, 0.0, 999.0), centroid_px=(99.5, 74.5))
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(fine_snapshot([target]), LOOKING_DOWN)
    log.pick(1, target, True, "success")
    row = read(log.dir / "picks.csv")[0]
    assert float(row["det_z_mm"]) == pytest.approx(200.0, abs=1.0)
    assert float(row["grasp_z_mm"]) == pytest.approx(999.0, abs=0.1)
    assert float(row["grasp_z_mm"]) != pytest.approx(float(row["det_z_mm"]), abs=1.0)


def test_the_cloud_z_follows_the_surface_and_not_the_target(tmp_path):
    """Two runs over surfaces at different depths give different det_z_mm for the same target."""
    target = make_target(base=(0.0, 0.0, 50.0), centroid_px=(99.5, 74.5))
    heights = []
    for depth in (0.8, 0.9):
        log = ex.ExperimentLog("rec", {}, root=tmp_path / f"exp{depth}")
        log.snapshot(fine_snapshot([target], depth_m=depth), LOOKING_DOWN)
        log.pick(1, target, True, "success")
        heights.append(float(read(log.dir / "picks.csv")[0]["det_z_mm"]))
    assert heights[0] == pytest.approx(200.0, abs=1.0)
    assert heights[1] == pytest.approx(100.0, abs=1.0)


def test_a_patch_with_no_depth_under_it_is_empty_and_does_not_cost_the_row(tmp_path):
    """A grasp has already happened by the time the row is written: an unreadable patch must cost
    that one cell and nothing else. And it must be empty, never 0.0, which would read as the floor.
    """
    target = make_target(base=(9000.0, 9000.0, 50.0))       # nowhere near the frame
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([target]), np.eye(4))
    log.pick(1, target, True, "success")
    row = read(log.dir / "picks.csv")[0]
    assert row["det_z_mm"] == ""
    assert row["verdict"] == "success" and len(row) == len(ex.PICK_FIELDS)


def test_no_snapshot_at_all_still_writes_the_row(tmp_path):
    """pick() before snapshot() should not raise: the row matters more than the depth column."""
    target = make_target()
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.pick(1, target, True, "success")
    assert read(log.dir / "picks.csv")[0]["det_z_mm"] == ""


# =============================================================================
# many cycles in one run, and surviving a crash
# =============================================================================
def test_every_cycle_appends_its_targets_rather_than_overwriting_them(tmp_path):
    first, second = make_target(cls=1, base=(400, 100, 50)), make_target(cls=2, base=(500, 0, 60))
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([first]), np.eye(4), cycle=1)
    log.snapshot(snapshot([second]), np.eye(4), cycle=2)
    rows = read(log.dir / "targets.csv")
    assert [row["cycle"] for row in rows] == ["1", "2"]
    assert [row["class"] for row in rows] == ["metal", "paper"]


def test_each_cycle_keeps_its_own_snapshot_and_cloud(tmp_path):
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    for cycle in (1, 2, 3):
        log.snapshot(snapshot([make_target()]), np.eye(4), cycle=cycle)
    for cycle in (1, 2, 3):
        assert (log.dir / "cycles" / f"{cycle:03d}" / "snapshot.png").exists()
        assert (log.dir / "cycles" / f"{cycle:03d}" / "scene_cloud.ply").exists()
    # The ASCII .pts is for RobotStudio's one-off manual import, so it is written once.
    assert not list((log.dir / "cycles").glob("*/scene_cloud.pts"))
    assert (log.dir / "scene_cloud.pts").exists()


def test_the_snapshot_at_the_root_is_the_scene_the_run_began_with(tmp_path):
    """Not the last, nearly empty frame: someone opening the folder wants to see what was there."""
    import cv2

    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    first = snapshot([make_target()])
    first.annotated[:] = 11
    log.snapshot(first, np.eye(4), cycle=1)
    later = snapshot([make_target()])
    later.annotated[:] = 222
    log.snapshot(later, np.eye(4), cycle=2)
    assert cv2.imread(str(log.dir / "snapshot.png"))[0, 0, 0] == 11
    assert cv2.imread(str(log.dir / "cycles" / "002" / "snapshot.png"))[0, 0, 0] == 222


def test_a_later_cycle_does_not_inherit_the_earlier_cycles_ground_truth_match(tmp_path):
    """Rank 1 is a different object each cycle, so a rank-keyed match must not carry over."""
    gt = write_gt(tmp_path / "gt.csv", [["metal", 400, 100, ""]])
    matched = make_target(cls=1, base=(400, 100, 50))
    elsewhere = make_target(cls=1, base=(900, -300, 50))
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp", ground_truth=gt)
    log.snapshot(snapshot([matched]), np.eye(4), cycle=1)
    log.pick(1, matched, True, "success", cycle=1)
    log.snapshot(snapshot([elsewhere]), np.eye(4), cycle=2)
    log.pick(1, elsewhere, True, "fail", cycle=2)
    rows = read(log.dir / "picks.csv")
    assert float(rows[0]["err_xy_mm"]) == pytest.approx(0.0, abs=0.1)
    assert rows[1]["err_xy_mm"] == "", "cycle 2's rank 1 was given cycle 1's ground truth"


def test_the_matched_count_is_a_union_so_recall_cannot_exceed_one(tmp_path):
    """The same object detected in three cycles is one object found, not three."""
    gt = write_gt(tmp_path / "gt.csv", [["metal", 400, 100, ""]])
    target = make_target(cls=1, base=(400, 100, 50))
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp", ground_truth=gt)
    for cycle in (1, 2, 3):
        log.snapshot(snapshot([target]), np.eye(4), cycle=cycle)
    meta = json.loads((log.dir / "meta.json").read_text())
    assert meta["n_matched"] == 1 and meta["n_ground_truth"] == 1
    assert meta["n_cycles"] == 3 and [c["cycle"] for c in meta["cycles"]] == [1, 2, 3]


def test_meta_is_marked_complete_only_when_the_run_finishes(tmp_path):
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([make_target()]), np.eye(4))
    assert "complete" not in json.loads((log.dir / "meta.json").read_text())
    log.finish(1)
    meta = json.loads((log.dir / "meta.json").read_text())
    assert meta["complete"] is True
    # Written last, so a file truncated mid-write cannot end up claiming to be complete.
    assert list(meta)[-1] == "complete"


def test_a_run_killed_mid_cycle_leaves_every_judged_grasp_in_the_csv(tmp_path):
    """The crash case. Each row is opened, written and closed before the next grasp starts, so
    whatever was judged is on disk; and meta.json has no "complete", so a reader can tell."""
    target = make_target()
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([target]), np.eye(4), cycle=1)
    log.pick(1, target, True, "success", cycle=1)
    log.snapshot(snapshot([target]), np.eye(4), cycle=2)
    log.pick(1, target, True, "fail", cycle=2)
    # ... and here the run dies: no finish(), no third row.

    rows = read(log.dir / "picks.csv")
    assert [row["verdict"] for row in rows] == ["success", "fail"]
    # Every row is the full width, so nothing was half-written.
    with open(log.dir / "picks.csv", newline="", encoding="utf-8") as handle:
        for line in csv.reader(handle):
            assert len(line) == len(ex.PICK_FIELDS)
    meta = json.loads((log.dir / "meta.json").read_text())       # still parses
    assert "complete" not in meta and meta["n_cycles"] == 2


def test_two_runs_started_in_the_same_second_do_not_collide(tmp_path):
    """Every run is logged now, so two in one second is ordinary. Separate folders, never merged."""
    first = ex.ExperimentLog("same", {}, root=tmp_path / "exp")
    second = ex.ExperimentLog("same", {}, root=tmp_path / "exp")
    assert first.dir != second.dir
    assert read(second.dir / "picks.csv") == []


# =============================================================================
# the three-failure streak and recovery
# =============================================================================
def test_two_grasps_within_the_radius_are_one_object_and_beyond_it_are_two():
    streak = ex.FailureStreak()
    assert streak.record(400.0, 100.0, "fail") == 1
    assert streak.record(410.0, 105.0, "fail") == 2          # 11 mm away: the same object
    assert streak.record(600.0, 100.0, "fail") == 1          # 200 mm away: a different one


def test_three_failures_in_a_row_on_one_object_suggest_taking_it_away_by_hand():
    streak = ex.FailureStreak()
    assert not streak.suggest_recovery(400.0, 100.0)         # nothing has failed yet
    streak.record(400.0, 100.0, "fail")
    assert not streak.suggest_recovery(400.0, 100.0)         # one miss is not a pattern
    streak.record(402.0, 99.0, "fail")
    assert streak.suggest_recovery(401.0, 100.0)             # the third try is offered a way out


def test_a_failure_somewhere_else_does_not_count_towards_the_suggestion():
    streak = ex.FailureStreak()
    streak.record(400.0, 100.0, "fail")
    streak.record(401.0, 100.0, "fail")
    streak.record(900.0, -300.0, "fail")                     # a different object
    assert not streak.suggest_recovery(400.0, 100.0)
    assert streak.attempts_before(400.0, 100.0) == 0


def test_a_refused_sequence_counts_as_an_attempt_on_that_object():
    """It did not move the robot, but the object is still there and the next cycle aims at it
    again, identically. That is the case most likely to repeat for ever."""
    streak = ex.FailureStreak()
    assert streak.record(400.0, 100.0, "not run") == 1
    assert streak.record(400.0, 100.0, "not run") == 2
    assert streak.suggest_recovery(400.0, 100.0)


@pytest.mark.parametrize("verdict", ["success", "recovery"])
def test_the_object_being_gone_clears_the_count(verdict):
    streak = ex.FailureStreak()
    streak.record(400.0, 100.0, "fail")
    streak.record(400.0, 100.0, "fail")
    assert streak.record(400.0, 100.0, verdict) == 0
    assert not streak.suggest_recovery(400.0, 100.0)
    assert streak.attempts_before(400.0, 100.0) == 0


def test_attempts_before_counts_only_the_tries_on_the_same_object():
    streak = ex.FailureStreak()
    assert streak.attempts_before(400.0, 100.0) == 0
    streak.record(400.0, 100.0, "fail")
    assert streak.attempts_before(405.0, 100.0) == 1
    assert streak.attempts_before(900.0, 100.0) == 0


def test_a_recovery_is_recorded_as_recovery_and_not_as_fail(tmp_path):
    target = make_target()
    log = logged(tmp_path, [target], [(target, True, "recovery")])
    assert read(log.dir / "picks.csv")[0]["verdict"] == "recovery"


def test_a_recovery_counts_against_the_success_rate(tmp_path):
    """The robot did not get the object and a human had to take it out: that is not a success, and
    leaving it out of the denominator would flatter the rig."""
    good, bad = make_target(cls=1, base=(400, 100, 50)), make_target(cls=1, base=(500, 100, 50))
    run_experiment(tmp_path, "r", [(good, "success"), (bad, "recovery")])
    rows = summary.per_experiment(summary.load(tmp_path / "exp"))
    assert rows[0]["recovery"] == 1 and rows[0]["success"] == 1
    assert rows[0]["success_rate"] == pytest.approx(0.5)


def test_a_skip_and_a_sequence_that_never_ran_stay_out_of_the_success_rate(tmp_path):
    """In those the robot never tried, so counting them would say nothing about the rig."""
    good = make_target(cls=1, base=(400, 100, 50))
    run_experiment(tmp_path, "s", [(good, "success"), (good, "skipped"), (good, "not run")])
    rows = summary.per_experiment(summary.load(tmp_path / "exp"))
    assert rows[0]["success_rate"] == pytest.approx(1.0)
    assert rows[0]["skipped"] == 1 and rows[0]["not_run"] == 1


def test_the_summary_counts_recoveries_separately_from_failures(tmp_path):
    metal = make_target(cls=1, base=(400, 100, 50))
    run_experiment(tmp_path, "c", [(metal, "fail"), (metal, "recovery")])
    rows, _ = summary.per_class(summary.load(tmp_path / "exp"))
    row = next(r for r in rows if r["class"] == "metal")
    assert row["fail"] == 1 and row["recovery"] == 1
    assert row["success_rate"] == pytest.approx(0.0)


def test_the_readme_documents_every_column_of_picks_csv():
    """The README is where someone who has not read the code finds out what a column means, so a
    new column that is not described there is a number nobody can interpret."""
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    undocumented = [name for name in ex.PICK_FIELDS if f"`{name}`" not in readme]
    assert undocumented == [], undocumented


def test_the_readme_does_not_describe_columns_that_no_longer_exist():
    """A column described but not written is worse than one that is missing: it reads as data."""
    from pathlib import Path
    import re

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    table = [line for line in readme.splitlines() if line.startswith("| `")]
    known = set(ex.PICK_FIELDS) | set(ex.TARGET_FIELDS)
    for line in table:
        for name in re.findall(r"`([a-z0-9_]+)`", line.split("|")[1]):
            assert name in known, f"{name} is documented but nothing writes it"


def test_the_summary_counts_an_aborted_grasp_without_counting_it_against_the_rate(tmp_path):
    """An error cut the grasp short, so nobody judged whether it would have worked. It has to be
    visible in the tables, and it must not quietly become a failure."""
    metal = make_target(cls=1, base=(400, 100, 50))
    run_experiment(tmp_path, "ab", [(metal, "success"), (metal, "aborted")])
    rows = summary.per_experiment(summary.load(tmp_path / "exp"))
    assert rows[0]["aborted"] == 1
    assert rows[0]["success_rate"] == pytest.approx(1.0)
    by_class, _ = summary.per_class(summary.load(tmp_path / "exp"))
    assert next(r for r in by_class if r["class"] == "metal")["aborted"] == 1


def test_a_row_that_does_not_match_the_header_is_refused_rather_than_written(tmp_path):
    """A column added to PICK_FIELDS but not to the row would shift every value after it into the
    wrong column, and the file would still parse. It has to fail where the mistake is."""
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    with pytest.raises(ValueError, match="a column was added to one of them and not the other"):
        log._append("picks.csv", ["too", "few"], ex.PICK_FIELDS)
    # Nothing was written, so the file is still just its header.
    assert read(log.dir / "picks.csv") == []


def test_the_row_count_is_readable_so_an_interrupted_grasp_is_not_recorded_twice(tmp_path):
    target = make_target()
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    assert log.grasps == 0
    log.pick(1, target, True, "success")
    assert log.grasps == 1


# =============================================================================
# findings from the code review
# =============================================================================
def test_a_camera_with_distortion_coefficients_costs_the_cloud_and_not_the_run(tmp_path, capsys):
    """cloud_in_base refuses a frame whose lens is not a pinhole, and every run is logged now, so
    an unguarded raise here would kill a session the robot could have finished."""
    # synthetic.Intrinsics is deliberately distortion-free, as every clip's colour stream is, so
    # the awkward case gets its own lens rather than loosening the shared one.
    @dataclasses.dataclass
    class Distorted(Intrinsics):
        coeffs: tuple = (0.12, 0.0, 0.0, 0.0, 0.0)

    lens = Distorted(width=32, height=24, fx=30.0, fy=31.0, ppx=15.5, ppy=11.5)
    image = np.full((24, 32, 3), 128, np.uint8)
    frame = Snapshot(1, image.copy(), [make_target()], [], image=image,
                     metres=np.full((24, 32), 0.8), intrinsics=lens)
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(frame, np.eye(4))                  # must not raise
    assert "WARNING: no point cloud" in capsys.readouterr().out
    assert not (log.dir / "scene_cloud.ply").exists()
    # The rows still happen, which is what the run is for.
    assert len(read(log.dir / "targets.csv")) == 1


def test_a_picture_that_cannot_be_written_is_a_warning_and_not_a_crash(tmp_path, capsys,
                                                                       monkeypatch):
    """cv2.imwrite reports failure by returning False, so an unwritable folder would otherwise
    lose the frame in silence."""
    monkeypatch.setattr("cv2.imwrite", lambda *a, **k: False)
    log = ex.ExperimentLog("rec", {}, root=tmp_path / "exp")
    log.snapshot(snapshot([make_target()]), np.eye(4))
    assert "could not write" in capsys.readouterr().out
    assert len(read(log.dir / "targets.csv")) == 1


def test_cannot_tell_does_not_build_towards_giving_up_on_the_object():
    """'x' is "I do not know", not a miss. Counting it would suggest abandoning an object that may
    well have been picked, and would move the streak onto its position."""
    streak = ex.FailureStreak()
    streak.record(400.0, 100.0, "fail")
    streak.record(401.0, 100.0, "fail")
    assert streak.record(900.0, -300.0, "skipped") == 2     # unchanged
    assert streak.attempts_before(400.0, 100.0) == 2        # and still about the old spot
    assert not streak.suggest_recovery(900.0, -300.0)


def test_the_summary_counts_objects_rather_than_sightings_of_them(tmp_path):
    """A camera run re-detects before every grasp, so targets.csv holds a row set per cycle and
    the same object appears in several. Summing them would make "how many objects" grow with the
    number of grasps."""
    three = [make_target(cls=1, base=(400, 100, 50)), make_target(cls=2, base=(500, 0, 50)),
             make_target(cls=3, base=(600, -100, 50))]
    log = ex.ExperimentLog("many", {"source": "camera"}, root=tmp_path / "exp")
    for cycle in (1, 2, 3):
        log.snapshot(snapshot(three, with_frame=False), np.eye(4), cycle=cycle)
        log.pick(1, three[0], True, "success", cycle=cycle)
    log.finish(3)

    assert len(read(log.dir / "targets.csv")) == 9          # nine sightings on disk
    row = summary.per_experiment(summary.load(tmp_path / "exp"))[0]
    assert row["n_targets"] == 3, "the headline target count grew with the number of grasps"
    assert row["n_sightings"] == 9
    assert row["n_cycles"] == 3
    by_class, _ = summary.per_class(summary.load(tmp_path / "exp"))
    assert {r["class"]: r["n_targets"] for r in by_class} == {"metal": 1, "paper": 1, "plastic": 1}


def test_a_run_from_before_the_cycle_column_still_summarises(tmp_path):
    """targets.csv written by an older version has no `cycle`, and must not read as zero objects."""
    log = ex.ExperimentLog("old", {"source": "camera"}, root=tmp_path / "exp")
    log.snapshot(snapshot([make_target(cls=1)], with_frame=False), np.eye(4))
    log.finish(0)
    rows = read(log.dir / "targets.csv")
    without = [{k: v for k, v in row.items() if k != "cycle"} for row in rows]
    assert summary.first_cycle(without) == without


def test_the_ground_truth_is_read_again_each_cycle_and_names_the_object(tmp_path):
    """After a failed grasp the operator nudges the objects and corrects their rows; the next
    cycle has to match against the corrected file, and the row says which object it was."""
    gt = tmp_path / "gt.csv"
    gt.write_text("object,class,x_mm,y_mm,axis_deg\ntin,metal,400,100,\n", encoding="utf-8")
    metal = make_target(cls=1, base=(400, 100, 50))
    log = ex.ExperimentLog("s2_rep1", {"source": "camera"}, root=tmp_path / "exp", ground_truth=gt)
    log.snapshot(snapshot([metal], with_frame=False), np.eye(4), cycle=1)
    log.pick(1, metal, True, "fail", cycle=1)
    gt.write_text("object,class,x_mm,y_mm,axis_deg\ntin,metal,430,100,\n", encoding="utf-8")
    log.snapshot(snapshot([metal], with_frame=False), np.eye(4), cycle=2)
    log.pick(1, metal, True, "success", cycle=2)
    with open(log.dir / "picks.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["gt_object"] for row in rows] == ["tin", "tin"]
    assert [float(row["err_xy_mm"]) for row in rows] == [0.0, 30.0]
    assert rows[0]["tcp_q3"] != "" and rows[0]["approach_z_mm"] != ""


# =============================================================================
# the grasp on the picture
# =============================================================================
def test_the_grasp_is_placed_on_the_picture_and_saved_per_pick(tmp_path):
    """grasp_u_px, grasp_v_px are the commanded grasp point projected back through the calibration;
    each pick saves the detector's picture and a copy with the grasp drawn on it."""
    intr = Intrinsics()
    metal = make_target(cls=1, base=(20.0, -10.0, 300.0), base_axis_deg=30.0)
    shot = snapshot([metal])
    shot = dataclasses.replace(shot, annotated=np.full((480, 640, 3), 128, np.uint8), intrinsics=intr)
    log = ex.ExperimentLog("s1_rep1", {"source": "camera"}, root=tmp_path / "exp")
    log.snapshot(shot, np.eye(4), cloud=False)          # camera frame = base frame
    log.pick(1, metal, True, "success")
    (row,) = read(log.dir / "picks.csv")
    z = grasp_z_for(metal)
    assert float(row["grasp_u_px"]) == pytest.approx(intr.fx * 20.0 / z + intr.ppx, abs=0.1)
    assert float(row["grasp_v_px"]) == pytest.approx(intr.fy * -10.0 / z + intr.ppy, abs=0.1)
    assert row["grasp_image"] == "001_metal_1.png"
    import cv2
    plain = cv2.imread(str(log.dir / "001_metal_1.png"))
    drawn = cv2.imread(str(log.dir / "001_metal_1_grasping.png"))
    assert plain is not None and drawn is not None
    assert (plain == 128).all() and not (drawn == plain).all()


def test_without_a_camera_model_the_grasp_pixel_is_empty(tmp_path):
    metal = make_target(cls=1, base=(400, 100, 50))
    log = ex.ExperimentLog("x", {"source": "camera"}, root=tmp_path / "exp")
    log.snapshot(snapshot([metal], with_frame=False), np.eye(4))
    log.pick(1, metal, True, "success")
    (row,) = read(log.dir / "picks.csv")
    assert row["grasp_u_px"] == "" and row["grasp_v_px"] == ""
    assert row["grasp_image"] == "001_metal_1.png"


def test_pictures_saved_before_the_verdict_are_not_written_again_by_the_row(tmp_path, monkeypatch):
    metal = make_target(cls=1, base=(400, 100, 50))
    log = ex.ExperimentLog("x", {"source": "camera"}, root=tmp_path / "exp")
    log.snapshot(snapshot([metal], with_frame=False), np.eye(4))
    assert log.save_grasp_pictures(1, metal) == "001_metal_1.png"
    assert (log.dir / "001_metal_1.png").exists() and (log.dir / "001_metal_1_grasping.png").exists()
    written = []
    monkeypatch.setattr(ex.ExperimentLog, "_write_picture",
                        staticmethod(lambda path, image: written.append(path)))
    log.pick(1, metal, True, "fail")
    assert written == []                                  # the row reuses the early pictures
    log.save_grasp_pictures(1, metal)
    log.pick(1, metal, True, "success")
    rows = read(log.dir / "picks.csv")
    assert [row["grasp_image"] for row in rows] == ["001_metal_1.png", "002_metal_1.png"]
    assert [row["grasp_index"] for row in rows] == ["1", "2"]
