import csv

import pytest

from robot import experiment as ex
from robot import ground_truth as gt
from robot import results_tables as rt


def run(name, scenario, rnd, verdict, obj="", cls="glass", axis=3.0, rz=-87.0, z=50.0, grasp_z=50.0):
    """An older per-round run: one folder per round, "round" in meta, no det_* columns."""
    pick = {"rank": "1", "class": cls, "conf": "0.9", "x_mm": "300", "y_mm": "-100",
            "grasp_z_mm": str(grasp_z), "axis_deg": str(axis), "rz_deg": str(rz),
            "verdict": verdict, "gt_object": obj, "err_xy_mm": "4.0" if obj else ""}
    target = {"rank": "1", "x_mm": "300", "y_mm": "-100", "z_mm": str(z)}
    return {"name": name, "meta": {"scenario": scenario, "round": rnd}, "targets": [target], "picks": [pick]}


def cycles(name, verdicts, obj="tin", cls="metal"):
    """A run as robot_trash_picker.py writes it now: one folder, a cycle per grasp, det_* columns."""
    picks = [{"rank": "1", "class": cls, "x_mm": "300", "y_mm": "-100", "grasp_z_mm": "50",
              "rz_deg": "-87", "verdict": v, "cycle": str(i), "det_x_mm": "301", "det_y_mm": "-100",
              "det_z_mm": "50", "det_axis_base_deg": "3", "gt_object": obj}
             for i, v in enumerate(verdicts, 1)]
    return {"name": name, "meta": {}, "targets": [], "picks": picks}


def test_only_plan_runs_count_and_a_repeated_round_keeps_the_later_folder():
    runs = [run("20261207_0001_s1_rep1_r1", "s1_rep1", 1, "fail"),
            run("20261207_0002_s1_rep1_r1", "s1_rep1", 1, "success"),
            run("20261203_0001_calib_tape_1", "calib_tape_1", 1, "success")]
    kept, ignored = rt.plan_runs(runs)
    assert [r["name"] for r in kept] == ["20261207_0002_s1_rep1_r1"]
    assert ignored == ["20261207_0001_s1_rep1_r1"]


def test_e_d_and_e_o_follow_the_plans_formulas():
    kept, _ = rt.plan_runs([run("a_s1", "s1_rep1", 1, "success", axis=3.0, rz=-87.0,
                                z=55.0, grasp_z=50.0)])
    row = rt.grasp_rows(kept)[0]
    assert row["e_d_mm"] == 5.0                     # only the depth differs
    assert row["e_o_deg"] == pytest.approx(0.0)     # fingers across the axis


def test_a_cycle_run_uses_the_perceived_centroid_and_depth_under_the_tool():
    kept, _ = rt.plan_runs([cycles("20261208_100000_s2_rep1", ["success"])])
    (row,) = rt.grasp_rows(kept)
    assert (row["scenario"], row["rep"], row["round"]) == ("s2", 1, 1)
    assert row["e_d_mm"] == 1.0 and row["e_o_deg"] == pytest.approx(0.0)


def test_an_r_is_a_failed_grasp_and_a_recovery():
    kept, _ = rt.plan_runs([cycles("20261208_100000_s2_rep1", ["fail", "fail", "recovery"])])
    counts = rt.outcome_counts(rt.grasp_rows(kept))
    assert counts[("s2", "tin")] == {"success": 0, "fail": 3, "recoveries": 1, "skipped": 0}


def test_a_restarted_repetition_keeps_both_folders():
    kept, ignored = rt.plan_runs([cycles("20261208_100000_s2_rep1", ["success"]),
                                  cycles("20261208_101000_s2_rep1", ["success"])])
    assert len(kept) == 2 and ignored == []


def test_three_fails_in_a_row_of_an_older_run_are_a_recovery():
    verdicts = ["fail", "fail", "fail", "fail", "success"]
    runs = [run(f"x_r{i}", "s2_rep1", i, v, obj="tin", cls="metal") for i, v in enumerate(verdicts, 1)]
    kept, _ = rt.plan_runs(runs)
    counts = rt.outcome_counts(rt.grasp_rows(kept))
    assert counts[("s2", "tin")] == {"success": 1, "fail": 4, "recoveries": 1, "skipped": 0}


def test_fails_in_different_repetitions_do_not_add_up():
    runs = [run("a", "s2_rep1", 1, "fail", obj="tin"), run("b", "s2_rep1", 2, "fail", obj="tin"),
            run("c", "s2_rep2", 1, "fail", obj="tin")]
    kept, _ = rt.plan_runs(runs)
    assert rt.outcome_counts(rt.grasp_rows(kept))[("s2", "tin")]["recoveries"] == 0


def test_the_tables_are_written(tmp_path):
    folder = tmp_path / "exp" / "20261208_100000_s1_rep1"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}", encoding="utf-8")
    with open(folder / "picks.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ex.PICK_FIELDS, restval="")
        writer.writeheader()
        writer.writerow({"experiment": folder.name, "rank": 1, "class": "glass", "x_mm": 300,
                         "y_mm": -100, "grasp_z_mm": 50, "rz_deg": -87, "sequence_ran": 1,
                         "verdict": "success", "cycle": 1, "det_x_mm": 300, "det_y_mm": -100,
                         "det_z_mm": 50, "det_axis_base_deg": 3})
    assert rt.main(["--experiments", str(tmp_path / "exp"), "--out", str(tmp_path / "t")]) == 0
    text = (tmp_path / "t" / "results.md").read_text(encoding="utf-8")
    assert "| S1 | 1 | 1 | 0 | 0 | 0 | 1.0 |" in text
    assert "Not run yet: s1_rep2" in text


def test_every_scenario_object_has_a_class_and_templates_are_not_overwritten(tmp_path):
    assert all(name in gt.OBJECTS for objects in gt.SCENARIOS.values() for name in objects)
    assert len(gt.SCENARIOS["s2"]) == 12 and len(gt.SCENARIOS["s3"]) == 10
    path = tmp_path / "s1_rep1.csv"
    assert gt.write_template(path, "s1") and not gt.write_template(path, "s1")
    with pytest.raises(SystemExit, match="must be numbers"):     # not measured yet
        ex.read_ground_truth(path)


def test_the_object_name_is_read_and_logged(tmp_path):
    path = tmp_path / "gt.csv"
    path.write_text("object,class,x_mm,y_mm,axis_deg\ntin,metal,400,100,\n", encoding="utf-8")
    assert ex.read_ground_truth(path) == [ex.GroundTruth("metal", 400.0, 100.0, None, "tin")]
