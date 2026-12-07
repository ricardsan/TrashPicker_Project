import csv

import pytest

from robot import experiment as ex
from robot import ground_truth as gt
from robot import results_tables as rt


def run(name, scenario, rnd, verdict, obj="", cls="glass", axis=3.0, tcp_rz=93.0, z=50.0, grasp_z=50.0):
    pick = {"rank": "1", "class": cls, "conf": "0.9", "x_mm": "300", "y_mm": "-100",
            "grasp_z_mm": str(grasp_z), "axis_deg": str(axis), "tcp_rz_deg": str(tcp_rz),
            "verdict": verdict, "gt_object": obj, "err_xy_mm": "4.0" if obj else ""}
    target = {"rank": "1", "x_mm": "300", "y_mm": "-100", "z_mm": str(z)}
    return {"name": name, "meta": {"scenario": scenario, "round": rnd}, "targets": [target], "picks": [pick]}


def test_only_plan_runs_count_and_a_repeated_round_keeps_the_later_folder():
    runs = [run("20261207_0001_s1_rep1_r1", "s1_rep1", 1, "fail"),
            run("20261207_0002_s1_rep1_r1", "s1_rep1", 1, "success"),
            run("20261203_0001_calib_tape_1", "calib_tape_1", 1, "success")]
    kept, ignored = rt.plan_runs(runs)
    assert [r["name"] for r in kept] == ["20261207_0002_s1_rep1_r1"]
    assert ignored == ["20261207_0001_s1_rep1_r1"]


def test_e_d_and_e_o_follow_the_plans_formulas():
    kept, _ = rt.plan_runs([run("a_s1", "s1_rep1", 1, "success", axis=3.0, tcp_rz=-87.0 + 180.0,
                                z=55.0, grasp_z=50.0)])
    row = rt.grasp_rows(kept)[0]
    assert row["e_d_mm"] == 5.0                     # only the depth differs
    assert row["e_o_deg"] == pytest.approx(0.0)     # jaws across the axis, turned by 180


def test_three_fails_in_a_row_of_one_object_are_a_recovery():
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
    root = tmp_path / "exp"
    log = ex.ExperimentLog("s1_rep1", {"source": "camera", "scenario": "s1_rep1", "round": 1}, root=root)
    (log.dir / "targets.csv").write_text("rank,class,x_mm,y_mm,z_mm\n1,glass,300,-100,50\n", encoding="utf-8")
    with open(log.dir / "picks.csv", "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ex.PICK_FIELDS, restval="")
        writer.writerow({"experiment": log.name, "rank": 1, "class": "glass", "x_mm": 300, "y_mm": -100,
                         "grasp_z_mm": 50, "axis_deg": 3, "tcp_rz_deg": 93, "sequence_ran": 1,
                         "verdict": "success"})
    assert rt.main(["--experiments", str(root), "--out", str(tmp_path / "t")]) == 0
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
