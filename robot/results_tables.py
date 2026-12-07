"""The experimental plan's result tables, from the experiment folders of the sN_repK runs.

    python robot/results_tables.py                         # experiments/ -> experiments/tables/
    python robot/results_tables.py --experiments experiments --out experiments/tables

Only runs whose scenario is named sN_repK (robot_trash_picker.py --experiment s2_rep1) count. A run
is one folder with a detection cycle per grasp; a repetition restarted into a second folder counts
both, in time order. Older runs logged one folder per round (NAME_r1, NAME_r2, ... with "round" in
meta.json): there, if a round was run twice, the later folder counts and the earlier one is listed
as ignored.

Writes to --out:

    grasps.csv               every grasp attempt (protocol step 6): the grasp point gx, gy, gz and the
                             end effector's orientation, the detected centroid cx, cy, the point-cloud
                             depth d at the grasp point, the perceived orientation, e_d, e_o, the
                             measured ground truth and the errors against it, the verdict
    grasp_quality.csv        e_d and e_o (and the ground-truth errors) per scenario and overall:
                             n, mean, std, max
    outcomes_by_object.csv   successful grasps, failed grasps and manual recoveries per object and
                             scenario
    outcomes_by_scenario.csv the same per scenario, with the success rate
    results.md               the tables above as Markdown, for the thesis

e_d = sqrt((cx - gx)^2 + (cy - gy)^2 + (d - gz)^2) and e_o = |gamma - theta|, as in the plan:
gx, gy, gz the point the tool was sent to (x_mm, y_mm, grasp_z_mm); cx, cy the detected centroid on
the floor (det_x_mm, det_y_mm); d the height the depth camera measured under the tool (det_z_mm);
gamma the gripper's commanded rz turned to the line its fingers close along, plus the 90 degrees
between that line and the object's long axis; theta the perceived axis (det_axis_base_deg). The
angle difference is taken between undirected axes (0..90), since two fingers look the same turned by
180 degrees. Older runs have no det_* columns: there cx, cy, d come from targets.csv.

Failed grasps are the 'fail' and 'recovery' verdicts: 'r' is pressed on the miss after which the
object was taken out by hand (protocol step 9), so it is a failed grasp and a manual recovery.
Older runs had no 'r': there three 'fail's in a row at the same object, within one repetition, count
as a recovery. The success rate is success / (success + failed). The object is the ground truth's
`object` name when the grasp matched one, otherwise the detected class.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robot.experiment import axis_error_deg
from robot.experiment_summary import DEFAULT_DIR, load, scenario_of
from robot.ground_truth import OBJECTS, SCENARIOS
from robot.pick_sequence import FINGER_CLOSE_AXIS_AT_RZ0_DEG

RUN_NAME = re.compile(r"^(s\d+)_rep(\d+)$")
JAW_OFFSET_DEG = 90.0


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _r(value, digits=1):
    return "" if value is None else round(value, digits)


def plan_runs(runs: list[dict]) -> tuple[list[dict], list[str]]:
    """The sN_repK runs in scenario, repetition, time order. Returns (kept, ignored): of an older
    per-round run, a round logged twice keeps its later folder."""
    kept: dict[tuple, dict] = {}
    ignored = []
    for run in sorted(runs, key=lambda r: r["name"]):
        match = RUN_NAME.match(scenario_of(run))
        if not match:
            continue
        per_round = "round" in run["meta"]
        run = dict(run, scenario=match.group(1), rep=int(match.group(2)),
                   round=int(run["meta"].get("round") or 1), per_round=per_round)
        key = (run["scenario"], run["rep"], run["round"]) if per_round else (run["name"],)
        if key in kept:
            ignored.append(kept[key]["name"])
        kept[key] = run
    ordered = sorted(kept.values(), key=lambda r: (int(r["scenario"][1:]), r["rep"], r["name"]))
    return ordered, ignored


def grasp_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        targets = {(t.get("cycle") or "1", t["rank"]): t for t in run["targets"]}
        for pick in run["picks"]:
            cycle = pick.get("cycle") or "1"
            target = targets.get((cycle, pick["rank"]), {})
            gx, gy, gz = (_float(pick.get(k)) for k in ("x_mm", "y_mm", "grasp_z_mm"))
            if "det_x_mm" in pick:
                cx, cy, d = (_float(pick.get(k)) for k in ("det_x_mm", "det_y_mm", "det_z_mm"))
                theta = _float(pick.get("det_axis_base_deg"))
            else:                                       # an older run: the detection's own row
                cx, cy, d = (_float(target.get(k)) for k in ("x_mm", "y_mm", "z_mm"))
                theta = _float(pick.get("axis_deg"))
            gamma = _float(pick.get("rz_deg"))
            e_d = (math.sqrt((cx - gx) ** 2 + (cy - gy) ** 2 + (d - gz) ** 2)
                   if None not in (gx, gy, gz, cx, cy, d) else None)
            e_o = (axis_error_deg(gamma + FINGER_CLOSE_AXIS_AT_RZ0_DEG + JAW_OFFSET_DEG, theta)
                   if None not in (gamma, theta) else None)
            rows.append({
                "scenario": run["scenario"], "rep": run["rep"],
                "round": run["round"] if run["per_round"] else int(cycle),
                "per_round": run["per_round"],
                "object": pick.get("gt_object") or pick["class"], "class": pick["class"],
                "conf": pick.get("conf", ""),
                "gx_mm": _r(gx), "gy_mm": _r(gy), "gz_mm": _r(gz), "ee_rz_deg": _r(gamma, 2),
                "finger1_x_mm": pick.get("finger1_x_mm", ""), "finger1_y_mm": pick.get("finger1_y_mm", ""),
                "finger2_x_mm": pick.get("finger2_x_mm", ""), "finger2_y_mm": pick.get("finger2_y_mm", ""),
                "cx_mm": _r(cx), "cy_mm": _r(cy), "d_mm": _r(d), "theta_deg": _r(theta),
                "e_d_mm": _r(e_d, 2), "e_o_deg": _r(e_o, 2),
                "gt_x_mm": pick.get("gt_x_mm", ""), "gt_y_mm": pick.get("gt_y_mm", ""),
                "gt_axis_deg": pick.get("gt_axis_deg", ""),
                "err_xy_mm": pick.get("err_xy_mm", ""), "err_axis_deg": pick.get("err_axis_deg", ""),
                "verdict": pick.get("verdict", ""),
                "grasp_u_px": pick.get("grasp_u_px", ""), "grasp_v_px": pick.get("grasp_v_px", ""),
                "grasp_image": pick.get("grasp_image", ""), "experiment": run["name"]})
    return rows


def _describe(values: list[float], prefix: str, unit: str) -> dict:
    if not values:
        return {f"{prefix}_mean_{unit}": "", f"{prefix}_std_{unit}": "", f"{prefix}_max_{unit}": ""}
    return {f"{prefix}_mean_{unit}": round(statistics.fmean(values), 2),
            f"{prefix}_std_{unit}": round(statistics.stdev(values), 2) if len(values) > 1 else "",
            f"{prefix}_max_{unit}": round(max(values), 2)}


def quality_rows(grasps: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in grasps:
        groups[row["scenario"]].append(row)
    rows = []
    for name, members in [*sorted(groups.items(), key=lambda kv: int(kv[0][1:])), ("all", grasps)]:
        if not members:
            continue
        values = {key: [v for v in (_float(m[key]) for m in members) if v is not None]
                  for key in ("e_d_mm", "e_o_deg", "err_xy_mm", "err_axis_deg")}
        rows.append({"scenario": name, "n_grasps": len(members),
                     **_describe(values["e_d_mm"], "e_d", "mm"),
                     **_describe(values["e_o_deg"], "e_o", "deg"),
                     "n_ground_truth": len(values["err_xy_mm"]),
                     **_describe(values["err_xy_mm"], "err_xy", "mm"),
                     **_describe(values["err_axis_deg"], "err_axis", "deg")})
    return rows


def outcome_counts(grasps: list[dict]) -> dict[tuple, dict]:
    """(scenario, object) -> success, fail (fail + recovery verdicts), recoveries, skipped."""
    counts = defaultdict(lambda: {"success": 0, "fail": 0, "recoveries": 0, "skipped": 0})
    streaks: dict[tuple, int] = defaultdict(int)
    for row in grasps:                                   # in scenario, rep, round order
        key = (row["scenario"], row["object"])
        streak_key = (row["scenario"], row["rep"], row["object"])
        verdict = row["verdict"]
        if verdict == "success":
            counts[key]["success"] += 1
            streaks[streak_key] = 0
        elif verdict == "recovery":
            counts[key]["fail"] += 1
            counts[key]["recoveries"] += 1
            streaks[streak_key] = 0
        elif verdict == "fail":
            counts[key]["fail"] += 1
            streaks[streak_key] += 1
            if row["per_round"] and streaks[streak_key] == 3:     # an older run, with no 'r'
                counts[key]["recoveries"] += 1
                streaks[streak_key] = 0
        elif verdict == "skipped":
            counts[key]["skipped"] += 1
    return dict(counts)


def _rate(success, fail):
    return round(success / (success + fail), 3) if success + fail else ""


def outcome_rows(counts: dict[tuple, dict]) -> tuple[list[dict], list[dict]]:
    names = list(OBJECTS) + sorted({obj for _, obj in counts} - set(OBJECTS))
    scenarios = sorted({s for s, _ in counts}, key=lambda s: int(s[1:]))
    by_object = []
    for obj in names:
        cells = {s: counts.get((s, obj)) for s in scenarios}
        if not any(cells.values()):
            continue
        total = {k: sum(c[k] for c in cells.values() if c) for k in ("success", "fail", "recoveries")}
        by_object.append({"object": obj, **{f"{s}_{k}": (cells[s] or {}).get(k, "")
                                            for s in scenarios for k in ("success", "fail", "recoveries")},
                          **{f"total_{k}": v for k, v in total.items()},
                          "success_rate": _rate(total["success"], total["fail"])})
    by_scenario = []
    for s in scenarios:
        cells = [c for (sc, _), c in counts.items() if sc == s]
        total = {k: sum(c[k] for c in cells) for k in ("success", "fail", "recoveries", "skipped")}
        by_scenario.append({"scenario": s, **total, "attempts": total["success"] + total["fail"],
                            "success_rate": _rate(total["success"], total["fail"])})
    return by_object, by_scenario


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _md(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join("–" if v in ("", None) else str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _pm(row: dict, prefix: str, unit: str) -> str:
    mean, std = row[f"{prefix}_mean_{unit}"], row[f"{prefix}_std_{unit}"]
    if mean == "":
        return ""
    return f"{mean} ± {std}" if std != "" else str(mean)


def markdown(grasps, quality, by_object, by_scenario, counts, ignored) -> str:
    scenarios = [r["scenario"] for r in by_scenario]
    parts = ["# Experiment results", ""]
    parts += ["## Grasp quality per scenario", "",
              "e_d and e_o as defined in the plan (where the tool was sent vs what was perceived, "
              "with d the depth measured under the tool); err_xy and err_axis are the detected "
              "position and axis against the measured ground truth. Mean ± std (max).", "",
              _md([[r["scenario"], r["n_grasps"],
                    f"{_pm(r, 'e_d', 'mm')} ({r['e_d_max_mm']})" if r["e_d_mean_mm"] != "" else "",
                    f"{_pm(r, 'e_o', 'deg')} ({r['e_o_max_deg']})" if r["e_o_mean_deg"] != "" else "",
                    r["n_ground_truth"],
                    f"{_pm(r, 'err_xy', 'mm')} ({r['err_xy_max_mm']})" if r["err_xy_mean_mm"] != "" else "",
                    f"{_pm(r, 'err_axis', 'deg')} ({r['err_axis_max_deg']})" if r["err_axis_mean_deg"] != "" else ""]
                   for r in quality],
                  ["Scenario", "Grasps", "e_d (mm)", "e_o (°)", "With GT", "err_xy (mm)", "err_axis (°)"]),
              ""]
    parts += ["## Successful grasps / failed grasps / manual recoveries per object", "",
              "Each cell is success / fail / recoveries (a recovery is also a failed grasp); – where the object was not in the scenario.", "",
              _md([[r["object"], *[(f"{r[f'{s}_success']} / {r[f'{s}_fail']} / {r[f'{s}_recoveries']}"
                                    if r[f"{s}_success"] != "" else "") for s in scenarios],
                    f"{r['total_success']} / {r['total_fail']} / {r['total_recoveries']}", r["success_rate"]]
                   for r in by_object],
                  ["Object", *[s.upper() for s in scenarios], "Total", "Success rate"]), ""]
    parts += ["## Per scenario", "",
              _md([[r["scenario"].upper(), r["attempts"], r["success"], r["fail"], r["recoveries"],
                    r["skipped"], r["success_rate"]] for r in by_scenario],
                  ["Scenario", "Attempts", "Successful", "Failed", "Recoveries", "Skipped", "Success rate"]),
              ""]
    parts += ["## Every grasp attempt", "",
              _md([[g["scenario"].upper(), g["rep"], g["round"], g["object"], g["gx_mm"], g["gy_mm"],
                    g["gz_mm"], g["ee_rz_deg"], g["cx_mm"], g["cy_mm"], g["d_mm"], g["theta_deg"],
                    g["e_d_mm"], g["e_o_deg"], g["gt_x_mm"], g["gt_y_mm"], g["gt_axis_deg"],
                    g["err_xy_mm"], g["err_axis_deg"], g["verdict"]] for g in grasps],
                  ["Sc.", "Rep", "Round", "Object", "gx", "gy", "gz", "γ (°)", "cx", "cy", "d",
                   "θ (°)", "e_d", "e_o", "GT x", "GT y", "GT axis", "err_xy", "err_axis", "Result"]),
              ""]
    missing = [f"{s}_rep{k}" for s in SCENARIOS for k in (1, 2, 3)
               if not any(g["scenario"] == s and g["rep"] == k for g in grasps)]
    if missing:
        parts += [f"Not run yet: {', '.join(missing)}.", ""]
    if ignored:
        parts += [f"Ignored (the same round was run again later): {', '.join(ignored)}.", ""]
    return "\n".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The experimental plan's result tables.")
    parser.add_argument("--experiments", default=DEFAULT_DIR, type=Path, metavar="DIR")
    parser.add_argument("--out", default=None, type=Path, metavar="DIR",
                        help="default: <experiments>/tables")
    args = parser.parse_args(argv)
    out = args.out or args.experiments / "tables"
    runs, ignored = plan_runs(load(args.experiments))
    if not runs:
        print(f"no sN_repK runs in {args.experiments}")
        return 1
    grasps = grasp_rows(runs)
    quality = quality_rows(grasps)
    counts = outcome_counts(grasps)
    by_object, by_scenario = outcome_rows(counts)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "grasps.csv", [{k: v for k, v in g.items() if k != "per_round"} for g in grasps])
    write_csv(out / "grasp_quality.csv", quality)
    write_csv(out / "outcomes_by_object.csv", by_object)
    write_csv(out / "outcomes_by_scenario.csv", by_scenario)
    (out / "results.md").write_text(markdown(grasps, quality, by_object, by_scenario, counts, ignored),
                                    encoding="utf-8")
    print(f"{len(runs)} rounds, {len(grasps)} grasps -> {out}")
    for name in ignored:
        print(f"  ignored {name} (the same round was run again later)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
