"""The experimental plan's result tables, from the experiment folders of the sN_repK runs.

    python robot/results_tables.py                         # experiments/ -> experiments/tables/
    python robot/results_tables.py --experiments experiments --out experiments/tables

Only runs whose scenario is named sN_repK (robot_trash_picker.py --experiment s2_rep1) count. If a
round was run twice (the same sN_repK and round number), the later folder counts and the earlier
one is listed as ignored.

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

e_d = sqrt((cx - gx)^2 + (cy - gy)^2 + (d - gz)^2) and e_o = |gamma - theta|, as in the plan. gamma
is the end effector's yaw (tcp_rz_deg) turned back by the 90 degrees between the jaws' closing
direction and the object's long axis, and the difference is taken between undirected axes (0..90),
since the parallel gripper is the same turned by 180 degrees.

A manual recovery is three failed grasps in a row of the same object within one repetition
(protocol step 9). The object is the ground truth's `object` name when the grasp matched one,
otherwise the detected class.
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
    """The sN_repK rounds, one folder per (run, round): the latest wins. Returns (kept, ignored)."""
    latest: dict[tuple, dict] = {}
    ignored = []
    for run in sorted(runs, key=lambda r: r["name"]):
        match = RUN_NAME.match(scenario_of(run))
        if not match:
            continue
        run = dict(run, scenario=match.group(1), rep=int(match.group(2)),
                   round=int(run["meta"].get("round") or 1))
        key = (run["scenario"], run["rep"], run["round"])
        if key in latest:
            ignored.append(latest[key]["name"])
        latest[key] = run
    kept = sorted(latest.values(), key=lambda r: (int(r["scenario"][1:]), r["rep"], r["round"]))
    return kept, ignored


def grasp_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        targets = {t["rank"]: t for t in run["targets"]}
        for pick in run["picks"]:
            target = targets.get(pick["rank"], {})
            gx, gy, gz = (_float(pick.get(k)) for k in ("x_mm", "y_mm", "grasp_z_mm"))
            cx, cy = _float(target.get("x_mm", pick.get("x_mm"))), _float(target.get("y_mm", pick.get("y_mm")))
            d = _float(target.get("z_mm"))
            gamma, theta = _float(pick.get("tcp_rz_deg")), _float(pick.get("axis_deg"))
            e_d = (math.sqrt((cx - gx) ** 2 + (cy - gy) ** 2 + (d - gz) ** 2)
                   if None not in (gx, gy, gz, cx, cy, d) else None)
            e_o = (axis_error_deg(gamma - JAW_OFFSET_DEG, theta)
                   if None not in (gamma, theta) else None)
            rows.append({
                "scenario": run["scenario"], "rep": run["rep"], "round": run["round"],
                "object": pick.get("gt_object") or pick["class"], "class": pick["class"],
                "conf": pick.get("conf", ""),
                "gx_mm": _r(gx), "gy_mm": _r(gy), "gz_mm": _r(gz), "ee_rz_deg": _r(gamma, 2),
                "cx_mm": _r(cx), "cy_mm": _r(cy), "d_mm": _r(d), "theta_deg": _r(theta),
                "e_d_mm": _r(e_d, 2), "e_o_deg": _r(e_o, 2),
                "gt_x_mm": pick.get("gt_x_mm", ""), "gt_y_mm": pick.get("gt_y_mm", ""),
                "gt_axis_deg": pick.get("gt_axis_deg", ""),
                "err_xy_mm": pick.get("err_xy_mm", ""), "err_axis_deg": pick.get("err_axis_deg", ""),
                "verdict": pick.get("verdict", ""), "experiment": run["name"]})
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
    """(scenario, object) -> success, fail, recoveries, skipped."""
    counts = defaultdict(lambda: {"success": 0, "fail": 0, "recoveries": 0, "skipped": 0})
    streaks: dict[tuple, int] = defaultdict(int)
    for row in grasps:                                   # in scenario, rep, round order
        key = (row["scenario"], row["object"])
        streak_key = (row["scenario"], row["rep"], row["object"])
        verdict = row["verdict"]
        if verdict == "success":
            counts[key]["success"] += 1
            streaks[streak_key] = 0
        elif verdict == "fail":
            counts[key]["fail"] += 1
            streaks[streak_key] += 1
            if streaks[streak_key] == 3:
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
              "e_d and e_o as defined in the plan (grasp vs perceived); err_xy and err_axis are the "
              "detected position and axis against the measured ground truth. Mean ± std (max).", "",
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
              "Each cell is success / fail / recoveries; – where the object was not in the scenario.", "",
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
    write_csv(out / "grasps.csv", grasps)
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
