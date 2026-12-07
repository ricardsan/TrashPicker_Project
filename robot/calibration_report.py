"""The statistics of one camera calibration, on disk next to the T_base_cam it describes.

camera/calibrate_T_base_cam.py calls write_report() at the end, saved or not:

    <output>_report.json   when, which board, the options, T_base_cam, where the camera is and how it
                           looks down (position, tilt, heading), each run's board-pose quality and
                           P0-P1 / P0-P2 check, and the error statistics over every point
    <output>_points.csv    one row per touched point: the board corner seen by the camera (camera
                           frame), the TCP reading typed in, where T_base_cam puts the corner, and
                           the difference, the residual and the reprojection error

Positions are in mm, angles in degrees. Nothing here needs a camera, so it is tested directly.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

POINT_FIELDS = ["run", "point",
                "cam_x_mm", "cam_y_mm", "cam_z_mm",
                "tcp_x_mm", "tcp_y_mm", "tcp_z_mm",
                "fit_x_mm", "fit_y_mm", "fit_z_mm",
                "err_x_mm", "err_y_mm", "err_z_mm", "residual_mm", "reprojection_px"]


def report_paths(output) -> tuple[Path, Path]:
    """(json, csv) beside the .npy: robot/T.npy -> robot/T_report.json, robot/T_points.csv."""
    output = Path(output)
    stem = output.with_suffix("") if output.suffix == ".npy" else output
    return Path(f"{stem}_report.json"), Path(f"{stem}_points.csv")


def euler_zyx_deg(R: np.ndarray) -> tuple[float, float, float]:
    """(rz, ry, rx): R = Rz(rz) Ry(ry) Rx(rx), the order RobotStudio shows orientations in."""
    ry = math.degrees(math.asin(max(-1.0, min(1.0, -float(R[2, 0])))))
    rz = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
    rx = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
    return rz, ry, rx


def camera_pose(T_base_cam: np.ndarray) -> dict:
    """Where the camera is (mm) and where it looks: tilt from straight down, heading on the floor."""
    T = np.asarray(T_base_cam, dtype=float)
    optical = T[:3, 2]                                   # the camera's +z, in the base frame
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -optical[2]))))
    heading = math.degrees(math.atan2(optical[1], optical[0])) if math.hypot(*optical[:2]) > 1e-9 else None
    rz, ry, rx = euler_zyx_deg(T[:3, :3])
    x, y, z = (T[:3, 3] * 1000.0).tolist()
    return {"x_mm": round(x, 1), "y_mm": round(y, 1), "z_mm": round(z, 1),
            "tilt_from_down_deg": round(tilt, 2),
            "heading_deg": None if heading is None else round(heading, 1),
            "euler_zyx_deg": [round(rz, 2), round(ry, 2), round(rx, 2)]}


def _stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"n": 0, "mean": None, "median": None, "rms": None, "p95": None, "max": None}
    return {"n": int(finite.size), "mean": round(float(finite.mean()), 2),
            "median": round(float(np.median(finite)), 2),
            "rms": round(float(np.sqrt(np.mean(finite ** 2))), 2),
            "p95": round(float(np.percentile(finite, 95)), 2), "max": round(float(finite.max()), 2)}


def _transform(T, points):
    points = np.asarray(points, dtype=float)
    return (np.hstack([points, np.ones((len(points), 1))]) @ np.asarray(T, dtype=float).T)[:, :3]


def build_report(T_base_cam, runs, residual_mm, reprojection_px, *, board: str,
                 expected_mm: tuple[float, float], saved: bool, output, options: dict | None = None,
                 problems=()) -> tuple[dict, list[dict]]:
    """(report, point rows). `runs`: dicts with number, points_cam and points_robot (3 x 3, metres),
    rms_px (one per frame) and spread ((mm, deg) or None). Residuals are in the runs' point order."""
    T = np.asarray(T_base_cam, dtype=float)
    residual_mm = np.asarray(residual_mm, dtype=float)
    reprojection_px = np.asarray(reprojection_px, dtype=float)
    rows, run_reports, index = [], [], 0
    for run in runs:
        cam = np.asarray(run["points_cam"], dtype=float) * 1000.0
        tcp = np.asarray(run["points_robot"], dtype=float) * 1000.0
        fitted = _transform(T, cam / 1000.0) * 1000.0
        for i in range(3):
            error = fitted[i] - tcp[i]
            rows.append(dict(zip(POINT_FIELDS, [
                run["number"], f"P{i}", *np.round(cam[i], 2), *np.round(tcp[i], 2),
                *np.round(fitted[i], 2), *np.round(error, 2),
                round(float(residual_mm[index]), 2), round(float(reprojection_px[index]), 2)])))
            index += 1
        d01, d02 = float(np.linalg.norm(tcp[1] - tcp[0])), float(np.linalg.norm(tcp[2] - tcp[0]))
        p01 = (fitted[1] - fitted[0])[:2]
        rms = np.asarray(run.get("rms_px") or [], dtype=float)
        spread = run.get("spread")
        run_reports.append({
            "run": run["number"],
            "board_frames": int(rms.size),
            "board_reprojection_px": _stats(rms),
            "pose_spread_mm": None if spread is None else round(float(spread[0]), 2),
            "pose_spread_deg": None if spread is None else round(float(spread[1]), 3),
            "tcp_d01_mm": round(d01, 1), "tcp_d02_mm": round(d02, 1),
            "d01_error_mm": round(d01 - expected_mm[0], 1), "d02_error_mm": round(d02 - expected_mm[1], 1),
            "board_yaw_deg": round(math.degrees(math.atan2(p01[1], p01[0])), 2),
            "residual_mm": _stats(residual_mm[index - 3:index]),
        })
    camera = camera_pose(T)
    options = dict(options or {})
    if options.get("camera_at") is not None:
        at = options["camera_at"]
        camera["minus_camera_at_mm"] = [round(camera["x_mm"] - at[0], 1), round(camera["y_mm"] - at[1], 1),
                                        round(camera["z_mm"] - at[2], 1)]
    report = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "saved": bool(saved), "output": str(output), "problems": list(problems),
        "board": board, "expected_d01_d02_mm": [round(expected_mm[0], 1), round(expected_mm[1], 1)],
        "options": options,
        "n_runs": len(runs), "n_points": len(rows),
        "T_base_cam": [[round(float(v), 6) for v in row] for row in T],
        "camera": camera,
        "residual_mm": _stats(residual_mm),
        "reprojection_px": _stats(reprojection_px),
        "error_axis_mean_mm": {axis: round(float(np.mean([r[f"err_{axis}_mm"] for r in rows])), 2)
                               for axis in "xyz"} if rows else {},
        "runs": run_reports,
    }
    return report, rows


def write_report(output, *args, **kwargs) -> tuple[Path, Path]:
    """build_report, written beside `output`. Returns (json path, csv path)."""
    report, rows = build_report(*args, output=output, **kwargs)
    json_path, csv_path = report_paths(output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POINT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
