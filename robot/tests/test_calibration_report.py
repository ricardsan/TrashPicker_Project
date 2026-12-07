"""robot/calibration_report.py and pick_sequence.tcp_orientation: the statistics written to files."""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

from robot.calibration_report import camera_pose, report_paths, write_report
from robot.pick_sequence import tcp_orientation


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def quaternion_matrix(q1, q2, q3, q4):
    w, x, y, z = q1, q2, q3, q4
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# =============================================================================
# the end effector's orientation
# =============================================================================
def test_without_rz_the_tcp_keeps_phome():
    pose = tcp_orientation(None)
    assert [pose[f"tcp_q{i}"] for i in range(1, 5)] == [0.0, 0.0, 1.0, 0.0]
    assert (pose["tcp_rz_deg"], pose["tcp_ry_deg"], pose["tcp_rx_deg"]) == (180.0, 0.0, 180.0)


@pytest.mark.parametrize("rz", [-90.0, -30.0, 15.0, 45.0, 89.0])
def test_rz_turns_phome_about_base_z(rz):
    pose = tcp_orientation(rz)
    R = quaternion_matrix(*(pose[f"tcp_q{i}"] for i in range(1, 5)))
    home = quaternion_matrix(0.0, 0.0, 1.0, 0.0)
    np.testing.assert_allclose(R, rot_z(rz) @ home, atol=1e-5)     # q is rounded to 6 places
    assert R[:, 2] == pytest.approx([0, 0, -1], abs=1e-5)            # the tool still points down
    euler = rot_z(pose["tcp_rz_deg"]) @ np.array(                     # Euler ZYX gives the same
        [[math.cos(math.radians(pose["tcp_ry_deg"])), 0, math.sin(math.radians(pose["tcp_ry_deg"]))],
         [0, 1, 0],
         [-math.sin(math.radians(pose["tcp_ry_deg"])), 0, math.cos(math.radians(pose["tcp_ry_deg"]))]]) @ \
        np.array([[1, 0, 0], [0, math.cos(math.radians(pose["tcp_rx_deg"])), -math.sin(math.radians(pose["tcp_rx_deg"]))],
                  [0, math.sin(math.radians(pose["tcp_rx_deg"])), math.cos(math.radians(pose["tcp_rx_deg"]))]])
    np.testing.assert_allclose(euler, R, atol=1e-4)


# =============================================================================
# the calibration report
# =============================================================================
def looking_down(x, y, z, tilt_deg=0.0):
    """T_base_cam (metres) of a camera at x, y, z mm, looking down, tilted about base x."""
    down = np.diag([1.0, -1.0, -1.0])
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    T = np.eye(4)
    T[:3, :3] = tilt @ down
    T[:3, 3] = np.array([x, y, z]) / 1000.0
    return T


def test_camera_pose_reads_position_and_tilt():
    pose = camera_pose(looking_down(585, 325, 821, tilt_deg=20.0))
    assert (pose["x_mm"], pose["y_mm"], pose["z_mm"]) == (585.0, 325.0, 821.0)
    assert pose["tilt_from_down_deg"] == pytest.approx(20.0, abs=0.01)
    assert camera_pose(looking_down(0, 0, 800))["heading_deg"] is None


def test_paths_sit_beside_the_npy(tmp_path):
    assert report_paths(tmp_path / "T_rs2.npy") == (tmp_path / "T_rs2_report.json",
                                                    tmp_path / "T_rs2_points.csv")


def test_the_report_has_every_point_and_the_statistics(tmp_path):
    T = looking_down(585, 325, 821)
    corners_base = np.array([[0.482, -0.0015, 0.0], [0.6368, -0.0015, 0.0], [0.482, -0.1047, 0.0]])
    cam = (np.linalg.inv(T) @ np.hstack([corners_base, np.ones((3, 1))]).T).T[:, :3]
    robot = corners_base + np.array([[0.002, 0, 0], [0, 0, 0], [0, -0.001, 0]])     # 2 mm, 0, 1 mm off
    runs = [{"number": 1, "points_cam": cam, "points_robot": robot, "rms_px": [0.2, 0.3],
             "spread": (0.4, 0.05)}]
    json_path, csv_path = write_report(
        tmp_path / "T.npy", T, runs, [2.0, 0.0, 1.0], [1.5, 0.0, 0.7], board="home50",
        expected_mm=(154.8, 103.2), saved=True, options={"camera_at": (580, 320, 820)})

    report = json.loads(json_path.read_text())
    assert report["saved"] and report["n_points"] == 3 and report["board"] == "home50"
    assert report["residual_mm"]["max"] == 2.0 and report["residual_mm"]["mean"] == 1.0
    assert report["camera"]["minus_camera_at_mm"] == [5.0, 5.0, 1.0]
    run = report["runs"][0]
    assert run["board_frames"] == 2 and run["pose_spread_mm"] == 0.4
    assert run["board_yaw_deg"] == pytest.approx(0.0, abs=0.01)
    assert run["d01_error_mm"] == pytest.approx(-2.0, abs=0.1)

    with open(csv_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["point"] for row in rows] == ["P0", "P1", "P2"]
    assert float(rows[0]["fit_x_mm"]) == pytest.approx(482.0, abs=0.01)
    assert float(rows[0]["err_x_mm"]) == pytest.approx(-2.0, abs=0.01)
    assert float(rows[2]["err_y_mm"]) == pytest.approx(1.0, abs=0.01)
