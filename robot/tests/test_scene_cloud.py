"""robot/scene_cloud.py: depth -> base-frame cloud, and the PLY / PTS files."""
from __future__ import annotations

import numpy as np
import pytest

from robot import scene_cloud as sc
from robot.scene_cloud import (cloud_in_base, cloud_in_camera, write_ply,
                               write_pts)
from synthetic import Intrinsics

INTR = Intrinsics(width=64, height=48, fx=60.0, fy=61.0, ppx=31.5, ppy=23.5)


def looking_down(height_m=0.8, at=(0.4, 0.1)) -> np.ndarray:
    """A camera straight above (at, height_m): its z is base -z, its x base +x, its y base -y."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [at[0], at[1], height_m]
    return T


def test_the_principal_point_deprojects_along_the_optical_axis():
    metres = np.zeros((48, 64))
    metres[24, 32] = 1.0
    intr = Intrinsics(width=64, height=48, fx=60.0, fy=61.0, ppx=32.0, ppy=24.0)
    points, pixels = cloud_in_camera(metres, intr, stride=1)
    assert points.tolist() == [[0.0, 0.0, 1.0]]
    assert pixels.tolist() == [[24, 32]]


def test_a_flat_floor_seen_from_above_comes_out_level_in_the_base_frame():
    metres = np.full((48, 64), 0.8)
    image = np.zeros((48, 64, 3), np.uint8)
    points, colours = cloud_in_base(image, metres, INTR, looking_down(0.8), stride=4)
    assert len(points) == 12 * 16
    assert np.allclose(points[:, 2], 0.0, atol=1e-9)                  # the floor is at base z = 0
    centre = points[np.argmin(np.hypot(points[:, 0] - 400, points[:, 1] - 100))]
    assert np.hypot(centre[0] - 400, centre[1] - 100) < 15            # optical axis meets it at (400, 100)


def test_colours_are_rgb_and_invalid_depth_is_left_out():
    metres = np.full((48, 64), 0.8)
    metres[:, :32] = 0.0                                               # no depth on the left half
    image = np.zeros((48, 64, 3), np.uint8)
    image[...] = (10, 20, 30)                                          # BGR
    points, colours = cloud_in_base(image, metres, INTR, looking_down(), stride=1)
    assert len(points) == 48 * 32
    assert colours[0].tolist() == [30, 20, 10]


def test_distortion_and_misaligned_frames_are_refused():
    class Distorted(Intrinsics):
        coeffs = [0.1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="distortion"):
        cloud_in_camera(np.ones((48, 64)), Distorted())
    with pytest.raises(ValueError, match="not aligned"):
        cloud_in_base(np.zeros((10, 10, 3), np.uint8), np.ones((48, 64)), INTR, np.eye(4))


def test_ply_and_pts_hold_the_points_in_metres(tmp_path):
    points = np.array([[1000.0, -500.0, 70.0], [0.0, 0.0, 0.0]])
    colours = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    ply = write_ply(tmp_path / "c.ply", points, colours).read_bytes()
    header, body = ply.split(b"end_header\n")
    assert b"element vertex 2" in header
    records = np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                         ("r", "u1"), ("g", "u1"), ("b", "u1")])
    assert records["x"].tolist() == pytest.approx([1.0, 0.0])
    assert records["z"][0] == pytest.approx(0.07)
    assert records["r"].tolist() == [255, 0]

    lines = write_pts(tmp_path / "c.pts", points, colours).read_text().splitlines()
    assert lines[0] == "2"
    assert lines[1].split() == ["1.00000", "-0.50000", "0.07000", "0", "255", "0", "0"]


# =============================================================================
# the patch under the end effector
# =============================================================================
# The rig's pixel pitch: fx = 600 at 0.8 m is 1.3 mm per pixel, so a 7 mm patch holds a couple of
# dozen readings. INTR above is far coarser and would hold none; see test_a_three_millimetre_patch.
FINE = Intrinsics(width=200, height=150, fx=600.0, fy=600.0, ppx=99.5, ppy=74.5)


def flat(depth_m=0.8, shape=(150, 200)) -> np.ndarray:
    return np.full(shape, depth_m)


def test_the_patch_median_is_the_middle_of_the_readings_under_the_point():
    """A flat surface 0.8 m under a camera 1 m up reads z = 200 mm, whichever pixels are used."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    assert sc.patch_z_under(flat(), FINE, T, 99.5, 74.5, 0.0, 0.0) == pytest.approx(200.0, abs=0.5)


def test_the_patch_follows_the_surface_it_is_over():
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    for depth, height in ((0.8, 200.0), (0.9, 100.0), (0.95, 50.0)):
        assert sc.patch_z_under(flat(depth), FINE, T, 99.5, 74.5, 0.0, 0.0) == \
            pytest.approx(height, abs=0.5)


def test_the_median_ignores_a_single_wild_reading():
    """What a median is for: one hole-adjacent pixel does not move the answer."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    metres = flat()
    metres[74, 99] = 0.2                                # one pixel reading 800 mm too close
    assert sc.patch_z_under(metres, FINE, T, 99.5, 74.5, 0.0, 0.0) == pytest.approx(200.0, abs=1.0)


def test_an_empty_patch_is_an_empty_answer_and_not_a_zero():
    """A 0.0 would read as the floor, which is a height the tool could be driven to."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    assert sc.patch_z_under(np.zeros((150, 200)), FINE, T, 99.5, 74.5, 0.0, 0.0) is None
    # Nothing within the patch, though the window has plenty of points.
    assert sc.patch_z_under(flat(), FINE, T, 99.5, 74.5, 9000.0, 9000.0) is None


def test_a_pixel_outside_the_frame_is_an_empty_answer_and_not_a_crash():
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    for u, v in ((-50.0, -50.0), (9999.0, 9999.0)):
        assert sc.patch_z_under(flat(), FINE, T, u, v, 0.0, 0.0) is None


def test_the_patch_is_read_at_full_resolution_not_the_strided_cloud():
    """cloud_in_base's default stride would quarter the readings and take a 7 mm patch to one."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    points = sc.base_points_near_pixel(flat(), FINE, T, 99.5, 74.5, window_px=15)
    assert len(points) == 15 * 15, "the window skipped pixels"


def test_the_patch_window_and_the_whole_cloud_deproject_identically():
    """Both go through _deproject, so the number under the tool and the cloud in the viewer cannot
    disagree about where a pixel is."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    metres = flat()
    whole, _ = sc.cloud_in_base(np.zeros((150, 200, 3), np.uint8), metres, FINE, T, stride=1)
    window = sc.base_points_near_pixel(metres, FINE, T, 99.5, 74.5, window_px=3)
    for point in window:
        assert np.isclose(whole, point).all(axis=1).any(), point


def test_a_square_patch_is_square_and_not_a_disc():
    """"7 x 7 mm" has to mean that: a corner of the square is in, and a point just outside it is
    not, even though it is nearer the centre than the corner is."""
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    points = np.array([[3.4, 3.4, 111.0]])              # inside the square, outside a 3.5 mm disc
    assert sc.patch_z(points, 0.0, 0.0) == pytest.approx(111.0)
    assert sc.patch_z(np.array([[3.6, 0.0, 111.0]]), 0.0, 0.0) is None


def test_a_three_millimetre_patch_is_about_one_pixel_at_this_rigs_geometry():
    """Why PATCH_HALF_MM is 3.5 mm and not 1.5.

    The ground sample distance at the rig is 1.3 mm per pixel at 0.8 m and over 2 mm at the lab's
    1.4 m, so a 3 x 3 mm patch spans barely more than one pixel: its "median" would be a single
    depth reading, which is a different quantity wearing the same name. Measured on a real clip it
    held a median of one sample against about a dozen at 7 mm. This pins the arithmetic, the way
    test_the_settling_period_covers_the_bad_depth_of_every_clip pins SETTLE_S.
    """
    T = looking_down(height_m=1.0, at=(0.0, 0.0))
    points = sc.base_points_near_pixel(flat(), FINE, T, 99.5, 74.5, window_px=21)
    inside = lambda half: int((((np.abs(points[:, 0]) <= half)        # noqa: E731
                                & (np.abs(points[:, 1]) <= half)).sum()))
    assert inside(1.5) <= 4, "a 3 mm patch is not a median at this pitch"
    assert inside(3.5) >= 9, "a 7 mm patch should hold enough readings to be a median"
    assert sc.PATCH_HALF_MM == 3.5
