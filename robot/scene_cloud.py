"""The scene as a coloured point cloud in the robot's base frame, and files RobotStudio can import.

One frame's aligned depth map, deprojected through the colour intrinsics, then moved into the base
frame with T_base_cam -- the same chain perception.py uses for a single target, applied to every
pixel. So the cloud and the targets agree by construction: a target sits on its object in the cloud
exactly as far as the calibration lets it.

Deprojection here is the pinhole model and ignores distortion. The RealSense colour stream reports
zero coefficients in every clip in rosbags/, and align_to_recording.sheet_points makes the same
assumption; a frame with non-zero coefficients is refused rather than drawn slightly wrong.

Files
-----
    write_ply   binary PLY, metres. Opens in CloudCompare, MeshLab and Open3D; CloudCompare can
                convert it to .e57 for RobotStudio's point-cloud import if .pts is not accepted.
    write_pts   ASCII .pts: a count line, then "x y z intensity r g b" per point, in metres.
                RobotStudio (Home > Import Geometry > point cloud) reads this format.

Both are in the robot BASE frame, so imported at the station origin -- the base -- the cloud lands
where the robot will reach for it. If the station's robot base is not at its origin, attach the
imported cloud to the robot's base frame instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MM_PER_M = 1000.0
DEFAULT_STRIDE = 2          # every 2nd pixel each way: ~58k points at 640x360, plenty for a picture
MAX_RANGE_M = 3.0           # past this, a D435i reading at this baseline is mostly noise

# The patch of cloud read under the end effector, for the z a grasp is scored against (det_z_mm in
# an experiment's picks.csv). Half the side of a square, so 3.5 mm is the 7 x 7 mm square.
#
# Why 7 mm and not smaller: the ground sample distance on the floor is range / fx, and the floor is
# oblique to the ray, so it is NOT camera height / fx. Measured over 400 patch centres on a settled
# frame of 20261016_231841_clutter_med, at stride 1: a 3 x 3 mm patch held a median of ONE reading
# (70% of centres had one or none), 6 x 6 mm held 9, and 10 x 10 mm held 29. A 3 mm patch is one
# depth pixel wearing the word "median"; 7 mm is a median of about a dozen readings.
PATCH_HALF_MM = 3.5
# The pixel neighbourhood deprojected to find that patch. 15 px is +-7 px, which covers +-7 mm even
# at the coarsest geometry in the rig (about 4.7 mm per pixel on a 640x360 clip at 1.4 m).
PATCH_WINDOW_PX = 15


def _intrinsic(intrinsics, name: str) -> float:
    return float(intrinsics[name] if isinstance(intrinsics, dict) else getattr(intrinsics, name))


def _deproject(rows: np.ndarray, columns: np.ndarray, depth: np.ndarray,
               intrinsics) -> np.ndarray:
    """(N x 3) camera-frame metres for the pixels (rows, columns) at `depth` metres.

    One place, so the whole-frame cloud and the patch under the tool cannot deproject differently.
    """
    fx, fy = _intrinsic(intrinsics, "fx"), _intrinsic(intrinsics, "fy")
    ppx, ppy = _intrinsic(intrinsics, "ppx"), _intrinsic(intrinsics, "ppy")
    return np.column_stack([(columns - ppx) / fx * depth, (rows - ppy) / fy * depth, depth])


def _to_base_mm(points_cam_m: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """(N x 3) camera-frame metres into the base frame, in millimetres."""
    T = np.asarray(T_base_cam, dtype=np.float64)
    return (points_cam_m @ T[:3, :3].T + T[:3, 3]) * MM_PER_M


def require_pinhole(intrinsics) -> None:
    """ValueError unless the distortion coefficients are all zero, so the pinhole model is exact.

    Also what keeps the floor picture and the cloud in step (station_feed.py): both are built with
    the pinhole model, so neither may be used on a frame where it is not the camera's.
    """
    coeffs = intrinsics["coeffs"] if isinstance(intrinsics, dict) else getattr(intrinsics, "coeffs", [])
    if any(coeffs):
        raise ValueError(f"distortion coefficients {list(coeffs)}: the pinhole deprojection here "
                         f"would be wrong for them")


def cloud_in_camera(metres: np.ndarray, intrinsics, stride: int = DEFAULT_STRIDE,
                    max_range_m: float = MAX_RANGE_M) -> tuple[np.ndarray, np.ndarray]:
    """(N x 3 points in the camera frame in metres, N x 2 their (row, column)), valid depth only."""
    require_pinhole(intrinsics)
    stride = max(1, int(stride))
    rows, columns = np.mgrid[0:metres.shape[0]:stride, 0:metres.shape[1]:stride]
    depth = metres[rows, columns]
    valid = (depth > 0) & (depth < max_range_m)
    rows, columns, depth = rows[valid], columns[valid], depth[valid]
    return _deproject(rows, columns, depth, intrinsics), np.column_stack([rows, columns])


def cloud_in_base(image_bgr: np.ndarray, metres: np.ndarray, intrinsics, T_base_cam: np.ndarray,
                  stride: int = DEFAULT_STRIDE) -> tuple[np.ndarray, np.ndarray]:
    """(N x 3 points in the base frame in MILLIMETRES, N x 3 RGB uint8 colours)."""
    if image_bgr.shape[:2] != metres.shape[:2]:
        raise ValueError(f"image {image_bgr.shape[:2]} and depth {metres.shape[:2]} are not aligned")
    points_cam, pixels = cloud_in_camera(metres, intrinsics, stride)
    colours = image_bgr[pixels[:, 0], pixels[:, 1]][:, ::-1].astype(np.uint8)
    return _to_base_mm(points_cam, T_base_cam), colours


def base_points_near_pixel(metres: np.ndarray, intrinsics, T_base_cam: np.ndarray, u_px: float,
                           v_px: float, window_px: int = PATCH_WINDOW_PX,
                           max_range_m: float = MAX_RANGE_M) -> np.ndarray:
    """The valid depth pixels of a square window round (u, v), as N x 3 base-frame millimetres.

    Stride 1, always: the patch under the tool is only a pixel or two wide (see PATCH_HALF_MM), so
    cloud_in_base's DEFAULT_STRIDE would leave it with one reading or none. A window clipped by the
    frame's edge, or one with no valid depth in it, gives an empty array rather than raising: a
    grasp has already happened by the time this is asked for, and losing its row would be worse
    than losing this one number.
    """
    require_pinhole(intrinsics)
    metres = np.asarray(metres)
    half = max(0, int(window_px) // 2)
    row, column = int(round(v_px)), int(round(u_px))
    row0, row1 = max(0, row - half), min(metres.shape[0], row + half + 1)
    column0, column1 = max(0, column - half), min(metres.shape[1], column + half + 1)
    if row0 >= row1 or column0 >= column1:
        return np.empty((0, 3))
    rows, columns = np.mgrid[row0:row1, column0:column1]
    depth = metres[rows, columns]
    valid = (depth > 0) & (depth < max_range_m)
    if not valid.any():
        return np.empty((0, 3))
    return _to_base_mm(_deproject(rows[valid], columns[valid], depth[valid], intrinsics),
                       T_base_cam)


def patch_z(points_base_mm: np.ndarray, x_mm: float, y_mm: float,
            half_mm: float = PATCH_HALF_MM) -> float | None:
    """The median base z of the points inside a square patch about (x, y), or None if it is empty.

    Square and not a disc, so "7 x 7 mm" means that. None is "nothing was measured here" and must
    stay empty in a log: a 0.0 would read as the floor, and the object's own perceived height is
    already its own column, so filling it in from there would make the two agree by construction.
    """
    points = np.asarray(points_base_mm)
    if points.size == 0:
        return None
    inside = (np.abs(points[:, 0] - x_mm) <= half_mm) & (np.abs(points[:, 1] - y_mm) <= half_mm)
    return float(np.median(points[inside, 2])) if inside.any() else None


def patch_z_under(metres: np.ndarray, intrinsics, T_base_cam: np.ndarray, u_px: float, v_px: float,
                  x_mm: float, y_mm: float, *, half_mm: float = PATCH_HALF_MM,
                  window_px: int = PATCH_WINDOW_PX) -> float | None:
    """The height the camera measured under (x, y), from the pixels round the one it came from.

    Anchored on the pixel because a target's base (x, y) *is* the deprojection of its centroid
    pixel (perception.measure_targets), so those are the pixels that look at that spot -- and going
    the other way, base (x, y) to a pixel, is nonlinear in the z this is trying to find.
    """
    points = base_points_near_pixel(metres, intrinsics, T_base_cam, u_px, v_px, window_px)
    return patch_z(points, x_mm, y_mm, half_mm)


def write_ply(path, points_mm: np.ndarray, colours: np.ndarray) -> Path:
    """Binary little-endian PLY, in metres."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = np.empty(len(points_mm), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                              ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    metres = np.asarray(points_mm, dtype=np.float64) / MM_PER_M
    records["x"], records["y"], records["z"] = metres[:, 0], metres[:, 1], metres[:, 2]
    records["red"], records["green"], records["blue"] = colours[:, 0], colours[:, 1], colours[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment TrashPicker scene, robot base frame, metres\n"
              f"element vertex {len(records)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(records.tobytes())
    return path


def write_pts(path, points_mm: np.ndarray, colours: np.ndarray) -> Path:
    """ASCII .pts: count, then "x y z intensity r g b" per line, in metres."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metres = np.asarray(points_mm, dtype=np.float64) / MM_PER_M
    intensity = np.zeros((len(metres), 1))
    table = np.hstack([metres, intensity, colours.astype(np.float64)])
    with open(path, "w", encoding="ascii") as handle:
        handle.write(f"{len(table)}\n")
        np.savetxt(handle, table, fmt=["%.5f", "%.5f", "%.5f", "%d", "%d", "%d", "%d"])
    return path
