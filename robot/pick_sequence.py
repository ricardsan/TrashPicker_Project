"""What the robot does with a target: over it, down, grip, up, drop, home, and ask.

Nothing here knows about cameras. A Target comes in with its position already in the base frame.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot.art_camera_client import (HOME_Z_MM, X_MAX_MM, X_MIN_MM, Y_MAX_MM,  # noqa: E402
                                     Y_MIN_MM, Z_TABLE_MM, ArtCameraClient, MoveRejected)
from robot.perception import Target  # noqa: E402

# #################################################################################################
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>  DUMMY DROP LOCATIONS -- EDIT THESE BY HAND  <<<<<<<<<<<<<<<<<<<<<<<<
#
# Where each class is released: (x, y, z) in mm, in the robot's base frame, keyed by class id.
# The bins of the table setup, in a row behind the robot at x -350, measured from the cross
# (2026-12-06). These are what the robot is sent to; pDrop0..pDrop3 in rapid/ArtCamera.modx are
# not used. check_drop_locations() refuses at startup anything the controller would
# reject, and a class with no entry here is skipped before the robot moves.
DROP_LOCATIONS_MM: dict[int, tuple[float, float, float]] = {
    0: (-350.0, 505.0, 120.0),      # glass - orange
    1: (-350.0, 210.0, 120.0),      # metal
    2: (-350.0, -380.0, 120.0),      # paper - blue
    3: (-350.0, -85.0, 120.0),      # plastic - yellow
}
# #################################################################################################

# The plane the arm travels in: home's z, so the first move over the object does not change height.
APPROACH_Z_MM = HOME_Z_MM

# What a grasp z may be. The controller has no check on z (a TODO in InWorkspace), so this is the
# only thing between a bad depth reading and the table. The base's +z is up, as checked in
# RobotStudio, so the upper limit is the approach plane: a z above it would turn the descent into a
# climb, and only comes from a calibration that does not match the scene. A clip through the real
# calibration.txt reads about 628 mm, which is exactly that.
#
# The margin is because Z_TABLE_MM is the table's surface, so a TCP sent exactly there is touching
# it, and z is not that exact. Settled depth was measured at 9 mm (p95) at 0.75 m, which grows with
# the square of the range to an estimated 30 mm at the rig's 1.4 m, before any calibration error.
# The camera now hangs about 0.79 m over the floor, so 10 mm covers that noise. Anything whose top
# reads under 10 mm above the floor is skipped. Raise this if the camera goes higher.
GRASP_Z_MARGIN_MM = 1.0
GRASP_Z_MIN_MM = Z_TABLE_MM + GRASP_Z_MARGIN_MM
GRASP_Z_MAX_MM = APPROACH_Z_MM

# The line the RG6's fingers close along at rz = 0, which is pHome's orientation: degrees from the
# base's +x, anticlockwise seen from above. 0 is along the base's x, read off the RobotStudio station.
FINGER_CLOSE_AXIS_AT_RZ0_DEG = 0.0

# #################################################################################################
# >>>>>>>>>>>>>>>>>>>>>>  THE FINGER HALF-SPAN -- MEASURE THIS ON THE RG6  <<<<<<<<<<<<<<<<<<<<<<<<<
#
# How far each fingertip sits from the TCP along the closing line, at the opening grip_open leaves.
# This is what an experiment's picks.csv records as finger1_*/finger2_*, and what the floor picture
# and the 3D view draw, so it has to be the real gripper and not a length that looks right: it
# replaced floor_overlay's 60 mm and live_view's 40 mm, neither of which was ever measured.
FINGER_HALF_OPEN_MM = 56.0 # 80.0     # RG6, fully open. CHECK AGAINST THE REAL TOOL. 
# #################################################################################################

# How close two grasps have to be to count as tries at the same object, for the run's
# three-failures-in-a-row warning and for picks.csv's attempts_before. The detector re-measures a
# failed object a few millimetres off, so this is wide enough to follow it and narrow enough not to
# swallow its neighbour.
SAME_OBJECT_RADIUS_MM = 40.0


# The bins are behind the robot and the objects in front of it. RAPID moves in straight lines
# (MoveL), and a straight line from in front to behind passes next to the base's z axis, through the
# robot itself, where the controller stops with a singularity or reach error. So a move whose line
# comes nearer the axis than this goes round the base instead, on an arc at the approach height.
BASE_CLEARANCE_MM = 300.0
ARC_STEP_DEG = 30.0                 # each chord then stays within 3.5% of the arc's radius
ARC_MIN_RADIUS_MM = 350.0           # never swing the tool closer to the base than this

EXTRINSICS_HINT = ("This position comes from the extrinsics in use, named at the start of the run. "
                   "--calibration changes them.")


class PickAborted(RuntimeError):
    """The robot is holding something and cannot carry on. It has been left where it is."""


def check_drop_locations(locations=None) -> None:
    """Refuse to start with a drop location the controller would reject mid-pick, gripper closed."""
    for cls, (x, y, z) in (DROP_LOCATIONS_MM if locations is None else locations).items():
        if not (X_MIN_MM <= x <= X_MAX_MM and Y_MIN_MM <= y <= Y_MAX_MM):
            raise SystemExit(f"DROP_LOCATIONS_MM[{cls}] = ({x}, {y}, {z}) is outside the workspace "
                             f"(x {X_MIN_MM:.0f}..{X_MAX_MM:.0f}, y {Y_MIN_MM:.0f}..{Y_MAX_MM:.0f})")
        if not Z_TABLE_MM <= z <= APPROACH_Z_MM:
            raise SystemExit(f"DROP_LOCATIONS_MM[{cls}] = ({x}, {y}, {z}): z must be between the "
                             f"table and the approach plane ({Z_TABLE_MM:.0f}.."
                             f"{APPROACH_Z_MM:.0f}), and the controller does not check it")


def gripper_rz_deg(base_axis_deg: float | None) -> float | None:
    """The rz that closes the fingers across an object's long axis, or None if it has no axis.

    rz turns the tool about the base's +z, so at rz the fingers close along
    FINGER_CLOSE_AXIS_AT_RZ0_DEG + rz. Two fingers look the same turned by 180 degrees, so of the two
    answers this takes the one in [-90, 90), which is the smaller turn away from pHome.
    """
    if base_axis_deg is None:
        return None
    return (base_axis_deg + 90.0 - FINGER_CLOSE_AXIS_AT_RZ0_DEG + 90.0) % 180.0 - 90.0


# pHome's orientation in rapid/ArtCamera.modx, [q1 q2 q3 q4] = [w x y z]: turned 180 degrees about y,
# so the tool's z points straight down. A move with rz is OrientZYX(rz, 0, 0) * pHome.rot.
HOME_QUATERNION = (0.0, 0.0, 1.0, 0.0)


def _quaternion_product(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _angle(degrees: float) -> float:
    """In (-180, 180], rounded, so 180 and -180 (and -0.0) print the same."""
    value = round(degrees, 3)
    value = (value + 180.0) % 360.0 - 180.0
    return 180.0 if value == -180.0 else value + 0.0


def tcp_orientation(rz_deg: float | None) -> dict:
    """The orientation RAPID gives the TCP for a move with rz (None keeps pHome's): the quaternion
    q1..q4 as in a robtarget, and Euler ZYX angles as RobotStudio shows them (degrees)."""
    half = math.radians(rz_deg or 0.0) / 2.0
    w, x, y, z = _quaternion_product((math.cos(half), 0.0, 0.0, math.sin(half)), HOME_QUATERNION)
    ez = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    ey = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    ex = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return {"tcp_q1": round(w, 6) + 0.0, "tcp_q2": round(x, 6) + 0.0, "tcp_q3": round(y, 6) + 0.0,
            "tcp_q4": round(z, 6) + 0.0,
            "tcp_rz_deg": _angle(ez), "tcp_ry_deg": _angle(ey), "tcp_rx_deg": _angle(ex)}


def grasp_pose(target: Target) -> dict:
    """Where the TCP goes for `target` and how it is turned: the grasp point, the approach plane above
    it, and tcp_orientation. The same numbers pick_and_place sends."""
    x, y, _ = target.xyz_base_mm
    rz = gripper_rz_deg(target.base_axis_deg)
    return {"tcp_x_mm": x, "tcp_y_mm": y, "tcp_z_mm": grasp_z_for(target),
            "approach_z_mm": APPROACH_Z_MM, "rz_deg": rz, **tcp_orientation(rz)}


def fingertips_base_mm(x_mm: float, y_mm: float, rz_deg: float | None):
    """Where the two fingertips are, in base mm, for a grasp commanded at (x, y) with `rz_deg`.

    ((x1, y1), (x2, y2)), or None when there is no rz: a one-pixel mask keeps pHome's orientation,
    so there is no closing line to put them on. One place, so the picture sent to RobotStudio, the
    3D view and the log cannot disagree about where the fingers were.
    """
    if rz_deg is None:
        return None
    angle = math.radians(FINGER_CLOSE_AXIS_AT_RZ0_DEG + rz_deg)
    dx, dy = math.cos(angle) * FINGER_HALF_OPEN_MM, math.sin(angle) * FINGER_HALF_OPEN_MM
    return (x_mm - dx, y_mm - dy), (x_mm + dx, y_mm + dy)


def grasp_z_for(target: Target) -> float:
    """The z the TCP goes down to for `target`. One place, so the log and the viewer agree with the move."""
    perceived_z = target.xyz_base_mm[2]
    # #############################################################################################
    # >>> THE GRASP Z: STILL TO BE TUNED <<<
    # This is the z of the point the camera saw, moved into the base frame, which is the object's
    # top surface at its centroid. The TCP stops exactly there, so the fingertips reach the surface
    # and do not straddle the object. Going below the surface by some depth, or a per-class height,
    # goes here. It used to be -perceived_z, which sent the TCP under the floor. GRASP_Z_MIN_MM
    # still keeps whatever this returns above the floor.
    return perceived_z
    # #############################################################################################


def distance_from_base_axis(start_xy, end_xy) -> float:
    """How near the straight line from start to end (x, y in mm) comes to the base's z axis."""
    (x0, y0), (x1, y1) = start_xy, end_xy
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, -(x0 * dx + y0 * dy) / length2))
    return math.hypot(x0 + t * dx, y0 + t * dy)


def around_the_base(start_xy, end_xy, z: float) -> list[tuple[float, float, float]]:
    """The points between start and end that keep a straight-line move clear of the base.

    Empty when the straight line is already clear. Otherwise points on an arc round the base at
    height z, every ARC_STEP_DEG at most, the last one straight above `end`. The angle runs from
    start to end without crossing behind the robot (+-180 degrees), the way axis 1 can turn.
    """
    if distance_from_base_axis(start_xy, end_xy) >= BASE_CLEARANCE_MM:
        return []
    a0, a1 = (math.atan2(y, x) for x, y in (start_xy, end_xy))
    r0, r1 = (max(ARC_MIN_RADIUS_MM, math.hypot(x, y)) for x, y in (start_xy, end_xy))
    steps = max(1, math.ceil(abs(a1 - a0) / math.radians(ARC_STEP_DEG)))
    points = []
    for k in range(1, steps + 1):
        f = k / steps
        angle, radius = a0 + f * (a1 - a0), r0 + f * (r1 - r0)
        points.append((round(radius * math.cos(angle), 1), round(radius * math.sin(angle), 1), z))
    if math.hypot(*end_xy) >= ARC_MIN_RADIUS_MM:    # the last point straight above the end itself
        points[-1] = (float(end_xy[0]), float(end_xy[1]), z)
    return points


def pick_and_place(robot: ArtCameraClient, target: Target) -> bool:
    """One whole pick, starting and ending at home. True if the whole sequence ran.

    True does not mean an object was held: RAPID's GripClose answers DONE even when it times out.

    A target that cannot be attempted returns False with the robot at home, and the operator
    decides what next. Once the gripper has closed, a refused move raises PickAborted instead:
    opening or going home from there would drop whatever it holds.
    """
    cls = target.cls
    x, y, _ = target.xyz_base_mm
    grasp_z = grasp_z_for(target)

    # None means a one-pixel mask, which keeps pHome's orientation. On a round object the angle is
    # arbitrary, and the turn is harmless. The drop move carries no rz, so the tool comes back to
    # pHome's orientation on the way there.
    rz = gripper_rz_deg(target.base_axis_deg)
    turned = "" if rz is None else f", rz {rz:.1f}"

    drop = DROP_LOCATIONS_MM.get(cls)
    if drop is None:
        print(f"  SKIPPED: no drop location for class {cls} ({target.name}) in DROP_LOCATIONS_MM.")
        return False
    if not GRASP_Z_MIN_MM <= grasp_z <= GRASP_Z_MAX_MM:
        print(f"  SKIPPED: z = {grasp_z:.1f} mm is outside {GRASP_Z_MIN_MM:.0f}.."
              f"{GRASP_Z_MAX_MM:.0f} mm, so the robot did not move.")
        # A z under the floor is a flat object or a bad reading, which says nothing about --calibration.
        if grasp_z > GRASP_Z_MAX_MM:
            print(f"  {EXTRINSICS_HINT}")
        return False

    try:
        print(f"  moving over the object: ({x:.1f}, {y:.1f}, {APPROACH_Z_MM:.1f}{turned})")
        robot.move_to(cls, x, y, APPROACH_Z_MM, rz)
        print(f"  moving down: ({x:.1f}, {y:.1f}, {grasp_z:.1f}{turned})")
        robot.move_to(cls, x, y, grasp_z, rz)
    except MoveRejected as rejection:
        print(f"  SKIPPED: {rejection}. {EXTRINSICS_HINT}")
        print("  going home")
        robot.home()
        return False

    print("  closing the gripper")
    robot.grip_close()

    try:
        print(f"  moving back up: ({x:.1f}, {y:.1f}, {APPROACH_Z_MM:.1f}{turned})")
        robot.move_to(cls, x, y, APPROACH_Z_MM, rz)
        for via in around_the_base((x, y), drop[:2], APPROACH_Z_MM):
            print(f"  round the base: ({via[0]:.1f}, {via[1]:.1f}, {via[2]:.1f})")
            robot.move_to(cls, *via)
        print(f"  moving to the drop location for {target.name}: {drop}")
        robot.move_to(cls, *drop)
    except MoveRejected as rejection:
        raise PickAborted(f"{rejection}, with the gripper closed. The robot has been left where "
                          f"it is, still holding the object.") from rejection

    print("  opening the gripper")
    robot.grip_open()
    print("  going home")
    robot.home()
    return True


def run_picks(robot: ArtCameraClient, targets, keys, on_picked=None, on_target=None) -> int:
    """Work down the list, asking between picks. Returns how many whole sequences ran.

    `on_picked(position, target, ran)`, when given, is called after each target with whether its
    whole sequence ran: the experiment log and the live view hang off it. It runs with the robot at
    home and may ask the operator for a key.

    `on_target(position, target)`, when given, is called just before the robot is sent anywhere,
    which is where a log records when the grasp started.
    """
    completed = 0
    for position, target in enumerate(targets, 1):
        x, y, z = target.xyz_base_mm
        print(f"\n--- Target {position} of {len(targets)}: {target.name}, base "
              f"({x:.1f}, {y:.1f}, {z:.1f}) mm, {target.z_cam_m:.3f} m from the camera")
        if on_target is not None:
            on_target(position, target)
        ran = pick_and_place(robot, target)
        completed += ran
        if on_picked is not None:
            on_picked(position, target, ran)

        if position == len(targets):
            print("\nThat was the last detection in the list.")
            break
        print(f"\nRobot is at home. Press 'c' to continue with target {position + 1} of "
              f"{len(targets)}, or 's' to stop.")
        print("The key works in the image window or in this terminal.")
        if keys.wait_for("cs") == "s":
            print("Stopping.")
            break
    return completed
