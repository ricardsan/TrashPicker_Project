"""The order of things a robot is told, and what happens when it says no."""
from __future__ import annotations

import math

import pytest

from robot.art_camera_client import Z_TABLE_MM, ArtCameraClient, RobotError
from robot.mock.fake_rapid import DROP, FakeRapid
from robot import pick_sequence
from robot.pick_sequence import (APPROACH_Z_MM, DROP_LOCATIONS_MM, FINGER_CLOSE_AXIS_AT_RZ0_DEG,
                                 FINGER_HALF_OPEN_MM, GRASP_Z_MAX_MM, GRASP_Z_MIN_MM, PickAborted,
                                 around_the_base, fingertips_base_mm, gripper_rz_deg,
                                 pick_and_place, run_picks)
from synthetic import ScriptedKeys, make_target

HOME, GRIP_OPEN, GRIP_CLOSE = "-1,0,0,0", "-2,0,0,0", "-3,0,0,0"


def to_the_drop(cls, x, y):
    """The messages from over (x, y) to cls's drop location: round the base if it has to, then down."""
    drop = DROP_LOCATIONS_MM[cls]
    return ([f"{cls},{vx:.1f},{vy:.1f},{vz:.1f}" for vx, vy, vz in around_the_base((x, y), drop[:2], APPROACH_Z_MM)]
            + [f"{cls},{drop[0]:.1f},{drop[1]:.1f},{drop[2]:.1f}"])


def drop_message(cls: int) -> str:
    """The move that takes a class to its bin, read off DROP_LOCATIONS_MM rather than copied.

    Those coordinates are hand-edited against the real bins -- the banner in pick_sequence.py says
    as much -- so a test that spells them out goes stale the next time a bin is measured, and says
    the pick sequence is broken when all that changed was a number it is supposed to read.
    """
    x, y, z = DROP_LOCATIONS_MM[cls]
    return f"{cls},{x:.1f},{y:.1f},{z:.1f}"


def session(script):
    """A scripted controller and a client on it, for a failure at a chosen message."""
    server = FakeRapid(script=script)
    server.__enter__()
    client = ArtCameraClient("127.0.0.1", server.port, reply_timeout_s=2.0)
    client.connect()
    return server, client


def test_the_whole_sequence_in_order(client, rapid):
    """Over it at home's height, down, grip, back up, drop, open, home. Nothing else."""
    assert pick_and_place(client, make_target(cls=2, base=(400.0, 100.0, 120.0))) is True
    assert rapid.received == [
        "2,400.0,100.0,400.0",      # over the object, z unchanged from home
        "2,400.0,100.0,120.0",      # straight down to the z it perceived
        GRIP_CLOSE,
        "2,400.0,100.0,400.0",      # back up to where it started
        *to_the_drop(2, 400.0, 100.0),  # round the base to the drop location for class 2
        GRIP_OPEN,
        HOME,
    ]


def test_it_ends_at_home_with_the_gripper_open(client, rapid):
    pick_and_place(client, make_target())
    assert rapid.pose == rapid.limits["pHome"]
    assert rapid.gripper == "open"


@pytest.mark.parametrize("cls", sorted(DROP_LOCATIONS_MM))
def test_each_class_goes_to_its_own_drop_location(client, rapid, cls):
    pick_and_place(client, make_target(cls=cls))
    x, y, z = DROP_LOCATIONS_MM[cls]
    assert rapid.received[rapid.received.index(GRIP_OPEN) - 1] == f"{cls},{x:.1f},{y:.1f},{z:.1f}"


def test_the_descent_is_vertical_and_the_climb_retraces_it(client, rapid):
    pick_and_place(client, make_target(base=(321.5, -77.2, 150.0)))
    over, down, _, up = rapid.received[:4]
    assert over.split(",")[1:3] == down.split(",")[1:3] == up.split(",")[1:3]
    assert over == up


@pytest.mark.parametrize("z", [GRASP_Z_MIN_MM, 136.3, 245.0, GRASP_Z_MAX_MM - 0.1])
def test_going_down_is_a_lower_positive_z(client, rapid, z):
    """The base's +z is up, as checked in RobotStudio, so a positive z below the approach plane is a
    descent. This is the sign a scene has to arrive with: it is sent as it is."""
    pick_and_place(client, make_target(base=(400.0, 100.0, z)))
    over, down = (float(message.split(",")[3]) for message in rapid.received[:2])
    assert over == APPROACH_Z_MM
    assert down == pytest.approx(z, abs=0.05)
    assert 0.0 < down < over


# =============================================================================
# the z guard
# =============================================================================
@pytest.mark.parametrize("z", [GRASP_Z_MIN_MM - 0.1, -50.0, -136.3, GRASP_Z_MAX_MM + 0.1,
                               416.3,   # the tall bottle in the stacked clip: would climb
                               628.0,   # a clip's sheet through the real calibration: would climb
                               780.0, Z_TABLE_MM, float("nan"), float("inf"), float("-inf")])
def test_a_z_outside_the_guard_does_not_move_the_robot_at_all(client, rapid, capsys, z):
    """The controller would accept these: InWorkspace does not look at z."""
    assert pick_and_place(client, make_target(base=(400.0, 0.0, z))) is False
    assert rapid.received == []
    assert "SKIPPED" in capsys.readouterr().out


def test_only_a_z_above_the_approach_plane_points_at_the_extrinsics(client, capsys):
    """A z under the floor is a flat object or a bad reading, with any extrinsics."""
    pick_and_place(client, make_target(base=(400.0, 0.0, 628.0)))
    assert "extrinsics in use" in capsys.readouterr().out
    pick_and_place(client, make_target(base=(400.0, 0.0, 80.0)))
    assert "extrinsics in use" not in capsys.readouterr().out


def test_a_rejected_position_points_at_the_extrinsics_and_at_no_particular_file(capsys):
    server, client = session({0: "REJECTED"})
    try:
        pick_and_place(client, make_target(base=(400.0, 0.0, 120.0)))
    finally:
        client.close()
        server.__exit__(None, None, None)
    out = capsys.readouterr().out
    assert "extrinsics in use" in out
    assert "calibration_rosbag_demo" not in out and "calibration.txt" not in out


@pytest.mark.parametrize("z", [GRASP_Z_MIN_MM, GRASP_Z_MAX_MM])
def test_the_ends_of_the_guard_are_allowed(client, z):
    assert pick_and_place(client, make_target(base=(400.0, 0.0, z))) is True


def test_a_class_with_no_drop_location_does_not_move_the_robot(client, rapid, capsys):
    assert pick_and_place(client, make_target(cls=9)) is False
    assert rapid.received == []
    assert "no drop location" in capsys.readouterr().out


# =============================================================================
# the gripper's rz
# =============================================================================
def line_distance_deg(a: float, b: float) -> float:
    """Between two lines, which wrap at 180."""
    difference = abs(a - b) % 180.0
    return min(difference, 180.0 - difference)


def test_the_fingers_close_along_the_bases_x_at_rz_0():
    """Read off the RobotStudio station."""
    assert FINGER_CLOSE_AXIS_AT_RZ0_DEG == 0.0


@pytest.mark.parametrize("axis, rz", [
    (0.0, -90.0),       # lying along x: the fingers have to turn to close along y
    (90.0, 0.0),        # lying along y: the fingers already close across it
    (45.0, -45.0),
    (135.0, 45.0),
    (1.0, -89.0),
    (179.0, 89.0),
])
def test_the_rz_for_an_object_axis(axis, rz):
    assert gripper_rz_deg(axis) == pytest.approx(rz)


def test_the_fingers_end_up_across_the_axis_at_every_angle_with_the_smaller_turn():
    for axis in [value / 2.0 for value in range(360)]:
        rz = gripper_rz_deg(axis)
        assert -90.0 <= rz < 90.0
        assert line_distance_deg(FINGER_CLOSE_AXIS_AT_RZ0_DEG + rz, axis) == pytest.approx(90.0)


def test_the_rz_follows_how_the_fingers_are_mounted(monkeypatch):
    """30 and not 90, which is its own negative modulo 180 and so cannot catch a wrong sign."""
    monkeypatch.setattr(pick_sequence, "FINGER_CLOSE_AXIS_AT_RZ0_DEG", 30.0)
    assert gripper_rz_deg(0.0) == pytest.approx(60.0)
    assert gripper_rz_deg(90.0) == pytest.approx(-30.0)


def test_no_axis_means_no_rz():
    assert gripper_rz_deg(None) is None


def test_over_down_and_up_carry_the_rz_and_the_drop_does_not(client, rapid):
    target = make_target(cls=2, base=(400.0, 100.0, 120.0), base_axis_deg=45.0)
    assert pick_and_place(client, target) is True
    assert rapid.received == [
        "2,400.0,100.0,400.0,-45.0",
        "2,400.0,100.0,120.0,-45.0",
        GRIP_CLOSE,
        "2,400.0,100.0,400.0,-45.0",
        *to_the_drop(2, 400.0, 100.0),
        GRIP_OPEN,
        HOME,
    ]


def test_the_tool_turns_before_it_goes_down(client, rapid):
    """So the fingers reach the object already lined up, and do not sweep round it on the way."""
    pick_and_place(client, make_target(base_axis_deg=30.0))
    assert rapid.received[0].endswith(",-60.0")


def test_a_target_with_no_axis_sends_four_fields_on_every_move(client, rapid):
    pick_and_place(client, make_target(base_axis_deg=None))
    assert all(message.count(",") == 3 for message in rapid.received)


def test_the_operator_is_shown_the_rz(client, capsys):
    pick_and_place(client, make_target(base_axis_deg=45.0))
    assert "rz -45.0" in capsys.readouterr().out


def test_every_rz_a_pick_can_send_is_one_the_controller_accepts(client, rapid):
    """Otherwise a turn could be refused after the gripper has closed, with an object in the air."""
    for axis in [value * 7.5 for value in range(24)]:
        assert pick_and_place(client, make_target(base_axis_deg=axis)) is True


# =============================================================================
# when the controller says no
# =============================================================================
def test_rejected_over_the_object_skips_it_and_goes_home(capsys):
    server, client = session({0: "REJECTED"})
    try:
        assert pick_and_place(client, make_target(base=(400.0, 0.0, 120.0))) is False
        assert server.received == ["0,400.0,0.0,400.0", HOME]
        assert GRIP_CLOSE not in server.received
        assert "SKIPPED" in capsys.readouterr().out
    finally:
        client.close()
        server.__exit__(None, None, None)


def test_the_grasp_z_is_the_top_of_the_object_and_stays_above_the_floor():
    from robot.pick_sequence import grasp_z_for
    assert grasp_z_for(make_target(base=(400.0, 0.0, 88.3))) == 88.3
    assert GRASP_Z_MIN_MM > Z_TABLE_MM == 0.0


def test_rejected_on_the_way_down_goes_home_without_gripping():
    server, client = session({1: "REJECTED"})
    try:
        assert pick_and_place(client, make_target()) is False
        assert server.received[2:] == [HOME]
        assert GRIP_CLOSE not in server.received
    finally:
        client.close()
        server.__exit__()


@pytest.mark.parametrize("failing", [3, 4], ids=["climbing", "to the drop location"])
def test_rejected_while_holding_stops_without_letting_go(failing):
    """Opening or going home from here would drop whatever it holds, somewhere unplanned."""
    server, client = session({failing: "REJECTED"})
    try:
        with pytest.raises(PickAborted, match="still holding"):
            pick_and_place(client, make_target())
        assert len(server.received) == failing + 1
        assert GRIP_OPEN not in server.received
        assert HOME not in server.received
        assert server.gripper == "closed"
    finally:
        client.close()
        server.__exit__()


@pytest.mark.parametrize("failing", range(7))
def test_a_parse_error_anywhere_sends_nothing_more(failing):
    server, client = session({failing: "PARSE_ERROR"})
    try:
        with pytest.raises(RobotError):
            pick_and_place(client, make_target())
        assert len(server.received) == failing + 1
    finally:
        client.close()
        server.__exit__()


@pytest.mark.parametrize("failing", range(7))
def test_a_lost_connection_anywhere_is_a_stop(failing):
    server, client = session({failing: DROP})
    try:
        with pytest.raises(RobotError, match="closed the connection"):
            pick_and_place(client, make_target())
    finally:
        client.close()
        server.__exit__()


# =============================================================================
# between picks
# =============================================================================
def test_c_moves_on_to_the_second_target_in_the_list(client, rapid):
    targets = [make_target(cls=0, base=(300.0, 0.0, 100.0)),
               make_target(cls=1, base=(350.0, 0.0, 100.0))]
    assert run_picks(client, targets, ScriptedKeys(waited=["c"])) == 2
    moves = [message for message in rapid.received if not message.startswith("-")]
    second = moves.index(next(m for m in moves if m.startswith("1,350.0")))
    assert moves[0].startswith("0,300.0") and moves[second:second + 2] == ["1,350.0,0.0,400.0", "1,350.0,0.0,100.0"]


def test_s_stops_with_the_robot_at_home_and_the_rest_untouched(client, rapid, capsys):
    targets = [make_target(base=(300.0, 0.0, 100.0)), make_target(base=(350.0, 0.0, 100.0))]
    assert run_picks(client, targets, ScriptedKeys(waited=["s"])) == 1
    assert not any(message.startswith(("0,350.0,0.0", "1,350.0,0.0", "2,350.0,0.0", "3,350.0,0.0"))
                   for message in rapid.received)
    assert rapid.received[-1] == HOME
    assert "Stopping" in capsys.readouterr().out


def test_it_prints_what_to_press(client, capsys):
    run_picks(client, [make_target(), make_target()], ScriptedKeys(waited=["s"]))
    out = capsys.readouterr().out
    assert "Press 'c'" in out and "'s' to stop" in out


def test_only_c_and_s_are_asked_for(client):
    keys = ScriptedKeys(waited=["s"])
    run_picks(client, [make_target(), make_target()], keys)
    assert keys.asked == ["cs"]


def test_there_is_no_prompt_after_the_last_target(client, capsys):
    keys = ScriptedKeys()
    assert run_picks(client, [make_target()], keys) == 1
    assert keys.asked == []
    assert "last detection" in capsys.readouterr().out


def test_a_skipped_target_still_asks_before_the_next(client, rapid):
    """Skipping is not a go-ahead: the operator decides whether the next one is wanted."""
    targets = [make_target(base=(400.0, 0.0, 900.0)),      # refused by the z guard
               make_target(base=(350.0, 0.0, 100.0))]
    keys = ScriptedKeys(waited=["c"])
    assert run_picks(client, targets, keys) == 1
    assert keys.asked == ["cs"]


def test_every_target_gets_a_turn_and_the_count_is_of_placed_objects(client):
    targets = [make_target(base=(300.0, 0.0, 100.0)),
               make_target(base=(300.0, 0.0, 900.0)),      # refused by the guard
               make_target(base=(350.0, 0.0, 100.0))]
    assert run_picks(client, targets, ScriptedKeys(waited=["c", "c"])) == 2


def test_nothing_in_the_list_sends_nothing(client, rapid):
    assert run_picks(client, [], ScriptedKeys()) == 0
    assert rapid.received == []


# =============================================================================
# the drop move goes round the base, not through it
# =============================================================================
from robot.pick_sequence import (ARC_MIN_RADIUS_MM, ARC_STEP_DEG, BASE_CLEARANCE_MM,  # noqa: E402
                                 around_the_base, distance_from_base_axis)


def test_a_line_in_front_of_the_base_needs_no_detour():
    assert around_the_base((300.0, -270.0), (600.0, 200.0), 400.0) == []


@pytest.mark.parametrize("drop", [(-350.0, 505.0), (-350.0, 210.0), (-350.0, -85.0), (-350.0, -380.0)])
@pytest.mark.parametrize("pick", [(302.1, -268.8), (298.8, 0.1), (150.0, 250.0), (450.0, -350.0)])
def test_every_leg_to_a_bin_behind_the_robot_stays_clear_of_the_base(pick, drop):
    via = around_the_base(pick, drop, 400.0)
    if not via:                                          # the straight line is already clear
        assert distance_from_base_axis(pick, drop) >= BASE_CLEARANCE_MM
        return
    assert via[-1][:2] == drop and all(z == 400.0 for _, _, z in via)
    legs = [pick] + [p[:2] for p in via]
    floor = ARC_MIN_RADIUS_MM * math.cos(math.radians(ARC_STEP_DEG / 2)) - 1
    assert distance_from_base_axis(legs[0], legs[1]) >= min(floor, 0.95 * math.hypot(*pick))
    for a, b in zip(legs[1:], legs[2:]):
        assert distance_from_base_axis(a, b) >= floor
    # never through the back (+-180 degrees), which axis 1 cannot turn through
    angles = [math.degrees(math.atan2(y, x)) for x, y in legs]
    assert all(abs(b - a) <= ARC_STEP_DEG + 0.1 for a, b in zip(angles, angles[1:]))


def test_the_move_that_got_stuck_now_goes_round():
    assert distance_from_base_axis((302.1, -268.8), (-350.0, 210.0)) < BASE_CLEARANCE_MM
    assert len(around_the_base((302.1, -268.8), (-350.0, 210.0), 400.0)) >= 6


# =============================================================================
# the fingertips
# =============================================================================
def test_the_fingertips_straddle_the_grasp_point_across_the_objects_axis():
    tips = fingertips_base_mm(400.0, 100.0, gripper_rz_deg(0.0))
    # The object lies along base +x, so the fingers close along +y, one each side of the point.
    assert tips[0][0] == pytest.approx(400.0) and tips[1][0] == pytest.approx(400.0)
    assert sorted(tip[1] for tip in tips) == [pytest.approx(100.0 - FINGER_HALF_OPEN_MM),
                                              pytest.approx(100.0 + FINGER_HALF_OPEN_MM)]


def test_the_grasp_point_is_halfway_between_the_fingertips_at_every_angle():
    for axis in [value / 2.0 for value in range(360)]:
        tips = fingertips_base_mm(321.5, -77.2, gripper_rz_deg(axis))
        assert (tips[0][0] + tips[1][0]) / 2 == pytest.approx(321.5)
        assert (tips[0][1] + tips[1][1]) / 2 == pytest.approx(-77.2)
        span = math.dist(tips[0], tips[1])
        assert span == pytest.approx(2 * FINGER_HALF_OPEN_MM)


def test_the_fingertips_lie_across_the_objects_long_axis():
    """The same property gripper_rz_deg has, measured on the points rather than the angle."""
    for axis in (0.0, 30.0, 90.0, 135.0, 179.0):
        tips = fingertips_base_mm(400.0, 100.0, gripper_rz_deg(axis))
        closing = math.degrees(math.atan2(tips[1][1] - tips[0][1], tips[1][0] - tips[0][0]))
        assert line_distance_deg(closing, axis) == pytest.approx(90.0)


def test_no_rz_means_no_fingertips():
    """A one-pixel mask keeps pHome's orientation, so there is no closing line to put them on."""
    assert fingertips_base_mm(400.0, 100.0, None) is None


def test_the_fingertips_are_the_same_geometry_the_floor_picture_draws():
    """The log records these and floor_overlay draws them, so they read from one helper and one
    constant. They were 60 mm in the overlay and 40 mm in the 3D view, and neither was measured."""
    from robot import floor_overlay, live_view

    assert floor_overlay.FINGERS_HALF_MM == FINGER_HALF_OPEN_MM
    assert live_view.FINGER_HALF_MM == FINGER_HALF_OPEN_MM
    target = make_target(base=(400.0, 100.0, 120.0), base_axis_deg=30.0)
    drawn = live_view.grasp_geometry(target)["fingers"]
    tips = fingertips_base_mm(400.0, 100.0, gripper_rz_deg(30.0))
    assert [tuple(point[:2]) for point in drawn] == [pytest.approx(tips[0]), pytest.approx(tips[1])]
