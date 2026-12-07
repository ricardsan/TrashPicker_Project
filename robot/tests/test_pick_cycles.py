"""The camera path: one detection cycle per grasp, and what has to be true between grasps.

test_end_to_end.py covers the --rosbag path, which works down one frame's whole list and is
deliberately unchanged. This file is the other mode: the camera and the detector come back up after
every grasp, the robot sits at home until 'n' is pressed, and only the nearest object of that fresh
frame is picked.

The camera here is synthetic.FakeSource and the controller is mock.fake_rapid.FakeRapid, so a test
knows exactly what the robot was told and how many times the stream was started. RobotStudio, where
a test asks for it, is fake_station.FakeAddin through conftest's `robotstudio` fixture -- the real
socket, the real JSON, the real PNG and cloud file.
"""
from __future__ import annotations

import csv
import functools
import json

import numpy as np
import pytest

import robot.robot_trash_picker as cli
from robot.experiment import PICK_FIELDS
from robot.operator_keys import OperatorKeys
from robot.station_feed import StationFeed
from synthetic import FakeDepth, FakeDetector, FakeSource, Intrinsics, detection, disc_mask

HOME, GRIP_OPEN, GRIP_CLOSE = "-1,0,0,0", "-2,0,0,0", "-3,0,0,0"
INTR = Intrinsics()


def picks_in(received):
    """The class of each object that was gripped, in order."""
    return [received[i - 1].split(",")[0] for i, message in enumerate(received)
            if message == GRIP_CLOSE]


@pytest.fixture
def camera_run(monkeypatch, tmp_path, no_window):
    """A factory for main() on the camera path, with a fake camera and a fake model.

    The camera looks straight down from 1.5 m over x = 450, so a depth reads directly as a height,
    the same geometry test_end_to_end's fake_inputs uses. Three objects at three depths, so
    "nearest first" has something to order.

    Returns `run(presses, verdicts=(), frames=12, extra=(), detections=None, rewind=False)`:
      presses   what OperatorKeys.poll hands back, in order -- the preview's keys
      verdicts  what wait_for hands back, in order -- the verdict after each grasp
      frames    how many frames the fake camera can serve before it runs out
    and gives back (exit code, source, rapid-received, out).
    """
    calibration = tmp_path / "T.txt"
    calibration.write_text("[[0 -1 0 0.45]\n [-1 0 0 0.0]\n [0 0 -1 1.5]\n [0 0 0 1]]")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"\x80\x05" + b"\x00" * 4096)

    metres = np.full((INTR.height, INTR.width), 1.45)
    metres[225:256, 305:336] = 1.30     # z = 200, class 1
    metres[165:196, 305:336] = 1.25     # z = 250, class 2  <- nearest the camera
    metres[285:316, 305:336] = 1.35     # z = 150, class 3
    metres[100:131, 100:131] = 1.00     # z = 500: above the approach plane, so the guard refuses it
    default_detections = [detection(disc_mask(320, 240, 15, INTR), cls=1),
                          detection(disc_mask(320, 180, 15, INTR), cls=2),
                          detection(disc_mask(320, 300, 15, INTR), cls=3)]
    image = np.zeros((INTR.height, INTR.width, 3), dtype=np.uint8)

    state = {"too_high": detection(disc_mask(115, 115, 12, INTR), cls=2),
             "nearest_only": [detection(disc_mask(320, 180, 15, INTR), cls=2)]}

    def run(presses, verdicts=(), frames=12, extra=(), detections=None, rewind=False,
            detector=None, rapid=None, start_raises=False):
        source = FakeSource([(image, FakeDepth(metres), INTR) for _ in range(frames)],
                            rewind=rewind)
        if start_raises:
            source.start = lambda: (_ for _ in ()).throw(RuntimeError("No device connected"))
        state["source"] = source
        monkeypatch.setattr(cli, "RealSenseSource", lambda: source)
        made = detector or FakeDetector([default_detections if detections is None else detections])
        state["detector"] = made
        monkeypatch.setattr(cli, "YoloDetector", lambda path, conf: made)

        keys = iter(presses)
        monkeypatch.setattr(OperatorKeys, "poll", lambda self, delay_ms=1: next(keys, None))
        answers = iter(verdicts)

        def answer(self, allowed):
            try:
                return next(answers)
            except StopIteration:
                pytest.fail(f"reached a prompt for {allowed!r} that this test did not script")

        monkeypatch.setattr(OperatorKeys, "wait_for", answer)
        argv = ["--calibration", str(calibration), "--model", str(weights), *extra]
        if rapid is not None:
            argv = ["--port", str(rapid.port), *argv]
        return cli.main(argv)

    run.state = state
    return run


# =============================================================================
# one grasp per detection
# =============================================================================
def test_a_cycle_grasps_only_the_nearest_target_and_leaves_the_rest(rapid, camera_run):
    """Three objects are on the floor and exactly one is picked: the clip path would take all three."""
    presses = [None, "n",       # cycle 1: take the frame
               None, "s"]       # cycle 2: end the run
    assert camera_run(presses, verdicts=["y"], extra=["--no-station"], rapid=rapid) == 0
    assert picks_in(rapid.received) == ["2"]        # class 2 is nearest the camera at 1.25 m
    assert rapid.received[-1] == HOME


def test_the_next_cycle_detects_again_rather_than_reusing_the_list(rapid, camera_run):
    """Two grasps, and the detector ran between them: that is the whole point of the cycle."""
    seen = []

    class Spy(FakeDetector):
        def predict(self, image):
            seen.append(len(rapid.received))
            return super().predict(image)

    presses = [None, "n",       # cycle 1
               None, "n",       # cycle 2: detect again, grasp again
               None, "s"]       # cycle 3: end
    assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station"], rapid=rapid,
                      detector=Spy([[detection(disc_mask(320, 180, 15, INTR), cls=2)]])) == 0
    assert picks_in(rapid.received) == ["2", "2"]
    # Inference happened again after the first grasp had finished, not only before it.
    assert max(seen) > min(seen), "the second cycle reused the first cycle's detections"


def test_nothing_is_grasped_until_n_is_pressed(rapid, camera_run):
    """The preview can run for as long as it likes: home and open, and nothing else."""
    presses = [None, None, None, None, "s"]
    assert camera_run(presses, extra=["--no-station"], rapid=rapid) == 0
    assert rapid.received == [HOME, GRIP_OPEN]


def test_s_in_the_preview_ends_the_run_with_the_robot_at_home(rapid, camera_run, capsys):
    presses = [None, "n", None, "s"]
    assert camera_run(presses, verdicts=["n"], extra=["--no-station"], rapid=rapid) == 0
    assert rapid.received[-1] == HOME
    assert "Run ended after 1 grasp(s)" in capsys.readouterr().out


def test_q_in_the_preview_ends_the_run_as_well(rapid, camera_run):
    presses = [None, "n", None, "q"]
    assert camera_run(presses, verdicts=["n"], extra=["--no-station"], rapid=rapid) == 0
    assert rapid.received[-1] == HOME


def test_the_run_carries_on_after_a_grasp_the_robot_refused(rapid, camera_run, capsys):
    """An object whose z is above the approach plane never moves the robot, and the run goes on.

    No verdict is asked for it -- there is nothing to judge -- but the next cycle still happens, so
    one unreachable object does not end the session.
    """
    refused = [camera_run.state["too_high"]]            # z = 500, above GRASP_Z_MAX_MM
    presses = [None, "n",       # cycle 1: refused, so no prompt
               None, "s"]       # cycle 2: still offered
    assert camera_run(presses, extra=["--no-station"], rapid=rapid, detections=refused) == 0
    assert picks_in(rapid.received) == []               # the gripper never closed
    assert rapid.received == [HOME, GRIP_OPEN]          # and the arm never left home
    out = capsys.readouterr().out
    assert "SKIPPED" in out
    assert "Cycle 2" in out, "a refused grasp ended the run instead of offering another cycle"


# =============================================================================
# the stream: down for the grasp, up again after it
# =============================================================================
def test_the_camera_is_stopped_before_the_robot_moves_and_started_again_after(rapid, camera_run):
    """One stream per cycle, each stopped again, so nothing grabs while the arm is in the view."""
    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station"], rapid=rapid) == 0
    source = camera_run.state["source"]
    assert (source.starts, source.stops) == (3, 3)      # two grasps, and the cycle that ended it


def test_the_detector_is_asked_for_nothing_while_the_robot_is_holding_something(rapid, camera_run):
    """At every inference, the last thing the gripper was told was to open -- never to close.

    If the preview ran during a grasp, some frame would be measured between the close and the open,
    which is exactly when the arm is in front of the camera and the scene it shows is a lie.
    """
    witnessed = []

    class Spy(FakeDetector):
        def predict(self, image):
            gripper = [m for m in rapid.received if m in (GRIP_CLOSE, GRIP_OPEN)]
            witnessed.append(gripper[-1] if gripper else None)
            return super().predict(image)

    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station"], rapid=rapid,
                      detector=Spy([[detection(disc_mask(320, 180, 15, INTR), cls=2)]])) == 0
    assert witnessed, "the detector never ran"
    assert GRIP_CLOSE not in witnessed, witnessed


def test_the_first_cycle_sends_the_robot_home_with_the_stream_already_up(rapid, camera_run):
    """Home and open happen inside the first stream, so a camera that cannot start costs no motion."""
    presses = [None, "s"]
    assert camera_run(presses, extra=["--no-station"], rapid=rapid) == 0
    assert camera_run.state["source"].starts == 1
    assert rapid.received == [HOME, GRIP_OPEN]


def test_a_camera_that_is_not_there_still_costs_a_message_and_no_motion(rapid, camera_run):
    """The property the on_start callback exists to keep: home and open happen inside the first
    stream, so nothing is commanded before the camera has proved it can give a frame."""
    with pytest.raises(SystemExit, match="could not start.*No device connected"):
        camera_run([None, "s"], extra=["--no-station"], rapid=rapid, start_raises=True)
    assert rapid.received == []


def test_keep_stream_holds_one_stream_for_the_whole_run(rapid, camera_run):
    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station", "--keep-stream"],
                      rapid=rapid) == 0
    source = camera_run.state["source"]
    assert (source.starts, source.stops) == (1, 1)
    assert picks_in(rapid.received) == ["2", "2"]


def test_a_source_that_rewinds_grasps_the_same_spot_twice(rapid, camera_run):
    """Why --rosbag is held to one cycle.

    ExportedFrameSource.start() rewinds a clip to frame 0, so a second detection cycle on a
    recording hands back the identical frame and the robot is sent to an object that was taken
    away a cycle ago -- two picks.csv rows that look like data and are not. FakeSource(rewind=True)
    is that camera, and this pins what it does, so the one-cycle rule has a reason on record.
    """
    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station"], rapid=rapid,
                      rewind=True, frames=4) == 0
    # The descent of each grasp: the move onto the object, at the z the camera perceived.
    descents = [rapid.received[index - 1] for index, message in enumerate(rapid.received)
                if message == GRIP_CLOSE]
    assert len(descents) == 2 and descents[0] == descents[1], descents


# =============================================================================
# the frame numbering and the settle gate
# =============================================================================
def test_the_frame_index_never_goes_backwards_across_cycles(rapid, camera_run, capsys):
    """Each stream counts its own frames from 0, but the run's timeline keeps climbing, so the 3D
    view does not overwrite the earlier cycles."""
    presses = [None, "n", None, "n", None, "s"]
    seen = []

    class View:
        def frame(self, index, *args):
            seen.append(index)

        def snapshot(self, index, targets):
            seen.append(index)

        def pick_result(self, rank, target, outcome):
            pass

    import robot.live_view as lv
    monkey = pytest.MonkeyPatch()
    monkey.setattr(lv, "LiveView", lambda T: View())
    try:
        assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station", "--viz"],
                          rapid=rapid) == 0
    finally:
        monkey.undo()
    assert seen == sorted(seen), seen
    assert len(set(seen)) > 1


def test_the_settling_gate_is_re_armed_every_time_the_stream_starts(rapid, camera_run, capsys):
    """A resumed stream is a brand new pipeline, so its first frames are distrusted again.

    With a source that reports a frame rate, 'n' on the first frame of the second stream has to be
    refused the same way it is on the first frame of the first one.
    """
    presses = [None, "n", "n",  # cycle 1: frame 0 is too early, frame 1 is accepted
               None, "n", "n",  # cycle 2: frame 0 of the NEW stream is too early again
               None, "s"]
    # settle_frames = ceil(SETTLE_S * stream_fps) = 1, so only frame 0 of each stream is refused.
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("synthetic.FakeSource.stream_fps", 1.0)
    try:
        assert camera_run(presses, verdicts=["y", "y"], extra=["--no-station"], rapid=rapid) == 0
    finally:
        monkeypatch.undo()
    out = capsys.readouterr().out
    assert picks_in(rapid.received) == ["2", "2"]
    # Twice, not once: the gate re-armed when the second stream started rather than remembering
    # that the first one had already settled.
    assert out.count("The depth is still settling") == 2, out


# =============================================================================
# against the mock RobotStudio
# =============================================================================
def test_each_cycle_sends_its_own_frame_to_the_station(rapid, camera_run, robotstudio,
                                                       monkeypatch):
    """A frame per cycle, not one per run and not one per preview frame."""
    addin = robotstudio("ok")
    monkeypatch.setattr(cli, "StationFeed", functools.partial(StationFeed, port=addin.port))
    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, verdicts=["y", "y"], rapid=rapid) == 0
    frames = [request["frame"] for request in addin.shown()]
    assert len(frames) == 2, addin.requests
    assert frames == sorted(frames) and len(set(frames)) == 2


def test_the_station_is_sent_a_real_picture_and_a_real_cloud(rapid, camera_run, robotstudio,
                                                             monkeypatch, tmp_path):
    """Through the real _exchange: the add-in gets a readable PNG, a cloud file and the floor
    rectangle, so a change to the wire format cannot pass unnoticed."""
    addin = robotstudio("ok")
    monkeypatch.setattr(cli, "StationFeed", functools.partial(StationFeed, port=addin.port))
    assert camera_run([None, "n", None, "s"], verdicts=["y"], rapid=rapid) == 0
    shown = addin.shown()[0]
    assert shown["cmd"] == "show" and shown["points"] > 0
    assert shown["part"] == "BoardOverlay"
    from pathlib import Path
    assert Path(shown["floor"]).exists() and Path(shown["cloud"]).exists()


def test_a_station_that_will_not_answer_costs_a_warning_and_not_the_run(rapid, camera_run,
                                                                        robotstudio, monkeypatch,
                                                                        capsys):
    addin = robotstudio("error")
    monkeypatch.setattr(cli, "StationFeed", functools.partial(StationFeed, port=addin.port))
    assert camera_run([None, "n", None, "s"], verdicts=["y"], rapid=rapid) == 0
    assert picks_in(rapid.received) == ["2"]
    assert "BoardOverlay" in capsys.readouterr().out


def test_the_object_axis_reaches_the_station_in_orange(rapid, camera_run, robotstudio,
                                                       monkeypatch):
    """The colour the operator reads the overlay by, checked on the PNG the add-in was handed."""
    import cv2
    from robot.floor_overlay import AXIS_BGR

    addin = robotstudio("ok")
    monkeypatch.setattr(cli, "StationFeed", functools.partial(StationFeed, port=addin.port))
    assert camera_run([None, "n", None, "s"], verdicts=["y"], rapid=rapid) == 0
    picture = cv2.imread(addin.shown()[0]["floor"])
    assert picture is not None
    assert (picture == np.array(AXIS_BGR, dtype=np.uint8)).all(axis=2).any(), \
        "no pixel of the axis colour reached the station"
    assert AXIS_BGR == (0, 140, 255)        # orange in BGR, not the cyan it used to be


# =============================================================================
# an error that cuts a grasp short
# =============================================================================
def test_a_controller_that_dies_mid_grasp_still_leaves_the_row_for_that_attempt(camera_run,
                                                                                tmp_path):
    """The point of a row per attempt: the grasp that ended the run must not be the one row
    missing. By then the arm has moved and may still be holding the object."""
    from robot.mock.fake_rapid import DROP, FakeRapid

    # The controller drops the connection on the descent: home, open, over, down.
    with FakeRapid(script={3: DROP}) as server:
        assert camera_run([None, "n", None, "s"], rapid=server,
                          extra=["--no-station", "--experiments-dir", str(tmp_path / "exp")]) == 1

    folder = next((tmp_path / "exp").iterdir())
    with open(folder / "picks.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1, "the attempt that ended the run was not recorded"
    assert rows[0]["verdict"] == "aborted"
    assert rows[0]["sequence_ran"] == "0"
    # And the row is complete, with the geometry of the object it died reaching for.
    assert float(rows[0]["x_mm"]) != 0.0 and rows[0]["det_axis_base_deg"] != ""
    assert len(rows[0]) == len(PICK_FIELDS)


def test_an_interrupted_run_is_not_marked_complete(camera_run, tmp_path):
    from robot.mock.fake_rapid import DROP, FakeRapid

    with FakeRapid(script={3: DROP}) as server:
        camera_run([None, "n", None, "s"], rapid=server,
                   extra=["--no-station", "--experiments-dir", str(tmp_path / "exp")])
    folder = next((tmp_path / "exp").iterdir())
    assert "complete" not in json.loads((folder / "meta.json").read_text())


def test_keep_stream_drains_a_frame_every_time_a_robot_reply_is_awaited():
    """librealsense raises "Frame didn't arrive" if nobody collects frames, and with --keep-stream
    the camera is still running through a move that takes seconds. So the wait for each robot reply
    throws a frame away; without that, the flag meant to save a restart would stall the camera.

    Driven directly rather than through a run: FakeRapid answers instantly, so ArtCameraClient
    never enters the wait loop that calls on_wait, and a whole-run test could not see this at all.
    """
    source = FakeSource([(None, None, None) for _ in range(5)])
    pumped = []

    class Keys:
        def pump(self, delay_ms=1):
            pumped.append(1)

    wait = cli.drain_while_waiting(Keys(), source)
    wait()
    wait()
    assert source.position == 2, "no frame was taken while the robot was moving"
    assert len(pumped) == 2, "the image window stopped being pumped"


def test_a_frame_that_cannot_be_grabbed_mid_move_does_not_stop_the_grasp():
    """This runs inside the wait for a robot reply. A frame nobody wanted must never become an
    exception that ends a grasp halfway through."""
    source = FakeSource([RuntimeError("Frame didn\'t arrive")])

    class Keys:
        def pump(self, delay_ms=1):
            pass

    wait = cli.drain_while_waiting(Keys(), source)
    wait()          # the source raises, and this must return quietly
    wait()          # and again once it has run out of frames entirely


def test_only_keep_stream_asks_for_the_draining_wait(rapid, camera_run, monkeypatch):
    """Without it the camera is stopped for the whole grasp, so there is nothing to drain and the
    plain key pump is what the client gets."""
    seen = {}
    real = cli.ArtCameraClient

    def capture(host, port, on_wait=None, **kwargs):
        seen["on_wait"] = on_wait
        return real(host, port, on_wait=on_wait, **kwargs)

    monkeypatch.setattr(cli, "ArtCameraClient", capture)
    camera_run([None, "s"], extra=["--no-station"], rapid=rapid)
    assert seen["on_wait"].__self__.__class__ is OperatorKeys     # the bare keys.pump

    camera_run([None, "s"], extra=["--no-station", "--keep-stream"], rapid=rapid)
    assert seen["on_wait"].__name__ == "wait"                     # the draining one


def test_an_attempt_already_judged_is_not_recorded_a_second_time(rapid, camera_run, tmp_path):
    """log_aborted runs while an exception unwinds, and by then the row may already be down -- a
    verdict was given and then something after it threw. A duplicate row would be false data."""
    class Blowing:
        """Stands in for the 3D view: it is handed the result after the row has been written."""

        def frame(self, *a, **k):
            pass

        def snapshot(self, *a, **k):
            pass

        def pick_result(self, *a, **k):
            raise KeyboardInterrupt("the operator gave up right after answering")

    import robot.live_view as lv
    monkey = pytest.MonkeyPatch()
    monkey.setattr(lv, "LiveView", lambda T: Blowing())
    try:
        assert camera_run([None, "n", None, "s"], verdicts=["y"], rapid=rapid,
                          extra=["--no-station", "--viz",
                                 "--experiments-dir", str(tmp_path / "exp")]) == 130
    finally:
        monkey.undo()
    folder = next((tmp_path / "exp").iterdir())
    with open(folder / "picks.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["verdict"] for row in rows] == ["success"], "the judged row was duplicated"


def test_keep_stream_pays_the_depth_settle_once_and_not_every_cycle(rapid, camera_run, capsys):
    """The saving the flag advertises. The bad depth the gate guards belongs to the start of a
    stream, and --keep-stream never restarts one -- so counting from the start of each preview
    would refuse 'n' for a second of every cycle and claim the depth was unsettled when it had
    been settled for minutes."""
    presses = [None, "n", "n",  # cycle 1: frame 0 is too early for this brand new stream
               None, "n",       # cycle 2: the same stream, so no wait this time
               None, "s"]
    monkey = pytest.MonkeyPatch()
    monkey.setattr("synthetic.FakeSource.stream_fps", 1.0)      # settle_frames -> 1
    try:
        assert camera_run(presses, verdicts=["y", "y"], rapid=rapid,
                          extra=["--no-station", "--keep-stream"]) == 0
    finally:
        monkey.undo()
    out = capsys.readouterr().out
    assert picks_in(rapid.received) == ["2", "2"]
    assert out.count("The depth is still settling") == 1, out


def test_restarting_the_stream_still_pays_the_settle_every_cycle(rapid, camera_run, capsys):
    """The other half of the same rule: without --keep-stream each cycle is a new stream, whose
    first frames really are untrustworthy -- 158 mm out, which passes the grasp z guard."""
    presses = [None, "n", "n", None, "n", "n", None, "s"]
    monkey = pytest.MonkeyPatch()
    monkey.setattr("synthetic.FakeSource.stream_fps", 1.0)
    try:
        assert camera_run(presses, verdicts=["y", "y"], rapid=rapid,
                          extra=["--no-station"]) == 0
    finally:
        monkey.undo()
    assert capsys.readouterr().out.count("The depth is still settling") == 2


def test_keep_stream_drains_frames_while_a_prompt_waits_for_a_person():
    """The longest undrained window there is: a verdict waits on a human, and with --keep-stream
    the camera streams the whole time. wait_for's loop takes a frame on every turn."""
    source = FakeSource([(None, None, None) for _ in range(5)])
    keys = OperatorKeys(on_idle=lambda: cli._drain(source))
    presses = iter([None, None, "y"])
    monkey = pytest.MonkeyPatch()
    monkey.setattr(OperatorKeys, "poll", lambda self, delay_ms=1: next(presses, None))
    monkey.setattr(OperatorKeys, "drain", lambda self: None)
    try:
        assert keys.wait_for("ynxr") == "y"
    finally:
        monkey.undo()
    assert source.position == 2, "nothing drained while the prompt was waiting"


# =============================================================================
# the grasp pictures are there before the verdict
# =============================================================================
def test_the_grasp_pictures_are_saved_before_the_verdict_is_asked(rapid, camera_run, monkeypatch,
                                                                  tmp_path):
    """The operator judges the grasp with its overlay on screen, so the picture has to exist when
    the prompt appears, not only once the row is written."""
    seen = []

    def verdict(keys, **_):
        folder = next((tmp_path / "exp").iterdir())
        seen.append(sorted(path.name for path in folder.glob("*_grasping.png")))
        return "y"

    monkeypatch.setattr(cli, "ask_verdict", verdict)
    presses = [None, "n", None, "n", None, "s"]
    assert camera_run(presses, rapid=rapid,
                      extra=["--no-station", "--experiments-dir", str(tmp_path / "exp")]) == 0
    assert len(seen) == 2
    assert len(seen[0]) == 1 and seen[0][0].startswith("001_")
    assert len(seen[1]) == 2 and seen[1][1].startswith("002_")
    folder = next((tmp_path / "exp").iterdir())
    with open(folder / "picks.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["grasp_image"] for row in rows] == [name.replace("_grasping", "") for name in seen[1]]
