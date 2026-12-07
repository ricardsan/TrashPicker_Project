"""Pick trash with the robot: segment a frame, then take the objects one by one, nearest first.

The robot end is robot/rapid/ArtCamera.modx, which has to be running on the controller first.

    # Socket and RAPID logic only: no model, no camera. This still moves the robot.
    python robot/robot_trash_picker.py --mock

    # An unpacked clip from rosbags/, using the detections of its last frame, or of --frame N.
    python robot/robot_trash_picker.py --rosbag 20261016_231841_clutter_med.db3

    # The RealSense on the real controller. Press 'n' for each grasp. --calibration is needed here:
    # the hardcoded extrinsics in extrinsics.py, which a run loads by default, are refused for any
    # host but this machine.
    python robot/robot_trash_picker.py --host 192.168.125.1 --calibration robot/calibration.txt

The run: load the model and the frames, send the robot home, run inference. On the chosen frame, or
when 'n' is pressed, measure every mask and sort nearest the camera first, and show the frame in the
running RobotStudio station: on BoardOverlay, and as the point cloud LiveCloud (station_feed.py;
needs the add-in in robot/rapid/TrashPickerStation, and --no-station turns it off; --hide-cloud
and --hide-rgb hide either, sent to RobotStudio as the run starts). 'h' stops the thread that does
this if RobotStudio hangs; the run carries on. Then a grasp: over the object, down, close the
gripper, back up, to its class's drop location, open, home.

On the camera, one grasp per detection. Between grasps the camera and the detector are live again
and the robot sits at home: nothing moves until 'n' is pressed, which re-detects and grasps the
nearest object of that fresh frame. So no grasp is ever aimed from a frame taken before the grasps
that came before it. 's', 'q' or ESC at that preview ends the run. --keep-stream holds the camera
open across cycles instead of restarting it for each.

With --rosbag the old flow is kept: one frame's whole list, worked down with 'c' (next target) or
's' (stop), not re-detected between picks. A recording cannot show the result of a grasp.

Every run writes an experiment folder (experiment.py) unless --no-log; --experiment only names it.
One row per grasp attempt, appended and closed before the next grasp, so a crash loses nothing.
After each grasp the operator answers y / n / x / r -- 'r' being "it would not come, I took it off
the floor by hand", which the run suggests after three tries at the same object. README.md says
what every picks.csv column means and how it was worked out.

The moving parts:

    art_camera_client.py    the socket protocol, and the mock run
    extrinsics.py           the HARDCODED EXTRINSICS, and calibration.txt -> T_base_cam
    frame_selection.py      rosbag or camera, and which frame
    perception.py           mask -> centroid, orientation, z, class, base position
    floor_overlay.py        on 'n', the frame laid on the floor for RobotStudio's surface
    station_feed.py         on 'n', that picture and the point cloud pushed into RobotStudio
    rapid/TrashPickerStation  the RobotStudio add-in that takes them
    pick_sequence.py        the motion sequence, the DUMMY DROP LOCATIONS, the grasp z PLACEHOLDER
    operator_keys.py        keys from the image window or the terminal
    align_to_recording.py   writes calibration_rosbag_demo.txt; not part of a run
"""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from camera.segmentation_realsense import (RealSenseSource, YoloDetector,  # noqa: E402
                                           check_weights, resolve_custom_weights)
from robot.art_camera_client import (DEFAULT_HOST, DEFAULT_PORT,  # noqa: E402
                                     ArtCameraClient, RobotError, run_mock)
from robot.extrinsics import (HARDCODED_NAME, HARDCODED_T_BASE_CAM,  # noqa: E402
                              check_transform, is_synthetic, load_T_base_cam)
from robot.floor_overlay import write_floor_overlay  # noqa: E402
from robot.station_feed import STOP_KEY, STOP_KEY_HELP, StationFeed  # noqa: E402
from robot.frame_selection import (open_recording, preview_until,  # noqa: E402
                                   resolve_frame_index, settle_frames, started)
from robot.experiment import (DEFAULT_DIR as EXPERIMENTS_DIR, ExperimentLog,  # noqa: E402
                              FailureStreak, ask_verdict, calibration_meta, read_ground_truth)
from robot.operator_keys import QUIT_KEYS, OperatorKeys  # noqa: E402
from robot.perception import format_targets  # noqa: E402
from robot.pick_sequence import (PickAborted, check_drop_locations,  # noqa: E402
                                 pick_and_place, run_picks)

DEFAULT_WEIGHTS = (ROOT / "runs" / "segment" / "runs" / "segment" / "original-seg"
                   / "original-finetune-augment_v" / "weights" / "best.pt")
LAST_FRAME = -1
DEFAULT_CONF = 0.25
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")

# The key that ends a camera run from the preview. 's' as in run_picks' "stop", so the operator has
# one stop key wherever they are; it ends the run at the only point where the robot is not moving.
STOP_PICKING_KEY = "s"
END_KEYS = QUIT_KEYS + (STOP_PICKING_KEY,)

# The verdict written for a grasp an error cut short, so the attempt that ended the run is still a
# row. Nobody judged it, so experiment_summary keeps it out of the success rate.
ABORTED_VERDICT = "aborted"


def _short(path) -> str:
    """A path for the help text: relative to the repo where it is inside it, absolute otherwise.

    relative_to raises for anything outside ROOT, and this is only ever a label.
    """
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pick objects with the robot, from a rosbag clip or the RealSense.")
    p.add_argument("--mock", action="store_true",
                   help="connect and run a fixed list of commands, with no model and no camera. "
                        "This still moves the robot.")
    p.add_argument("--host", default=DEFAULT_HOST,
                   help=f"the controller (default: {DEFAULT_HOST}, the virtual one; the real one "
                        f"is 192.168.125.1)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help=f"default: {DEFAULT_PORT}, as in ArtCamera.modx")
    p.add_argument("--model", default=None, metavar="BEST.PT",
                   help=f"a YOLO segmentation checkpoint, or a run directory holding one (default: "
                        f"{DEFAULT_WEIGHTS.relative_to(ROOT)})")
    p.add_argument("--conf", type=float, default=None,
                   help=f"confidence threshold (default: {DEFAULT_CONF})")
    p.add_argument("--rosbag", default=None, metavar="BAG.db3",
                   help="use a clip instead of the camera: a file name in rosbags/, served from "
                        "its unpacked copy in rosbags/export/, and unpacked first if there is none")
    p.add_argument("--frame", type=int, default=None, metavar="N",
                   help="with --rosbag: which frame's detections to use, from 0, or negative to "
                        "count from the end (default: -1, the last frame). The depth of a clip's "
                        "first second is unreliable.")
    p.add_argument("--calibration", default=None, metavar="FILE",
                   help=f"T_base_cam, a text file like calibration.txt or a .npy (default: "
                        f"{HARDCODED_NAME}, for a virtual controller on this machine only)")
    p.add_argument("--experiment", default=None, metavar="NAME",
                   help="name this run's experiment folder. Every run is logged anyway, as "
                        "experiments/<date>_run/; this only makes it experiments/<date>_NAME/")
    p.add_argument("--no-log", action="store_true",
                   help="do not write an experiment folder, and do not ask for a verdict after a "
                        "grasp. A run is logged by default, so nothing is lost to a crash.")
    p.add_argument("--experiments-dir", default=None, metavar="DIR",
                   help=f"where experiments go (default: {_short(EXPERIMENTS_DIR)})")
    p.add_argument("--keep-stream", action="store_true",
                   help="hold the camera open for the whole run instead of restarting it for each "
                        "detection cycle. Saves the restart and the 1 s depth settle per grasp; "
                        "the camera then keeps streaming while the arm is in front of it.")
    p.add_argument("--one-at-a-time", action="store_true",
                   help="accepted for older commands and ignored: a camera run always detects "
                        "afresh and grasps one object per 'n'")
    p.add_argument("--ground-truth", default=None, metavar="CSV",
                   help="with --experiment: class,x_mm,y_mm,axis_deg of each object in the base "
                        "frame, to measure position and angle errors")
    p.add_argument("--viz", action="store_true",
                   help="open a live 3D view (Rerun) of the RGB image, point cloud and planned "
                        "grasps in the base frame, to run beside RobotStudio")
    p.add_argument("--no-station", action="store_true",
                   help="do not push the snapshot frame and its point cloud into RobotStudio "
                        "(BoardOverlay and LiveCloud, through robot/rapid/TrashPickerStation)")
    p.add_argument("--hide-cloud", action="store_true",
                   help="hide the point cloud LiveCloud in RobotStudio (it is still updated)")
    p.add_argument("--hide-rgb", action="store_true",
                   help="hide the RGB frame on BoardOverlay in RobotStudio (it is still updated)")
    return p


def check_args(parser: argparse.ArgumentParser, args) -> None:
    """Reject flags that mean nothing together, rather than quietly ignoring them."""
    if args.mock:
        for flag in ("model", "conf", "rosbag", "frame", "calibration", "experiment",
                     "ground_truth"):
            if getattr(args, flag) is not None:
                parser.error(f"--{flag.replace('_', '-')} means nothing with --mock, which loads "
                             f"no model and no frames")
        for flag in ("viz", "no_station", "hide_cloud", "hide_rgb", "no_log", "keep_stream"):
            if getattr(args, flag):
                parser.error(f"--{flag.replace('_', '-')} means nothing with --mock, which loads "
                             f"no model and no frames")
    if args.frame is not None and args.rosbag is None:
        parser.error("--frame needs --rosbag: with the camera, the frame is the one on screen "
                     "when 'n' is pressed")
    if args.no_station and (args.hide_cloud or args.hide_rgb):
        parser.error("--hide-cloud and --hide-rgb need the station: --no-station sends nothing "
                     "to RobotStudio")
    if args.no_log:
        for flag in ("experiment", "ground_truth", "experiments_dir"):
            if getattr(args, flag) is not None:
                parser.error(f"--{flag.replace('_', '-')} and --no-log contradict each other: one "
                             f"describes the experiment folder, the other says not to write one")
    if args.keep_stream and args.rosbag:
        parser.error("--keep-stream means nothing with --rosbag, which reads one frame of a "
                     "recording and does not restart anything")


def show_in_station(snapshot, T_base_cam, station=None, label: str = "detection") -> None:
    """The detection frame laid on the floor, kept as floor.png and in history/.

    `station` is the StationFeed that also puts it on BoardOverlay, or None with --no-station.
    A picture that cannot be written costs a warning, never the run. `label` names the copy in
    history/, which a camera run fills one entry per detection cycle.
    """
    try:
        floor = write_floor_overlay(snapshot.annotated, T_base_cam, snapshot.intrinsics,
                                    snapshot.targets, label=label)
    except Exception as failure:                    # noqa: BLE001 - only a picture
        print(f"WARNING: no floor picture for RobotStudio: {failure}")
        return
    if station is None:
        print(f"floor picture for RobotStudio: {floor}  (reload it as the surface's texture; "
              f"the red crosses are where the TCP is sent)")
    else:
        print(f"floor picture, also sent to BoardOverlay: {floor}  (the red crosses are where the "
              f"TCP is sent)")


@dataclass(frozen=True)
class Session:
    """Everything a detect-and-grasp cycle needs, assembled once before the robot moves."""

    robot: object                       # ArtCameraClient
    source: object                      # RealSenseSource or ExportedFrameSource
    detector: object                    # YoloDetector
    T_base_cam: object                  # 4x4, metres
    keys: OperatorKeys
    log: ExperimentLog | None
    view: object | None                 # live_view.LiveView
    station: object | None              # station_feed.StationFeed


def _drain(source) -> None:
    """Throw one frame away, for --keep-stream.

    Without --keep-stream the camera is stopped for the whole grasp and there is nothing to drain.
    With it the stream stays up through a move that takes seconds and a prompt that waits for a
    person, and librealsense raises "Frame didn't arrive" if nobody collects them (see
    RealSenseSource.explain_stall) -- so the flag meant to save a restart per cycle would instead
    stall the camera mid-run, and one cycle later blame USB 2.

    Every failure is swallowed: this runs inside a wait, and a frame nobody wanted must never turn
    into a stopped grasp.
    """
    try:
        source.grab()
    except Exception:                           # noqa: BLE001 - a frame being thrown away
        pass


def drain_while_waiting(keys, source):
    """An on_wait for ArtCameraClient that pumps the window and also drains a frame."""
    def wait() -> None:
        keys.pump()
        _drain(source)
    return wait


def prepare(robot) -> None:
    """Home, and open the gripper. The gripper's state is unknown at the start of a run, and a
    closed one cannot pick anything.

    Called with the camera already streaming, so a camera that is not plugged in costs a message
    and no motion: see frame_selection.started.
    """
    print("sending the robot home")
    robot.home()
    print("opening the gripper")
    robot.grip_open()


def report_snapshot(session: Session, snapshot, cycle: int) -> bool:
    """The detections table, the floor picture, the log and the 3D view. False if nothing to pick."""
    print(f"\nDetections on frame {snapshot.frame_index}, nearest the camera first:")
    for reason in snapshot.dropped:
        print(f"  not in the list -- {reason}")
    if not snapshot.targets:
        return False
    print(format_targets(snapshot.targets))
    show_in_station(snapshot, session.T_base_cam, session.station, label=f"cycle{cycle:03d}")
    if session.log is not None:
        session.log.snapshot(snapshot, session.T_base_cam, cycle=cycle)
    if session.view is not None:
        # A viewer that has gone away is not worth a run, the same as the floor picture above.
        try:
            session.view.snapshot(snapshot.timeline_index, snapshot.targets)
        except Exception as failure:            # noqa: BLE001 - only the 3D view
            print(f"WARNING: nothing drawn in the 3D view: {failure}")
    return True


def log_aborted(session: Session, cycle: int, rank: int, target, started_at,
                streak: FailureStreak, rows_before: int | None = None) -> None:
    """Record a grasp an error cut short, before the run unwinds.

    A RobotError, a PickAborted or a Ctrl+C at the verdict prompt ends the run, and by then the arm
    has already moved and may still be holding the object. Without this, the one row that would
    explain the stop is the one row missing from picks.csv -- the opposite of the point of writing
    a row per attempt.

    `rows_before` is how many rows picks.csv held before the attempt: if it has grown, the attempt
    was already judged and written, and a second row would be a duplicate.

    Its own failure is swallowed: this runs while an exception is on its way out, and the error
    being reported matters more than the row.
    """
    if session.log is None or target is None:
        return
    try:
        if rows_before is not None and session.log.grasps > rows_before:
            return
        x, y, _ = target.xyz_base_mm
        session.log.pick(rank, target, False, ABORTED_VERDICT, cycle=cycle,
                         attempts_before=streak.attempts_before(x, y), started_at=started_at)
    except Exception as failure:                # noqa: BLE001 - never mask the real error
        print(f"WARNING: could not record the interrupted grasp: {failure}")


def judge_and_log(session: Session, cycle: int, rank: int, target, ran: bool,
                  streak: FailureStreak, started_at) -> str:
    """Ask what happened to a grasp, write its row, and keep the per-object count.

    One place, so a clip run and a camera run judge a grasp the same way. With --no-log there is
    nowhere to put a verdict, so none is asked: a prompt whose answer is thrown away is just a key
    the operator has to press.
    """
    if session.log is None:
        verdict = "" if ran else "not run"
        if session.view is not None:
            session.view.pick_result(rank, target, verdict or "done")
        return verdict

    x, y, _ = target.xyz_base_mm
    attempts_before = streak.attempts_before(x, y)
    suggest = streak.suggest_recovery(x, y)
    # The grasp pictures go to disk now, before the prompt, so the overlay can be looked at while
    # deciding. Only pictures: a failure here is a warning, never the verdict or the row.
    try:
        picture = session.log.save_grasp_pictures(rank, target)
        if picture:
            print(f"  grasp picture: {session.log.dir / picture}")
    except Exception as failure:                # noqa: BLE001 - only pictures
        print(f"WARNING: the grasp pictures were not saved before the verdict: {failure}")
    if ran:
        verdict = ask_verdict(session.keys, suggest_recovery=suggest, tries=attempts_before + 1)
    else:
        verdict = "not run"
        if suggest:
            # There is no prompt to hang the suggestion off, because there is nothing to judge, so
            # it is said here. This is the case most likely to repeat identically for ever.
            print(f"  NOTE: that is try {attempts_before + 1} at this object and the robot has "
                  f"still not moved for it. Take it off the floor by hand: the reason it was "
                  f"refused is printed above, and the next cycle would refuse it again.")
    streak.record(x, y, verdict)
    session.log.pick(rank, target, ran, verdict, cycle=cycle, attempts_before=attempts_before,
                     started_at=started_at)
    if session.view is not None:
        session.view.pick_result(rank, target, verdict)
    return verdict


def preview_cycle(session: Session, cycle: int, first_index: int, *, on_start=None,
                  stream: bool = True, already_settled: bool = False):
    """One live preview, and the Snapshot its frame makes. None when the operator ended the run.

    The camera is started for this preview and stopped again on the way out, so nothing grabs and
    nothing infers while the arm is in front of it. `stream` is False under --keep-stream, where
    the run holds the camera open itself.

    `on_start` runs with the camera up and before the first frame is grabbed: the first cycle sends
    the robot home there, so a camera that cannot start costs a message and no motion.
    """
    with (started(session.source) if stream else nullcontext()):
        if on_start is not None:
            on_start()
        print(f"\nCycle {cycle}. The camera and the detector are live. Press 'n' to take this "
              f"frame and grasp the nearest object, or '{STOP_PICKING_KEY}', 'q' or ESC to end "
              f"the run.")
        print("The keys work in the image window or in this terminal.")
        return preview_until(session.source, session.detector, session.T_base_cam, session.keys,
                             view=session.view, station=session.station, first_index=first_index,
                             end_keys=END_KEYS, already_settled=already_settled)


def run_cycles(session: Session, *, keep_stream: bool = False) -> tuple[int, int]:
    """Detect, grasp the nearest object, judge it, detect again. (grasps, whole sequences run).

    One grasp per detection, so no grasp is ever aimed from a frame taken before the grasps that
    came before it. Between grasps the camera and the detector are live and the robot is at home:
    nothing moves again until the operator presses 'n'.
    """
    streak = FailureStreak()
    grasps = completed = cycle = 0
    next_index = 0
    with (started(session.source) if keep_stream else nullcontext()):
        if keep_stream:
            prepare(session.robot)
        while True:
            cycle += 1
            first = cycle == 1
            snapshot = preview_cycle(
                session, cycle, next_index, stream=not keep_stream,
                on_start=(lambda: prepare(session.robot)) if first and not keep_stream else None,
                # The depth settles once per stream. Without --keep-stream every cycle starts a
                # new one and pays the gate; with it, only the first cycle does.
                already_settled=keep_stream and not first)
            if snapshot is None:
                print("Quit before picking anything. The robot is at home." if first
                      else f"\nRun ended after {grasps} grasp(s). The robot is at home.")
                return grasps, completed
            next_index = snapshot.timeline_index + 1
            if not report_snapshot(session, snapshot, cycle):
                print("Nothing pickable in this frame. The robot is at home.")
                return grasps, completed

            target = snapshot.targets[0]
            x, y, z = target.xyz_base_mm
            print(f"\n--- Cycle {cycle}, nearest of {len(snapshot.targets)}: {target.name}, base "
                  f"({x:.1f}, {y:.1f}, {z:.1f}) mm, {target.z_cam_m:.3f} m from the camera")
            started_at = datetime.now().astimezone()
            rows_before = 0 if session.log is None else session.log.grasps
            try:
                ran = pick_and_place(session.robot, target)
                grasps += 1
                completed += ran
                judge_and_log(session, cycle, 1, target, ran, streak, started_at)
            except (RobotError, PickAborted, KeyboardInterrupt):
                # Including Ctrl+C at the verdict prompt: the grasp has already happened, so the
                # row goes down even though nobody judged it.
                log_aborted(session, cycle, 1, target, started_at, streak, rows_before)
                raise


def run_clip(session: Session, stop_at: int) -> tuple[int, int]:
    """A recording: one frame's whole list, worked down with 'c' between picks.

    Deliberately the flow this program had before the camera gained a detection cycle per grasp. A
    recording cannot show the result of a grasp, and ExportedFrameSource.start() rewinds a clip to
    frame 0, so re-detecting between picks would hand back the same frame for ever and fill
    picks.csv with grasps at an object that had already been taken away.
    """
    with started(session.source):
        prepare(session.robot)
        print(f"\nRunning inference up to frame {stop_at}. Press 'q' or ESC to quit.")
        if session.station is not None:
            print(f"That frame is also sent to RobotStudio. {STOP_KEY_HELP}; it works at every "
                  f"prompt.")
        snapshot = preview_until(session.source, session.detector, session.T_base_cam, session.keys,
                                 stop_at=stop_at, view=session.view, station=session.station)
    if snapshot is None:
        print("Quit before picking anything. The robot is at home.")
        return 0, 0
    if not report_snapshot(session, snapshot, 1):
        print("Nothing to pick. The robot is at home.")
        return 0, 0

    streak = FailureStreak()
    grasps = [0]
    # Which grasp is in flight, so an error that escapes run_picks can still be recorded as the
    # attempt it interrupted.
    flight: dict = {}

    def on_target(rank, target):
        flight.update(rank=rank, target=target, started_at=datetime.now().astimezone(),
                      rows_before=0 if session.log is None else session.log.grasps)

    def on_picked(rank, target, ran):
        grasps[0] += 1
        judge_and_log(session, 1, rank, target, ran, streak, flight.get("started_at"))
        flight.clear()

    try:
        completed = run_picks(session.robot, snapshot.targets, session.keys, on_picked=on_picked,
                              on_target=on_target)
    except (RobotError, PickAborted, KeyboardInterrupt):
        log_aborted(session, 1, flight.get("rank", 1), flight.get("target"),
                    flight.get("started_at"), streak, flight.get("rows_before"))
        raise
    return grasps[0], completed


@contextmanager
def station_waits(station, keys):
    """On the way out of a session, let a frame on its way reach RobotStudio: the send is a daemon
    thread, which the exit would cut off. Only on a normal end: an error or Ctrl+C is reported at
    once rather than after RobotStudio's timeout."""
    yield
    if station is not None:
        station.wait(keys)


def run_pick_session(args) -> int:
    # Everything that can be wrong with the inputs is checked before the robot moves, so a bad
    # --frame, a missing checkpoint or an absent camera costs nothing but a message.
    if args.calibration:
        calibration, T_base_cam = args.calibration, load_T_base_cam(args.calibration)
        synthetic = is_synthetic(args.calibration)
    else:
        calibration, T_base_cam = HARDCODED_NAME, check_transform(HARDCODED_T_BASE_CAM, HARDCODED_NAME)
        synthetic = True
    if synthetic and args.host not in LOCAL_HOSTS:
        raise SystemExit(f"{calibration} is synthetic and describes nothing in the room, so it is "
                         f"refused for {args.host}. It is only for a virtual controller on this "
                         f"machine. For a real run, pass --calibration robot/calibration.txt.")
    check_drop_locations()
    try:
        weights = check_weights(resolve_custom_weights(args.model or DEFAULT_WEIGHTS))
    except (FileNotFoundError, RuntimeError) as failure:
        raise SystemExit(str(failure)) from failure
    if args.ground_truth:
        read_ground_truth(args.ground_truth)        # a bad file fails here, not after the picks
    view = None
    if args.viz:
        from robot.live_view import LiveView
        view = LiveView(T_base_cam)
    station = None
    if not args.no_station:
        station = StationFeed(T_base_cam, show_cloud=not args.hide_cloud,
                              show_floor=not args.hide_rgb)
        station.set_visibility()

    if args.rosbag:
        source = open_recording(args.rosbag)
        stop_at = resolve_frame_index(LAST_FRAME if args.frame is None else args.frame,
                                      len(source.frames))
        if stop_at < settle_frames(source):
            print(f"WARNING: frame {stop_at} is in the first {settle_frames(source)} frames, "
                  f"where a clip's depth was measured at 33-77% holes and up to 158 mm off.")
    else:
        source, stop_at = RealSenseSource(), None

    keys = OperatorKeys()
    if station is not None:
        keys.on(STOP_KEY, station.stop)
    print(f"connecting to {args.host}:{args.port} ...")
    # Pumping the window while a move is awaited, or Windows marks it as Not Responding. Through
    # keys, so 'h' is heard mid-move too. With --keep-stream the camera is still running during
    # that move, and something has to take its frames or librealsense stalls: see drain_while_waiting.
    on_wait = keys.pump
    if args.keep_stream:
        on_wait = drain_while_waiting(keys, source)
        # And through the prompts, which is where the run waits longest of all: a verdict waits
        # for a person, and the camera is still streaming the whole time.
        keys.on_idle = lambda: _drain(source)
    with ArtCameraClient(args.host, args.port, on_wait=on_wait) as robot, \
            station_waits(station, keys):
        print(f"loading {weights}")
        detector = YoloDetector(weights, DEFAULT_CONF if args.conf is None else args.conf)
        print(f"frames from: {source.describe()}")
        print(f"calibration: {calibration}")
        if station is not None:
            shown = [name for name, visible in (("on BoardOverlay", station.show_floor),
                                                 ("as LiveCloud", station.show_cloud))
                     if visible]
            print(f"Each chosen frame is also sent to RobotStudio, shown "
                  f"{' and '.join(shown) or 'nowhere (both hidden)'}. {STOP_KEY_HELP}; "
                  f"it works at every prompt.")
            print("NOTE: the picture is laid on the floor rectangle FLOOR_X_MM/FLOOR_Y_MM in "
                  "robot/floor_overlay.py. If BoardOverlay is moved in RobotStudio, the code "
                  "must change too: see robot/rapid/TrashPickerStation/BOARD_OVERLAY_MOVE.md.")

        # Opened here, after the controller has answered, so a run that cannot connect does not
        # leave an empty folder behind -- and before the first grasp, because there is no longer
        # one snapshot per run to hang it off.
        log = None
        if not args.no_log:
            log = ExperimentLog(args.experiment or "run", {
                "source": source.describe(), "rosbag": args.rosbag or "",
                "frame_requested": "" if args.frame is None else args.frame,
                "model": str(weights),
                "conf": DEFAULT_CONF if args.conf is None else args.conf,
                "calibration": str(calibration), "synthetic_calibration": synthetic,
                "T_base_cam": calibration_meta(T_base_cam), "host": args.host,
                "mode": "clip" if args.rosbag else "camera",
            }, root=args.experiments_dir or EXPERIMENTS_DIR, ground_truth=args.ground_truth)
            print(f"experiment: {log.dir}")

        session = Session(robot=robot, source=source, detector=detector, T_base_cam=T_base_cam,
                          keys=keys, log=log, view=view, station=station)
        try:
            if stop_at is None:
                grasps, completed = run_cycles(session, keep_stream=args.keep_stream)
            else:
                grasps, completed = run_clip(session, stop_at)
        finally:
            # However the run ended -- a quit, a robot error, Ctrl+C -- say where the rows are.
            if log is not None:
                print(f"experiment written to {log.dir}")
        print(f"\nFinished {grasps} grasp(s), {completed} whole pick sequence(s).")
        # "Sequence ran" is all the controller can tell us: RAPID's GripClose answers DONE even
        # when the fingers closed on nothing, so the count above does not say an object was held.
        print("A whole sequence means every move and the gripper answered; it does not say an "
              "object was really held. The verdicts in picks.csv are what say that.")
        if log is not None:
            log.finish(completed)
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    check_args(parser, args)

    try:
        if args.mock:
            with ArtCameraClient(args.host, args.port) as robot:
                return 0 if run_mock(robot) else 1
        return run_pick_session(args)
    except (RobotError, PickAborted) as failure:
        print(f"\nSTOPPED: {failure}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. The robot finishes the move it is on; no more are sent.",
              file=sys.stderr)
        return 130
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
