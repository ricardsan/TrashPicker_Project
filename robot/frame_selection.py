"""Where the detections come from: a chosen frame of an unpacked rosbag, or the camera on 'n'.

preview_until is deliberately not camera/segmentation_realsense.run_frames. That loop holds the
project's timing contract and runs until ESC; it has no way to stop on a frame or hand back what it
found. This one times and logs nothing, so nothing here needs keeping in step with it. Both share
the same frame-source interface, so RealSenseSource and ExportedFrameSource are reused unchanged.
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from camera.rosbag_frames import (ExportedFrameSource, default_export_dir,  # noqa: E402
                                  export_bag, is_exported)
from camera.segmentation_realsense import depth_map_metres  # noqa: E402
from robot.operator_keys import QUIT_KEYS  # noqa: E402
from robot.operator_keys import ESC  # noqa: E402,F401 - re-exported for callers building end_keys
from robot.perception import (Target, draw_targets, measure_targets,  # noqa: E402
                              sort_nearest_first)

ROSBAG_DIR = ROOT / "rosbags"
EXPORT_DIR = ROSBAG_DIR / "export"

WINDOW = "robot trash picker"

# How long to distrust the depth after a stream starts. Measured on all three clips at 15 Hz: up to
# frame 9 or 10, 33-77% of the depth pixels are holes and the rest are up to 158 mm (p95) from where
# the settled frames put them, and from frame 10 or 11 on it is under 4% and 9 mm. A z that wrong can
# still pass the guard in pick_sequence.py, so it would send the gripper too deep. That the live
# camera settles the same way is an assumption: there was none to measure.
SETTLE_S = 1.0


@dataclass(frozen=True)
class Snapshot:
    """The frame the robot will work from."""

    frame_index: int            # the frame's number in the stream it came from: restarts with it
    annotated: np.ndarray
    targets: list[Target]       # nearest the camera first
    dropped: list[str]          # why the other detections are not in the list
    # The raw frame, for the experiment log's point cloud. None where a source cannot give them.
    image: np.ndarray | None = None
    metres: np.ndarray | None = None
    intrinsics: object = None
    # Frames counted across the whole run rather than this stream, so a camera run that stops and
    # starts the camera once per grasp still numbers its frames in order. The 3D view's timeline
    # hangs off this: restarting at 0 each cycle would overwrite the earlier cycles.
    timeline_index: int = 0


def resolve_bag(name) -> Path:
    """The .db3 meant by --rosbag: a bare name is looked up in rosbags/, .db3 is optional."""
    path = Path(name)
    if path.suffix != ".db3":
        path = path.with_name(path.name + ".db3")
    return ROSBAG_DIR / path if path.parent == Path(".") else path


def open_recording(name) -> ExportedFrameSource:
    """An unpacked bag as a frame source. Unpacks it first only if that has not been done.

    real_time=False because the clock has no business here: real-time pacing skips the frames a
    slow model misses, which could be the very frame that was asked for. preload=False because only
    one pass is made and no latency is being measured.
    """
    bag = resolve_bag(name)
    export_dir = default_export_dir(bag, EXPORT_DIR)
    if not is_exported(export_dir) and not bag.exists():
        available = ", ".join(sorted(p.name for p in ROSBAG_DIR.glob("*.db3"))) or "none"
        raise SystemExit(f"no such rosbag: {bag}\nAvailable in {ROSBAG_DIR}: {available}")
    export_bag(bag, export_dir, clouds=False)
    return ExportedFrameSource(export_dir, real_time=False, preload=False)


def resolve_frame_index(requested: int, n_frames: int) -> int:
    """--frame as a position in the clip. Negative counts from the end, so -1 is the last frame."""
    index = requested if requested >= 0 else n_frames + requested
    if not 0 <= index < n_frames:
        raise SystemExit(f"--frame {requested} is outside this clip, which has {n_frames} frames "
                         f"(0..{n_frames - 1}, or -1..-{n_frames} from the end)")
    return index


def settle_frames(source) -> int:
    """How many frames of this source come before its depth can be trusted. See SETTLE_S."""
    return math.ceil(SETTLE_S * source.stream_fps)


@contextmanager
def started(source):
    """`source` running for the length of the block, and stopped however the block ends.

    The caller opens this before it moves the robot, so a camera that is not plugged in, or a
    missing pyrealsense2, costs a message and no motion.
    """
    try:
        source.start()
    except (RuntimeError, ImportError) as error:
        raise SystemExit(f"could not start {source.describe()}: {error}") from error
    try:
        yield source
    finally:
        source.stop()


def preview_until(source, detector, T_base_cam, keys, *, stop_at: int | None = None,
                  window: str = WINDOW, view=None, station=None, first_index: int = 0,
                  end_keys=QUIT_KEYS, already_settled: bool = False) -> Snapshot | None:
    """Show inference frame by frame, and return the Snapshot of the frame to work from.

    With `stop_at` that is frame number `stop_at`; without it, the frame on screen when 'n' is
    pressed, once the depth has settled. None means the operator ended the preview. `source` must
    be running: see started(). `view`, a live_view.LiveView, also gets every frame. `station`, a
    station_feed.StationFeed, gets only the frame 'n' is accepted on -- with or without anything
    pickable in it -- or frame `stop_at`.

    `first_index` is what this stream's first frame is numbered for the view and the station, so a
    run that restarts the camera between grasps keeps counting up: see Snapshot.timeline_index.
    The settle gate always counts from this stream's own start, because the bad depth it guards
    belongs to the start of a stream and a resumed stream is a brand new one.

    `end_keys` are the keys that end the preview with None. The default is 'q' and ESC, which is
    what a clip run wants; a camera run adds its stop key, so the operator can end the run from the
    preview rather than having to take one more grasp first.

    `already_settled` turns the gate off, for a preview on a stream that was NOT restarted for it
    (--keep-stream). The bad depth the gate guards belongs to the start of a stream, so counting
    from the start of this preview would refuse 'n' for a second of every cycle and tell the
    operator the depth is unsettled when it has been settled for minutes.
    """
    settling = 0 if already_settled else settle_frames(source)
    # A key pressed while the robot was going home was not pressed at this picture.
    keys.drain()
    index = -1
    while True:
        try:
            grabbed = source.grab()
        except StopIteration:
            raise SystemExit(f"{source.describe()} ran out before frame {stop_at}") from None
        except RuntimeError as error:
            explanation = source.explain_stall(error)
            if explanation is None:
                raise
            raise SystemExit(explanation) from error
        if grabbed is None:
            continue

        index += 1
        timeline = first_index + index
        image, depth_frame, intrinsics = grabbed
        targets, dropped = measure_targets(detector.predict(image), depth_frame, intrinsics,
                                           source.rs, detector.names, T_base_cam)
        targets = sort_nearest_first(targets)
        annotated = draw_targets(image, targets, detector.names)
        cv2.imshow(window, annotated)
        if view is not None:
            view.frame(timeline, image, depth_frame, intrinsics, targets, annotated)

        key = keys.poll()
        if key in end_keys:
            return None
        if stop_at is None:
            if key != "n":
                continue
            if index < settling:
                print(f"The depth is still settling (frame {index + 1} of {settling}). "
                      f"Press 'n' again in a moment.")
                continue
            if station is not None:
                station.show(timeline, image, depth_frame, intrinsics, targets, annotated)
            if not targets:
                print("Nothing pickable in this frame. Press 'n' again when there is.")
                continue
        elif index != stop_at:
            continue
        elif station is not None:
            station.show(timeline, image, depth_frame, intrinsics, targets, annotated)
        return Snapshot(index, annotated, targets, dropped, image=image,
                        metres=depth_map_metres(depth_frame), intrinsics=intrinsics,
                        timeline_index=timeline)
