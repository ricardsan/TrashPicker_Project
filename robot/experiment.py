"""One experiment on disk: the scene the robot worked from, every planned and attempted pick, the result.

    python robot/robot_trash_picker.py --conf 0.4 --experiment sep3_a
    python robot/robot_trash_picker.py --conf 0.4 --experiment sep3_a --ground-truth experiments/gt_sep3_a.csv

Every run writes experiments/<date>_<time>_<name>/ unless --no-log says otherwise; --experiment
only names it. README.md says what each picks.csv column means and how it was worked out.

    meta.json        what produced it: source (camera or bag + frame), model, conf, calibration and
                     the T_base_cam itself, host, ground-truth file, one record per detection
                     cycle, and "complete": true -- written last, and only when the run finishes
    snapshot.png     the annotated frame the run began with (cycle 1)
    targets.csv      every target of every cycle, in pick order, with where the algorithm put it
    picks.csv        one row per grasp attempt: commanded x/y/grasp z/rz, whether the sequence ran,
                     the operator's verdict, what the detector perceived, the depth under the tool,
                     the fingertips, the timestamp, and -- with ground truth -- the errors
    scene_cloud.ply  cycle 1 as a coloured point cloud in the robot base frame, metres
    scene_cloud.pts  the same as ASCII .pts, for RobotStudio's point-cloud import
    cycles/<NN>/     each cycle's own snapshot.png and scene_cloud.ply
    NNN_<class>_<rank>.png            per grasp: the detector's picture it was aimed from (NNN the
                                      grasp's number in the run, rank the #N drawn on the picture)
    NNN_<class>_<rank>_grasping.png   the same with the grasp drawn on it: a cross where the tool
                                      was sent, the two fingertips and their closing line. Both are
                                      written right after the pick, before the verdict is asked

A camera run detects afresh before every grasp, so it has one cycle per grasp; a --rosbag run works
down one frame's list and has a single cycle.

After each grasp the operator presses y (grasp good), n (grasp failed), x (cannot tell / skip) or
r (recovery: the object would not come and was taken off the floor by hand). After three tries at
the same object the prompt suggests r. In RobotStudio the real object is not in the station, so
"good" means the TCP came down on the object in the live view, with the fingers across it.

Ground truth
------------
A CSV with a header `class,x_mm,y_mm,axis_deg` and optionally `object`: where each object really
was, in the robot base frame, and its long axis in degrees from base +x towards +y, 0..180 (empty for
round objects). `class` is the class name; `object` names the item (e.g. "brown glass bottle") so the
results can be told apart per object, and goes into the gt_object column. robot/ground_truth.py writes
a template per scenario and repetition. The file is read again at every detection cycle, so after a
failed grasp the nudged objects' rows can be corrected before the next 'n'. Each target is matched to the nearest ground-truth object of the same class within
MATCH_RADIUS_MM, and the errors go into picks.csv and targets.csv. With the board calibration,
positions measured on the sheet relative to the board convert to base mm through --board-at and
--board-yaw.

experiment_summary.py turns a folder of these into the results tables and figures.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from robot.pick_sequence import (SAME_OBJECT_RADIUS_MM, fingertips_base_mm, grasp_pose,
                                 grasp_z_for, gripper_rz_deg)
from robot.floor_overlay import camera_matrix
from robot.scene_cloud import cloud_in_base, patch_z_under, write_ply, write_pts

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "experiments"
MATCH_RADIUS_MM = 60.0
VERDICT_KEYS = {"y": "success", "n": "fail", "x": "skipped", "r": "recovery"}

# How many tries at one object before the run suggests taking it out by hand. A refused sequence
# counts too: it is the case most likely to repeat identically for ever.
RECOVERY_AFTER = 3

# The grasp drawn on NNN_<class>_<rank>_grasping.png: a cross where the tool went, and the fingers.
GRASP_CROSS_BGR = (0, 0, 255)
GRASP_FINGERS_BGR = (255, 0, 255)

# The end effector at the grasp: approach plane, and orientation as a robtarget quaternion and
# RobotStudio's Euler ZYX (pick_sequence.grasp_pose).
TCP_FIELDS = ["approach_z_mm", "tcp_q1", "tcp_q2", "tcp_q3", "tcp_q4",
              "tcp_rz_deg", "tcp_ry_deg", "tcp_rx_deg"]

TARGET_FIELDS = ["rank", "class", "conf", "u_px", "v_px", "z_cam_m", "z_source",
                 "x_mm", "y_mm", "z_mm", "axis_deg", "rz_deg", "grasp_z_mm",
                 "gt_x_mm", "gt_y_mm", "gt_axis_deg", "err_xy_mm", "err_axis_deg",
                 "cycle",
                 # appended for the table setup: the detection in the image and camera frame, the
                 # end effector's orientation as RAPID gets it, and the ground truth's object name
                 "image_axis_deg", "centroid_on_mask", "x_cam_mm", "y_cam_mm", *TCP_FIELDS,
                 "gt_object"]

# The first sixteen are the original columns, in their original order: an older reader, and
# experiment_summary.py, keep working. Anything new goes on the end -- the same append-only
# contract camera/latency_figures.py names. Nothing here renames or reorders what was already
# written, so x_mm/y_mm/grasp_z_mm/rz_deg are still the four numbers the robot was sent, and
# det_x_mm/det_y_mm/det_z_mm are what the camera perceived; see the README for the pair.
PICK_FIELDS = ["experiment", "rank", "class", "conf", "x_mm", "y_mm", "grasp_z_mm", "rz_deg",
               "sequence_ran", "verdict", "duration_s",
               "gt_x_mm", "gt_y_mm", "gt_axis_deg", "err_xy_mm", "err_axis_deg",
               # appended by the per-grasp record
               "cycle", "grasp_index", "attempts_before", "grasp_started",
               "det_u_px", "det_v_px", "det_x_mm", "det_y_mm", "det_z_mm",
               "det_orientation_deg", "det_axis_base_deg",
               "bbox_w_px", "bbox_h_px", "bbox_length_mm", "bbox_width_mm",
               "finger1_x_mm", "finger1_y_mm", "finger2_x_mm", "finger2_y_mm",
               # appended for the table setup
               *TCP_FIELDS, "gt_object",
               # where the grasp was on the detector's picture, and that picture's file
               "grasp_u_px", "grasp_v_px", "grasp_image"]


@dataclass(frozen=True)
class GroundTruth:
    cls: str
    x_mm: float
    y_mm: float
    axis_deg: float | None
    obj: str = ""


def read_ground_truth(path) -> list[GroundTruth]:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"no ground-truth file at {path}")
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"class", "x_mm", "y_mm"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path}: needs the columns class,x_mm,y_mm[,axis_deg]; "
                             f"missing {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            axis = (row.get("axis_deg") or "").strip()
            name = (row.get("object") or "").strip()
            try:
                x, y = float(row["x_mm"]), float(row["y_mm"])
                angle = float(axis) if axis else None
            except (TypeError, ValueError):
                raise SystemExit(f"{path} line {line} ({name or row['class']}): x_mm and y_mm must be "
                                 f"numbers -- measure the object and fill them in") from None
            rows.append(GroundTruth(row["class"].strip(), x, y, angle, name))
    return rows


def axis_error_deg(measured: float | None, truth: float | None) -> float | None:
    """Smallest angle between two undirected axes, in [0, 90]."""
    if measured is None or truth is None:
        return None
    difference = abs(measured - truth) % 180.0
    return min(difference, 180.0 - difference)


def match(target, truths: list[GroundTruth], used: set[int]) -> tuple[int, GroundTruth] | None:
    """The nearest unused ground truth of the same class within MATCH_RADIUS_MM."""
    x, y, _ = target.xyz_base_mm
    best = None
    for index, truth in enumerate(truths):
        if index in used or truth.cls != target.name:
            continue
        distance = math.hypot(x - truth.x_mm, y - truth.y_mm)
        if distance <= MATCH_RADIUS_MM and (best is None or distance < best[0]):
            best = (distance, index, truth)
    return None if best is None else (best[1], best[2])


def _round(value, digits=2):
    return "" if value is None else round(float(value), digits)


def _tcp(target) -> list:
    pose = grasp_pose(target)
    return [_round(pose["approach_z_mm"], 1)] + [pose[f"tcp_q{i}"] for i in range(1, 5)] +         [_round(pose[f"tcp_{axis}_deg"], 2) for axis in ("rz", "ry", "rx")]


class FailureStreak:
    """How many times in a row the robot has tried the same object and not got it.

    "The same object" is decided by where the grasp was sent: within SAME_OBJECT_RADIUS_MM of the
    last unsuccessful try. A camera run re-detects between grasps, so an object that is still on
    the floor comes back a few millimetres from where it was, and there is no object id to follow.

    A refused sequence ('not run') counts as a try: the robot did not move, but the object is still
    there and the next cycle will aim at it again, identically. A success or a recovery clears the
    count, because the object has gone -- picked up, or taken away by hand.
    """

    def __init__(self, radius_mm: float = SAME_OBJECT_RADIUS_MM):
        self.radius_mm = radius_mm
        self.count = 0
        self.at: tuple[float, float] | None = None

    def attempts_before(self, x_mm: float, y_mm: float) -> int:
        """How many tries this object has already had, for the row about to be written."""
        return self.count if self._is_same(x_mm, y_mm) else 0

    def record(self, x_mm: float, y_mm: float, verdict: str) -> int:
        """Fold one verdict in. Returns the streak after it."""
        if verdict == "skipped":
            # "Cannot tell" is not a miss. Counting it would build a streak towards giving up on
            # an object that may well have been picked, and move the streak's position onto it.
            return self.count
        if verdict in ("success", "recovery"):
            self.count, self.at = 0, None
        else:
            self.count = (self.count + 1) if self._is_same(x_mm, y_mm) else 1
            self.at = (x_mm, y_mm)
        return self.count

    def suggest_recovery(self, x_mm: float, y_mm: float) -> bool:
        """Whether the prompt for a grasp at (x, y) should offer to give up on the object.

        True from the RECOVERY_AFTER'th try on, so with RECOVERY_AFTER = 3 the suggestion is on
        screen while the operator judges the third one: they see the third miss and can answer 'r'
        there and then, which records that attempt as the recovery rather than a third bare failure.
        """
        return self._is_same(x_mm, y_mm) and self.count >= RECOVERY_AFTER - 1

    def _is_same(self, x_mm: float, y_mm: float) -> bool:
        return self.at is not None and math.hypot(x_mm - self.at[0], y_mm - self.at[1]) <= self.radius_mm


class ExperimentLog:
    """Writes one experiment folder. Call snapshot() per detection cycle, then pick() per grasp.

    A clip run has one cycle; a camera run has one per grasp. Both CSVs get their header once here
    and one appended, closed row per entry after that, so whatever has been judged is already on
    disk if the run is killed. meta.json is rewritten whole at each cycle and only gains
    "complete": true in finish(), which is how a partial run is recognised afterwards.
    """

    def __init__(self, name: str, meta: dict, root=DEFAULT_DIR, ground_truth=None):
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "run"
        # A suffix on collision rather than exist_ok: the stamp is to the second, and now that
        # every run is logged, two runs started inside the same second are an ordinary thing. Never
        # exist_ok=True, which would merge two runs' rows into one picks.csv.
        stem = f"{datetime.now():%Y%m%d_%H%M%S}_{safe}"
        self.name, attempt = stem, 1
        while True:
            self.dir = Path(root) / self.name
            try:
                self.dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                attempt += 1
                self.name = f"{stem}-{attempt}"
        self._ground_truth_path = ground_truth
        self.truths = read_ground_truth(ground_truth) if ground_truth else []
        self.meta = dict(meta, experiment=self.name, ground_truth=str(ground_truth or ""),
                         started=datetime.now().isoformat(timespec="seconds"))
        self._write_meta()
        self._matches: dict[int, GroundTruth] = {}
        self._matched_truths: set[int] = set()      # across cycles, so n_matched is a union
        self._cycles: list[dict] = []
        self._grasps = 0
        self._pick_started = None
        # The frame the current cycle's grasps are measured against, kept so pick() can read the
        # depth under the tool without the caller having to carry it.
        self._frame: tuple | None = None
        self._annotated = None                      # the detector's picture of the current cycle
        self._pending_picture: str | None = None    # saved by save_grasp_pictures, for pick()
        for path, fields in (("picks.csv", PICK_FIELDS), ("targets.csv", TARGET_FIELDS)):
            with open(self.dir / path, "w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(fields)

    @property
    def grasps(self) -> int:
        """How many rows picks.csv holds. A caller recording an interrupted grasp checks this, so
        it cannot write a second row for an attempt that already has one."""
        return self._grasps

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    def _append(self, name: str, row: list, fields: list) -> None:
        """One row, opened and closed, so it is on disk before the robot moves again.

        The width is checked rather than trusted: a column added to PICK_FIELDS but not to the row
        that builds it would silently shift every value after it into the wrong column, and the CSV
        would still parse. Better to fail where the mistake is.
        """
        if len(row) != len(fields):
            raise ValueError(f"{name}: {len(row)} values for {len(fields)} columns -- a column was "
                             f"added to one of them and not the other")
        with open(self.dir / name, "a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(row)

    def _errors(self, rank: int, target) -> list:
        truth = self._matches.get(rank)
        if truth is None:
            return ["", "", "", "", ""]
        x, y, _ = target.xyz_base_mm
        return [truth.x_mm, truth.y_mm, _round(truth.axis_deg, 1),
                _round(math.hypot(x - truth.x_mm, y - truth.y_mm)),
                _round(axis_error_deg(target.base_axis_deg, truth.axis_deg))]

    def snapshot(self, snapshot, T_base_cam, *, cycle: int = 1, cloud: bool = True) -> None:
        """One detection cycle's frame: picture, targets with ground-truth matches, point cloud.

        Called once per cycle. Cycle 1's picture and cloud are also written at the folder's root,
        because that is the scene the run began with, which is what someone opening the folder
        wants; later cycles only live under cycles/<NN>/. The .pts is written once, for
        RobotStudio's manual point-cloud import, which is a one-off act.
        """
        cycle_dir = self.dir / "cycles" / f"{cycle:03d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        self._write_picture(cycle_dir / "snapshot.png", snapshot.annotated)
        if cycle == 1:
            self._write_picture(self.dir / "snapshot.png", snapshot.annotated)

        self._reread_ground_truth()
        # Fresh for this cycle: an object still on the floor should match its ground truth again,
        # and rank 1 is a different object each cycle, so last cycle's matches must not carry over.
        self._matches = {}
        used: set[int] = set()
        for rank, target in enumerate(snapshot.targets, 1):
            found = match(target, self.truths, used)
            if found is not None:
                used.add(found[0])
                self._matches[rank] = found[1]
        self._matched_truths |= used

        for rank, target in enumerate(snapshot.targets, 1):
            x, y, z = target.xyz_base_mm
            u, v = target.centroid_px
            self._append("targets.csv",
                         [rank, target.name, _round(target.conf, 3), _round(u, 1), _round(v, 1),
                          _round(target.z_cam_m, 4), target.z_source,
                          _round(x, 1), _round(y, 1), _round(z, 1),
                          _round(target.base_axis_deg, 1),
                          _round(gripper_rz_deg(target.base_axis_deg), 1),
                          _round(grasp_z_for(target), 1)] + self._errors(rank, target) + [cycle]
                         + [_round(target.orientation_deg, 1), int(bool(target.centroid_on_mask)),
                            _round(target.xyz_cam_m[0] * 1000.0, 1),
                            _round(target.xyz_cam_m[1] * 1000.0, 1)]
                         + _tcp(target) + [self._object(rank)],
                         TARGET_FIELDS)

        self._frame = (snapshot.metres, snapshot.intrinsics, T_base_cam)
        self._annotated = snapshot.annotated
        self._cycles.append({"cycle": cycle, "frame_index": snapshot.frame_index,
                             "timeline_index": getattr(snapshot, "timeline_index",
                                                       snapshot.frame_index),
                             "n_targets": len(snapshot.targets), "n_matched": len(self._matches),
                             "dropped": list(snapshot.dropped)})
        self.meta.update(frame_index=snapshot.frame_index, n_targets=len(snapshot.targets),
                         n_ground_truth=len(self.truths), n_matched=len(self._matched_truths),
                         unmatched_ground_truth=[t.obj or t.cls for i, t in enumerate(self.truths)
                                                 if i not in self._matched_truths],
                         dropped=list(snapshot.dropped),
                         n_cycles=len(self._cycles), cycles=self._cycles)
        self._write_meta()
        if cloud and snapshot.image is not None and snapshot.metres is not None:
            # A picture of the scene is worth less than the run. cloud_in_base refuses a frame
            # whose camera reports distortion coefficients (require_pinhole), and every run is
            # logged now, so an unguarded raise here would kill a session the robot could have
            # finished -- while show_in_station and the depth patch beside it both degrade to a
            # warning on the very same geometry.
            try:
                points, colours = cloud_in_base(snapshot.image, snapshot.metres,
                                                snapshot.intrinsics, T_base_cam)
                write_ply(cycle_dir / "scene_cloud.ply", points, colours)
                if cycle == 1:
                    write_ply(self.dir / "scene_cloud.ply", points, colours)
                    write_pts(self.dir / "scene_cloud.pts", points, colours)
            except Exception as failure:        # noqa: BLE001 - only the cloud
                print(f"WARNING: no point cloud for cycle {cycle}: {failure}")
        self._pick_started = time.monotonic()

    def _object(self, rank: int) -> str:
        """The matched ground truth's object name, for the gt_object column."""
        truth = self._matches.get(rank)
        return "" if truth is None else truth.obj

    def _reread_ground_truth(self) -> None:
        """The ground-truth file again, so rows corrected between cycles count. A file that has
        become unreadable keeps the last good one, with a warning: never the run."""
        if not self._ground_truth_path:
            return
        try:
            self.truths = read_ground_truth(self._ground_truth_path)
        except SystemExit as failure:
            print(f"WARNING: ground truth not re-read, the previous one is used: {failure}")

    @staticmethod
    def _write_picture(path, image) -> None:
        """A picture, or a warning. cv2.imwrite reports failure by returning False, not by
        raising, so an unwritable folder would otherwise lose the frame in silence."""
        try:
            if not cv2.imwrite(str(path), image):
                raise OSError(f"cv2.imwrite could not write {path}")
        except Exception as failure:            # noqa: BLE001 - only a picture
            print(f"WARNING: {failure}")

    def _depth_under(self, x_mm: float, y_mm: float, target) -> float | None:
        """The height the camera measured under the tool, or None if it could not be read.

        Never fatal: this is called after a grasp has already happened, so losing the row to an
        unreadable patch would cost the only record of it. A warning and an empty cell instead.
        """
        if self._frame is None or self._frame[0] is None:
            return None
        metres, intrinsics, T_base_cam = self._frame
        u, v = target.centroid_px
        try:
            return patch_z_under(metres, intrinsics, T_base_cam, u, v, x_mm, y_mm)
        except Exception as failure:                # noqa: BLE001 - only one column of the row
            print(f"WARNING: no depth under the end effector for this grasp: {failure}")
            return None

    def _to_pixel(self, x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float] | None:
        """A point in base mm on the current cycle's picture, in pixels, or None.

        Inverse of what perception does: base -> camera with R^T (p - t), then the camera's own
        lens model, as floor_overlay.lay_on_floor projects the floor. None without a frame or
        behind the camera; never fatal, as _depth_under.
        """
        if self._frame is None or self._frame[1] is None:
            return None
        _, intrinsics, T_base_cam = self._frame
        try:
            T = np.asarray(T_base_cam, dtype=np.float64)
            cam = (np.array([x_mm, y_mm, z_mm]) / 1000.0 - T[:3, 3]) @ T[:3, :3]
            if cam[2] <= 1e-6:
                return None
            K, dist = camera_matrix(intrinsics)
            projected, _ = cv2.projectPoints(cam.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
            u, v = projected.reshape(2)
            return float(u), float(v)
        except Exception as failure:                # noqa: BLE001 - only two columns of the row
            print(f"WARNING: the grasp could not be placed on the picture: {failure}")
            return None

    def save_grasp_pictures(self, rank: int, target) -> str:
        """The two pictures of the grasp about to be recorded, written now.

        Called right after the pick has run and before the operator is asked for a verdict, so the
        grasp overlay is on disk to look at while deciding. The number is the one the next
        picks.csv row gets (its grasp_index), and pick() then records this name instead of writing
        the pictures a second time. Returns the plain picture's name, or "" without a picture.
        """
        self._pending_picture = self._save_pictures(self._grasps + 1, rank, target)
        return self._pending_picture

    def _save_pictures(self, number: int, rank: int, target) -> str:
        """Both pictures of grasp `number`: the grasp point and fingertips put on the picture."""
        x, y, _ = target.xyz_base_mm
        grasp_z = grasp_z_for(target)
        grasp_px = self._to_pixel(x, y, grasp_z)
        tips = fingertips_base_mm(x, y, gripper_rz_deg(target.base_axis_deg))
        tips_px = None
        if tips is not None:
            tips_px = [self._to_pixel(tx, ty, grasp_z) for tx, ty in tips]
            tips_px = None if None in tips_px else tips_px
        return self._grasp_pictures(number, rank, target, grasp_px, tips_px)

    def _grasp_pictures(self, number: int, rank: int, target, grasp_px, tips_px) -> str:
        """The detector's picture this grasp was aimed from, as NNN_<class>_<rank>.png, and the
        same with the grasp drawn on it as NNN_<class>_<rank>_grasping.png. Returns the first
        name, or "" when the cycle has no picture."""
        if self._annotated is None:
            return ""
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(target.name))
        stem = f"{number:03d}_{safe}_{rank}"
        self._write_picture(self.dir / f"{stem}.png", self._annotated)
        drawn = np.array(self._annotated, copy=True)
        if tips_px is not None:
            ends = [(int(round(u)), int(round(v))) for u, v in tips_px]
            cv2.line(drawn, ends[0], ends[1], GRASP_FINGERS_BGR, 2, cv2.LINE_AA)
            for end in ends:
                cv2.circle(drawn, end, 6, GRASP_FINGERS_BGR, -1, cv2.LINE_AA)
        if grasp_px is not None:
            centre = (int(round(grasp_px[0])), int(round(grasp_px[1])))
            cv2.drawMarker(drawn, centre, GRASP_CROSS_BGR, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
            cv2.putText(drawn, f"grasp {number}", (centre[0] + 10, centre[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRASP_CROSS_BGR, 1, cv2.LINE_AA)
        self._write_picture(self.dir / f"{stem}_grasping.png", drawn)
        return f"{stem}.png"

    def pick(self, rank: int, target, ran: bool, verdict: str, *, cycle: int = 1,
             attempts_before: int = 0, started_at=None) -> None:
        """One row of picks.csv. `verdict` is success, fail, skipped, recovery, not run or aborted.

        Appended and closed before this returns, so a crash before the next grasp cannot lose it.
        """
        now = time.monotonic()
        duration = None if self._pick_started is None else now - self._pick_started
        self._pick_started = now
        self._grasps += 1
        x, y, _ = target.xyz_base_mm
        u, v = target.centroid_px
        rz = gripper_rz_deg(target.base_axis_deg)
        x0, y0, x1, y1 = target.detection.xyxy
        tips = fingertips_base_mm(x, y, rz)
        finger_cells = ["", "", "", ""] if tips is None else [_round(tips[0][0], 1),
                                                              _round(tips[0][1], 1),
                                                              _round(tips[1][0], 1),
                                                              _round(tips[1][1], 1)]
        grasp_px = self._to_pixel(x, y, grasp_z_for(target))
        # Saved already, before the verdict, by save_grasp_pictures; otherwise (an aborted grasp,
        # or a caller that never saved early) now, so every row has its picture.
        picture = self._pending_picture
        if picture is None:
            picture = self._save_pictures(self._grasps, rank, target)
        self._pending_picture = None
        stamp = (started_at or datetime.now().astimezone()).isoformat(timespec="milliseconds")
        row = [self.name, rank, target.name, _round(target.conf, 3), _round(x, 1), _round(y, 1),
               _round(grasp_z_for(target), 1), _round(rz, 1),
               int(bool(ran)), verdict, _round(duration, 1)] + self._errors(rank, target) + [
            cycle, self._grasps, attempts_before, stamp,
            _round(u, 1), _round(v, 1), _round(x, 1), _round(y, 1),
            _round(self._depth_under(x, y, target), 1),
            _round(target.orientation_deg, 1), _round(target.base_axis_deg, 1),
            int(x1 - x0), int(y1 - y0),
            _round(getattr(target, "bbox_length_mm", None), 1),
            _round(getattr(target, "bbox_width_mm", None), 1)] + finger_cells +             _tcp(target) + [self._object(rank)] +             [_round(grasp_px and grasp_px[0], 1), _round(grasp_px and grasp_px[1], 1), picture]
        self._append("picks.csv", row, PICK_FIELDS)

    def finish(self, completed: int) -> None:
        """Close the run off. "complete" goes in last, and only here.

        camera/rosbag_frames.py does the same with its export: a run killed partway leaves a
        meta.json without it, so a reader can tell a finished run from an interrupted one.
        """
        self.meta.update(finished=datetime.now().isoformat(timespec="seconds"),
                         completed_sequences=completed, n_grasps=self._grasps)
        self.meta["complete"] = True
        self._write_meta()


def ask_verdict(keys, *, suggest_recovery: bool = False, tries: int = 0) -> str:
    """y / n / x / r from the operator, as success / fail / skipped / recovery.

    'r' is accepted at every prompt, not only once the robot has given up: a key that works only
    sometimes is a trap. `suggest_recovery` only adds the line that says to use it, which the run
    sets once an object has had RECOVERY_AFTER tries (see FailureStreak).
    """
    print("Grasp good? Press 'y' (yes), 'n' (no), 'x' (cannot tell) or 'r' (recovery: you took it "
          "out by hand).")
    if suggest_recovery:
        print(f"  NOTE: that is try {tries} at this object and the robot has not got it. Take the "
              f"object off the floor by hand and press 'r', so the run moves on to the next one.")
    return VERDICT_KEYS[keys.wait_for("ynxr")]


def calibration_meta(T_base_cam: np.ndarray) -> list[list[float]]:
    return [[round(float(value), 6) for value in row] for row in np.asarray(T_base_cam)]
