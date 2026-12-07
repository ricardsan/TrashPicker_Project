"""The experimental plan's objects and scenarios, and a ground-truth template for every run.

    python robot/ground_truth.py                 # experiments/ground_truth/s1_rep1.csv ... s6_rep3.csv
    python robot/ground_truth.py --only s2_rep1  # one file

Each template lists the scenario's objects with empty x_mm, y_mm, axis_deg. Before the run, lay the
objects out, then measure each one from the origin cross on the table:

    x_mm      along the robot's +X (away from the robot, towards the camera), to the object's centre
              as seen from above
    y_mm      along +Y (to the robot's left when it faces +X)
    axis_deg  the object's long axis, degrees from +X towards +Y, 0..180 (0 = lying along X,
              90 = lying along Y); leave empty for round objects (upright can, tin, cup)

and run with it:

    python robot/robot_trash_picker.py --calibration robot/T_base_cam_home_table3.npy --conf 0.7
        --one-at-a-time --experiment s2_rep1 --ground-truth experiments/ground_truth/s2_rep1.csv

Each round reads the file again, so after a failed grasp (n) and the nudge, correct the moved
objects' rows before pressing n for the next round. Picked objects need no change: they are simply
not matched any more. An existing file is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "experiments" / "ground_truth"
REPETITIONS = 3

# The plan's object list (numbered as in the plan) and the class the detector gives each one.
OBJECTS = {
    "toilet roll": "paper",
    "plastic tray": "plastic",
    "metal spoon": "metal",
    "egg carton": "paper",
    "glass jar": "glass",
    "plastic bottle": "plastic",
    "paper cup": "paper",
    "blue glass bottle": "glass",
    "brown glass bottle": "glass",
    "soft drink can": "metal",
    "tin": "metal",
    "plastic soap container": "plastic",
}
BOTTLES = ["plastic bottle", "blue glass bottle", "brown glass bottle"]
SCENARIOS = {
    "s1": ["egg carton", "plastic tray", "soft drink can", "brown glass bottle"],
    "s2": list(OBJECTS),
    "s3": [name for name in OBJECTS if name not in ("metal spoon", "glass jar")],
    "s4": ["egg carton", "brown glass bottle", "blue glass bottle", "soft drink can"],
    "s5": ["plastic tray", "tin", "egg carton", *BOTTLES],
    "s6": ["egg carton", *BOTTLES],
}
FIELDS = ["object", "class", "x_mm", "y_mm", "axis_deg"]


def run_names() -> list[str]:
    return [f"{scenario}_rep{rep}" for scenario in SCENARIOS for rep in range(1, REPETITIONS + 1)]


def write_template(path: Path, scenario: str) -> bool:
    """The scenario's objects with empty measurements; False if the file is already there."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for name in SCENARIOS[scenario]:
            writer.writerow([name, OBJECTS[name], "", "", ""])
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write a ground-truth template per run.")
    parser.add_argument("--out", default=DEFAULT_DIR, type=Path, metavar="DIR")
    parser.add_argument("--only", default=None, metavar="sN_repK", help="just this run")
    args = parser.parse_args(argv)
    names = [args.only] if args.only else run_names()
    for name in names:
        scenario = name.split("_", 1)[0]
        if scenario not in SCENARIOS:
            parser.error(f"{name}: the scenario must be one of {', '.join(SCENARIOS)}")
        path = args.out / f"{name}.csv"
        print(("wrote " if write_template(path, scenario) else "kept   ") + str(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
