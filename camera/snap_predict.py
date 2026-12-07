"""Take one photo with the RealSense and run the YOLO segmentation model on it.

    python camera/snap_predict.py                 # live preview, SPACE = take photo, Esc = quit
    python camera/snap_predict.py --conf 0.7 --weights path/to/best.pt

Each photo is saved twice in snapshots/: the raw image and the image with the model's masks.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = (ROOT / "runs" / "segment" / "runs" / "segment" / "original-seg"
                   / "original-finetune-augment_v" / "weights" / "best.pt")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
p.add_argument("--conf", type=float, default=0.7)
p.add_argument("--out", default=str(ROOT / "snapshots"))
a = p.parse_args()

model = YOLO(a.weights)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipe.start(cfg)
print("SPACE = take photo and run the model, Esc = quit")
try:
    for _ in range(30):                      # let auto-exposure settle
        pipe.wait_for_frames()
    while True:
        image = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())
        cv2.imshow("camera (SPACE = photo, Esc = quit)", image)
        key = cv2.waitKey(1)
        if key == 27:
            break
        if key == 32:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            result = model.predict(image, conf=a.conf, verbose=False)[0]
            annotated = result.plot()
            cv2.imwrite(str(out / f"{stamp}_raw.png"), image)
            cv2.imwrite(str(out / f"{stamp}_pred.png"), annotated)
            found = [f"{result.names[int(c)]} {s:.2f}" for c, s in zip(result.boxes.cls, result.boxes.conf)]
            print(f"{stamp}: {', '.join(found) or 'nothing found'}  -> {out / (stamp + '_pred.png')}")
            cv2.imshow("prediction", annotated)
finally:
    pipe.stop()
    cv2.destroyAllWindows()
