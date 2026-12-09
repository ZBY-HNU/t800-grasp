#!/usr/bin/env python3
"""Detect the four table corner tags in a captured RGB image.

Pure OpenCV; no Isaac Sim and no ROS. Reads the same layout JSON that the scene
was built from, reports each tag's pixel side length, and fails if any of the
four IDs is missing.

Run:
    /home/aris/venvs/isaacsim/bin/python vision_grasp/check_tags.py \
        --image captures/vision_grasp/left_rgb.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "apriltag_layout.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    parser.add_argument("--out", default=None, help="annotated image path")
    args = parser.parse_args()

    layout = json.loads(Path(args.layout).read_text())
    expected = [int(tag["id"]) for tag in layout["tags"]]
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read image: {args.image}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    family = getattr(cv2.aruco, layout["dictionary"])
    params = cv2.aruco.DetectorParameters()
    for key, value in dict(
        minMarkerPerimeterRate=0.01,
        maxMarkerPerimeterRate=4.0,
        polygonalApproxAccuracyRate=0.05,
        errorCorrectionRate=0.6,
        cornerRefinementWinSize=5,
        cornerRefinementMaxIterations=30,
        cornerRefinementMinAccuracy=0.05,
    ).items():
        if hasattr(params, key):
            setattr(params, key, value)
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(family), params)
    corners, ids, _ = detector.detectMarkers(gray)
    found = {} if ids is None else {
        int(tag_id): np.asarray(corner[0], float)
        for tag_id, corner in zip(ids.ravel(), corners)
    }

    print(f"image {args.image}  size {image.shape[1]}x{image.shape[0]}")
    print(f"expected ids {expected}")
    for tag_id in expected:
        if tag_id not in found:
            print(f"  id {tag_id}: MISSING")
            continue
        pts = found[tag_id]
        sides = [float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).min()),
                 float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).max())]
        print(f"  id {tag_id}: side {sides[0]:.1f}-{sides[1]:.1f} px  "
              f"centre {pts.mean(axis=0).round(1).tolist()}")

    if args.out:
        annotated = image.copy()
        cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(f"wrote {out}")

    missing = [tag_id for tag_id in expected if tag_id not in found]
    if missing:
        raise SystemExit(f"FAIL: missing tag ids {missing}")
    print("PASS: all four tags detected")


if __name__ == "__main__":
    main()
