#!/usr/bin/env python3
"""Generate the four table-corner AprilTag textures and the layout JSON.

Same dictionary as the real perception stack (``DICT_APRILTAG_16h5``) with a
100 mm code. The far pair is moved inward to x=-0.20 so the four tags form a
0.40 m square in the near half of the table: the old far corners were seen at a
shallow angle and rendered only ~12x6 px, which ArUco does not decode, while the
square's far tags render at ~24 px and detect reliably at 640x544.

The board frame used by ``table_apriltag.py`` is the table frame projected to
the sticker plane: origin at the table centre, +x along the long axis, +y along
the short axis, z = 0 on the printed face. ``T_table_board`` below is the
translation from that frame to the table frame.

Run:
    /home/aris/venvs/isaacsim/bin/python vision_grasp/build_apriltag_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "apriltag"
LAYOUT_PATH = HERE / "apriltag_layout.json"

FAMILY = "DICT_APRILTAG_16h5"
TAG_SIZE_M = 0.10
# 16h5 markers are 6x6 modules including the black border, so one module is
# tag_size / 6. One module of white margin is the standard quiet zone.
QUIET_FRACTION = 1.0 / 6.0
PATCH_SIZE_M = TAG_SIZE_M * (1.0 + 2.0 * QUIET_FRACTION)
TABLE_SIZE_M = (1.50, 0.60)
TABLE_TOP_Z_M = 0.80
TAG_PLANE_Z_M = TABLE_TOP_Z_M + 0.0005

TAGS = [
    {"id": 0, "center_xy_m": [-0.60, 0.20], "yaw_deg": 0.0},  # near-left
    {"id": 1, "center_xy_m": [-0.60, -0.20], "yaw_deg": 0.0},  # near-right
    {"id": 2, "center_xy_m": [-0.20, 0.20], "yaw_deg": 0.0},  # far-left
    {"id": 3, "center_xy_m": [-0.20, -0.20], "yaw_deg": 0.0},  # far-right
]


def marker_image(tag_id: int, pixels: int = 512) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    marker = (cv2.aruco.generateImageMarker(dictionary, tag_id, pixels)
              if hasattr(cv2.aruco, "generateImageMarker")
              else cv2.aruco.drawMarker(dictionary, tag_id, pixels))
    quiet = round(pixels * QUIET_FRACTION)
    return cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet,
                              cv2.BORDER_CONSTANT, value=255)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5),
        cv2.aruco.DetectorParameters(),
    )

    for tag in TAGS:
        image = marker_image(tag["id"])
        path = OUT_DIR / f"tag16h5_id{tag['id']}.png"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"failed to write {path}")
        _, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        found = [] if ids is None else [int(value) for value in ids.ravel()]
        if found != [tag["id"]]:
            raise RuntimeError(f"{path}: decoded {found}, expected {[tag['id']]}")

    layout = {
        "dictionary": FAMILY,
        "tag_size_m": TAG_SIZE_M,
        "quiet_zone_m": TAG_SIZE_M * QUIET_FRACTION,
        "patch_size_m": PATCH_SIZE_M,
        "table_frame": "/World/Table2",
        "table_size_m": list(TABLE_SIZE_M),
        "table_top_z_m": TABLE_TOP_Z_M,
        "tag_plane_z_m": TAG_PLANE_Z_M,
        "measured": False,
        "min_side_px": 8.0,
        "max_reprojection_px": 3.0,
        "ambiguity_gap_px": 0.02,
        "T_board_grasp": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "T_wrist_grasp": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        # Accepted directly by table_apriltag.estimate(); the board frame is the
        # table frame projected to the sticker plane (z=0.8005).
        "tags": [{**tag, "size_m": TAG_SIZE_M} for tag in TAGS],
        # Board frame -> table frame. Board z=0 lies on the printed face.
        "T_table_board": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, TAG_PLANE_Z_M],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "tag_family_note": (
            "Tag ids 0/1 are the near pair (x=-0.60), 2/3 the far pair (x=-0.20); "
            "odd ids are on -y. The four centres form a 0.40 m square in the near "
            "half of the table. All tags share yaw 0 in the table frame."
        ),
    }
    LAYOUT_PATH.write_text(json.dumps(layout, indent=2) + "\n")
    print(f"wrote {len(TAGS)} textures to {OUT_DIR}")
    print(f"wrote {LAYOUT_PATH}")
    print(f"patch {PATCH_SIZE_M * 1000:.1f} mm, code {TAG_SIZE_M * 1000:.1f} mm")


if __name__ == "__main__":
    main()
