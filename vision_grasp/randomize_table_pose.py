#!/usr/bin/env python3
"""Sample a new table pose for vision_grasp_scene and write the GT.

Writes, in the output directory:
  table_random_pose.usda          override layer for /World/Table2
  vision_grasp_scene_random.usda  scene wrapper sublayering the override
  table_pose_gt.json              T_world_table for the sampled pose

Run with the pxr interpreter (no Isaac Sim needed):
    /home/aris/venvs/isaacsim/bin/python vision_grasp/randomize_table_pose.py --seed 0
Then capture with:
    capture_stereo.py --headless --no-stereo \
        --scene vision_grasp/vision_grasp_scene_random.usda --out captures/random_0
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd

HERE = Path(__file__).resolve().parent
DEFAULT_SCENE = HERE.parent / "vision_grasp_scene.usda"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--out-dir", default=str(HERE))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--x", type=float, help="table centre x (m), default random")
    parser.add_argument("--y", type=float, help="table centre y (m), default random")
    parser.add_argument("--yaw-deg", type=float, help="table yaw (deg), default random")
    args = parser.parse_args()

    scene = Path(args.scene).expanduser().resolve()
    if not scene.is_file():
        raise SystemExit(f"scene not found: {scene}")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    x = args.x if args.x is not None else float(rng.uniform(0.30, 0.60))
    y = args.y if args.y is not None else float(rng.uniform(-0.15, 0.15))
    yaw_deg = (args.yaw_deg if args.yaw_deg is not None
               else float(rng.uniform(-20.0, 20.0)))

    override_path = out_dir / "table_random_pose.usda"
    layer = Sdf.Layer.CreateNew(str(override_path))
    stage = Usd.Stage.Open(layer)
    prim = stage.OverridePrim("/World/Table2")
    half = math.radians(yaw_deg) * 0.5
    prim.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
        Gf.Vec3d(x, y, 0.0))
    prim.CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatf).Set(
        Gf.Quatf(math.cos(half), 0.0, 0.0, math.sin(half)))
    prim.CreateAttribute("xformOpOrder", Sdf.ValueTypeNames.TokenArray).Set(
        ["xformOp:translate", "xformOp:orient"])
    layer.Save()

    wrapper = out_dir / "vision_grasp_scene_random.usda"
    relative_scene = os.path.relpath(scene, out_dir)
    wrapper.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "World"\n'
        f"    subLayers = [@./table_random_pose.usda@, @{relative_scene}@]\n"
        ")\n"
    )

    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    transform = [
        [c, -s, 0.0, x],
        [s, c, 0.0, y],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    gt = {
        "seed": args.seed,
        "table_frame": "/World/Table2",
        "translate_m": [x, y, 0.0],
        "yaw_deg": yaw_deg,
        "T_world_table": transform,
        "tag_plane_offset_m": 0.8005,
        "scene": str(wrapper),
        "note": "Tags are children of /World/Table2; add T_table_board from apriltag_layout.json.",
    }
    gt_path = out_dir / "table_pose_gt.json"
    gt_path.write_text(json.dumps(gt, indent=2) + "\n")

    print(f"table pose: x={x:.4f} y={y:.4f} yaw={yaw_deg:.2f} deg")
    print(f"wrote {override_path}")
    print(f"wrote {wrapper}")
    print(f"wrote {gt_path}")


if __name__ == "__main__":
    main()
