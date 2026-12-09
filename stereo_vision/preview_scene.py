#!/usr/bin/env python3
"""Render a preview of the table + bucket task scene in Isaac Sim.

Run with:
    /home/aris/venvs/isaacsim/bin/python preview_scene.py --headless
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

HERE = Path(__file__).resolve().parent
DEFAULT_SCENE = HERE.parent / "bucket_task_usd" / "bucket_task_scene_table.usda"
DEFAULT_OUT = HERE.parent / "previews" / "table_bucket.png"


def parse_vec3(text: str):
    values = [float(v) for v in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--eye", type=parse_vec3, default=[2.8, -2.8, 2.0])
    parser.add_argument("--target", type=parse_vec3, default=[0.8, 0.0, 0.9])
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--focal-length", type=float, default=18.0)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "multi_gpu": False})

    try:
        import cv2
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom
        from scipy.spatial.transform import Rotation

        settings = __import__("carb").settings.get_settings()
        settings.set("/rtx/post/aa/op", 1)
        settings.set("/rtx/post/dlss/execMode", 2)

        # Resolve to an absolute path: Kit resolves nested relative sublayers/references
        # against the root layer only when the root layer path is absolute.
        scene_path = str(Path(args.scene).expanduser().resolve())
        if not omni.usd.get_context().open_stage(scene_path):
            raise RuntimeError(f"Failed to open stage: {scene_path}")
        omni.timeline.get_timeline_interface().stop()
        app.update()

        eye = np.array(args.eye, dtype=float)
        target = np.array(args.target, dtype=float)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        up_hint = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up_hint)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        # USD camera: +X right, +Y up, -Z forward.
        rotation = np.column_stack([right, up, -forward])
        xyzw = Rotation.from_matrix(rotation).as_quat()
        quat_wxyz = (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))

        stage = omni.usd.get_context().get_stage()
        cam_prim = UsdGeom.Camera.Define(stage, "/World/PreviewCam")
        cam_prim.AddTranslateOp().Set(Gf.Vec3d(*eye))
        cam_prim.AddOrientOp().Set(Gf.Quatf(*quat_wxyz))
        cam_prim.GetFocalLengthAttr().Set(args.focal_length)
        cam_prim.GetHorizontalApertureAttr().Set(20.955)
        cam_prim.GetVerticalApertureAttr().Set(20.955 * args.height / args.width)
        cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
        app.update()

        camera = Camera(
            prim_path="/World/PreviewCam",
            name="preview",
            resolution=(args.width, args.height),
            frequency=30,
        )
        camera.initialize(attach_rgb_annotator=True)
        camera.add_distance_to_image_plane_to_frame()
        rep.orchestrator.step(rt_subframes=8, pause_timeline=True, delta_time=0.0)

        rgb = camera.get_rgb(device="cpu")
        depth = camera.get_depth(device="cpu")
        for _ in range(20):
            if rgb is not None and depth is not None:
                break
            rep.orchestrator.step(rt_subframes=8, pause_timeline=True, delta_time=0.0)
            rgb = camera.get_rgb(device="cpu")
            depth = camera.get_depth(device="cpu")
        if rgb is None:
            raise RuntimeError("No RGB frame produced")

        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            if rgb.size and float(np.nanmax(rgb)) <= 1.0:
                rgb = rgb * 255.0
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"Wrote preview: {out_path}")
        print(f"RGB stats: min={rgb.min()} max={rgb.max()} mean={rgb.mean():.1f}")
        if depth is not None:
            depth = np.asarray(depth)
            finite = depth[np.isfinite(depth)]
            if finite.size:
                print(f"Depth finite: {finite.size}, min={finite.min():.3f}, max={finite.max():.3f}")
    finally:
        app.close()


if __name__ == "__main__":
    main()
