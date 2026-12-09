#!/usr/bin/env python3
"""Validate the T800 Pro Odin2 stereo rig USD without launching Isaac Sim.

Run with:
    /home/aris/venvs/isaacsim/bin/python check_stereo_rig.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom

HERE = Path(__file__).resolve().parent
RIG_USDA = HERE / "t800pro_odin2_stereo.usda"
CONFIG = HERE / "stereo_config.json"
LEFT = "/World/RobotMount/Robot/LINK_HEAD_YAW/LINK_O2S_IMU/LINK_O2S_LEFT_RGB/Camera_Left"
RIGHT = "/World/RobotMount/Robot/LINK_HEAD_YAW/LINK_O2S_IMU/LINK_O2S_RIGHT_RGB/Camera_Right"


def main() -> None:
    stage = Usd.Stage.Open(str(RIG_USDA))
    if stage is None:
        raise RuntimeError(f"Failed to open {RIG_USDA}")

    print(f"stage: {RIG_USDA}")
    print(f"defaultPrim: {stage.GetDefaultPrim().GetPath()}")
    print(f"upAxis: {UsdGeom.GetStageUpAxis(stage)}")
    print(f"metersPerUnit: {UsdGeom.GetStageMetersPerUnit(stage)}")

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    poses = {}
    for name, path in (("left", LEFT), ("right", RIGHT)):
        prim = stage.GetPrimAtPath(path)
        if not prim or prim.GetTypeName() != "Camera":
            raise RuntimeError(f"Missing Camera prim: {path}")
        cam = UsdGeom.Camera(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        translation = matrix.ExtractTranslation()
        forward = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)).GetNormalized()
        up = matrix.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0)).GetNormalized()
        poses[name] = {
            "position_world": [round(float(v), 6) for v in translation],
            "forward_world": [round(float(v), 6) for v in forward],
            "up_world": [round(float(v), 6) for v in up],
            "focal_length_mm": round(float(cam.GetFocalLengthAttr().Get()), 6),
            "horizontal_aperture_mm": round(float(cam.GetHorizontalApertureAttr().Get()), 6),
            "vertical_aperture_mm": round(float(cam.GetVerticalApertureAttr().Get()), 6),
            "clipping_m": [float(v) for v in cam.GetClippingRangeAttr().Get()],
            "stereo_role": prim.GetAttribute("stereoRole").Get(),
            "resolution": list(prim.GetAttribute("odin2:resolution").Get()),
            "fps": float(prim.GetAttribute("odin2:fps").Get()),
            "lens_model": prim.GetAttribute("omni:lensdistortion:model").Get(),
        }

    baseline = (Gf.Vec3d(*poses["left"]["position_world"]) - Gf.Vec3d(*poses["right"]["position_world"])).GetLength()
    left_forward = Gf.Vec3d(*poses["left"]["forward_world"])
    right_forward = Gf.Vec3d(*poses["right"]["forward_world"])
    axis_dot = left_forward.GetDot(right_forward)
    forward_dot_x = left_forward.GetDot(Gf.Vec3d(1.0, 0.0, 0.0))

    print(json.dumps(poses, indent=2, ensure_ascii=False))
    print(f"baseline_m: {baseline:.6f} (expected ~0.051)")
    print(f"left/right optical-axis dot: {axis_dot:.6f} (expected ~1.0)")
    print(f"left camera forward dot world +X: {forward_dot_x:.6f} (robot faces +X)")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    print(f"calibration_status: {config['calibration_status']}")
    print(f"left intrinsics: {config['camera']['left']}")
    print(f"right intrinsics: {config['camera']['right']}")
    expected_baseline = float(config["camera"]["baseline_m"])
    print(f"expected baseline_m: {expected_baseline:.6f}")

    if abs(baseline - expected_baseline) > 2e-4:
        raise RuntimeError(f"Baseline mismatch: measured {baseline:.6f}, expected {expected_baseline:.6f}")
    if axis_dot < 0.999:
        raise RuntimeError(f"Left/right optical axes are not parallel: {axis_dot}")
    if forward_dot_x < 0.9:
        raise RuntimeError(f"Camera forward is not aligned with robot +X: {forward_dot_x}")

    # --- Odin2 lidar frame and depth probe ---
    lidar_cfg = config["lidar"]
    lidar_prim = stage.GetPrimAtPath(config["rig"]["lidar_path"])
    probe_prim = stage.GetPrimAtPath(lidar_cfg["probe"]["camera_path"])
    if not lidar_prim:
        raise RuntimeError(f"Missing lidar frame: {config['rig']['lidar_path']}")
    if not probe_prim or probe_prim.GetTypeName() != "Camera":
        raise RuntimeError(f"Missing lidar probe camera: {lidar_cfg['probe']['camera_path']}")

    probe_resolution = [int(v) for v in probe_prim.GetAttribute("odin2:resolution").Get()]
    probe_forward = (
        cache.GetLocalToWorldTransform(probe_prim)
        .TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
        .GetNormalized()
    )
    probe_dot = probe_forward.GetDot(Gf.Vec3d(*poses["left"]["forward_world"]))
    lidar_forward = (
        cache.GetLocalToWorldTransform(lidar_prim).TransformDir(Gf.Vec3d(1.0, 0.0, 0.0)).GetNormalized()
    )
    lidar_dot = lidar_forward.GetDot(Gf.Vec3d(*poses["left"]["forward_world"]))
    angle_deg = float(np.degrees(np.arccos(min(1.0, probe_dot))))

    t_head_cam_left = np.array(config["rig"]["T_head_cam_left"], dtype=float)
    t_cam_lidar = np.array(config["rig"]["T_cam_lidar"], dtype=float)
    t_head_lidar = np.array(config["rig"]["T_head_lidar"], dtype=float)
    chain_error = float(np.max(np.abs(t_head_cam_left @ t_cam_lidar - t_head_lidar)))

    print(f"lidar xyz (head): {t_head_lidar[:3, 3]}")
    print(f"lidar probe resolution: {probe_resolution}")
    print(f"probe fov_deg: {lidar_cfg['fov_deg']}, grid: {lidar_cfg['resolution']}")
    print(f"probe/left forward dot: {probe_dot:.6f} (angle {angle_deg:.3f} deg)")
    print(f"lidar +X/left forward dot: {lidar_dot:.6f}")
    print(f"T_head_cam_left @ T_cam_lidar vs T_head_lidar max diff: {chain_error:.3g}")

    if probe_resolution != [960, 720]:
        raise RuntimeError(f"Lidar probe resolution changed: {probe_resolution}")
    if probe_prim.GetAttribute("omni:lensdistortion:model").Get() != "opencvFisheye":
        raise RuntimeError("Lidar probe is not using opencvFisheye")
    if probe_dot < 0.999:
        raise RuntimeError(f"Probe view direction differs from the left camera: dot={probe_dot}")
    if lidar_dot < 0.999:
        raise RuntimeError(f"Lidar +X differs from the left camera: dot={lidar_dot}")
    if chain_error > 1e-6:
        raise RuntimeError(f"Lidar extrinsic chain mismatch: {chain_error}")

    print("PASS")


if __name__ == "__main__":
    main()
