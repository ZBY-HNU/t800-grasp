#!/usr/bin/env python3
"""Build the T800 Pro Odin2 stereo camera USD rig from the URDF extrinsics.

The URDF is the source of truth for the sensor mount transforms. The camera
intrinsics come from the Odin2 factory calibration (FishPoly, fitted to the
OpenCV fisheye model that Isaac Sim exposes).

Run with the Isaac Sim Python:
    /home/aris/venvs/isaacsim/bin/python build_stereo_rig.py
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

import calibration

HERE = Path(__file__).resolve().parent
REAL2SIM = HERE.parent
WORKSPACE = REAL2SIM  # standalone: t800_calib and t800pro_43dof live in the package

SCENE = REAL2SIM / "bucket_task_usd" / "bucket_task_scene_table.usda"
CALIB_DIR = WORKSPACE / "t800_calib" / "t800_bucket_vision_v2"
URDF_CANDIDATES = [
    WORKSPACE / "t800pro_43dof" / "urdf" / "serial_t800pro.urdf",
]
OUT_USDA = HERE / "t800pro_odin2_stereo.usda"
OUT_USD = HERE / "t800pro_odin2_stereo.usd"
OUT_CONFIG = HERE / "stereo_config.json"

# Real Odin2 stream on the T800: the driver publishes 640x544 MJPEG.
# The factory calibration carries both 640x544 and 1280x1088 entries.
RESOLUTION = (640, 544)
ALTERNATE_RESOLUTION = (1280, 1088)
FPS = 30.0
FOV_H_DEG = 121.0
FOV_V_DEG = 90.0
FOV_D_DEG = 151.0
BASELINE_M = 0.051
HORIZONTAL_APERTURE_MM = 20.955
CLIPPING = (0.05, 100.0)
FSTOP = 4.0
FOCUS_DISTANCE = 1.0

HEAD_LINK_PATH = "/World/RobotMount/Robot/LINK_HEAD_YAW"

# Real Odin2 dToF layout, measured from live cloud/raw on 2026-12-02:
# 256x192 @ 10 Hz, ~130.4 deg H x ~89.3 deg V (linear angular grid, fit rms
# < 0.5 deg), 0.2 m .. 30 m, lidar frame x forward / y left / z up.
LIDAR_RESOLUTION = (256, 192)
LIDAR_FOV_H_DEG = 130.4
LIDAR_FOV_V_DEG = 89.3
LIDAR_FPS = 10.0
LIDAR_RANGE_M = (0.2, 30.0)
LIDAR_FRAME_CONVENTION = "x forward, y left, z up"
# Depth probe: an equidistant fisheye camera at the lidar pose. 960x720 with
# f=400px covers 137.5 deg horizontal and 103 deg vertical, i.e. the measured
# dToF FOV plus margin.
LIDAR_PROBE_RESOLUTION = (960, 720)
LIDAR_PROBE_FOCAL_PX = 400.0


def find_urdf() -> Path:
    for path in URDF_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("T800 Pro URDF not found. Checked: " + ", ".join(str(p) for p in URDF_CANDIDATES))


def parse_joint_origin(root: ET.Element, joint_name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    joint = root.find(f".//joint[@name='{joint_name}']")
    if joint is None:
        raise ValueError(f"Joint '{joint_name}' not found in URDF")
    origin = joint.find("origin")
    if origin is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
    rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
    return xyz, rpy


def rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(roll), -math.sin(roll)], [0.0, math.sin(roll), math.cos(roll)]]
    )
    ry = np.array(
        [[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]]
    )
    rz = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    return rz @ ry @ rx


def rpy_to_quat_wxyz(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    xyzw = Rotation.from_matrix(rpy_to_matrix(rpy)).as_quat()
    return float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])


def fisheye_intrinsics(width: int, height: int, fov_diag_deg: float) -> dict[str, float]:
    """Equidistant fisheye nominal intrinsics from the diagonal FOV.

    The datasheet gives 121H x 90V x 151D for a wide-angle lens. A single
    rectilinear pinhole cannot satisfy those numbers, so the diagonal FOV is
    used as the least-squares-ish compromise. Replace with the real ROS YAML
    when available.
    """
    diagonal = math.hypot(width, height)
    focal_px = (diagonal / 2.0) / math.radians(fov_diag_deg / 2.0)
    return {
        "fx": focal_px,
        "fy": focal_px,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
    }


def set_attr(prim, name: str, type_name, value) -> None:
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, type_name, custom=True)
    attr.Set(value)


def add_xform(stage: Usd.Stage, path: str, xyz, rpy):
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    xform.AddOrientOp().Set(Gf.Quatf(*rpy_to_quat_wxyz(rpy)))
    return xform


def add_xform_transform(stage: Usd.Stage, path: str, transform: np.ndarray):
    xyz, quat = calibration.matrix_to_xyz_quat_wxyz(transform)
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    xform.AddOrientOp().Set(Gf.Quatf(*quat))
    return xform


def add_camera(
    stage: Usd.Stage,
    path: str,
    role: str,
    intrinsics: dict,
    width: int,
    height: int,
    baseline_m: float,
    cam_serial: str,
):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    # Calibrated RGB frames are ROS optical frames (x right, y down, z forward).
    # USD cameras look down -Z with +Y up, so rotate 180 deg about X.
    cam.AddOrientOp().Set(Gf.Quatf(0.0, 1.0, 0.0, 0.0))

    focal_mm = intrinsics["fx"] * HORIZONTAL_APERTURE_MM / width
    cam.GetFocalLengthAttr().Set(focal_mm)
    cam.GetHorizontalApertureAttr().Set(HORIZONTAL_APERTURE_MM)
    cam.GetVerticalApertureAttr().Set(HORIZONTAL_APERTURE_MM * height / width)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(*CLIPPING))
    cam.GetFStopAttr().Set(FSTOP)
    cam.GetFocusDistanceAttr().Set(FOCUS_DISTANCE)
    cam.GetProjectionAttr().Set("perspective")

    prim = cam.GetPrim()
    set_attr(prim, "stereoRole", Sdf.ValueTypeNames.Token, role)
    set_attr(prim, "odin2:model", Sdf.ValueTypeNames.String, "Odin2")
    set_attr(prim, "odin2:cam_serial", Sdf.ValueTypeNames.String, cam_serial)
    set_attr(prim, "odin2:resolution", Sdf.ValueTypeNames.Int2, Gf.Vec2i(width, height))
    set_attr(prim, "odin2:fps", Sdf.ValueTypeNames.Float, FPS)
    set_attr(prim, "odin2:baseline_m", Sdf.ValueTypeNames.Float, baseline_m)
    set_attr(prim, "odin2:projection", Sdf.ValueTypeNames.String, "opencvFisheye")
    set_attr(prim, "odin2:fov_h_deg", Sdf.ValueTypeNames.Float, FOV_H_DEG)
    set_attr(prim, "odin2:fov_v_deg", Sdf.ValueTypeNames.Float, FOV_V_DEG)
    set_attr(prim, "odin2:fov_d_deg", Sdf.ValueTypeNames.Float, FOV_D_DEG)
    set_attr(prim, "odin2:frame_convention", Sdf.ValueTypeNames.String, "ros_optical")
    set_attr(prim, "odin2:fishpoly_fit_rms_px", Sdf.ValueTypeNames.Float, float(intrinsics["fit_rms_px"]))
    set_attr(prim, "odin2:fishpoly_fit_max_px", Sdf.ValueTypeNames.Float, float(intrinsics["fit_max_px"]))
    set_attr(prim, "omni:lensdistortion:model", Sdf.ValueTypeNames.Token, "opencvFisheye")
    for key in ("cx", "cy", "fx", "fy", "k1", "k2", "k3", "k4"):
        set_attr(prim, f"omni:lensdistortion:opencvFisheye:{key}", Sdf.ValueTypeNames.Float, intrinsics[key])
    return cam


def add_lidar_depth_probe(stage: Usd.Stage, path: str, width: int, height: int, focal_px: float) -> None:
    """Wide equidistant fisheye camera at the lidar pose.

    It renders the depth that is resampled onto the real 240x180 dToF ray grid.
    The parent frame already carries the USD-camera axes for the lidar pose, so
    the camera itself only applies the usual 180 deg X optical-frame rotation.
    """
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddOrientOp().Set(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
    focal_mm = focal_px * HORIZONTAL_APERTURE_MM / width
    cam.GetFocalLengthAttr().Set(focal_mm)
    cam.GetHorizontalApertureAttr().Set(HORIZONTAL_APERTURE_MM)
    cam.GetVerticalApertureAttr().Set(HORIZONTAL_APERTURE_MM * height / width)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(*CLIPPING))
    cam.GetFStopAttr().Set(0.0)
    cam.GetFocusDistanceAttr().Set(1.0)
    cam.GetProjectionAttr().Set("perspective")

    prim = cam.GetPrim()
    set_attr(prim, "stereoRole", Sdf.ValueTypeNames.Token, "lidar_depth_probe")
    set_attr(prim, "odin2:model", Sdf.ValueTypeNames.String, "Odin2 dToF depth probe")
    set_attr(prim, "odin2:resolution", Sdf.ValueTypeNames.Int2, Gf.Vec2i(width, height))
    set_attr(prim, "odin2:fps", Sdf.ValueTypeNames.Float, LIDAR_FPS)
    set_attr(prim, "odin2:projection", Sdf.ValueTypeNames.String, "opencvFisheye")
    set_attr(prim, "odin2:frame_convention", Sdf.ValueTypeNames.String, "ros_optical")
    set_attr(prim, "omni:lensdistortion:model", Sdf.ValueTypeNames.Token, "opencvFisheye")
    values = {
        "cx": width / 2.0,
        "cy": height / 2.0,
        "fx": focal_px,
        "fy": focal_px,
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
    }
    for key, value in values.items():
        set_attr(prim, f"omni:lensdistortion:opencvFisheye:{key}", Sdf.ValueTypeNames.Float, value)


def main() -> None:
    urdf_path = find_urdf()
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    imu_xyz, imu_rpy = parse_joint_origin(root, "LINK_O2S_IMU_Joint")

    width, height = RESOLUTION
    alt_width, alt_height = ALTERNATE_RESOLUTION
    calib = calibration.load_calibration(CALIB_DIR, width, height)
    calib_alt = calibration.load_calibration(CALIB_DIR, alt_width, alt_height)
    intrinsics = calib["intrinsics"]
    alt_intrinsics = calib_alt["intrinsics"]

    t_head_imu = calibration.make_transform(imu_xyz, imu_rpy)
    t_head_imu_inv = calibration.invert_transform(t_head_imu)
    t_imu_cam_left = t_head_imu_inv @ calib["T_head_cam_left"]
    t_imu_cam_right = t_head_imu_inv @ calib["T_head_cam_right"]

    # Real dToF frame (x forward, y left, z up) in the head, from factory Tcl.
    t_head_lidar = calib["T_head_lidar"]
    t_imu_lidar = t_head_imu_inv @ t_head_lidar
    # Optical frame (x right, y down, z forward) of the lidar in lidar axes.
    r_lidar_optical = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    # The probe frame uses the optical convention; its camera child then applies
    # the usual 180 deg X rotation, exactly like the RGB cameras.
    t_lidar_optical = np.eye(4)
    t_lidar_optical[:3, :3] = r_lidar_optical

    stage = Usd.Stage.CreateNew(str(OUT_USDA))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(SCENE, HERE)]
    stage.GetRootLayer().defaultPrim = "World"
    stage.GetRootLayer().customLayerData = {
        "odin2:extrinsics_source": calib["validated_path"],
        "odin2:intrinsics_source": calib["factory_path"],
        "odin2:baseline_m": calib["baseline_m"],
        "odin2:resolution": Gf.Vec2i(width, height),
        "odin2:fishpoly_fit_rms_px_left": intrinsics["left"]["fit_rms_px"],
        "odin2:fishpoly_fit_rms_px_right": intrinsics["right"]["fit_rms_px"],
        "odin2:lidar_resolution": Gf.Vec2i(*LIDAR_RESOLUTION),
        "odin2:lidar_consistency_max": calib["lidar_consistency"],
    }

    imu_path = f"{HEAD_LINK_PATH}/LINK_O2S_IMU"
    left_path = f"{imu_path}/LINK_O2S_LEFT_RGB"
    right_path = f"{imu_path}/LINK_O2S_RIGHT_RGB"
    lidar_path = f"{imu_path}/LINK_O2S_LIDAR"
    probe_frame_path = f"{lidar_path}/DepthProbe"
    probe_cam_path = f"{probe_frame_path}/Camera_LidarDepth"

    add_xform_transform(stage, imu_path, t_head_imu)
    add_xform_transform(stage, left_path, t_imu_cam_left)
    add_xform_transform(stage, right_path, t_imu_cam_right)
    add_xform_transform(stage, lidar_path, t_imu_lidar)
    add_xform_transform(stage, probe_frame_path, t_lidar_optical)
    add_lidar_depth_probe(stage, probe_cam_path, *LIDAR_PROBE_RESOLUTION, LIDAR_PROBE_FOCAL_PX)
    add_camera(
        stage,
        f"{left_path}/Camera_Left",
        "left",
        intrinsics["left"],
        width,
        height,
        calib["baseline_m"],
        calib["cam_serial"],
    )
    add_camera(
        stage,
        f"{right_path}/Camera_Right",
        "right",
        intrinsics["right"],
        width,
        height,
        calib["baseline_m"],
        calib["cam_serial"],
    )

    stage.Save()
    # Export only the overlay root layer; stage.Export() would flatten the 76 MB robot
    # base into this file. The binary overlay must keep the scene as a sublayer.
    stage.GetRootLayer().Export(str(OUT_USD))

    left_xyz, left_quat = calibration.matrix_to_xyz_quat_wxyz(t_imu_cam_left)
    right_xyz, right_quat = calibration.matrix_to_xyz_quat_wxyz(t_imu_cam_right)

    config = {
        "source": {
            "urdf": str(urdf_path),
            "scene": str(SCENE),
            "rig_usda": str(OUT_USDA),
            "rig_usd": str(OUT_USD),
            "factory_camera": calib["factory_path"],
            "validated_extrinsics": calib["validated_path"],
        },
        "calibration_status": {
            "extrinsics": "validated_T_head_cam + factory_T_cl_cr",
            "intrinsics": "factory_fishpoly_fit_to_opencv_fisheye",
            "distortion": "opencv_fisheye_fit",
            "factory_camera": calib["factory_path"],
            "validated_extrinsics": calib["validated_path"],
        },
        "rig": {
            "head_link": HEAD_LINK_PATH,
            "head_yaw_to_o2s_imu": {"xyz": imu_xyz, "rpy": imu_rpy, "quat_wxyz": rpy_to_quat_wxyz(imu_rpy)},
            "o2s_imu_to_left_rgb": {
                "xyz": left_xyz,
                "quat_wxyz": left_quat,
                "matrix": t_imu_cam_left.tolist(),
            },
            "o2s_imu_to_right_rgb": {
                "xyz": right_xyz,
                "quat_wxyz": right_quat,
                "matrix": t_imu_cam_right.tolist(),
            },
            "T_head_cam_left": calib["T_head_cam_left"].tolist(),
            "T_head_cam_right": calib["T_head_cam_right"].tolist(),
            "T_cl_cr": calib["T_cl_cr"].tolist(),
            "T_cam_lidar": calib["T_cam_lidar"].tolist(),
            "T_cam1_lidar": calib["T_cam1_lidar"].tolist(),
            "T_head_lidar": calib["T_head_lidar"].tolist(),
            "lidar_path": lidar_path,
            "lidar_probe_path": probe_cam_path,
            "camera_paths": {
                "left": f"{left_path}/Camera_Left",
                "right": f"{right_path}/Camera_Right",
            },
        },
        "camera": {
            "model": "Odin2 FishPoly -> OpenCV fisheye fit",
            "resolution": [width, height],
            "device_stream": {"width": 640, "height": 544, "format": "mjpeg", "fps": 30.0},
            "fps": FPS,
            "baseline_m": calib["baseline_m"],
            "fov_deg": {"h": FOV_H_DEG, "v": FOV_V_DEG, "d": FOV_D_DEG},
            "projection": "opencvFisheye",
            "left": intrinsics["left"],
            "right": intrinsics["right"],
            "horizontal_aperture_mm": HORIZONTAL_APERTURE_MM,
            "vertical_aperture_mm": HORIZONTAL_APERTURE_MM * height / width,
            "clipping_m": list(CLIPPING),
            "frame_convention": "ros_optical (x right, y down, z forward)",
            "usd_camera_rotation_from_optical": "180 deg about X",
        },
        "alternate_resolution_1280x1088": {
            "resolution": [alt_width, alt_height],
            "left": alt_intrinsics["left"],
            "right": alt_intrinsics["right"],
        },
        "lidar": {
            "model": "Odin2 dToF -> depth-probe resampled cloud",
            "frame_id": "lidar",
            "frame_convention": LIDAR_FRAME_CONVENTION,
            "resolution": list(LIDAR_RESOLUTION),
            "fps": LIDAR_FPS,
            "fov_deg": {"h": LIDAR_FOV_H_DEG, "v": LIDAR_FOV_V_DEG},
            "range_m": list(LIDAR_RANGE_M),
            "T_cam_lidar": calib["T_cam_lidar"].tolist(),
            "T_cam1_lidar": calib["T_cam1_lidar"].tolist(),
            "T_head_lidar": calib["T_head_lidar"].tolist(),
            "consistency_max": calib["lidar_consistency"],
            "angular_grid": {
                "shape": [LIDAR_RESOLUTION[1], LIDAR_RESOLUTION[0]],
                "azimuth_deg": [-LIDAR_FOV_H_DEG / 2.0, LIDAR_FOV_H_DEG / 2.0],
                "elevation_deg": [LIDAR_FOV_V_DEG / 2.0, -LIDAR_FOV_V_DEG / 2.0],
                "order": "row-major, elevation descending (top row first), azimuth ascending",
            },
            "probe": {
                "frame_path": probe_frame_path,
                "camera_path": probe_cam_path,
                "resolution": list(LIDAR_PROBE_RESOLUTION),
                "intrinsics": {
                    "fx": LIDAR_PROBE_FOCAL_PX,
                    "fy": LIDAR_PROBE_FOCAL_PX,
                    "cx": LIDAR_PROBE_RESOLUTION[0] / 2.0,
                    "cy": LIDAR_PROBE_RESOLUTION[1] / 2.0,
                    "k1": 0.0,
                    "k2": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                },
                "T_lidar_optical": r_lidar_optical.tolist(),
            },
        },
        "notes": [
            "Extrinsics use the validated T_head_cam (camera0) and factory T_cl_cr (left->right).",
            "Intrinsics are the factory Odin2 FishPoly parameters, fitted to Isaac Sim's OpenCV fisheye model.",
            "FishPoly coefficients k2..k7 are not the same as OpenCV fisheye k1..k4; the fit residuals are recorded per camera.",
            "The RGB link frames are calibrated ROS optical frames; the USD Camera prim is rotated 180 deg about X.",
            "The primary resolution matches the real driver stream (640x544 MJPEG); the 1280x1088 factory entry is kept as an alternate.",
            "The real ROS camera_info publishes an equidistant D that is a driver approximation; perception uses the factory FishPoly model fitted here.",
            "Factory Tcl_0/Tcl_1 are camera<-lidar transforms; both chains give the same T_head_lidar (consistency recorded above).",
            "The dToF cloud is produced by rendering depth from a probe camera at the lidar pose and resampling the measured 256x192 angular grid; it is not an RTX LiDAR model.",
            "Real cloud/raw is an unstructured PointCloud2 with float32 xyz in the lidar frame; the sim cloud is exported in the same frame and layout.",
        ],
        "capture": {
            "multi_gpu": False,
            "hide_head_occluder": True,
            "head_occluder_paths": [
                "/World/RobotMount/Robot/LINK_HEAD_YAW/visuals",
                "/World/RobotMount/Robot/LINK_HEAD_YAW/collisions",
                "/World/RobotMount/Robot/LINK_HEAD_PITCH/visuals",
                "/World/RobotMount/Robot/LINK_HEAD_PITCH/collisions",
            ],
            "antialiasing": "TAA",
            "dlss_mode": "Quality",
            "disable_dof": True,
            "note": "The head shell encloses the Odin2 lens positions; hide it for ego-view RGB/depth captures. Capture also sets fStop=0 to avoid close-range defocus blur.",
        },
    }
    OUT_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {OUT_USDA}")
    print(f"Wrote {OUT_USD}")
    print(f"Wrote {OUT_CONFIG}")
    print(f"URDF: {urdf_path}")
    print(f"Calibration: {calib['validated_path']}")
    print(f"Factory camera: {calib['factory_path']}")
    print(f"Baseline: {calib['baseline_m']:.6f} m")
    print(f"Lidar xyz (head): {calib['T_head_lidar'][:3, 3]}")
    print(f"Lidar consistency (left/right chains, max abs): {calib['lidar_consistency']:.6g}")
    print(f"Left camera xyz (head): {calib['T_head_cam_left'][:3, 3]}")
    print(f"Right camera xyz (head): {calib['T_head_cam_right'][:3, 3]}")
    for name in ("left", "right"):
        intr = intrinsics[name]
        print(
            f"{name}: fx={intr['fx']:.3f} fy={intr['fy']:.3f} cx={intr['cx']:.3f} cy={intr['cy']:.3f} "
            f"fit_rms={intr['fit_rms_px']:.3f}px fit_max={intr['fit_max_px']:.3f}px"
        )


if __name__ == "__main__":
    main()
