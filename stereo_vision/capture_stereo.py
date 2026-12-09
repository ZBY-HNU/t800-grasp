#!/usr/bin/env python3
"""Capture synchronized left/right RGB + ground truth, and run the dense stereo pipeline.

Run with the Isaac Sim Python:
    /home/aris/venvs/isaacsim/bin/python capture_stereo.py --headless

The script opens t800pro_odin2_stereo.usda, initializes the two Camera prims,
applies the factory OpenCV fisheye fit, rectifies the pair with the same
fisheye stereoRectify + SGBM pipeline used on the real robot, and writes:
    captures/left_rgb.png / right_rgb.png          # raw fisheye views
    captures/left_depth.npy / right_depth.npy      # rendered GT z-depth
    captures/left_depth_vis.png / right_depth_vis.png
    captures/left_rect.png / right_rect.png        # rectified pinhole pair
    captures/disparity.npy                         # SGBM float32, NaN = invalid
    captures/stereo_depth.npy                      # z-depth in rectified left frame
    captures/left_rect_gt_depth.npy                # GT warped into the rectified view
    captures/stereo_depth_vis.png / stereo_depth_overlay.png
    captures/stereo_cloud.npy                      # (N,3) in rectified left optical frame
    captures/stereo_meta.json
Optional Odin2-like dToF cloud (--lidar-cloud, off by default):
    captures/odin2_cloud_raw.npy
    captures/odin2_cloud_raw_organized.npy         # (192,256,3), NaN = invalid
    captures/left_cloud_overlay.png / right_cloud_overlay.png

Run the identical dense stereo pipeline on real camera frames (no Isaac Sim):
    python capture_stereo.py --images real2sim/ref_real_20261202/cam0.jpg \
        real2sim/ref_real_20261202/cam1.jpg --out real2sim/ref_real_20261202/stereo
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "stereo_config.json"


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "numpy"):
        return value.numpy()
    return value


def rgb_to_uint8(rgb):
    import numpy as np

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        if rgb.size and float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def depth_to_vis(depth, max_depth=5.0):
    import cv2
    import numpy as np

    depth = np.asarray(depth, dtype=np.float32)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = np.clip(depth / max_depth, 0.0, 1.0)
    gray = (normalized * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def project_fisheye(xn, yn, intrinsics):
    """OpenCV fisheye projection of normalized optical coordinates (x/z, y/z)."""
    import numpy as np

    r = np.hypot(xn, yn)
    theta = np.arctan(r)
    theta_d = theta * (
        1.0
        + intrinsics["k1"] * theta**2
        + intrinsics["k2"] * theta**4
        + intrinsics["k3"] * theta**6
        + intrinsics["k4"] * theta**8
    )
    scale = np.where(r > 1e-9, theta_d / np.maximum(r, 1e-12), 1.0)
    u = intrinsics["fx"] * xn * scale + intrinsics["cx"]
    v = intrinsics["fy"] * yn * scale + intrinsics["cy"]
    return u, v


def intrinsics_at_resolution(config, name, width, height):
    """Scale the 640x544 factory fisheye fit to the capture resolution."""
    import numpy as np

    base_w, base_h = config["camera"]["resolution"]
    sx, sy = width / base_w, height / base_h
    intr = config["camera"][name]
    k = np.array(
        [
            [intr["fx"] * sx, 0.0, intr["cx"] * sx],
            [0.0, intr["fy"] * sy, intr["cy"] * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    d = np.array([intr["k1"], intr["k2"], intr["k3"], intr["k4"]], dtype=float)
    return k, d


def build_rectification(config, width, height, focal_px=None, cx=None, cy=None):
    """Fisheye stereo rectification shared by the sim and the real robot.

    Uses the factory FishPoly fit (OpenCV fisheye) and T_cl_cr (cam0 <- cam1).
    The rectified pair is a pinhole pair with a common K, so disparity maps to
    z = f * B / d with B = |t|. Default focal equals the left fisheye focal, which
    keeps the central angular resolution and leaves no black border at 640x544.
    """
    import cv2
    import numpy as np

    k1, d1 = intrinsics_at_resolution(config, "left", width, height)
    k2, d2 = intrinsics_at_resolution(config, "right", width, height)

    t_cl_cr = np.asarray(config["rig"]["T_cl_cr"], dtype=float)
    rot, trans = t_cl_cr[:3, :3], t_cl_cr[:3, 3]
    # cv2.stereoRectify expects x2 = R x1 + t; T_cl_cr is x0 = R x1 + t.
    r_stereo = rot.T
    t_stereo = -rot.T @ trans

    r1, r2, _, _, _, _, _ = cv2.stereoRectify(
        k1,
        np.zeros(5),
        k2,
        np.zeros(5),
        (width, height),
        r_stereo,
        t_stereo,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    focal = float(focal_px) if focal_px else float(k1[0, 0])
    principal_x = float(cx) if cx is not None else float(k1[0, 2])
    principal_y = float(cy) if cy is not None else float(k1[1, 2])
    k_rect = np.array(
        [[focal, 0.0, principal_x], [0.0, focal, principal_y], [0.0, 0.0, 1.0]],
        dtype=float,
    )

    map_left = cv2.fisheye.initUndistortRectifyMap(
        k1, d1, r1, k_rect, (width, height), cv2.CV_32FC1
    )
    map_right = cv2.fisheye.initUndistortRectifyMap(
        k2, d2, r2, k_rect, (width, height), cv2.CV_32FC1
    )

    rect = {
        "width": width,
        "height": height,
        "model": "factory_fishpoly_opencv_fisheye -> pinhole rectified",
        "K": k_rect.tolist(),
        "focal_px": focal,
        "baseline_m": float(np.linalg.norm(trans)),
        "baseline_config_m": float(config["camera"]["baseline_m"]),
        "R1": r1.tolist(),
        "R2": r2.tolist(),
        "T_cl_cr": t_cl_cr.tolist(),
        "maps": {"left": map_left, "right": map_right},
    }
    return rect


def rectify_pair(left_bgr, right_bgr, rect):
    import cv2

    maps = rect["maps"]
    left = cv2.remap(left_bgr, maps["left"][0], maps["left"][1], cv2.INTER_LINEAR)
    right = cv2.remap(right_bgr, maps["right"][0], maps["right"][1], cv2.INTER_LINEAR)
    return left, right


def compute_disparity(left_bgr, right_bgr, num_disparities=96, block_size=5):
    """Semi-global matching with the settings used for both sim and real frames."""
    import cv2
    import numpy as np

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disparity = np.where(raw > 0.5, raw, np.nan).astype(np.float32)
    return disparity


def disparity_to_depth(disparity, rect, min_depth=0.15, max_depth=20.0):
    import numpy as np

    f = rect["focal_px"]
    baseline = rect["baseline_m"]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (f * baseline) / disparity
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    return np.where(valid, depth, np.nan).astype(np.float32)


def depth_to_cloud(depth, rect):
    """Unproject a rectified z-depth map into the rectified left optical frame."""
    import numpy as np

    f = rect["focal_px"]
    height, width = depth.shape
    cx, cy = rect["K"][0][2], rect["K"][1][2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    valid = np.isfinite(depth) & (depth > 0.0)
    z = depth[valid]
    points = np.stack(
        ((u[valid] - cx) * z / f, (v[valid] - cy) * z / f, z), axis=-1
    ).astype(np.float32)
    return points


def depth_error_stats(depth, reference, stride=1):
    """Absolute depth error of `depth` against `reference` on mutually valid pixels."""
    import numpy as np

    depth = np.asarray(depth, dtype=np.float64)[::stride, ::stride]
    reference = np.asarray(reference, dtype=np.float64)[::stride, ::stride]
    mask = np.isfinite(depth) & np.isfinite(reference) & (reference > 0.0)
    if not mask.any():
        return {"samples": 0}
    error = np.abs(depth[mask] - reference[mask])
    reference_valid = reference[mask]
    stats = {
        "samples": int(mask.sum()),
        "valid_ratio": float(mask.mean()),
        "median_abs_error_m": float(np.median(error)),
        "p90_abs_error_m": float(np.percentile(error, 90)),
        "p95_abs_error_m": float(np.percentile(error, 95)),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_relative_error": float(np.median(error / reference_valid)),
    }
    if stats["samples"] > 10:
        near = reference_valid < 1.0
        if near.any():
            stats["median_abs_error_under_1m_m"] = float(np.median(error[near]))
    return stats


def depth_raw_stats(depth, stride=1):
    import numpy as np

    depth = np.asarray(depth, dtype=np.float64)[::stride, ::stride]
    valid = np.isfinite(depth)
    if not valid.any():
        return {"valid_ratio": 0.0}
    values = depth[valid]
    return {
        "valid_ratio": float(valid.mean()),
        "p5_m": float(np.percentile(values, 5)),
        "median_m": float(np.median(values)),
        "p95_m": float(np.percentile(values, 95)),
    }


def depth_overlay(bgr, depth, max_depth=3.0, alpha=0.55):
    """Blend a turbo-coloured depth map over the rectified RGB."""
    import numpy as np

    color = depth_to_vis(depth, max_depth)
    valid = np.isfinite(depth)[..., None]
    blend = bgr.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha
    return np.where(valid, blend, bgr).astype(np.uint8)


def run_dense_stereo(left_bgr, right_bgr, rect, out_dir, gt_depth=None, prefix=""):
    """Rectify, run SGBM, convert to depth/cloud, save artefacts and return stats."""
    import cv2
    import numpy as np

    left_rect, right_rect = rectify_pair(left_bgr, right_bgr, rect)
    disparity = compute_disparity(left_rect, right_rect)
    depth = disparity_to_depth(disparity, rect)
    points = depth_to_cloud(depth, rect)

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{prefix}left_rect.png"), left_rect)
    cv2.imwrite(str(out_dir / f"{prefix}right_rect.png"), right_rect)
    np.save(out_dir / f"{prefix}disparity.npy", disparity)
    np.save(out_dir / f"{prefix}stereo_depth.npy", depth)
    np.save(out_dir / f"{prefix}stereo_cloud.npy", points)
    cv2.imwrite(str(out_dir / f"{prefix}stereo_depth_vis.png"), depth_to_vis(depth))
    cv2.imwrite(
        str(out_dir / f"{prefix}stereo_depth_overlay.png"),
        depth_overlay(left_rect, depth),
    )

    stats = {
        "rectification": {k: v for k, v in rect.items() if k != "maps"},
        "depth": depth_raw_stats(depth),
        "cloud_points": int(len(points)),
        "files": {
            "left_rect_png": str(out_dir / f"{prefix}left_rect.png"),
            "right_rect_png": str(out_dir / f"{prefix}right_rect.png"),
            "disparity_npy": str(out_dir / f"{prefix}disparity.npy"),
            "depth_npy": str(out_dir / f"{prefix}stereo_depth.npy"),
            "cloud_npy": str(out_dir / f"{prefix}stereo_cloud.npy"),
        },
    }

    if gt_depth is not None:
        gt = np.asarray(gt_depth, dtype=np.float32)
        gt_rect = cv2.remap(gt, rect["maps"]["left"][0], rect["maps"]["left"][1], cv2.INTER_NEAREST)
        np.save(out_dir / f"{prefix}left_rect_gt_depth.npy", gt_rect)
        stats["gt"] = depth_raw_stats(gt_rect)
        stats["error_vs_gt"] = depth_error_stats(depth, gt_rect, stride=2)
        stats["error_vs_gt"]["valid_ratio"] = float(
            (np.isfinite(depth) & np.isfinite(gt_rect) & (gt_rect > 0)).mean()
        )
    return stats


def run_image_mode(args, config):
    """Run the dense stereo pipeline on existing fisheye frames (real robot)."""
    import cv2

    out_dir = Path(args.out)
    width = args.width or config["camera"]["resolution"][0]
    height = args.height or config["camera"]["resolution"][1]
    rect = build_rectification(config, width, height, args.rect_focal)
    left = cv2.imread(str(args.images[0]), cv2.IMREAD_COLOR)
    right = cv2.imread(str(args.images[1]), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise RuntimeError(f"Failed to read images: {args.images}")
    if left.shape[:2] != (height, width) or right.shape[:2] != (height, width):
        raise RuntimeError(
            f"Image size {left.shape[:2]} / {right.shape[:2]} != configured {(height, width)}"
        )

    stats = run_dense_stereo(left, right, rect, out_dir)
    stats["inputs"] = [str(Path(p).resolve()) for p in args.images]
    if args.ref_cloud:
        stats["reference_cloud"] = compare_depth_with_cloud(
            out_dir / "stereo_depth.npy", Path(args.ref_cloud), config, rect
        )
    import json

    (out_dir / "stereo_meta.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "rectification"}, indent=2)[:2000])


def compare_depth_with_cloud(depth_path, cloud_path, config, rect):
    """Compare dense stereo depth against a dToF cloud (far-field cross-check)."""
    import numpy as np

    depth = np.load(depth_path)
    points = np.load(cloud_path)
    t_cam_lidar = np.asarray(config["lidar"]["T_cam_lidar"], dtype=float)
    points_cam = points @ t_cam_lidar[:3, :3].T + t_cam_lidar[:3, 3]
    # Project into the rectified left frame: p_rect = R1 @ p_cam0.
    r1 = np.asarray(rect["R1"], dtype=float)
    points_rect = points_cam @ r1.T
    z = points_rect[:, 2]
    f = rect["focal_px"]
    cx, cy = rect["K"][0][2], rect["K"][1][2]
    valid = z > 0.1
    u = np.rint(f * points_rect[:, 0] / np.where(valid, z, 1.0) + cx).astype(np.int64)
    v = np.rint(f * points_rect[:, 1] / np.where(valid, z, 1.0) + cy).astype(np.int64)
    height, width = depth.shape
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    stereo = np.full(len(points), np.nan)
    stereo[valid] = depth[v[valid], u[valid]].astype(np.float64)
    sample = np.isfinite(stereo)
    if not sample.any():
        return {"cloud_points": int(len(points)), "pixels_with_stereo": 0}
    error = np.abs(stereo[sample] - z[sample])
    return {
        "cloud_points": int(len(points)),
        "pixels_with_stereo": int(sample.sum()),
        "median_abs_error_m": float(np.median(error)),
        "p90_abs_error_m": float(np.percentile(error, 90)),
    }


def build_lidar_cloud(probe_depth, lidar_cfg, noise_m=0.0):
    """Resample the lidar-pose depth probe onto the configured dToF grid.

    Returns (organized, points, ranges):
      organized (H, W, 3) float32 in the lidar frame, NaN where invalid
      points    (N, 3) float32 valid xyz in the lidar frame
      ranges    (N,) float32 Euclidean range
    """
    import numpy as np

    width, height = lidar_cfg["resolution"]
    az_limits = lidar_cfg["angular_grid"]["azimuth_deg"]
    el_limits = lidar_cfg["angular_grid"]["elevation_deg"]
    azimuth = np.deg2rad(np.linspace(az_limits[0], az_limits[1], width))
    elevation = np.deg2rad(np.linspace(el_limits[0], el_limits[1], height))
    az_grid, el_grid = np.meshgrid(azimuth, elevation)
    directions = np.stack(
        (
            np.cos(el_grid) * np.cos(az_grid),
            np.cos(el_grid) * np.sin(az_grid),
            np.sin(el_grid),
        ),
        axis=-1,
    )

    # T_lidar_optical columns are the optical axes in lidar coordinates.
    r_lidar_optical = np.asarray(lidar_cfg["probe"]["T_lidar_optical"], dtype=float)[:3, :3]
    directions_optical = directions @ r_lidar_optical

    z_optical = directions_optical[..., 2]
    in_front = z_optical > 1e-6
    xn = directions_optical[..., 0] / np.where(in_front, z_optical, 1.0)
    yn = directions_optical[..., 1] / np.where(in_front, z_optical, 1.0)
    u, v = project_fisheye(xn, yn, lidar_cfg["probe"]["intrinsics"])

    probe_height, probe_width = np.asarray(probe_depth).shape[:2]
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    inside = in_front & (ui >= 0) & (ui < probe_width) & (vi >= 0) & (vi < probe_height)

    depth_z = np.full((height, width), np.nan, dtype=np.float64)
    depth_z[inside] = np.asarray(probe_depth, dtype=np.float64)[vi[inside], ui[inside]]

    # probe depth is along the optical z axis; convert to range along the ray.
    t = depth_z / np.where(in_front, z_optical, 1.0)
    valid = inside & np.isfinite(t) & (t >= lidar_cfg["range_m"][0]) & (t <= lidar_cfg["range_m"][1])

    if noise_m > 0.0:
        t = t + np.where(valid, np.random.normal(0.0, noise_m, t.shape), 0.0)
        valid &= t >= lidar_cfg["range_m"][0]

    points_optical = directions_optical * t[..., None]
    with np.errstate(invalid="ignore"):
        points_lidar = points_optical @ r_lidar_optical.T

    organized = np.full((height, width, 3), np.nan, dtype=np.float32)
    organized[valid] = points_lidar[valid].astype(np.float32)
    ranges = t[valid].astype(np.float32)
    return organized, organized[valid], ranges


def cloud_overlay(points, ranges, rgb, depth, config, camera_name="left"):
    """Project the lidar cloud into one RGB view and measure depth agreement."""
    import cv2
    import numpy as np

    t_cam_lidar = np.asarray(
        config["lidar"]["T_cam_lidar" if camera_name == "left" else "T_cam1_lidar"], dtype=float
    )
    points_cam = points @ t_cam_lidar[:3, :3].T + t_cam_lidar[:3, 3]
    z = points_cam[:, 2]
    valid = z > 1e-6
    xn = points_cam[:, 0] / np.where(valid, z, 1.0)
    yn = points_cam[:, 1] / np.where(valid, z, 1.0)
    u, v = project_fisheye(xn, yn, config["camera"][camera_name])

    height, width = rgb.shape[:2]
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    valid &= (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)

    residual = np.full(len(points), np.nan, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    finite = np.isfinite(depth) & (depth > 0.0)
    finite_at_point = np.zeros(len(points), dtype=bool)
    finite_at_point[valid] = finite[vi[valid], ui[valid]]
    sample = valid & finite_at_point
    residual[sample] = np.abs(z[sample] - depth[vi[sample], ui[sample]])

    overlay = rgb.copy()
    color = cv2.applyColorMap(
        np.clip(ranges / 5.0 * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1),
        cv2.COLORMAP_TURBO,
    ).reshape(-1, 3)[:, ::-1]
    # base image is RGB; applyColorMap returns BGR, so flip the color channels.
    # overlay is BGR, color is BGR from applyColorMap; scatter then dilate.
    overlay[vi[valid], ui[valid]] = color[valid]
    overlay = cv2.dilate(overlay, np.ones((3, 3), np.uint8))

    stats = {
        "projected_points": int(valid.sum()),
        "depth_samples": int(sample.sum()),
    }
    if sample.any():
        values = residual[sample]
        stats.update(
            {
                "median_abs_depth_residual_m": float(np.median(values)),
                "p90_abs_depth_residual_m": float(np.percentile(values, 90)),
                "p99_abs_depth_residual_m": float(np.percentile(values, 99)),
            }
        )
    return overlay, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default=None, help="USD overlay path; defaults to stereo_config.json")
    parser.add_argument("--out", default=str(HERE / "captures"))
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim GUI instead of headless")
    parser.add_argument("--headless", action="store_true", help="Run headless (default)")
    parser.add_argument("--pinhole", action="store_true", help="Use the pinhole projection; skip the nominal fisheye model")
    parser.add_argument("--no-aa", action="store_true", help="Disable antialiasing/DLSS for a crisp reference capture")
    parser.add_argument(
        "--keep-head-visible",
        action="store_true",
        help="Do not hide the head shell; by default it is hidden because the ego cameras sit inside the head mesh",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument(
        "--lidar-cloud",
        action="store_true",
        help="Also export the Odin2-like dToF cloud (off by default; dense stereo is the grasp input)",
    )
    parser.add_argument("--lidar-noise-m", type=float, default=0.0, help="Optional Gaussian range noise (1 sigma, m)")
    parser.add_argument(
        "--images",
        nargs=2,
        default=None,
        metavar=("LEFT", "RIGHT"),
        help="Run dense stereo on existing fisheye images instead of Isaac Sim",
    )
    parser.add_argument("--ref-cloud", default=None, help="Optional dToF cloud .npy to cross-check stereo depth")
    parser.add_argument("--rect-focal", type=float, default=None, help="Rectified focal in px (default: left fisheye fx)")
    parser.add_argument("--no-stereo", action="store_true", help="Skip the dense stereo stage (sim only)")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if args.images:
        run_image_mode(args, config)
        return
    # Absolute path so Kit anchors nested relative sublayers/references to the scene layer.
    # Standalone package: relative config paths are resolved from the package root.
    scene_source = Path(args.scene or config["source"]["rig_usda"]).expanduser()
    if not scene_source.is_absolute():
        scene_source = HERE.parent / scene_source
    scene_path = str(scene_source.resolve())
    width = args.width or config["camera"]["resolution"][0]
    height = args.height or config["camera"]["resolution"][1]
    fps = int(config["camera"]["fps"])
    lidar_cfg = config.get("lidar") if args.lidar_cloud else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "multi_gpu": False})

    try:
        import carb
        import cv2
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.sensors.camera import Camera
        from pxr import UsdGeom

        # Multi-GPU with mismatched cards produced blank render products in this environment.
        # Use the native-resolution TAA path instead of DLSS upscaling for sharper stereo pairs.
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/aa/op", 0 if args.no_aa else 1)
        settings.set("/rtx/post/dlss/execMode", 2)

        if not omni.usd.get_context().open_stage(scene_path):
            raise RuntimeError(f"Failed to open stage: {scene_path}")
        # Keep the robot at its rest pose; this is a sensor capture, not a physics rollout.
        omni.timeline.get_timeline_interface().stop()
        app.update()

        # The T800 head mesh encloses the Odin2 lens positions. The real robot has a
        # window there; in USD the shell is opaque, so hide it for ego-view captures.
        if not args.keep_head_visible:
            stage = omni.usd.get_context().get_stage()
            for prim_path in (
                "/World/RobotMount/Robot/LINK_HEAD_YAW/visuals",
                "/World/RobotMount/Robot/LINK_HEAD_YAW/collisions",
                "/World/RobotMount/Robot/LINK_HEAD_PITCH/visuals",
                "/World/RobotMount/Robot/LINK_HEAD_PITCH/collisions",
            ):
                prim = stage.GetPrimAtPath(prim_path)
                if prim:
                    UsdGeom.Imageable(prim).MakeInvisible()
                    print(f"[info] hidden head occluder: {prim_path}")

        cameras = {}
        stage = omni.usd.get_context().get_stage()
        for name in ("left", "right"):
            prim_path = config["rig"]["camera_paths"][name]
            if not stage.GetPrimAtPath(prim_path):
                raise RuntimeError(
                    f"Camera prim not found: {prim_path}. "
                    "Open a scene that includes t800pro_odin2_stereo.usda, not the raw task scene."
                )
            camera = Camera(
                prim_path=prim_path,
                name=f"odin2_{name}",
                resolution=(width, height),
                frequency=fps,
            )
            intr = config["camera"][name]
            base_w, base_h = config["camera"]["resolution"]
            sx, sy = width / base_w, height / base_h
            camera.initialize(attach_rgb_annotator=True)
            camera.add_distance_to_image_plane_to_frame()
            camera.set_clipping_range(*config["camera"]["clipping_m"])
            camera.set_focal_length(
                intr["fx"] * config["camera"]["horizontal_aperture_mm"] / base_w
            )
            camera.set_horizontal_aperture(config["camera"]["horizontal_aperture_mm"])
            # The USD rig carries fStop=4/focusDistance=1m; at this close range that
            # produced a heavy defocus blur in headless RGB. Disable DOF for capture.
            camera.prim.GetAttribute("fStop").Set(0.0)
            camera.prim.GetAttribute("focusDistance").Set(1.0)

            if config["camera"]["projection"] == "opencvFisheye" and not args.pinhole:
                try:
                    camera.set_lens_distortion_model("OmniLensDistortionOpenCvFisheyeAPI")
                    camera.set_opencv_fisheye_properties(
                        cx=intr["cx"] * sx,
                        cy=intr["cy"] * sy,
                        fx=intr["fx"] * sx,
                        fy=intr["fy"] * sy,
                        fisheye=[intr["k1"], intr["k2"], intr["k3"], intr["k4"]],
                    )
                except Exception as exc:  # noqa: BLE001 - fall back to pinhole if the schema is unavailable
                    print(f"[WARN] fisheye setup failed for {name}: {exc}; using pinhole")
            else:
                # The USD rig authors an opencvFisheye model; remove it explicitly for pinhole captures.
                camera.set_lens_distortion_model("pinhole")

            cameras[name] = camera

        probe_camera = None
        if lidar_cfg is not None:
            probe_cfg = lidar_cfg["probe"]
            probe_path = probe_cfg["camera_path"]
            if not stage.GetPrimAtPath(probe_path):
                raise RuntimeError(
                    f"Lidar probe camera not found: {probe_path}. Rebuild the rig with build_stereo_rig.py."
                )
            probe_w, probe_h = probe_cfg["resolution"]
            probe_camera = Camera(
                prim_path=probe_path,
                name="odin2_lidar_probe",
                resolution=(probe_w, probe_h),
                frequency=int(lidar_cfg["fps"]),
            )
            probe_camera.initialize(attach_rgb_annotator=False)
            probe_camera.add_distance_to_image_plane_to_frame()
            probe_camera.set_clipping_range(*config["camera"]["clipping_m"])
            pintr = probe_cfg["intrinsics"]
            probe_camera.set_focal_length(
                pintr["fx"] * config["camera"]["horizontal_aperture_mm"] / probe_w
            )
            probe_camera.set_horizontal_aperture(config["camera"]["horizontal_aperture_mm"])
            probe_camera.prim.GetAttribute("fStop").Set(0.0)
            probe_camera.set_lens_distortion_model("OmniLensDistortionOpenCvFisheyeAPI")
            probe_camera.set_opencv_fisheye_properties(
                cx=pintr["cx"],
                cy=pintr["cy"],
                fx=pintr["fx"],
                fy=pintr["fy"],
                fisheye=[pintr["k1"], pintr["k2"], pintr["k3"], pintr["k4"]],
            )

        for _ in range(max(1, args.warmup)):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=True, delta_time=0.0)

        frames = {}
        probe_depth = None
        for _ in range(max(1, args.max_frames)):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=True, delta_time=0.0)
            ready = True
            for name, camera in cameras.items():
                rgb = to_numpy(camera.get_rgb(device="cpu"))
                depth = to_numpy(camera.get_depth(device="cpu"))
                if rgb is None or depth is None:
                    ready = False
                    continue
                frames[name] = (rgb, depth)
            if probe_camera is not None:
                probe_depth = to_numpy(probe_camera.get_depth(device="cpu"))
                if probe_depth is None:
                    ready = False
            if ready and len(frames) == 2:
                break

        if len(frames) != 2:
            raise RuntimeError("Camera frames were not ready; try increasing --max-frames")
        if lidar_cfg is not None and probe_depth is None:
            raise RuntimeError("Lidar probe depth was not ready; try increasing --max-frames")

        meta = {
            "scene": scene_path,
            "resolution": [width, height],
            "fps": fps,
            "baseline_m": config["camera"]["baseline_m"],
            "projection": config["camera"]["projection"],
            "calibration_status": config["calibration_status"],
            "intrinsics": {
                name: {
                    "fx": config["camera"][name]["fx"] * width / config["camera"]["resolution"][0],
                    "fy": config["camera"][name]["fy"] * height / config["camera"]["resolution"][1],
                    "cx": config["camera"][name]["cx"] * width / config["camera"]["resolution"][0],
                    "cy": config["camera"][name]["cy"] * height / config["camera"]["resolution"][1],
                    "k1": config["camera"][name]["k1"],
                    "k2": config["camera"][name]["k2"],
                    "k3": config["camera"][name]["k3"],
                    "k4": config["camera"][name]["k4"],
                }
                for name in ("left", "right")
            },
            "frames": {},
        }

        for name, camera in cameras.items():
            rgb, depth = frames[name]
            rgb = rgb_to_uint8(rgb)
            depth = np.asarray(depth, dtype=np.float32)

            cv2.imwrite(str(out_dir / f"{name}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(out_dir / f"{name}_depth.npy", depth)
            cv2.imwrite(str(out_dir / f"{name}_depth_vis.png"), depth_to_vis(depth))

            position, orientation = camera.get_world_pose(camera_axes="world")
            meta["frames"][name] = {
                "rgb_png": str(out_dir / f"{name}_rgb.png"),
                "depth_npy": str(out_dir / f"{name}_depth.npy"),
                "shape": list(rgb.shape),
                "position_world": [float(v) for v in np.asarray(position)],
                "orientation_world_wxyz": [float(v) for v in np.asarray(orientation)],
            }

        if not args.no_stereo:
            left_bgr = cv2.cvtColor(rgb_to_uint8(frames["left"][0]), cv2.COLOR_RGB2BGR)
            right_bgr = cv2.cvtColor(rgb_to_uint8(frames["right"][0]), cv2.COLOR_RGB2BGR)
            rect = build_rectification(config, width, height, args.rect_focal)
            meta["stereo"] = run_dense_stereo(
                left_bgr,
                right_bgr,
                rect,
                out_dir,
                gt_depth=np.asarray(frames["left"][1], dtype=np.float32),
            )

        if lidar_cfg is not None:
            organized, points, ranges = build_lidar_cloud(probe_depth, lidar_cfg, args.lidar_noise_m)
            cloud_path = out_dir / "odin2_cloud_raw.npy"
            organized_path = out_dir / "odin2_cloud_raw_organized.npy"
            probe_path = out_dir / "lidar_probe_depth.npy"
            np.save(cloud_path, np.ascontiguousarray(points, dtype=np.float32))
            np.save(organized_path, organized)
            np.save(probe_path, np.asarray(probe_depth, dtype=np.float32))

            overlay_stats = {}
            overlay_paths = {}
            for camera_name in ("left", "right"):
                overlay, stats = cloud_overlay(
                    points,
                    ranges,
                    rgb_to_uint8(frames[camera_name][0]),
                    np.asarray(frames[camera_name][1], dtype=np.float32),
                    config,
                    camera_name,
                )
                overlay_path = out_dir / f"{camera_name}_cloud_overlay.png"
                cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                overlay_stats[camera_name] = stats
                overlay_paths[camera_name] = str(overlay_path)

            meta["lidar"] = {
                "frame_id": lidar_cfg["frame_id"],
                "frame_convention": lidar_cfg["frame_convention"],
                "resolution": lidar_cfg["resolution"],
                "grid_shape": lidar_cfg["angular_grid"]["shape"],
                "fov_deg": lidar_cfg["fov_deg"],
                "rate_hz": lidar_cfg["fps"],
                "range_m": lidar_cfg["range_m"],
                "source": "depth probe at the lidar pose, resampled onto the configured dToF angular grid",
                "noise_m": args.lidar_noise_m,
                "point_count": int(len(points)),
                "invalid_count": int(organized.size // 3 - len(points)),
                "cloud_npy": str(cloud_path),
                "organized_npy": str(organized_path),
                "probe_depth_npy": str(probe_path),
                "overlay_png": overlay_paths,
                "overlay": overlay_stats,
                "T_cam_lidar": lidar_cfg["T_cam_lidar"],
                "T_head_lidar": lidar_cfg["T_head_lidar"],
            }

        (out_dir / "stereo_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote stereo capture to {out_dir}")
        for name in ("left", "right"):
            rgb, depth = frames[name]
            print(f"  {name}: rgb {np.asarray(rgb).shape}, depth {np.asarray(depth).shape}")
        if "lidar" in meta:
            info = meta["lidar"]
            print(f"  lidar cloud: {info['point_count']} points, {info['invalid_count']} invalid")
            print(f"  cloud overlay: {info['overlay']}")
        if "stereo" in meta:
            info = meta["stereo"]
            print(f"  rectified pair: {width}x{height}, f={info['rectification']['focal_px']:.1f}px, B={info['rectification']['baseline_m']*1000:.1f}mm")
            print(f"  stereo depth: {info['depth']}")
            print(f"  stereo vs GT: {info.get('error_vs_gt')}")
    finally:
        app.close()


if __name__ == "__main__":
    main()
