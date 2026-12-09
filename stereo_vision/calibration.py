"""Parse the T800 Odin2 factory calibration and validated hand-eye extrinsics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

# RTX evaluates the OpenCV fisheye polynomial beyond the image corner when it builds
# its undistortion lookup. If the fitted radius curve folds (d r / d theta < 0) inside
# that range, the inverse can pick the wrong branch and leave black wedges in the
# fisheye corners (seen on the right lens at 640x544). Keep the fit monotonic here.
MONOTONIC_ANGLE_DEG = 85.0


def rpy_to_matrix(rpy):
    roll, pitch, yaw = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return rz @ ry @ rx


def make_transform(xyz, rpy=None, rotation=None):
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = rotation
    elif rpy is not None:
        transform[:3, :3] = rpy_to_matrix(rpy)
    transform[:3, 3] = xyz
    return transform


def invert_transform(transform):
    result = np.eye(4)
    result[:3, :3] = transform[:3, :3].T
    result[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    return result


def matrix_to_xyz_quat_wxyz(transform):
    xyz = tuple(float(v) for v in transform[:3, 3])
    xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return xyz, (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


def _flat_to_matrix(values):
    return np.array(values, dtype=float).reshape(4, 4)


def _poly_fishpoly(theta, coefficients):
    """FishPoly radial polynomial in incident angle: 1 + k2 t^2 + ... + k7 t^12."""
    result = np.ones_like(theta)
    for index, coefficient in enumerate(coefficients, start=2):
        result = result + coefficient * theta ** (2 * index)
    return result


def _opencv_fisheye_derivative(parameters, theta):
    """d(theta_d)/d(theta) of the fitted OpenCV fisheye polynomial (focal factored out)."""
    _, k1, k2, k3, k4 = parameters
    return (
        1.0
        + 3.0 * k1 * theta**2
        + 5.0 * k2 * theta**4
        + 7.0 * k3 * theta**6
        + 9.0 * k4 * theta**8
    )


def _fit_opencv_fisheye(focal_px, fishpoly_coefficients, width, height):
    """Fit OpenCV fisheye k1..k4 to the FishPoly radial curve over the image.

    The fitted curve is kept monotonic up to MONOTONIC_ANGLE_DEG so the renderer's
    numerical inverse of the distortion polynomial has a unique branch.
    """
    half_diagonal = math.hypot(width / 2.0, height / 2.0)

    def radius(theta):
        return focal_px * theta * _poly_fishpoly(theta, fishpoly_coefficients)

    low, high = 0.0, 2.5
    for _ in range(80):
        middle = 0.5 * (low + high)
        if radius(middle) < half_diagonal:
            low = middle
        else:
            high = middle
    theta_max = min(2.0, max(0.5, high * 1.05))

    theta = np.linspace(1e-4, theta_max, 500)
    target = radius(theta)

    def model(parameters, theta_grid=theta):
        fitted_focal, k1, k2, k3, k4 = parameters
        return fitted_focal * theta_grid * (
            1.0 + k1 * theta_grid**2 + k2 * theta_grid**4 + k3 * theta_grid**6 + k4 * theta_grid**8
        )

    lower = [focal_px * 0.5, -5.0, -5.0, -5.0, -5.0]
    upper = [focal_px * 1.5, 5.0, 5.0, 5.0, 5.0]
    result = least_squares(
        lambda parameters: model(parameters) - target,
        [focal_px, 0.0, 0.0, 0.0, 0.0],
        bounds=(lower, upper),
        max_nfev=20000,
    )
    parameters = result.x

    theta_check = np.linspace(1e-4, math.radians(MONOTONIC_ANGLE_DEG), 800)
    constrained = False
    if np.any(_opencv_fisheye_derivative(parameters, theta_check) <= 0.0):
        solution = minimize(
            lambda params: float(np.sum((model(params) - target) ** 2)),
            parameters,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda params: _opencv_fisheye_derivative(params, theta_check),
                }
            ],
            options={"maxiter": 4000, "ftol": 1e-14},
        )
        if solution.success:
            parameters = solution.x
            constrained = True
        else:
            print("[WARN] monotonic fisheye refit failed; keeping the unconstrained fit")

    residual = model(parameters) - target
    return {
        "fx": float(parameters[0]),
        "fy": float(parameters[0]),
        "k1": float(parameters[1]),
        "k2": float(parameters[2]),
        "k3": float(parameters[3]),
        "k4": float(parameters[4]),
        "fit_rms_px": float(np.sqrt(np.mean(residual**2))),
        "fit_max_px": float(np.max(np.abs(residual))),
        "theta_max_rad": float(theta_max),
        "fit_monotonic_constrained": constrained,
        "fit_monotonic_angle_deg": MONOTONIC_ANGLE_DEG,
    }


def load_calibration(calib_dir: Path, width: int = 640, height: int = 544):
    factory_path = calib_dir / "factory_camera.yaml"
    validated_path = calib_dir / "camera_base_extrinsic_validated.json"
    factory = yaml.safe_load(factory_path.read_text(encoding="utf-8"))
    validated = json.loads(validated_path.read_text(encoding="utf-8"))

    resolution_key = f"{width}_{height}"
    intrinsics = {}
    for name, key_prefix in (("left", "cam_0"), ("right", "cam_1")):
        key = f"{key_prefix}_{resolution_key}"
        if key not in factory:
            raise KeyError(f"Missing {key} in {factory_path}")
        entry = factory[key]
        fishpoly = {
            "k2": float(entry["k2"]),
            "k3": float(entry["k3"]),
            "k4": float(entry["k4"]),
            "k5": float(entry["k5"]),
            "k6": float(entry["k6"]),
            "k7": float(entry["k7"]),
            "p1": float(entry.get("p1", 0.0)),
            "p2": float(entry.get("p2", 0.0)),
            "max_incident_angle_deg": float(entry.get("maxIncidentAngle", 120.0)),
        }
        focal_px = float(entry["A11"])
        fitted = _fit_opencv_fisheye(
            focal_px,
            [fishpoly[key] for key in ("k2", "k3", "k4", "k5", "k6", "k7")],
            width,
            height,
        )
        fitted.update(
            {
                "cx": float(entry["u0"]),
                "cy": float(entry["v0"]),
                "fx_factory": float(entry["A11"]),
                "fy_factory": float(entry["A22"]),
                "skew": float(entry.get("A12", 0.0)),
                "fishpoly": fishpoly,
                "resolution": [width, height],
            }
        )
        intrinsics[name] = fitted

    t_head_cam_left = np.array(validated["T_head_cam"], dtype=float)
    t_cl_cr = _flat_to_matrix(factory["T_cl_cr"])
    t_head_cam_right = t_head_cam_left @ t_cl_cr
    baseline = float(np.linalg.norm(t_cl_cr[:3, 3]))

    # Factory Tcl_0/Tcl_1 map lidar coordinates into camera0/camera1 optical
    # coordinates (p_cam = Tcl @ p_lidar). Check the two chains agree.
    t_cam_lidar = _flat_to_matrix(factory["Tcl_0"])
    t_cam1_lidar = _flat_to_matrix(factory["Tcl_1"])
    t_head_lidar = t_head_cam_left @ t_cam_lidar
    t_head_lidar_from_right = t_head_cam_right @ t_cam1_lidar
    lidar_consistency = float(np.max(np.abs(t_head_lidar - t_head_lidar_from_right)))

    return {
        "factory_path": str(factory_path),
        "validated_path": str(validated_path),
        "cam_model": factory.get("cam_model"),
        "cam_serial": factory.get("cam_serial", "O2S-P060300004"),
        "intrinsics": intrinsics,
        "T_head_cam_left": t_head_cam_left,
        "T_head_cam_right": t_head_cam_right,
        "T_cl_cr": t_cl_cr,
        "T_cam_lidar": t_cam_lidar,
        "T_cam1_lidar": t_cam1_lidar,
        "T_head_lidar": t_head_lidar,
        "T_head_lidar_from_right": t_head_lidar_from_right,
        "lidar_consistency": lidar_consistency,
        "baseline_m": baseline,
        "validated": validated,
    }
