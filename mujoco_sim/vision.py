"""Table 6D pose from the simulated head camera.

Same chain as on the real robot: fisheye image -> undistort with the factory
intrinsics -> detect the four table AprilTags -> one PnP over all 16 corners.
MuJoCo only renders pinhole images, so a wide pinhole render is remapped to the
OpenCV fisheye model of the Odin2 first.
"""
from __future__ import annotations

import cv2
import mujoco
import numpy as np

import config as C

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # MuJoCo camera frame -> optical frame (z forward, y down)


def invert_distortion(theta_d: np.ndarray, k: np.ndarray) -> np.ndarray:
    theta = theta_d.copy()
    for _ in range(30):
        t2 = theta * theta
        poly = 1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4
        deriv = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
        theta -= (theta * poly - theta_d) / deriv
    return theta


class FisheyeCamera:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.renderer = mujoco.Renderer(model, C.CAM_H * C.SRC_SCALE, C.CAM_W * C.SRC_SCALE)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[2] = False  # head shell would block the lens
        self.option.geomgroup[3] = False
        fovy = np.radians(model.cam_fovy[model.camera("head_cam").id])
        focal_src = (C.CAM_H * C.SRC_SCALE / 2) / np.tan(fovy / 2)

        cols, rows = np.meshgrid(np.arange(C.CAM_W), np.arange(C.CAM_H))
        x = (cols - C.CAM_CX) / C.CAM_FX
        y = (rows - C.CAM_CY) / C.CAM_FX
        theta_d = np.hypot(x, y)
        theta = invert_distortion(theta_d, C.CAM_D)
        scale = np.divide(np.sin(theta), theta_d, out=np.ones_like(theta_d), where=theta_d > 1e-9)
        z = np.maximum(np.cos(theta), 1e-6)
        self.map_x = (C.CAM_W * C.SRC_SCALE / 2 + focal_src * x * scale / z).astype(np.float32)
        self.map_y = (C.CAM_H * C.SRC_SCALE / 2 + focal_src * y * scale / z).astype(np.float32)

    def capture(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera="head_cam", scene_option=self.option)
        return cv2.remap(self.renderer.render(), self.map_x, self.map_y, cv2.INTER_LINEAR)

    def close(self) -> None:
        self.renderer.close()


class TableDetector:
    def __init__(self):
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.TAG_DICT))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.minMarkerPerimeterRate = 0.01
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.K = np.array([[C.CAM_FX, 0.0, C.CAM_CX], [0.0, C.CAM_FX, C.CAM_CY], [0.0, 0.0, 1.0]])
        self.D = C.CAM_D.reshape(4, 1)
        unit = np.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]) * C.TAG_SIZE / 2  # TL TR BR BL
        self.object_points = {i: np.c_[unit + c, np.full(4, C.TAG_Z)] for i, c in C.TAGS.items()}

    def undistort(self, fisheye: np.ndarray) -> np.ndarray:
        return cv2.fisheye.undistortImage(fisheye, self.K, self.D, Knew=self.K)

    def estimate(self, fisheye: np.ndarray):
        """Return (T_cam_table 4x4 or None, image with the detection drawn)."""
        image = self.undistort(fisheye)
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return None, image
        obj, img = [], []
        for corner, tag_id in zip(corners, ids.ravel()):
            if tag_id in self.object_points:
                obj.append(self.object_points[tag_id])
                img.append(corner.reshape(4, 2))
        if len(obj) < 2:
            return None, image
        obj, img = np.vstack(obj), np.vstack(img).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, image
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, None, rvec, tvec)
        pose = np.eye(4)
        pose[:3, :3], _ = cv2.Rodrigues(rvec)
        pose[:3, 3] = tvec.ravel()
        return pose, cv2.aruco.drawDetectedMarkers(image, corners, ids)


def world_to_base(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """T_base_world of the fixed robot base (LINK_BASE)."""
    world_to_base = np.eye(4)
    world_to_base[:3, :3] = data.xmat[model.body("LINK_BASE").id].reshape(3, 3).T
    world_to_base[:3, 3] = -world_to_base[:3, :3] @ data.xpos[model.body("LINK_BASE").id]
    return world_to_base


def camera_pose_in_world(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """T_world_cam of the optical frame from forward kinematics."""
    cam = model.camera("head_cam").id
    pose = np.eye(4)
    pose[:3, :3] = data.cam_xmat[cam].reshape(3, 3) @ FLIP[:3, :3]
    pose[:3, 3] = data.cam_xpos[cam]
    return pose


def camera_pose_in_base(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """T_base_cam (what tf2 gives on the robot)."""
    return world_to_base(model, data) @ camera_pose_in_world(model, data)


def true_table_pose(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """T_base_table straight from the simulator, for the accuracy check."""
    table = model.body("table").id
    world_to_table = np.eye(4)
    world_to_table[:3, :3] = data.xmat[table].reshape(3, 3)
    world_to_table[:3, 3] = data.xpos[table]
    return world_to_base(model, data) @ world_to_table
