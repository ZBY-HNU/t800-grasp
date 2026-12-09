"""Rigid tabletop AprilTag board localization. No ROS or robot commands.

T_A_B maps coordinates from B into A. Board tags lie in z=0, +y up
the printed page, +z out of the face. All translations are metres.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .apriltag_pose import detect_markers, _object_points, _validate_transform, _pnp_all, select_marker


class BoardPoseError(ValueError):
    """Rejected measurement with diagnostics, never an accepted bucket pose."""
    def __init__(self, reason, **diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


def validate_config(config):
    tags = config["tags"]
    if len(tags) < 2 or len({t["id"] for t in tags}) != len(tags):
        raise ValueError("BOARD_NEEDS_UNIQUE_TAG_IDS")
    for tag in tags:
        if (not np.isfinite(tag["size_m"]) or not 0 < tag["size_m"] < .5
                or np.asarray(tag["center_xy_m"]).shape != (2,)
                or not np.isfinite(tag["center_xy_m"]).all()
                or not np.isfinite(tag["yaw_deg"])):
            raise ValueError("INVALID_TAG_LAYOUT")
    for key in ("T_board_grasp", "T_wrist_grasp"):
        _validate_transform(config[key], "INVALID_" + key)
    for key in ("min_side_px", "max_reprojection_px", "ambiguity_gap_px"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("INVALID_THRESHOLD")
    return config


def board_corners(tag):
    angle = np.deg2rad(tag["yaw_deg"])
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return _object_points(tag["size_m"]) @ R.T + [*tag["center_xy_m"], 0]


class Camera:
    """Explicitly calibrated rectified pinhole or native factory FishPoly."""
    def __init__(self, config):
        self.size = tuple(config["image_size"])
        if len(self.size) != 2 or any(int(v) != v or v <= 0 for v in self.size):
            raise ValueError("INVALID_IMAGE_SIZE")
        self.fish = None
        if config["model"] == "fishpoly":
            from .geometry import FishPoly
            self.fish = FishPoly(config["parameters"])
        elif config["model"] == "rectified_pinhole":
            self.K = np.asarray(config["K"], float)
            if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                    or self.K[0, 0] <= 0 or self.K[1, 1] <= 0
                    or not np.allclose(self.K[2], [0, 0, 1])):
                raise ValueError("INVALID_CAMERA_MATRIX")
        else:
            raise ValueError("UNSUPPORTED_CAMERA_MODEL")

    def normalized(self, pixels):
        rays = (self.fish.rays(pixels) if self.fish else
                np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(self.K).T)
        if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0):
            raise ValueError("INVALID_CAMERA_RAYS")
        return np.ascontiguousarray(rays[:, :2] / rays[:, 2:3])

    def project(self, points):
        if self.fish:
            return self.fish.project(points)
        pixels = points @ self.K.T
        return pixels[:, :2] / pixels[:, 2:3]


def estimate(corners, ids, config, camera):
    """Joint planar PnP; reject ambiguous branches and inconsistent board corners."""
    validate_config(config)
    ids = [] if ids is None else np.asarray(ids).ravel().tolist()
    objects, pixels, used = [], [], []
    for tag in config["tags"]:
        matches = [i for i, value in enumerate(ids) if value == tag["id"]]
        if len(matches) > 1:
            raise ValueError("DUPLICATE_TAG")
        if not matches:
            continue
        p = np.asarray(corners[matches[0]], float).reshape(4, 2)
        if not np.isfinite(p).all():
            raise ValueError("INVALID_CORNERS")
        if np.min(np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1)) < config["min_side_px"]:
            continue
        objects.extend(board_corners(tag))
        pixels.extend(p)
        used.append(tag["id"])
    if len(used) < 2:
        raise ValueError("INSUFFICIENT_VISIBLE_BOARD_TAGS")
    objects, pixels = np.asarray(objects), np.asarray(pixels)
    ok, rotations, translations, _ = cv2.solvePnPGeneric(
        objects, camera.normalized(pixels), np.eye(3), None,
        flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    if ok:
        for r, t in zip(rotations, translations):
            R = cv2.Rodrigues(r)[0]
            points = objects @ R.T + t.reshape(3)
            if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
                continue
            error = np.linalg.norm(camera.project(points)-pixels, axis=1)
            if not np.isfinite(error).all():
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t.reshape(3)
            candidates.append((float(np.sqrt(np.mean(error**2))), float(error.max()), T))
    candidates.sort(key=lambda row: row[0])
    if not candidates:
        raise ValueError("INVALID_BOARD_POSE")
    rms, maximum, T = candidates[0]
    if maximum > config["max_reprojection_px"]:
        raise BoardPoseError("BOARD_REPROJECTION_ERROR", tag_ids=used,
                             reprojection_rms_px=rms, reprojection_max_px=maximum,
                             max_reprojection_px=config["max_reprojection_px"])
    if len(candidates) > 1 and candidates[1][0]-rms < config["ambiguity_gap_px"]:
        raise ValueError("AMBIGUOUS_BOARD_POSE")
    return T, dict(tag_ids=used, reprojection_rms_px=rms,
                   reprojection_max_px=maximum)


def estimate_fixed_tag(corners, ids, config, camera, tag_id, reference=None):
    """Fixed sticker pose with existing pixel gates, returned in the board frame.

    Missing ID is rejected; never substitute whichever visible tag fits best.

    A planar square has a mirrored IPPE solution that reprojects almost as well,
    and near a fronto-parallel view the two differ by tens of degrees - through
    the tag's 365 mm lever arm that is up to 100 mm at the grasp point. Choosing
    the lowest reprojection each frame therefore alternates between branches
    whenever their residuals are close. Measured 2026-10-24: the published z
    moved between -0.373 and -0.449 m in the waist frame (76 mm) with the head
    pitch, the floor fit and the robot pose all constant. ``reference`` carries
    the previous accepted tag pose; when given, the candidate closest to it wins
    instead of the marginally lower residual, so the branch stays put. It only
    chooses among solutions that already pass the pixel gates.
    """
    validate_config(config)
    layout=[tag for tag in config['tags'] if tag['id']==tag_id]
    if len(layout)!=1:raise ValueError('UNKNOWN_FIXED_TAG_ID')
    tag=layout[0];pixels=select_marker(corners,ids,tag_id)
    if np.min(np.linalg.norm(np.roll(pixels,-1,axis=0)-pixels,axis=1))<config['min_side_px']:
        raise ValueError('TAG_TOO_SMALL')
    candidates=[]
    for T,_ in _pnp_all(camera.normalized(pixels),np.eye(3),tag['size_m']):
        points=_object_points(tag['size_m'])@T[:3,:3].T+T[:3,3]
        if not np.isfinite(points).all() or np.any(points[:,2]<=0):continue
        error=np.linalg.norm(camera.project(points)-pixels,axis=1)
        if np.isfinite(error).all():
            candidates.append((float(np.sqrt(np.mean(error**2))),float(error.max()),T))
    if not candidates:raise ValueError('INVALID_TAG_POSE')
    candidates.sort(key=lambda row:row[0])
    if reference is not None and len(candidates)>1:
        ref=np.asarray(reference,float)
        def branch_penalty(row):
            T=row[2]
            pos_gap=float(np.linalg.norm(T[:3,3]-ref[:3,3]))
            rot_gap=float(np.linalg.norm(
                Rotation.from_matrix(ref[:3,:3].T@T[:3,:3]).as_rotvec()))
            return pos_gap+0.25*rot_gap
        candidates=sorted(candidates,key=branch_penalty)
    rms,maximum,T=candidates[0]
    gap=None
    if len(candidates)>1:
        gap=min(row[0] for row in candidates[1:])-rms
    quality=dict(tag_ids=[tag_id],reprojection_rms_px=rms,reprojection_max_px=maximum,
                 ambiguity_gap_px=gap,estimation_mode='fixed_single_tag')
    if maximum>config['max_reprojection_px']:
        raise BoardPoseError('TAG_REPROJECTION_ERROR',**quality)
    # The gap gate protects against publishing an arbitrary branch of a planar
    # ambiguity. With a reference pose it is no longer arbitrary: the candidates
    # were already sorted by distance to the accepted branch, so the one chosen
    # is the one that continues the tracked track. Refusing on the gap alone
    # regardless threw away exactly the frames that tracking exists to resolve.
    # Measured 2026-11-09: tag 1 at bucket x=0.36, y=0.24 sat in the ambiguity
    # cone for 43% of frames (13 of 30), so the task lost the pose and aborted
    # with BUCKET_POSE_LOST_DURING_PLANNING on every attempt.
    #
    # The gate still applies when there is no reference, which is the case that
    # has no history to disambiguate with.
    if reference is None and gap is not None and gap<config['ambiguity_gap_px']:
        raise BoardPoseError('AMBIGUOUS_TAG_POSE',**quality)
    T_board_tag=np.eye(4)
    T_board_tag[:3,:3]=cv2.Rodrigues(np.array([0.,0.,np.deg2rad(tag['yaw_deg'])]))[0]
    T_board_tag[:2,3]=tag['center_xy_m']
    return T@np.linalg.inv(T_board_tag),quality


def locate(image, config, calibration):
    camera = Camera(calibration)
    if image is None or image.shape[1::-1] != camera.size:
        raise ValueError("CAMERA_IMAGE_SIZE_MISMATCH")
    corners, ids = detect_markers(image, config["dictionary"])
    T_camera_board, quality = estimate(corners, ids, config, camera)
    T_camera_grasp = T_camera_board @ np.asarray(config["T_board_grasp"])
    result = dict(state="TABLE_TAG_CANDIDATE", candidate_only=True,
                  pose_valid=False, grasp_ready=False, quality=quality,
                  T_camera_board=T_camera_board.tolist(),
                  T_camera_grasp=T_camera_grasp.tolist())
    # Deliberately no consumer's `point` / `handle_pose`: these are not an
    # executable grasp plan (IK, collision and freshness checks still required).
    if calibration.get("T_base_camera") is not None:
        T_base_camera = _validate_transform(calibration["T_base_camera"],
                                            "INVALID_CAMERA_EXTRINSIC")
        if calibration.get("base_frame") != "LINK_BASE":
            raise ValueError("INVALID_BASE_FRAME")
        grasp = T_base_camera @ T_camera_grasp
        wrist = grasp @ np.linalg.inv(np.asarray(config["T_wrist_grasp"]))
        result.update(T_base_grasp=grasp.tolist(), T_base_wrist=wrist.tolist(),
                      frame_id="LINK_BASE")
    result["calibration_measured"] = (
        config.get("measured") is True and calibration.get("measured") is True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="saved image; no camera/control connection")
    parser.add_argument("--board", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = dict(state="REJECTED", candidate_only=True, pose_valid=False, grasp_ready=False)
    code = 2
    try:
        config = json.loads(Path(args.board).read_text())
        calibration = json.loads(Path(args.camera).read_text())
        result = locate(cv2.imread(args.image), config, calibration)
        code = 0
    except (ValueError, KeyError, TypeError, OSError, cv2.error) as exc:
        result["reason"] = str(exc)
    result.update(image=str(Path(args.image).resolve()), processed_unix_s=time.time(),
                  capture_time_known=False)
    # Replace old success even when this frame fails.
    output = Path(args.out)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
