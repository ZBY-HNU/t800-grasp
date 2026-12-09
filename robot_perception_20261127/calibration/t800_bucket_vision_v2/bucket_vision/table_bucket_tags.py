"""AprilTag board lying flat on the table, with the bucket fixed to it.

The board is a rigid plate: its printed face is up (+z), tags lie in its z=0 plane,
and the bucket sits at a fixed offset in the board frame. Localising the board
therefore localises the bucket, with no depth or cylinder fitting.

Rendering and estimation are deliberately separate entry points: ``render`` receives
the simulated board pose (as any camera sensor must), ``estimate`` receives only
pixels, the camera calibration and the known marker layout.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np


FAMILY = 'DICT_APRILTAG_16h5'
TAG_SIZE_M = .072
QUIET_FRACTION = 1. / 6.                       # 16h5: one module on each side
OUTER_HALF_M = TAG_SIZE_M * (.5 + QUIET_FRACTION)
# Three 96 mm patches (72 mm code + 12 mm white margin per side) fit
# along the 300 mm edge. Table/board origin is its centre.
TABLE_SIZE_M = (.400, .300)
TAG_IDS = (0, 1, 2)
TAG_CENTER = {0: (.140, -.100), 1: (.140, 0.), 2: (.140, .100)}
# The table is rotated about its centre relative to the bucket's grasp yaw.
# At 0 deg the tags sit directly behind the bucket from the head camera, and the
# bucket body occludes all three (measured by mesh raycast: 0/3 fully visible).
# -90 deg moves them to the robot's right, where the head camera sees all three
# through the lateral offset; +90 deg leaves the bail across one of them (1/3).
# The bucket keeps its own yaw so the verified front grasp is unchanged; the two
# are independent, and the board-to-bucket transform below carries the difference.
TABLE_YAW_DEG = -90.0
BUCKET_YAW_DEG = 0.0
# Table centre relative to the bucket's own frame. Rotating the table about its
# centre keeps this length and swings its direction by TABLE_YAW_DEG.
BOARD_FROM_BUCKET_M = .075
TAG_PLANE_OFFSET_M = -.0005


def yaw_matrix(degrees):
    angle = math.radians(float(degrees))
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def board_bucket_transform(table_yaw_deg=TABLE_YAW_DEG,
                           bucket_yaw_deg=BUCKET_YAW_DEG):
    """T_BOARD_BUCKET for a table turned by ``table_yaw_deg`` under the bucket.

    Definition: ``T_BOARD_BUCKET = inv(T_world_board) @ T_world_bucket`` with the
    board origin at the table centre and the bucket at ``board - 75 mm`` along the
    board x axis. Rotating the table about its centre rotates the board frame, so
    the translation stays on board -x while the bucket's yaw leaks in as
    ``bucket_yaw - table_yaw``.
    """
    T = np.eye(4)
    T[:3, :3] = yaw_matrix(float(bucket_yaw_deg) - float(table_yaw_deg))
    T[:3, 3] = [-BOARD_FROM_BUCKET_M, 0., TAG_PLANE_OFFSET_M]
    return T


T_BOARD_BUCKET = board_bucket_transform()


@lru_cache(maxsize=8)
def marker_bitmap(tag_id, pixels=512):
    # Geometry/configuration are also imported by the task server on the motion
    # computer, which does not run image detection or require OpenCV.
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    marker = (cv2.aruco.generateImageMarker(dictionary, tag_id, pixels)
              if hasattr(cv2.aruco, 'generateImageMarker')
              else cv2.aruco.drawMarker(dictionary, tag_id, pixels))
    quiet = round(pixels * QUIET_FRACTION)
    return cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet,
                              cv2.BORDER_CONSTANT, value=255)


def tag_corners(tag_id):
    """The four printed marker corners in the board frame (detector order)."""
    cx, cy = TAG_CENTER[tag_id]
    half = TAG_SIZE_M / 2
    return np.array([[cx - half, cy + half, 0.],
                     [cx + half, cy + half, 0.],
                     [cx + half, cy - half, 0.],
                     [cx - half, cy - half, 0.]])


def mesh_triangles(paths):
    """Concatenate OBJ meshes into an (N, 3, 3) triangle array.

    Used to give the synthetic camera a real occluder: without it the renderer
    draws every tag regardless of the bucket standing between camera and table,
    so a simulation can report a valid pose for tags a real camera cannot see.
    """
    triangles = []
    for path in paths:
        vertices, faces = [], []
        for line in Path(path).read_text().splitlines():
            if line.startswith('v '):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith('f '):
                index = [int(token.split('/')[0]) - 1 for token in line.split()[1:]]
                for k in range(1, len(index) - 1):
                    faces.append([index[0], index[k], index[k + 1]])
        if faces:
            triangles.append(np.asarray(vertices)[np.asarray(faces)])
    return (np.concatenate(triangles, axis=0) if triangles
            else np.zeros((0, 3, 3)))


def blocked_samples(triangles, T_camera_board, points_board, eps=1e-4):
    """True where the segment camera->point crosses ``triangles``.

    ``triangles`` and ``points_board`` are both in the board frame. That transform
    maps board coordinates into the camera frame, so the camera centre expressed
    in the board frame is its inverse translation.
    """
    if triangles is None or not len(triangles) or not len(points_board):
        return np.zeros(len(points_board), bool)
    origin = np.linalg.inv(np.asarray(T_camera_board, float))[:3, 3]
    delta = np.asarray(points_board, float) - origin
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / np.maximum(lengths, 1e-12)[:, None]
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    blocked = np.zeros(len(points_board), bool)
    for index, (direction, length) in enumerate(zip(directions, lengths)):
        h = np.cross(direction, e2)
        a = np.einsum('ij,ij->i', e1, h)
        usable = np.abs(a) > 1e-12
        f = np.zeros_like(a)
        f[usable] = 1. / a[usable]
        s = origin - v0
        u = f * np.einsum('ij,ij->i', s, h)
        q = np.cross(s, e1)
        v = f * np.einsum('ij,ij->i', np.broadcast_to(direction, q.shape), q)
        t = f * np.einsum('ij,ij->i', e2, q)
        blocked[index] = bool((usable & (u >= 0) & (u <= 1) & (v >= 0) &
                               (v <= 1) & (t > eps) & (t < length - eps)).any())
    return blocked


def _tag_visibility_grid(triangles, T_camera_board, tag_id, samples=10):
    """Fraction of a tag patch the bucket hides, on a regular board-plane grid."""
    cx, cy = TAG_CENTER[tag_id]
    axis = np.linspace(-OUTER_HALF_M, OUTER_HALF_M, samples)
    grid_x, grid_y = np.meshgrid(cx + axis, cy + axis)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel(),
                              np.zeros(grid_x.size)))
    return blocked_samples(triangles, T_camera_board, points).reshape(samples, samples)


def board_config(tag_size=TAG_SIZE_M, table_yaw_deg=TABLE_YAW_DEG,
                 bucket_yaw_deg=BUCKET_YAW_DEG):
    tags = [dict(id=i, size_m=tag_size,
                 center_xy_m=list(TAG_CENTER[i]), yaw_deg=0.0) for i in TAG_IDS]
    return dict(dictionary=FAMILY, tags=tags, measured=False,
                T_board_grasp=np.eye(4).tolist(), T_wrist_grasp=np.eye(4).tolist(),
                T_board_bucket=board_bucket_transform(table_yaw_deg,
                                                      bucket_yaw_deg).tolist(),
                table_yaw_deg=float(table_yaw_deg),
                bucket_yaw_deg=float(bucket_yaw_deg),
                min_side_px=8.0, max_reprojection_px=3.0, ambiguity_gap_px=0.02)


def render(fish, T_camera_board, background=196, height=None, width=None,
           occluders=None):
    """Render the flat tag board seen from the camera.

    ``fish`` is the FishPoly lens model (it owns the projection and ray grid); the
    estimator takes the ``table_apriltag.Camera`` wrapper instead.

    ``occluders`` is an (N, 3, 3) triangle array in the board frame; pass the bucket
    meshes so tags hidden behind the bucket really disappear from the image. Without
    it the renderer draws every tag, which is how a simulated run can validate a
    layout a real camera cannot see. The estimator below is shared by both paths.
    """
    camera = fish
    height = int(height or camera.c['image_height'])
    width = int(width or camera.c['image_width'])
    image = np.full((height, width), background, np.uint8)
    T_board_camera = np.linalg.inv(T_camera_board)
    origin = T_board_camera[:3, 3]
    grid, _, _ = camera.ray_grid(width, height, 1)
    hidden = {}
    if occluders is not None and len(occluders):
        for tag_id in TAG_IDS:
            mask = _tag_visibility_grid(occluders, T_camera_board, tag_id, samples=24)
            hidden[tag_id] = mask
    for tag_id in TAG_IDS:
        bitmap = marker_bitmap(tag_id)
        corners_board = tag_corners(tag_id)
        uv = camera.project((T_camera_board @ np.c_[corners_board,
                                                   np.ones(4)].T).T[:, :3])
        if not np.isfinite(uv).all():
            continue
        centre = uv.mean(axis=0)
        pad = int(math.ceil(np.max(np.linalg.norm(uv - centre, axis=1)))) + 6
        u0, u1 = max(0, int(centre[0]) - pad), min(width, int(centre[0]) + pad)
        v0, v1 = max(0, int(centre[1]) - pad), min(height, int(centre[1]) + pad)
        if u1 <= u0 or v1 <= v0:
            continue
        roi = grid[v0:v1, u0:u1]
        finite = np.isfinite(roi).all(axis=2).ravel()
        rays = roi.reshape(-1, 3) @ T_board_camera[:3, :3].T
        # Board plane is z=0 in the board frame; the camera centre is origin.
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = -origin[2] / rays[:, 2]
        hit = origin + distance[:, None] * rays
        local_x = hit[:, 0] - TAG_CENTER[tag_id][0]
        local_y = hit[:, 1] - TAG_CENTER[tag_id][1]
        visible = finite & (distance > 0) & (np.abs(local_x) <= OUTER_HALF_M) & (
            np.abs(local_y) <= OUTER_HALF_M)
        if tag_id in hidden:
            # Hidden board points are painted as background, exactly as a real
            # occluder would: no corner of the marker reaches the detector.
            mask = hidden[tag_id]
            steps = mask.shape[0]
            column = np.clip(np.rint((local_x / OUTER_HALF_M + 1) * .5 *
                                     (steps - 1)).astype(int), 0, steps - 1)
            row = np.clip(np.rint((1 - local_y / OUTER_HALF_M) * .5 *
                                  (steps - 1)).astype(int), 0, steps - 1)
            visible &= ~mask[row, column]
        if not visible.any():
            continue
        bx = np.clip(np.rint((local_x[visible] / OUTER_HALF_M + 1) * .5 *
                             (bitmap.shape[1] - 1)).astype(int), 0, bitmap.shape[1] - 1)
        by = np.clip(np.rint((1 - local_y[visible] / OUTER_HALF_M) * .5 *
                             (bitmap.shape[0] - 1)).astype(int), 0, bitmap.shape[0] - 1)
        yy, xx = np.mgrid[v0:v1, u0:u1]
        image[yy.ravel()[visible], xx.ravel()[visible]] = bitmap[by, bx]
    return image


def estimate(image, camera, T_base_camera, config=None, *, native_detection=False,
             fixed_tag_id=None, branch_reference=None):
    """Board and bucket pose from detected sticker corners only."""
    from .apriltag_pose import detect_markers
    from . import table_apriltag

    config = config or board_config()
    if native_detection:
        # Fit edges on actual sensor pixels, not nearest-neighbour-like blocks
        # from INTER_AREA upsampling. Keep PnP, minimum side and rejection
        # thresholds in the existing estimator grid; this does not relax them.
        scale = np.asarray(camera.size, float) / np.asarray(image.shape[1::-1])
        if not np.allclose(scale, scale[0]):
            raise ValueError('CAMERA_IMAGE_ASPECT_MISMATCH')
        corners, ids = detect_markers(image, FAMILY, refinement='apriltag')
        # The AprilTag corner refinement can fail to converge on one sticker and
        # silently drop it. Measured on this rig it lost tag 1 in every frame
        # while the native pass found it in all of them, which starves any
        # fixed-tag request. Retry only when the requested tag is missing; the
        # retry's corners still go through the same PnP, minimum-side and
        # reprojection gates below, so this cannot admit a bad tag.
        if fixed_tag_id is not None:
            refined = set() if ids is None else {int(v) for v in np.asarray(ids).ravel()}
            if int(fixed_tag_id) not in refined:
                corners, ids = detect_markers(image, FAMILY)
        corners = [np.asarray(corner, float) * scale for corner in corners]
    else:
        corners, ids = detect_markers(image, FAMILY)
    if fixed_tag_id is None:
        T_camera_board, quality = table_apriltag.estimate(corners, ids, config, camera)
    else:
        T_camera_board, quality = table_apriltag.estimate_fixed_tag(
            corners, ids, config, camera, fixed_tag_id, reference=branch_reference)
    T_base_board = T_base_camera @ T_camera_board
    T_board_bucket = np.asarray(config.get('T_board_bucket', T_BOARD_BUCKET), float)
    return dict(T_camera_board=T_camera_board, T_base_board=T_base_board,
                T_base_bucket=T_base_board @ T_board_bucket, quality=quality,
                tag_ids=quality['tag_ids'])
