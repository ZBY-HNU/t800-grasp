"""AprilTag ring on the bucket inner wall near the top rim.

The tags are plain flat stickers on the inner cylindrical wall. Each sticker
is a chord-plane square whose corners just touch the 105 mm inner wall; the
printed face points at the bucket axis.

The renderer receives the simulated bucket pose, as any camera sensor must.
The estimator receives only the rendered pixels, the camera calibration and
the known marker layout. The two paths deliberately have separate entry
points.

Marker bitmaps carry a one-module white quiet zone. AprilTag 16h5 has six
modules per side (4x4 data plus a one-module black border), so the quiet zone
is 1/6 of the marker side on every side. A smaller margin is rejected by the
detector even for an unoccluded marker, which is why the earlier 0.6-module
prototype never produced a pose.
"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import apriltag_pose


RADIUS_M = .105
BODY_HEIGHT_M = .28
TAG_SIZE_M = .072
TAG_CENTER_HEIGHT_M = .230
TAG_IDS = tuple(range(6))
TAG_ANGLES_RAD = tuple(2 * math.pi * index / len(TAG_IDS) for index in TAG_IDS)
# 16h5: 4 data modules + 1 black border module per side.
MODULES_PER_SIDE = 6
QUIET_CELLS = 1
QUIET_FRACTION = QUIET_CELLS / MODULES_PER_SIDE

# The sticker plane sits 0.5 mm inside the wall so its corners stay inside the
# simulated collision cylinder.
_WALL_INSET_M = .0005
# Half extent of the bitmap in metres: marker half plus one quiet module.
_OUTER_HALF_M = TAG_SIZE_M * (.5 + QUIET_FRACTION)


@lru_cache(maxsize=32)
def marker_bitmap(tag_id, pixels=512):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_16h5)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, pixels)
    else:
        marker = cv2.aruco.drawMarker(dictionary, tag_id, pixels)
    quiet = round(pixels * QUIET_FRACTION)
    return cv2.copyMakeBorder(marker, quiet, quiet, quiet, quiet,
                              cv2.BORDER_CONSTANT, value=255)


def tag_frame(tag_id):
    """Sticker centre, in-plane axes and inward normal in the bucket frame."""
    angle = TAG_ANGLES_RAD[tag_id]
    radial = np.array([math.cos(angle), math.sin(angle), 0.])
    tangent = np.array([-math.sin(angle), math.cos(angle), 0.])
    half = TAG_SIZE_M / 2
    radius = math.sqrt(RADIUS_M ** 2 - half ** 2) - _WALL_INSET_M
    center = radius * radial + np.array([0., 0., TAG_CENTER_HEIGHT_M])
    # Printed face points along the inward normal. x cross y must equal that
    # normal so the bitmap is not mirrored for a viewer inside the bucket.
    x_axis = -tangent
    y_axis = np.array([0., 0., 1.])
    return center, x_axis, y_axis, -radial


def tag_corners(tag_id):
    """The four printed marker corners in the bucket frame (detector order)."""
    center, x_axis, y_axis, _ = tag_frame(tag_id)
    half = TAG_SIZE_M / 2
    return np.array([center - half * x_axis + half * y_axis,
                     center + half * x_axis + half * y_axis,
                     center + half * x_axis - half * y_axis,
                     center - half * x_axis - half * y_axis])


def object_corners(tag_id):
    return tag_corners(tag_id)


def _roots(origin, rays, radius):
    a = np.sum(rays[:, :2] ** 2, axis=1)
    b = 2 * (rays[:, :2] @ origin[:2])
    c = float(origin[:2] @ origin[:2] - radius ** 2)
    discriminant = b * b - 4 * a * c
    root = np.sqrt(np.maximum(discriminant, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t0 = (-b - root) / (2 * a)
        t1 = (-b + root) / (2 * a)
    t0[discriminant < 0] = np.inf
    t1[discriminant < 0] = np.inf
    return np.column_stack((t0, t1))


def _first_hit(origin, rays, radius):
    roots = _roots(origin, rays, radius)
    valid = (roots > 0) & (origin[2] + roots * rays[:, 2:3] >= -1e-6) & (
        origin[2] + roots * rays[:, 2:3] <= BODY_HEIGHT_M)
    return np.min(np.where(valid, roots, np.inf), axis=1)


def _background(camera, T_camera_bucket, height, width, scale):
    """Coarse cylinder preview; detection does not depend on this layer."""
    T_bucket_camera = np.linalg.inv(T_camera_bucket)
    origin = T_bucket_camera[:3, 3]
    direction_grid, _, _ = camera.ray_grid(width, height, scale)
    rays = direction_grid.reshape(-1, 3) @ T_bucket_camera[:3, :3].T
    finite = np.isfinite(rays).all(axis=1)
    rays[~finite] = 0.
    bg_width, bg_height = direction_grid.shape[1], direction_grid.shape[0]
    first_inner = _first_hit(origin, rays, RADIUS_M)
    first_outer = _first_hit(origin, rays, .12)
    with np.errstate(divide='ignore', invalid='ignore'):
        floor_distance = -origin[2] / rays[:, 2]
    floor_hit = origin + floor_distance[:, None] * rays
    floor_visible = finite & (floor_distance > 0) & (
        np.sum(floor_hit[:, :2] ** 2, axis=1) <= RADIUS_M ** 2)
    floor_d = np.where(floor_visible, floor_distance, np.inf)
    inner_visible = finite & np.isfinite(first_inner) & (first_inner < floor_d)
    outer_visible = finite & np.isfinite(first_outer) & (
        first_outer <= first_inner) & (first_outer < floor_d)
    coarse = np.full((bg_height, bg_width), 145, np.uint8)
    coarse.ravel()[outer_visible] = 184
    coarse.ravel()[inner_visible] = 214
    coarse.ravel()[floor_visible] = 205
    return cv2.resize(coarse, (width, height), interpolation=cv2.INTER_NEAREST)


def render(camera, T_camera_bucket, height=None, width=None, background=145,
           background_scale=4, draw_handle=True, handle_mesh=None):
    """Render flat inner-wall stickers from the simulated bucket pose."""
    height = int(height or camera.c['image_height'])
    width = int(width or camera.c['image_width'])
    if background != 145:
        # Keep the documented override: the caller wants a flat backdrop.
        image = np.full((height, width), background, np.uint8)
    else:
        image = _background(camera, T_camera_bucket, height, width,
                            max(1, int(background_scale)))
    T_bucket_camera = np.linalg.inv(T_camera_bucket)
    origin = T_bucket_camera[:3, 3]
    grid, _, _ = camera.ray_grid(width, height, 1)
    for tag_id in TAG_IDS:
        bitmap = marker_bitmap(tag_id)
        center, x_axis, y_axis, normal = tag_frame(tag_id)
        if float(normal @ (origin - center)) <= 0:
            continue
        uv = camera.project((T_camera_bucket @ np.r_[center, 1])[:3])[0]
        if not np.isfinite(uv).all():
            continue
        # Screen-space half extent from the projected sticker plus margin.
        half_diag_px = 0
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            point = center + sx * _OUTER_HALF_M * x_axis + sy * _OUTER_HALF_M * y_axis
            corner = camera.project((T_camera_bucket @ np.r_[point, 1])[:3])[0]
            if not np.isfinite(corner).all():
                half_diag_px = 0
                break
            half_diag_px = max(half_diag_px, float(np.linalg.norm(corner - uv)))
        pad = int(math.ceil(half_diag_px)) + 4
        if pad <= 4:
            continue
        u0 = max(0, int(uv[0]) - pad)
        u1 = min(width, int(uv[0]) + pad)
        v0 = max(0, int(uv[1]) - pad)
        v1 = min(height, int(uv[1]) + pad)
        if u1 <= u0 or v1 <= v0:
            continue
        roi = grid[v0:v1, u0:u1]
        finite = np.isfinite(roi).all(axis=2).ravel()
        rays = roi.reshape(-1, 3) @ T_bucket_camera[:3, :3].T
        denominator = rays @ normal
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = ((center - origin) @ normal) / denominator
        hit = origin + distance[:, None] * rays
        local_x = (hit - center) @ x_axis
        local_y = (hit - center) @ y_axis
        # A sticker is visible only before the opaque bucket surface.
        wall = np.minimum(_first_hit(origin, rays, RADIUS_M),
                          _first_hit(origin, rays, .12))
        visible = finite & (distance > 0) & (np.abs(local_x) <= _OUTER_HALF_M) & (
            np.abs(local_y) <= _OUTER_HALF_M) & (distance + .001 < wall)
        if not visible.any():
            continue
        bx = np.clip(np.rint((local_x[visible] / _OUTER_HALF_M + 1) * .5 *
                             (bitmap.shape[1] - 1)).astype(int),
                     0, bitmap.shape[1] - 1)
        by = np.clip(np.rint((1 - local_y[visible] / _OUTER_HALF_M) * .5 *
                             (bitmap.shape[0] - 1)).astype(int),
                     0, bitmap.shape[0] - 1)
        yy, xx = np.mgrid[v0:v1, u0:u1]
        image[yy.ravel()[visible], xx.ravel()[visible]] = bitmap[by, bx]
    if draw_handle:
        path = handle_mesh or default_handle_mesh()
        if path is not None:
            image = overlay_handle(image, camera, T_camera_bucket, path)
    return image


def default_handle_mesh():
    for root in (Path('/ws/src/legged_robot_mpc_controller/description/t800pro/bucket'),
                 Path(__file__).resolve().parents[2] /
                 'src/legged_robot_mpc_controller/description/t800pro/bucket'):
        path = root / 'bucket_handle.obj'
        if path.exists():
            return path
    return None


@lru_cache(maxsize=2)
def _handle_mesh(mesh_path):
    vertices, faces = [], []
    for line in Path(mesh_path).read_text().splitlines():
        if line.startswith('v '):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith('f '):
            faces.append([int(value.split('/')[0]) - 1 for value in line.split()[1:4]])
    return np.asarray(vertices), np.asarray(faces, dtype=np.int32)


def overlay_handle(image, camera, T_camera_bucket, mesh_path):
    """Occlude printed markers with the bucket's actual MuJoCo handle mesh."""
    vertices, faces = _handle_mesh(str(mesh_path))
    points = vertices @ T_camera_bucket[:3, :3].T + T_camera_bucket[:3, 3]
    projected = camera.project(points)
    mask = np.zeros(image.shape, np.uint8)
    for face in faces:
        triangle = projected[face]
        if np.isfinite(triangle).all():
            cv2.fillConvexPoly(mask, np.rint(triangle).astype(np.int32), 1)
    image = image.copy()
    image[mask != 0] = 75
    return image


def _validate_pose(T, camera_origin, T_base_camera):
    position = T[:3, 3]
    if not np.isfinite(T).all() or not np.isfinite(camera_origin).all():
        raise ValueError('APRILTAG_POSE_NOT_FINITE')
    distance = float(np.linalg.norm(position - camera_origin))
    if not .20 < distance < 3.0:
        raise ValueError('APRILTAG_POSE_OUT_OF_RANGE')
    # The estimate is expressed in the camera's base frame (the waist), whose
    # origin is above the bucket, so check the drop below the camera instead
    # of an absolute height.
    if not -.15 < (camera_origin[2] - position[2]) < 1.5:
        raise ValueError('APRILTAG_POSE_IMPLAUSIBLE')


def estimate(image, camera, T_base_camera, min_tags=2, max_rms_px=2.0):
    """Estimate an upright bucket from detected sticker corners only."""
    corners, ids = apriltag_pose.detect_markers(image, 'DICT_APRILTAG_16h5')
    if ids is None:
        raise ValueError('NO_APRILTAG')
    observations = []
    for corner, raw_id in zip(corners, np.asarray(ids).ravel()):
        tag_id = int(raw_id)
        if tag_id in TAG_IDS:
            observations.append((tag_id, np.asarray(corner, float).reshape(4, 2)))
    if len(observations) < min_tags:
        raise ValueError('INSUFFICIENT_APRILTAGS')
    observed = np.concatenate([corner for _, corner in observations])
    object_points = np.concatenate([tag_corners(tag_id)
                                    for tag_id, _ in observations])
    rays = camera.rays(observed)
    focal = .5 * (camera.c['A11'] + camera.c['A22'])
    K = np.array([[focal, 0, camera.c['u0']], [0, focal, camera.c['v0']],
                  [0, 0, 1.]])
    virtual = np.column_stack((focal * rays[:, 0] / rays[:, 2] + camera.c['u0'],
                               focal * rays[:, 1] / rays[:, 2] + camera.c['v0']))
    ok, rvec, tvec = cv2.solvePnP(object_points, virtual, K, None,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('APRILTAG_PNP_FAILED')
    T_base_bucket_seed = T_base_camera.copy()
    T_base_bucket_seed[:3, :3] = T_base_camera[:3, :3] @ cv2.Rodrigues(rvec)[0]
    T_base_bucket_seed[:3, 3] = (T_base_camera @ np.r_[tvec.ravel(), 1.])[:3]
    yaw = math.atan2(T_base_bucket_seed[1, 0], T_base_bucket_seed[0, 0])
    xyz = T_base_bucket_seed[:3, 3]
    T_camera_base = np.linalg.inv(T_base_camera)

    def project(values):
        rotation = Rotation.from_euler('z', values[0]).as_matrix()
        points_base = object_points @ rotation.T + values[1:]
        points_camera = points_base @ T_camera_base[:3, :3].T + T_camera_base[:3, 3]
        return camera.project(points_camera).reshape(-1)

    best = None
    for offset in np.arange(-math.pi, math.pi + 1e-9, math.pi / 8):
        initial = np.r_[yaw + offset, xyz]
        fit = least_squares(lambda values: project(values) - observed.reshape(-1),
                            initial, loss='soft_l1', f_scale=1.5, max_nfev=60)
        if not fit.success:
            continue
        residual = project(fit.x).reshape(-1, 2) - observed
        rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, fit.x)
        # The PnP seed is normally the right branch; skip the sweep once it
        # already explains the corners to well under one pixel.
        if best[0] < .35:
            break
    if best is None:
        raise ValueError('APRILTAG_POSE_FIT_FAILED')
    residual, values = best
    T_base_bucket = np.eye(4)
    T_base_bucket[:3, :3] = Rotation.from_euler('z', values[0]).as_matrix()
    T_base_bucket[:3, 3] = values[1:]
    _validate_pose(T_base_bucket, T_base_camera[:3, 3], T_base_camera)
    if not np.isfinite(residual) or residual > max_rms_px:
        raise ValueError('APRILTAG_REPROJECTION_ERROR')
    return dict(T_base_bucket=T_base_bucket,
                tag_ids=[tag_id for tag_id, _ in observations],
                reprojection_rms_px=residual,
                corners_px=observed.tolist())
