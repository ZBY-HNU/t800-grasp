"""Read-only AprilTag bucket pose estimate from calibrated camera images.

The tag-to-grasp transform must be measured for the actual bucket, tag size and
mounting. The result is a candidate, not a motion command or an accuracy
certificate.

Two entry points share one detector:

* ``detect_grasp`` takes a pinhole camera matrix (used by the synthetic
  validation and by any caller that already rectified its image).
* ``detect_grasp_fisheye`` takes the factory FishPoly model. It converts the
  detected corner pixels to rays with the same polynomial the rest of the
  vision module uses, solves PnP in a virtual pinhole built from those rays,
  then re-projects the tag through the FishPoly model for the acceptance
  residual. No image undistortion is needed, so the pose is expressed in the
  original camera optical frame.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DICTIONARY = 'DICT_APRILTAG_36h11'
DEFAULT_MIN_SIDE_PX = 12.0
DEFAULT_MAX_REPROJ_PX = 2.0
DEFAULT_MIN_DISTANCE_M = .20
DEFAULT_MAX_DISTANCE_M = 3.0


def _dictionary(name):
    value = getattr(cv2.aruco, name, None)
    if value is None:
        raise ValueError('UNKNOWN_TAG_DICTIONARY')
    return cv2.aruco.getPredefinedDictionary(value)


def _parameters():
    """Detector parameters, tolerant of the 4.5/4.7 API split.

    The tag is small in a 640x544 wide-angle frame: 80 mm at 1 m covers about
    18 px, below the default 0.03 perimeter rate (about 18 px of side). The
    lower rate keeps the far half of the approach visible, while subpixel
    corner refinement keeps the near pose from inheriting whole-pixel corners.
    """
    if hasattr(cv2.aruco, 'DetectorParameters'):
        params = cv2.aruco.DetectorParameters()
    else:                                                       # OpenCV < 4.7
        params = cv2.aruco.DetectorParameters_create()
    values = dict(minMarkerPerimeterRate=.01, maxMarkerPerimeterRate=4.,
                  polygonalApproxAccuracyRate=.05, errorCorrectionRate=.6,
                  cornerRefinementWinSize=5, cornerRefinementMaxIterations=30,
                  cornerRefinementMinAccuracy=.05)
    for key, value in values.items():
        if hasattr(params, key):
            setattr(params, key, value)
    if hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return params


def detect_markers(image, dictionary=DEFAULT_DICTIONARY, *, refinement=None):
    """Return (corners, ids) for every marker of the dictionary in ``image``."""
    dictionary = _dictionary(dictionary)
    parameters = _parameters()
    if refinement is not None:
        if refinement != 'apriltag':
            raise ValueError('UNKNOWN_CORNER_REFINEMENT')
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, _ = detector.detectMarkers(image)
    else:                                                       # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(
            image, dictionary, parameters=parameters)
    return corners, ids


def select_marker(corners, ids, tag_id):
    """The four corners of exactly one marker with ``tag_id``."""
    if ids is None:
        raise ValueError('TAG_NOT_UNIQUE_OR_MISSING')
    matches = np.flatnonzero(np.asarray(ids).ravel() == int(tag_id))
    if len(matches) != 1:
        raise ValueError('TAG_NOT_UNIQUE_OR_MISSING')
    return np.asarray(corners[int(matches[0])], dtype=float).reshape(4, 2)


def _object_points(tag_size_m):
    """Tag corners in the marker frame, in IPPE_SQUARE's required order.

    OpenCV's SOLVEPNP_IPPE_SQUARE requires exactly this order: top-left,
    top-right, bottom-right, bottom-left, with marker +y up and +z out of the
    printed face. The detected corner order follows the same convention.
    """
    s = tag_size_m / 2
    return np.array([[-s, s, 0.], [s, s, 0.], [s, -s, 0.], [-s, -s, 0.]], float)


def _validate_transform(matrix, error):
    T = np.asarray(matrix, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(error)
    R = T[:3, :3]
    if (np.max(np.abs(R.T @ R - np.eye(3))) > 1e-4 or
            np.linalg.det(R) <= 0 or
            np.max(np.abs(T[3] - [0., 0., 0., 1.])) > 1e-9):
        raise ValueError(error)
    return T


def _validate_tag(tag_size_m, T_tag_grasp):
    if not np.isfinite(tag_size_m) or not 0 < tag_size_m < .5:
        raise ValueError('INVALID_TAG_SIZE')
    return _validate_transform(T_tag_grasp, 'INVALID_CALIBRATION')


def _pnp_all(image_points, camera_matrix, tag_size_m):
    """Every IPPE solution, best reprojection first.

    A planar square has a second, mirrored pose that fits the same corners
    almost as well; near a fronto-parallel view the two differ by tens of
    degrees and, through the tag's 0.36 m lever arm to the grasp point, by up
    to 100 mm. Returning both lets the temporal gate pick the one that repeats
    across frames instead of trusting one noisy reprojection comparison.
    """
    object_points = _object_points(tag_size_m)
    K = np.asarray(camera_matrix, dtype=float)
    ok, rvecs, tvecs, residuals = cv2.solvePnPGeneric(
        object_points, image_points, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or len(rvecs) == 0:
        raise ValueError('INVALID_TAG_POSE')
    solutions = []
    for rvec, tvec in zip(rvecs, tvecs):
        tvec = np.asarray(tvec, float).ravel()
        if not np.isfinite(tvec).all() or tvec[2] <= 0:
            continue
        T_camera_tag = np.eye(4)
        T_camera_tag[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_camera_tag[:3, 3] = tvec
        reproj, _ = cv2.projectPoints(object_points, rvec, tvec, K, None)
        residual = float(np.sqrt(np.mean(np.sum(
            (reproj.reshape(4, 2) - image_points) ** 2, axis=1))))
        solutions.append((T_camera_tag, residual))
    if not solutions:
        raise ValueError('INVALID_TAG_POSE')
    solutions.sort(key=lambda item: item[1])
    return solutions


def _pnp(image_points, camera_matrix, tag_size_m):
    return _pnp_all(image_points, camera_matrix, tag_size_m)[0]


def _side_px(image_points):
    edges = np.linalg.norm(np.roll(image_points, -1, axis=0) - image_points, axis=1)
    return float(np.mean(edges))


def _orthonormal_frame(x, z):
    """Right-handed, orthonormal frame from the tag x axis and face normal.

    Measured mount vectors are never exactly orthogonal and never exactly unit
    length. Up to 5 degrees of misalignment is corrected by projecting x onto
    the plane normal to z, and the correction is reported so a mount that was
    typed wrong by tens of degrees still fails instead of being silently
    rotated.
    """
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    if x.shape != (3,) or z.shape != (3,):
        raise ValueError('INVALID_TAG_MOUNT')
    nx, nz = np.linalg.norm(x), np.linalg.norm(z)
    if nx < 1e-9 or nz < 1e-9:
        raise ValueError('INVALID_TAG_MOUNT')
    x, z = x / nx, z / nz
    sine = float(np.linalg.norm(np.cross(x, z)))
    if sine < 1e-9 or abs(float(x @ z)) > math.sin(math.radians(5.0)):
        raise ValueError('INVALID_TAG_MOUNT')
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    orthogonal = np.cross(y, z)
    correction = math.degrees(math.acos(max(-1., min(1., float(orthogonal @ x)))))
    return np.column_stack((orthogonal, y, z)), correction


def load_config(path):
    """Load and validate an AprilTag bucket configuration.

    The mount is either the measured ``T_tag_grasp`` (grasp frame -> tag frame)
    or ``mount`` vectors plus the trained CAD's ``T_bucket_grasp``. The latter
    builds ``T_bucket_tag`` from ``tag_center_in_bucket_m``,
    ``tag_x_in_bucket`` and ``tag_normal_in_bucket``; every field is recorded
    and returned so the status can show which mounting was used.
    """
    path = Path(path)
    config = json.loads(path.read_text())
    tag_size_m = float(config['tag_size_m'])
    if not 0 < tag_size_m < .5:
        raise ValueError('INVALID_TAG_SIZE')
    tag_id = int(config.get('tag_id', 0))
    dictionary = str(config.get('dictionary', DEFAULT_DICTIONARY))
    if not hasattr(cv2.aruco, dictionary):
        raise ValueError('UNKNOWN_TAG_DICTIONARY')
    if 'T_tag_grasp' in config:
        T_tag_grasp = np.asarray(config['T_tag_grasp'], float)
        _validate_tag(tag_size_m, T_tag_grasp)
        mounting = 'T_tag_grasp'
        measured = bool(config.get('measured', False))
        detail = None
    else:
        mount = config['mount']
        T_bucket_grasp = _validate_transform(config.get('T_bucket_grasp'),
                                             'INVALID_BUCKET_GRASP')
        center = np.asarray(mount['tag_center_in_bucket_m'], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError('INVALID_TAG_MOUNT')
        R, correction = _orthonormal_frame(mount['tag_x_in_bucket'],
                                           mount['tag_normal_in_bucket'])
        T_bucket_tag = np.eye(4)
        T_bucket_tag[:3, :3] = R
        T_bucket_tag[:3, 3] = center
        T_tag_grasp = np.linalg.inv(T_bucket_tag) @ T_bucket_grasp
        mounting = 'mount_vectors'
        measured = bool(config.get('measured', False))
        detail = dict(tag_center_in_bucket_m=[float(v) for v in center],
                      tag_x_in_bucket=[float(v) for v in R[:, 0]],
                      tag_normal_in_bucket=[float(v) for v in R[:, 2]],
                      mount_orthogonalization_deg=round(correction, 3),
                      T_bucket_tag=T_bucket_tag.tolist())
    return dict(source=str(path), tag_id=tag_id, dictionary=dictionary,
                tag_size_m=tag_size_m, T_tag_grasp=T_tag_grasp,
                mounting=mounting, measured=measured, detail=detail,
                metric_accuracy_verified=bool(config.get('metric_accuracy_verified', False)),
                bail_assumed_up=bool(config.get('bail_assumed_up', True)),
                notes=config.get('notes'))


def detect_grasp(image, camera_matrix, tag_size_m, T_tag_grasp, tag_id=0,
                 dictionary=DEFAULT_DICTIONARY, min_side_px=0., max_reproj_px=2.0,
                 min_distance_m=0., max_distance_m=np.inf):
    """Tag pose from a pinhole image; returns tag, grasp and residuals."""
    G = _validate_tag(tag_size_m, T_tag_grasp)
    corners, ids = detect_markers(image, dictionary)
    image_points = select_marker(corners, ids, tag_id)
    if _side_px(image_points) < min_side_px:
        raise ValueError('TAG_TOO_SMALL')
    T_camera_tag, residual = _pnp(image_points, camera_matrix, tag_size_m)
    distance = float(np.linalg.norm(T_camera_tag[:3, 3]))
    if distance < min_distance_m or distance > max_distance_m:
        raise ValueError('TAG_DISTANCE_OUT_OF_RANGE')
    if residual > max_reproj_px:
        raise ValueError('TAG_REPROJECTION_ERROR')
    return dict(tag_id=int(tag_id),
                T_camera_tag=T_camera_tag,
                T_camera_grasp=T_camera_tag @ G,
                reprojection_rms_px=residual,
                virtual_reprojection_rms_px=residual,
                distance_m=distance,
                side_px=_side_px(image_points),
                corners_px=image_points)


def _rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def refine_upright(T_base_camera, camera, image_points, tag_size_m,
                   T_camera_tag_guess, max_iterations=12, T_bucket_tag=None):
    """Re-solve the tag pose with the bucket's upright mounting as a constraint.

    A small planar tag at a shallow incidence does not pin all six degrees of
    freedom: free PnP trades a few degrees of tilt for depth, and through the
    0.36 m lever arm to the grasp point that shows up as centimetres. But the
    tag is rigidly mounted on an upright bucket. Its measured ``T_bucket_tag``
    fixes the tag normal and offset, including a vertical inner-wall mount.
    That leaves four unknowns (bucket yaw + translation), which the four corners
    over-determine. The refinement
    is a Gauss-Newton fit over exactly those four, started from the branch
    PnP already selected, with the production FishPoly projection in the
    residual.

    Returns ``(T_base_tag, residual_px, yaw_rad)``. A large residual means the
    upright assumption does not explain the image; the caller refuses the
    frame rather than publishing a pose it cannot defend.
    """
    object_points = _object_points(tag_size_m)
    mount = (np.eye(4) if T_bucket_tag is None else
             _validate_transform(T_bucket_tag, 'INVALID_TAG_MOUNT'))
    # base <- bucket, from the (camera <- tag) guess and known rigid mount
    T_base_tag_guess = T_base_camera @ T_camera_tag_guess
    T_base_bucket_guess = T_base_tag_guess @ np.linalg.inv(mount)
    x_axis = T_base_bucket_guess[:3, 0]
    yaw = math.atan2(x_axis[1], x_axis[0])
    parameters = np.r_[yaw, T_base_bucket_guess[:3, 3]]

    T_camera_base = np.linalg.inv(T_base_camera)

    def project(state):
        T = np.eye(4)
        T[:3, :3] = _rotation_z(state[0])
        T[:3, 3] = state[1:4]
        corners = (T_camera_base @ T @ mount @
                   np.column_stack((object_points, np.ones(4))).T).T[:, :3]
        return np.asarray(camera.project(corners), float)

    observed = np.asarray(image_points, float).reshape(4, 2)
    damping = 1e-3
    step = np.array([1e-4, 1e-5, 1e-5, 1e-5])
    for _ in range(max_iterations):
        base = project(parameters)
        if not np.isfinite(base).all():
            raise ValueError('TAG_OUTSIDE_CALIBRATED_VIEW')
        residual = (base - observed).ravel()
        jacobian = np.empty((8, 4))
        for index in range(4):
            perturbed = parameters.copy()
            perturbed[index] += step[index]
            jacobian[:, index] = (project(perturbed) - base).ravel() / step[index]
        normal = jacobian.T @ jacobian + damping * np.eye(4)
        try:
            delta = np.linalg.solve(normal, -jacobian.T @ residual)
        except np.linalg.LinAlgError:
            raise ValueError('TAG_REFINEMENT_FAILED')
        parameters += delta
        if np.linalg.norm(delta[:1]) < 1e-6 and np.linalg.norm(delta[1:]) < 1e-6:
            break
    projected = project(parameters)
    if not np.isfinite(projected).all():
        raise ValueError('TAG_OUTSIDE_CALIBRATED_VIEW')
    residual = float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=1))))
    T_base_bucket = np.eye(4)
    T_base_bucket[:3, :3] = _rotation_z(parameters[0])
    T_base_bucket[:3, 3] = parameters[1:4]
    T_base_tag = T_base_bucket @ mount
    return T_base_tag, residual, float(parameters[0])


def _virtual_pinhole(camera):
    """Focal length and principal point for the ray-to-pinhole conversion."""
    c = getattr(camera, 'c', {})
    focal = .5 * (float(c['A11']) + float(c['A22']))
    return focal, np.array([float(c['u0']), float(c['v0'])])


def detect_grasp_fisheye(image, camera, tag_size_m, T_tag_grasp, tag_id=0,
                         dictionary=DEFAULT_DICTIONARY,
                         min_side_px=DEFAULT_MIN_SIDE_PX,
                         max_reproj_px=DEFAULT_MAX_REPROJ_PX,
                         min_distance_m=DEFAULT_MIN_DISTANCE_M,
                         max_distance_m=DEFAULT_MAX_DISTANCE_M):
    """Tag pose under the factory FishPoly model, without undistorting.

    The four detected corners are turned into rays by the same calibrated
    polynomial ``geometry.FishPoly.rays`` that the depth stages use. A virtual
    pinhole (focal from the factory A11/A22, principal point from u0/v0)
    expresses those rays as image coordinates, PnP runs there, and the pose is
    accepted only after the marker corners re-project through the real
    FishPoly model within ``max_reproj_px``. That last check is what catches a
    bad ray conversion or a wrong intrinsic: a pose that fits the virtual
    pinhole but not the fisheye is not a pose this camera measured.
    """
    G = _validate_tag(tag_size_m, T_tag_grasp)
    if not all(hasattr(camera, name) for name in ('rays', 'project', 'c')):
        raise ValueError('INVALID_FISHEYE_CAMERA')
    corners, ids = detect_markers(image, dictionary)
    image_points = select_marker(corners, ids, tag_id)
    side = _side_px(image_points)
    if side < min_side_px:
        raise ValueError('TAG_TOO_SMALL')
    try:
        rays = np.asarray(camera.rays(image_points), float)
    except ValueError:
        raise ValueError('TAG_OUTSIDE_CALIBRATED_VIEW')
    if rays.shape != (4, 3) or not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0):
        raise ValueError('TAG_BEHIND_CAMERA')
    focal, principal = _virtual_pinhole(camera)
    pinhole_points = np.column_stack((focal * rays[:, 0] / rays[:, 2] + principal[0],
                                      focal * rays[:, 1] / rays[:, 2] + principal[1]))
    K_virtual = np.array([[focal, 0., principal[0]],
                          [0., focal, principal[1]],
                          [0., 0., 1.]])
    object_points = _object_points(tag_size_m)
    solutions = []
    distance_rejected = residual_rejected = False
    for T_camera_tag, virtual_residual in _pnp_all(pinhole_points, K_virtual,
                                                   tag_size_m):
        distance = float(np.linalg.norm(T_camera_tag[:3, 3]))
        if distance < min_distance_m or distance > max_distance_m:
            distance_rejected = True
            continue
        corners_camera = (T_camera_tag @
                          np.column_stack((object_points, np.ones(4))).T).T[:, :3]
        projected = np.asarray(camera.project(corners_camera), float)
        if projected.shape != (4, 2) or not np.isfinite(projected).all():
            residual_rejected = True
            continue
        residual = float(np.sqrt(np.mean(np.sum((projected - image_points) ** 2,
                                                axis=1))))
        if residual > max_reproj_px:
            residual_rejected = True
            continue
        solutions.append(dict(tag_id=int(tag_id),
                              T_camera_tag=T_camera_tag,
                              T_camera_grasp=T_camera_tag @ G,
                              reprojection_rms_px=residual,
                              virtual_reprojection_rms_px=virtual_residual,
                              distance_m=distance,
                              side_px=side,
                              corners_px=image_points))
    if not solutions:
        if residual_rejected:
            raise ValueError('TAG_REPROJECTION_ERROR')
        if distance_rejected:
            raise ValueError('TAG_DISTANCE_OUT_OF_RANGE')
        raise ValueError('INVALID_TAG_POSE')
    solutions.sort(key=lambda item: item['reprojection_rms_px'])
    solutions[0]['alternatives'] = solutions[1:]
    return solutions[0]
