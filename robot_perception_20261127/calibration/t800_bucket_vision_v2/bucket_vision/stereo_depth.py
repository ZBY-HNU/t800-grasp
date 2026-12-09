"""Dense stereo bucket depth through the calibrated FishPoly chain. Read-only.

SGBM runs on the vendor-rectified pair; every rectified pixel is mapped back to
its raw pixels in both eyes through the same remap tables ``stereo.py`` builds,
so the 3-D points come from the same calibrated rays as the sparse matcher -
only the correspondence source differs. The cloud then goes through the exact
gates of the LiDAR path in ``geometry.fit_grasp``.

No ROS publishers exist here. The output is a candidate localization of the
same kind the LiDAR path produces, not a grasp-ready target: the dense cloud
improves spatial coverage at close range where the dToF returns are sparse, but
it does not verify hand-eye accuracy and is bounded by the ~5 cm stereo
baseline's depth resolution (about 3.7 cm per disparity pixel at 0.7 m).
"""
import cv2
import numpy as np

from .geometry import transform, fit_grasp

# Same ray gates as stereo.Stereo.triangulate, kept as shared constants so the
# dense path cannot quietly diverge from the reviewed sparse one.
ANGLE_MIN_RAD = .012
GAP_MAX_M = .005
REPROJECTION_MAX_PX = 1.
MIN_RANGE_M, MAX_RANGE_M = .25, 4.
# fit_grasp itself only checks its 45-point LiDAR-density gate; a dense stereo
# frame that dropped to a few hundred scattered matches must not be treated as
# a cloud. Measured on hardware 2026-10-16: healthy close-range frames carry
# 8-16k triangulated points inside the detection box.
MIN_POINTS = 200


def disparity_range(stereo, min_depth=.30, block=16):
    """numDisparities covering min_depth to infinity for this baseline.

    Disparity is f*baseline/depth; zeros in SGBM need the actual search range,
    and OpenCV wants a multiple of 16. Measured bucket depth 0.4-1.5 m maps to
    8-33 px at 640x544 and 17-66 px at 1280x1088, so a 0.30 m floor leaves the
    whole working range matched while keeping the search cheap.
    """
    baseline = float(np.linalg.norm(
        stereo.transforms[1][:3, 3]-stereo.transforms[0][:3, 3]))
    focal = float(stereo.projections[0][0, 0])
    return int(min(256, max(32, np.ceil(focal*baseline/min_depth/block)*block)))


def rect_box(stereo, box, pad=8):
    """Bounding box in rectified coordinates of a raw-pixel detection box.

    The vendor rectification moves content by tens of pixels (measured 2026-10-16:
    a raw pixel at (614,716) sits at (561,784) rectified), so sampling the
    rectified grid with raw coordinates selects the wrong region - at close
    range the box would land on the wall above the bucket. The raw box maps to
    a smooth quadrilateral in rectified space; its bounding box is a superset
    that fit_grasp's own raw-coordinate box filter then trims exactly.

    The result is intersected with the rectified frame: raw content near the
    image bottom can map wholly below it (the vendor crop keeps only rays valid
    in both eyes, and 2026-10-16 a level-head close placement put every corner
    at rect y 574-695 against a 544-high frame). An empty intersection raises
    its own gate instead of producing an inverted index range the sampler would
    crash on, and a partial overlap returns just the overlapping strip.
    """
    corners = np.array([[box[0], box[1]], [box[2], box[1]],
                        [box[0], box[3]], [box[2], box[3]]])
    rect = np.array([stereo.rectified_pixel(corner, 0) for corner in corners])
    height, width = stereo.size[1], stereo.size[0]
    x0 = int(np.floor(rect[:, 0].min()-pad))
    y0 = int(np.floor(rect[:, 1].min()-pad))
    x1 = int(np.ceil(rect[:, 0].max()+pad))
    y1 = int(np.ceil(rect[:, 1].max()+pad))
    x0, x1 = max(0, x0), min(width-1, x1)
    y0, y1 = max(0, y0), min(height-1, y1)
    if x0 > x1 or y0 > y1:
        raise ValueError('STEREO_BOX_OUTSIDE_RECTIFIED')
    return x0, y0, x1, y1


def dense_disparity(stereo, left, right, num_disparities=None, block=5):
    """Subpixel disparity of the rectified pair; returns (rectified, disparity).

    blockSize 5 keeps the close-range wall and the thin bail from blending into
    the background; left-right consistency (disp12MaxDiff=1) removes the
    mismatches that would otherwise triangulate into scattered outliers.
    """
    rectified = stereo.rectify(left, right)
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            for image in rectified]
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities or disparity_range(stereo),
        blockSize=block, P1=8*block*block, P2=32*block*block,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
        speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(gray[0], gray[1]).astype(np.float32)/16.
    return rectified, disparity


def triangulate_rays(stereo, raw0, raw1):
    """Vectorized closest-approach triangulation of raw pixel correspondences.

    Solves the same two-ray least-squares problem as ``Stereo.triangulate`` in
    closed form (identical result; verified per-point against the lstsq path in
    the tests) and applies the same gates: depth ahead of both cameras within
    4 m, ray angle above 0.012 rad, closest approach within 5 mm, and the
    midpoint reprojecting within 1 px of both selected pixels.
    """
    raw0 = np.asarray(raw0, float).reshape(-1, 2)
    raw1 = np.asarray(raw1, float).reshape(-1, 2)
    poses = [np.linalg.inv(T) for T in stereo.transforms]
    origins = [T[:3, 3] for T in poses]
    if len(raw0) == 0:
        empty = np.zeros(0)
        return dict(point=np.zeros((0, 3)), valid=np.zeros(0, bool),
                    gap_m=empty, angle_rad=empty, ray_lengths=np.zeros((0, 2)))
    # The factory rotations are rounded and not exactly orthonormal (measured
    # |R1 r|-1 = 3e-7), so normalize: the closed-form minimizer below assumes
    # unit directions; the ray itself is unchanged by re-parametrization.
    directions = []
    for T, camera, uv in zip(poses, stereo.cameras, (raw0, raw1)):
        d = camera.rays(uv)@T[:3, :3].T
        directions.append(d/np.linalg.norm(d, axis=1, keepdims=True))
    d0, d1 = directions
    w0 = origins[0]-origins[1]
    b = np.sum(d0*d1, axis=1)
    d, e = np.sum(d0*w0, axis=1), np.sum(d1*w0, axis=1)
    denom = 1.-b*b
    s0 = np.divide(b*e-d, denom, out=np.full_like(denom, np.nan), where=denom > 1e-9)
    s1 = np.divide(e-b*d, denom, out=np.full_like(denom, np.nan), where=denom > 1e-9)
    nearest0 = origins[0]+s0[:, None]*d0
    nearest1 = origins[1]+s1[:, None]*d1
    point = (nearest0+nearest1)/2
    gap = np.linalg.norm(nearest0-nearest1, axis=1)
    angle = np.arccos(np.clip(b, -1, 1))
    range_m = np.linalg.norm(point, axis=1)
    valid = (np.isfinite(point).all(axis=1) & (s0 > 0) & (s1 > 0) &
             (s0 <= MAX_RANGE_M) & (s1 <= MAX_RANGE_M) &
             (angle >= ANGLE_MIN_RAD) & (gap <= GAP_MAX_M) &
             (range_m >= MIN_RANGE_M) & (range_m <= MAX_RANGE_M))
    # Reproject the midpoint into both eyes; a correspondence whose triangle
    # does not land back on the selected pixels is not that pixel's depth.
    for side, raw in ((0, raw0), (1, raw1)):
        projected = stereo.cameras[side].project(
            transform(stereo.transforms[side], point))
        error = np.linalg.norm(projected-raw, axis=1)
        valid &= np.isfinite(error) & (error <= REPROJECTION_MAX_PX)
    return dict(point=point, valid=valid, gap_m=gap, angle_rad=angle,
                ray_lengths=np.column_stack((s0, s1)))


def _match_right(stereo, yy, xx, d):
    """Raw left/right pixels for rectified samples (yy, xx) with disparity d.

    Left raw pixel comes straight from the left remap table; the right raw
    pixel is looked up at the fractional rectified column xx-d, bilinear in
    the right remap table (both components; one column step moves v by <1 px).
    Samples whose right column leaves the stored table are dropped together.
    """
    raw0 = np.column_stack((stereo.maps[0][0][yy, xx], stereo.maps[0][1][yy, xx]))
    xf = xx.astype(np.float64)-d
    xl = np.floor(xf).astype(int)
    inside = (xl >= 0) & (xl+1 < stereo.maps[1][0].shape[1])
    yy, xx, raw0, xf, xl = yy[inside], xx[inside], raw0[inside], xf[inside], xl[inside]
    frac = xf-xl
    map_u, map_v = stereo.maps[1][0], stereo.maps[1][1]
    raw1 = np.column_stack((
        map_u[yy, xl]*(1-frac)+map_u[yy, xl+1]*frac,
        map_v[yy, xl]*(1-frac)+map_v[yy, xl+1]*frac))
    return yy, xx, raw0, raw1


def depth_cloud(stereo, left, right, box, pad=8, min_depth=.30, block=5,
                disparity=None):
    """Triangulated cloud of the detection box through the calibrated chain.

    Returns points in the sensor (lidar) frame, the raw left pixels they were
    triangulated from, and diagnostics. ``disparity`` may carry a precomputed
    map so callers that want both a preview and a localization pay SGBM once.
    """
    search = disparity_range(stereo, min_depth)
    if disparity is None:
        rectified, disparity = dense_disparity(stereo, left, right, search, block)
    x0, y0, x1, y1 = rect_box(stereo, box, pad)
    yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
    d = disparity[yy, xx]
    keep = d > .5
    yy, xx, d = yy[keep], xx[keep], d[keep]
    yy, xx, raw0, raw1 = _match_right(stereo, yy, xx, d)
    triangulated = triangulate_rays(stereo, raw0, raw1)
    valid = triangulated['valid']
    return dict(points=triangulated['point'][valid], uv=raw0[valid],
                rect_uv=np.column_stack((xx, yy))[valid],
                disparity=d[valid], gap_m=triangulated['gap_m'][valid],
                angle_rad=triangulated['angle_rad'][valid],
                samples=int(len(d)), matched=int(valid.sum()),
                search_px=search)


def depth_map(stereo, left, right, step=2, min_depth=.30, block=5, disparity=None):
    """Full-view metric depth of the pair, subsampled for live previews.

    One depth value per sampled rectified pixel, triangulated through the same
    gates as ``depth_cloud`` and written back onto the raw left-image grid at
    the raw pixel its ray belongs to (far-to-near, so the nearest surface wins,
    matching ``stereo_annotate.depth_image``'s convention). ``step`` trades
    resolution for CPU: 2 keeps the close-range bucket covered at 640x544 while
    cutting the ray work fourfold. Everything invalid stays NaN - the map never
    interpolates across unmatched regions.

    Returns the raw-grid depth image plus the accepted samples' raw pixels and
    ranges (both descriptive; this function produces no grasp candidate).
    """
    search = disparity_range(stereo, min_depth)
    if disparity is None:
        rectified, disparity = dense_disparity(stereo, left, right, search, block)
    height, width = disparity.shape
    yy, xx = np.mgrid[0:height:step, 0:width:step]
    d = disparity[yy, xx]
    keep = d > .5
    yy, xx, d = yy[keep], xx[keep], d[keep]
    yy, xx, raw0, raw1 = _match_right(stereo, yy, xx, d)
    triangulated = triangulate_rays(stereo, raw0, raw1)
    valid = triangulated['valid']
    origin0 = np.linalg.inv(stereo.transforms[0])[:3, 3]
    points = triangulated['point'][valid]
    ranges = np.linalg.norm(points-origin0, axis=1)
    uv = raw0[valid]
    depth = np.full((stereo.size[1], stereo.size[0]), np.nan, np.float32)
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    u, v, ranges = u[inside], v[inside], ranges[inside]
    order = np.argsort(-ranges)
    depth[v[order], u[order]] = ranges[order]
    return dict(depth=depth, uv=uv[inside], ranges=ranges,
                matched=int(valid.sum()), samples=int(len(d)), search_px=search,
                sample_step=int(step))


def fit_stereo(stereo, calibration, left, right, box, keypoint, up,
               min_depth=.30, block=5, disparity=None):
    """Dense-stereo counterpart of geometry.fit_grasp for one detection.

    Returns the same fields as fit_grasp (point in the sensor frame, radius,
    residual, anchor, keypoint association) plus stereo diagnostics. Raises
    ValueError with a state name on every rejection, exactly like fit_grasp.
    """
    cloud = depth_cloud(stereo, left, right, box, min_depth=min_depth,
                        block=block, disparity=disparity)
    if cloud['matched'] < MIN_POINTS:
        raise ValueError('INSUFFICIENT_STEREO_DEPTH')
    # Project through the camera the same way node.py does for the LiDAR cloud:
    # fit_grasp's box membership and coverage stats are defined on projected
    # raw pixels, not on the sampled rectified ones. The camera must match the
    # working resolution: Calibration always carries the 640x544 intrinsics,
    # while Stereo loads cam_{side}_{width}_{height} for the given size (at
    # 1280x1088 the two differ by a factor of two in focal length).
    camera = stereo.cameras[0]
    uv = camera.project(transform(calibration.T_camera_lidar, cloud['points']))
    grasp = fit_grasp(cloud['points'], uv, box, keypoint,
                      camera, calibration.T_camera_lidar, up)
    grasp.update(depth_source='stereo_sgbm', stereo_points=cloud['matched'],
                 stereo_samples=cloud['samples'],
                 stereo_search_px=cloud['search_px'],
                 stereo_gap_median_m=float(np.median(cloud['gap_m'])))
    return grasp


def locate(stereo, calibration, head_q, left, right, box, keypoint,
           min_depth=.30, block=5, disparity=None):
    """Full localization: sensor-frame fit plus LINK_WAIST_YAW transform.

    Mirrors node.Pipeline.process field names so a caller can swap depth
    sources: ``sensor_point`` (lidar frame) and ``point`` (waist frame) plus
    the geometric diagnostics. ``head_q`` is the two head joints collected by
    the caller under its own freshness rules; this function trusts them.
    """
    T = calibration.base_from_lidar(head_q)
    up = T[:3, :3].T@np.array([0., 0., 1.])
    grasp = fit_stereo(stereo, calibration, left, right, box, keypoint, up,
                       min_depth=min_depth, block=block, disparity=disparity)
    point = grasp.pop('point')
    grasp.pop('up')
    grasp.update(point=transform(T, point).tolist(), sensor_point=point.tolist(),
                 frame_id=calibration.base_frame,
                 candidate_only=True, grasp_ready=False)
    return grasp
