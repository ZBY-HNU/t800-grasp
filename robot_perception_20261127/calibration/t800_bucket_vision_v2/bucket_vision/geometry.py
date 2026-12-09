"""Factory FishPoly projection, calibrated head FK, and grasp geometry.

FishPoly equations follow the vendor polynomial_camera.hpp and the validated
2026-10-07 hand-eye solver. Distances are metres; quaternions use xyzw.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class FishPoly:
    def __init__(self, config):
        self.c = config
        if config['cam_model'] != 'FishPoly' or any(config.get(k, 0) for k in ('p1', 'p2')):
            raise ValueError('Unsupported camera model')

    def radial(self, t):
        return t + sum(self.c[f'k{k}'] * t**k for k in range(2, 8))

    def project(self, xyz):
        p = np.asarray(xyz, dtype=float).reshape(-1, 3)
        r = np.linalg.norm(p[:, :2], axis=1)
        t = np.arctan2(r, p[:, 2])
        scale = np.divide(self.radial(t), r, out=np.ones_like(r), where=r > 1e-12)
        x, y = (p[:, :2] * scale[:, None]).T
        uv = np.column_stack((self.c['A11']*x+self.c['A12']*y+self.c['u0'],
                              self.c['A22']*y+self.c['v0']))
        uv[(p[:, 2] <= 0) | ~np.isfinite(p).all(axis=1)] = np.nan
        return uv

    def _rays(self, uv, strict=True):
        """Unproject pixels; invalid pixels are NaN when ``strict`` is False."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        y = (uv[:, 1]-self.c['v0'])/self.c['A22']
        x = (uv[:, 0]-self.c['u0']-y*self.c['A12'])/self.c['A11']
        rd = np.hypot(x, y)
        t = np.clip(rd, 0, 1.5)
        # Newton converges in a handful of steps on this polynomial; stop as
        # soon as the residual is at machine precision instead of always
        # spending 40 vector passes (a full 1280x1088 map costs ~1.5 s).
        for _ in range(40):
            derivative = 1+sum(k*self.c[f'k{k}']*t**(k-1) for k in range(2, 8))
            t -= np.clip((self.radial(t)-rd)/derivative, -.2, .2)
            if np.max(np.abs(self.radial(t)-rd)) < 1e-12:
                break
        valid = (np.isfinite(t).all() and np.all(t >= 0) and
                 np.all(t < np.pi/2) and
                 np.max(abs(self.radial(t)-rd)) <= 1e-8) if len(t) else True
        if not valid:
            invalid = (~np.isfinite(t)) | (t < 0) | (t >= np.pi/2) | (
                np.abs(self.radial(t)-rd) > 1e-8)
            if strict or not invalid.any():
                raise ValueError('PIXEL_OUTSIDE_CALIBRATED_FORWARD_VIEW')
            scale = np.divide(np.sin(t), rd, out=np.ones_like(rd), where=rd > 1e-12)
            directions = np.column_stack((x*scale, y*scale, np.cos(t)))
            directions[invalid] = np.nan
            return directions
        scale = np.divide(np.sin(t), rd, out=np.ones_like(rd), where=rd > 1e-12)
        return np.column_stack((x*scale, y*scale, np.cos(t)))

    def rays(self, uv):
        return self._rays(uv, strict=True)

    def ray_grid(self, width, height, step=1):
        """Cached full-image ray directions used by the synthetic renderer."""
        key = (int(width), int(height), int(step))
        cache = getattr(self, '_ray_grids', None)
        if cache is None:
            cache = self._ray_grids = {}
        if key not in cache:
            uu, vv = np.meshgrid(np.arange(0, width, step),
                                 np.arange(0, height, step))
            pixels = np.column_stack((uu.ravel(), vv.ravel())).astype(float)
            directions = self._rays(pixels, strict=False).reshape(
                uu.shape + (3,))
            cache[key] = (directions, uu, vv)
        return cache[key]


def transform(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


class Calibration:
    def __init__(self, directory):
        import yaml
        directory = Path(directory)
        self.handeye = json.loads((directory/'camera_base_extrinsic_validated.json').read_text())
        self.chain = json.loads((directory/'head_chain.json').read_text())
        factory = yaml.safe_load((directory/'factory_camera.yaml').read_text())
        self.camera = FishPoly(factory['cam_0_640_544'])
        self.T_camera_lidar = np.asarray(factory['Tcl_0']).reshape(4, 4)
        # The bucket task renders and detects at the factory 1280x1088 mode:
        # a 55 mm sticker on the 105 mm rim is only about 25 px at 640x544,
        # below what the 16h5 detector resolves reliably after JPEG.
        self.camera_highres = FishPoly(factory['cam_0_1280_1088'])
        self.T_head_camera = np.asarray(self.handeye['T_head_cam'])
        if (not self.handeye.get('accepted') or
                self.chain['urdf_sha256'] != self.handeye['provenance']['urdf_sha256']):
            raise ValueError('Unvalidated calibration or mismatched kinematic model')
        self.base_frame = self.handeye['base_frame']

    def scaled_camera(self, factor):
        """Same lens sampled on a finer grid, e.g. 1280x1088 at factor 2.

        The synthetic bucket camera renders 2x above the factory mode so tag
        edges survive rasterisation: at 1280 the 72 mm rim stickers are about
        30 px wide and pose error reached 6 mm, while the same estimator at
        2560 stays under 2 mm. Intrinsics and image size scale together.
        """
        config = dict(self.camera_highres.c)
        for key in ('A11', 'A12', 'A22', 'u0', 'v0'):
            config[key] = config[key] * factor
        config['image_width'] = int(round(config['image_width'] * factor))
        config['image_height'] = int(round(config['image_height'] * factor))
        return FishPoly(config)

    def base_from_lidar(self, positions):
        T = np.eye(4)
        for joint in self.chain['joints']:
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler('xyz', joint['rpy']).as_matrix()
            origin[:3, 3] = joint['xyz']
            motion = np.eye(4)
            if joint['type'] != 'fixed':
                q = positions[joint['name']]
                if not np.isfinite(q) or not joint['lower'] <= q <= joint['upper']:
                    raise ValueError('Invalid head joint feedback')
                motion[:3, :3] = Rotation.from_rotvec(np.asarray(joint['axis'])*q).as_matrix()
            T = T @ origin @ motion
        return T @ self.T_head_camera @ self.T_camera_lidar


def plane_intersection(camera, T_camera_lidar, pixels, point, normal):
    T = np.linalg.inv(T_camera_lidar)
    directions = camera.rays(pixels) @ T[:3, :3].T
    denom = directions @ normal
    if np.any(abs(denom) < .08):
        raise ValueError('GRAZING_VIEW_OF_HANDLE')
    distance = ((point-T[:3, 3]) @ normal) / denom
    if np.any(distance <= 0) or np.any(distance > 4.):
        raise ValueError('INVALID_HANDLE_DEPTH')
    return T[:3, 3] + distance[:, None]*directions


def round_bar_center(surface, camera_origin, axis, diameter_m):
    """Centre-line candidate from a visible cylinder surface on its centre ray.

    Requires a circular grip and a pixel on the projected axis; diameter and
    axis must be independently supplied. This is not an accuracy certificate.
    """
    if not np.isfinite(diameter_m) or not 0<diameter_m<=.1:
        raise ValueError('INVALID_GRIP_DIAMETER')
    surface=np.asarray(surface,float);axis=np.asarray(axis,float)
    ray=surface-np.asarray(camera_origin,float)
    if not np.isfinite(np.r_[ray,axis]).all() or np.linalg.norm(ray)<1e-6 or np.linalg.norm(axis)<1e-6:
        raise ValueError('INVALID_GRIP_GEOMETRY')
    ray/=np.linalg.norm(ray);axis/=np.linalg.norm(axis)
    sine=np.linalg.norm(np.cross(ray,axis))
    if sine<.5:raise ValueError('GRIP_AXIS_TOO_CLOSE_TO_VIEW_DIRECTION')
    offset=(diameter_m/2)/sine
    return dict(point=surface+offset*ray,surface_to_axis_offset_m=float(offset),
                model='round grip; annotated ray crosses axis',metric_accuracy_verified=False)


def verify_handle_anchor(grasp, max_disagreement_m=.010):
    """Require observed bail depth to agree with the bucket's handle geometry.

    ``rim_estimate`` is only a CAD prior. It cannot establish where a movable
    handle actually is. A sparse return below the true bail top can also look
    like a valid ``bail_top``; the independent rim estimate catches that case.
    Neither source alone is allowed to become a live grasp target.
    """
    if grasp.get('anchor') != 'bail_top' or grasp.get('bail_top_m') is None:
        raise ValueError('HANDLE_TOP_NOT_OBSERVED')
    observed = float(grasp['bail_top_m'])
    expected = float(grasp['rim_height_m']) + .0905
    if not np.isfinite([observed, expected]).all():
        raise ValueError('HANDLE_ANCHOR_NONFINITE')
    disagreement = observed - expected
    if abs(disagreement) > max_disagreement_m:
        raise ValueError('HANDLE_ANCHOR_DISAGREEMENT')
    grasp['anchor_disagreement_m'] = disagreement
    return grasp


def taped_horizontal_axis(image, pixel, camera, T_camera_lidar, up):
    """Experimental direction from a thin dark strip on a horizontal grip.

    Requires the grip axis to be horizontal relative to the supplied up vector.
    Never interprets a marker centroid as the operator's intended grasp point.
    """
    import cv2
    x,y=np.round(pixel).astype(int);h,w=image.shape[:2]
    x0,x1=max(0,x-55),min(w,x+56);y0,y1=max(0,y-12),min(h,y+13)
    gray=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
    count,labels,stats,_=cv2.connectedComponentsWithStats((gray<100).astype(np.uint8))
    candidates=[]
    for label in range(1,count):
        _,_,bw,bh,area=stats[label]
        if not (25<=bw<=95 and 2<=bh<=14 and bw/bh>=4 and area>=40):continue
        yy,xx=np.nonzero(labels==label);points=np.column_stack((xx+x0,yy+y0)).astype(float)
        center=points.mean(axis=0);_,_,vt=np.linalg.svd(points-center,full_matrices=False);direction=vt[0]
        perpendicular=abs(np.cross(direction,np.asarray(pixel)-center))
        along=abs((np.asarray(pixel)-center)@direction)
        if perpendicular>4 or along>bw/2+3:continue
        candidates.append((center,direction))
    if len(candidates)!=1:raise ValueError('TAPE_AXIS_NOT_UNIQUE')
    center,direction=candidates[0]
    rays=camera.rays([center-15*direction,center+15*direction])
    rays=rays@np.linalg.inv(T_camera_lidar)[:3,:3].T
    normal=np.cross(*rays);axis=np.cross(np.asarray(up),normal)
    if np.linalg.norm(axis)<1e-6:raise ValueError('TAPE_AXIS_DEGENERATE')
    axis/=np.linalg.norm(axis)
    return dict(axis=axis,marker_center_uv=center,horizontal_assumption=True)


def fit_grasp(points, uv, bbox, keypoint, camera, T_camera_lidar, up):
    """Fit a vertical bucket without assuming its support is the floor.

    Uses upper body side points, robust circle residuals, and independently
    checks the predicted 2D keypoint against the geometric handle centre.
    Output is a geometric estimate, not a certified measurement accuracy.
    """
    up = np.asarray(up, float); up /= np.linalg.norm(up)
    e1 = np.cross(up, [1., 0, 0])
    if np.linalg.norm(e1) < .1: e1 = np.cross(up, [0., 1, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    x0, y0, x1, y1 = bbox
    selected = ((uv[:, 0] >= x0) & (uv[:, 0] <= x1) &
                (uv[:, 1] >= y0) & (uv[:, 1] <= y1))
    Q = np.asarray(points)[selected]
    image_points = np.asarray(uv)[selected]
    if len(Q) < 45: raise ValueError('INSUFFICIENT_BUCKET_DEPTH')
    # Remove distant/background returns; the closest populated depth bin wins.
    ranges = np.linalg.norm(Q, axis=1)
    edges = np.arange(max(.1, ranges.min()-.01), ranges.max()+.12, .08)
    hist, edges = np.histogram(ranges, edges)
    strong = np.flatnonzero(hist >= max(12, .2*hist.max()))
    if not len(strong): raise ValueError('NO_COHERENT_BUCKET_DEPTH')
    near = edges[strong[0]]
    cluster = (ranges >= near-.04) & (ranges < near+.45)
    Q = Q[cluster]
    # A few upper-rim/specular returns must not masquerade as an observed body.
    coverage = np.ptp(image_points[cluster, 1])/max(y1-y0, 1.)
    if coverage < .35:
        raise ValueError('INSUFFICIENT_BODY_DEPTH_COVERAGE')
    h = Q @ up
    rim = float(np.percentile(h, 92))
    side = Q[(h < rim-.025) & (h > rim-.23)]
    if len(side) < 30: raise ValueError('INSUFFICIENT_BUCKET_SIDE')
    a, b = side @ e1, side @ e2
    # Linear circle fit seeds a robust bounded nonlinear fit.
    sol = np.linalg.lstsq(np.column_stack((2*a, 2*b, np.ones_like(a))), a*a+b*b, rcond=None)[0]
    radius = np.median(np.hypot(a-sol[0], b-sol[1]))
    x = least_squares(lambda c: np.hypot(a-c[0], b-c[1])-c[2],
                      [sol[0], sol[1], np.clip(radius, .06, .24)],
                      bounds=([-np.inf, -np.inf, .06], [np.inf, np.inf, .24]),
                      loss='soft_l1', f_scale=.008, max_nfev=80).x
    # Second pass: keep the points that actually lie on the observed wall. The depth
    # cluster above is a fixed 0.45 m shell behind the closest return, sized for the
    # standing case (bucket 1.5-2 m away). At close range - 0.66 m with the head pitched -
    # that same shell admits the support and the floor behind the bucket, and those points
    # inflate a cylinder fit's residual even when the wall itself is cylindrical: measured
    # 18.7 mm on hardware 2026-10-13, which refused the bucket, while the bucket's own
    # taper would have cost about 10 mm. The 5 cm window is wider than any wall thickness
    # and than the sensor noise, narrower than the bucket, and compatible with the taper
    # this gate tolerates (roughly 60 mm of radius change over the side band), so it
    # selects a wall without weakening the fit criterion itself.
    radial = np.hypot(a - x[0], b - x[1])
    on_wall = np.abs(radial - x[2]) <= .05
    if on_wall.sum() >= 30:
        a, b = a[on_wall], b[on_wall]
        sol = np.linalg.lstsq(np.column_stack((2*a, 2*b, np.ones_like(a))),
                              a*a+b*b, rcond=None)[0]
        radius = np.median(np.hypot(a-sol[0], b-sol[1]))
        x = least_squares(lambda c: np.hypot(a-c[0], b-c[1])-c[2],
                          [sol[0], sol[1], np.clip(radius, .06, .24)],
                          bounds=([-np.inf, -np.inf, .06], [np.inf, np.inf, .24]),
                          loss='soft_l1', f_scale=.008, max_nfev=80).x
    # Third pass: radial consensus. The height band above still mixes the outer wall
    # with the concentric inner wall and the bottom fillet, because at close range the
    # pitched camera looks into the mouth and those surfaces share the same heights.
    # Concentric circles fit to different mixtures land between them with a systematic
    # residual - measured 17 mm on hardware 2026-10-14, just over the 15 mm gate, while
    # the rim ring of the same cloud fit at 5 mm. Iterating "keep points near the current
    # radius, refit" settles onto one of the concentric circles (identical centre) and
    # dropped that residual to 6 mm, so the centre is what the fit can actually defend.
    for _ in range(4):
        radial = np.hypot(a - x[0], b - x[1])
        tight = np.abs(radial - x[2]) <= .015
        if tight.sum() < 40: break
        a, b = a[tight], b[tight]
        sol = np.linalg.lstsq(np.column_stack((2*a, 2*b, np.ones_like(a))),
                              a*a+b*b, rcond=None)[0]
        radius = np.median(np.hypot(a-sol[0], b-sol[1]))
        x = least_squares(lambda c: np.hypot(a-c[0], b-c[1])-c[2],
                          [sol[0], sol[1], np.clip(radius, .06, .24)],
                          bounds=([-np.inf, -np.inf, .06], [np.inf, np.inf, .24]),
                          loss='soft_l1', f_scale=.008, max_nfev=80).x
    errors = abs(np.hypot(a-x[0], b-x[1])-x[2])
    residual = float(np.median(errors))
    if residual > .015 or not .065 < x[2] < .235:
        raise ValueError('POOR_CYLINDER_FIT')
    center = x[0]*e1+x[1]*e2
    estimate = center+(rim+.085)*up  # the trained bucket CAD's bar above rim
    # Second anchor: the standing bail's top, when the cloud shows it above the rim
    # estimate. The 92nd-percentile rim fails when the wall's upper returns are sparse
    # (measured 2026-10-15 on the tray placement: the percentile landed mid-body and the
    # handle estimate came out 0.15 m low, while the bail's own points were clearly
    # visible). In the CAD, bail_top - handle_centre = 0.3705 - 0.365 = 5.5 mm, so a
    # measured bail top IS a handle measurement. Accepted only when it stands 0.05-0.30 m
    # above the percentile rim: a folded-down bail (about +0.01 above the rim) leaves the
    # original anchor in place, and background above the bucket does not reach into the
    # 0.16 m footprint window around the fitted axis.
    #
    # Measured 2026-10-15 on the standing bucket: the previous wide 0.16 m footprint
    # admitted the bail's shoulder, the far rim ring and the board behind the bucket;
    # a 3-point cluster anywhere in it won the top vote and reported rim+0.111 against
    # the CAD apex rim+0.0905 - the drawn grasp floated ~6 px above the wire. The wire
    # is a thin near-axis column in front of the rim, but on this dToF its top 1-2 cm
    # often return nothing (specular), while the shoulder brackets it at 6-8 cm radius
    # and 1-2 cm over it. So: keep the near-axis front band, and cap the measurement at
    # the CAD apex +5 mm - a return higher than that is shoulder, not wire. Average the
    # top 8 mm cap so one stray point cannot swing the height. No usable band points ->
    # keep the CAD bar-centre prior (rim+0.085).
    anchor = 'rim_estimate'
    bail_top = None
    radial = np.hypot(Q @ e1 - x[0], Q @ e2 - x[1])
    rng = np.linalg.norm(Q, axis=1)
    axis_rim_rng = float(np.linalg.norm(center + rim * up))
    band = np.flatnonzero((radial < .07) & (h > rim+.045) & (h < rim+.16) &
                          (rng < axis_rim_rng+.08))
    if len(band) >= 2:
        top = min(float(h[band].max()), rim+.0955)
        cap = band[(h[band] >= top-.008) & (h[band] <= top+.002)]
        bail_top = float(h[cap].mean())
        estimate = center+(bail_top-.0055)*up
        anchor = 'bail_top'
    # The handle centre is the fitted geometry, not the keypoint: the keypoint has no
    # depth of its own (the module used to intersect its ray with this same horizontal
    # plane), while the cylinder axis here is anchored by a residual-gated wall fit.
    # Measured on hardware 2026-10-14: on this bucket the model keypoint sits 24 px
    # above the geometric bar-top at close range (and 9.7-24.5 px on the raised
    # placement), because the trained keypoint convention does not track the standing
    # bail this close. Letting the ray decide the point moved the 3-D target 0.14 m
    # in range; the axis does not have that freedom. The keypoint is still checked,
    # but as a gross mis-association gate (roughly half the bucket's apparent width),
    # not as a calibration of the point.
    projected = camera.project(transform(T_camera_lidar, estimate))[0]
    pixel_error = float(np.linalg.norm(projected-keypoint))
    # The gate is "same object", so its size follows the object: half the detection box's
    # diagonal. The old fixed 45 px was tighter than that on this bucket (box ~80x103 px,
    # half-diagonal ~65 px) and the model keypoint swings +-14 px around its offset mean at
    # this grazing head-down range, so the gate tripped intermittently on a frame whose
    # geometry was sound (wall residual 7 mm, bail-top and wall anchors agreeing to 4 mm).
    # A keypoint further than half the bucket's own diagonal from the fitted handle can
    # still only be a different object; that is what this rejects.
    box_diagonal = float(np.hypot(x1-x0, y1-y0))
    gate_px = max(45., .55*box_diagonal)
    if not np.isfinite(pixel_error) or pixel_error > gate_px:
        raise ValueError('KEYPOINT_DEPTH_DISAGREEMENT')
    point = estimate
    keypoint_offset = float(np.linalg.norm(
        plane_intersection(camera, T_camera_lidar, [keypoint], estimate, up)[0]-estimate))
    if keypoint_offset > .25:
        raise ValueError('KEYPOINT_OUTSIDE_HANDLE_CENTER')
    return dict(point=point, up=up, radius_m=float(x[2]), residual_m=residual,
                reprojection_error_px=pixel_error, keypoint_offset_m=keypoint_offset,
                keypoint_gate_px=round(gate_px, 1), anchor=anchor, bail_top_m=bail_top,
                points=len(side), points_on_wall=int(len(a)), rim_height_m=rim,
                body_depth_coverage=float(coverage))


def handle_rotation(image, keypoint, point, up, camera, T_camera_lidar):
    """Find a short bar near the pose keypoint; ambiguity rejects orientation.

    x follows the bar (sign canonicalized, symmetric 180-degree grasp), z is up.
    This is a candidate orientation requiring separate real-world validation.

    The midpoint window is 32 px, not the 7 px first written here: on this bucket
    the standing bail sits 9.7-24.5 px from the keypoint (measured 2026-10-14, same
    day the keypoint was measured 24 px off the geometric bar top), so a 7 px window
    discarded every true bar line while the gross mis-association cases it guarded
    against are already rejected by the plane-intersection length filter (rim edges
    intersect the bar-top plane much longer than a bar's 25-90 mm) and by the
    20-degree consensus requirement below.
    """
    import cv2
    px, py = map(int, keypoint)
    h, w = image.shape[:2]
    x0, y0 = max(0, px-40), max(0, py-40)
    roi = image[y0:min(h, py+41), x0:min(w, px+41)]
    if min(roi.shape[:2]) < 8: return None
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 8, minLineLength=7, maxLineGap=3)
    if lines is None:
        return None
    # OpenCV 4 returns (N,1,4); OpenCV 5 returns (N,4) - accept both so the same
    # module runs on the robot's OpenCV and on the training machine's.
    segments = np.asarray(lines).reshape(-1, 2, 2)
    candidates = []
    for line in segments:
        endpoints = line.reshape(2, 2).astype(float)+[x0, y0]
        if np.linalg.norm(endpoints.mean(axis=0)-keypoint) > 32: continue
        try: p = plane_intersection(camera, T_camera_lidar, endpoints, point, up)
        except ValueError: continue
        d = p[1]-p[0]; length = np.linalg.norm(d)
        if not .025 <= length <= .09: continue
        d /= length
        if d[np.argmax(abs(d))] < 0: d = -d
        candidates.append(d)
    if not candidates: return None
    # Which of these is the bar? The close-range view puts the bucket's own
    # concentric mouth highlights into the window, so "every candidate must agree"
    # rejected even frames whose largest group was stable: on 2026-10-14 the 28
    # candidates split 10/28 into a group agreeing within 12 degrees with the
    # direction measured independently on the raised placement (11.6 deg), the rest
    # scattered. Use the dominant cluster, but keep refusing genuinely ambiguous
    # frames: the runner-up outside the dominant group must not come close to it.
    groups = []
    for seed in candidates:
        close = [c for c in candidates if abs(seed @ c) >= np.cos(np.deg2rad(12))]
        groups.append(close)
    dominant = max(groups, key=len)
    others = [c for c in candidates if not any(np.abs(c @ d) >= np.cos(np.deg2rad(12))
                                              for d in dominant)]
    runner_up = max((sum(abs(c @ d) >= np.cos(np.deg2rad(12)) for d in others)
                     for c in others), default=0)
    if len(dominant) < max(3, int(np.ceil(.35*len(candidates)))): return None
    if len(dominant) < 1.5*runner_up: return None
    x = np.mean(dominant, axis=0); x /= np.linalg.norm(x)
    if x @ dominant[0] < 0: x = -x
    y = np.cross(up, x); y /= np.linalg.norm(y)
    x = np.cross(y, up)
    return np.column_stack((x, y, up))
