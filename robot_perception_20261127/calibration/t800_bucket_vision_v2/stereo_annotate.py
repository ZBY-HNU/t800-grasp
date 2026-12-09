"""Live stereo bucket annotation with depth overlays. Read-only preview.

Subscribes to both Odin2 cameras and the dToF cloud, runs the deployed bucket
pose model on both eyes, and serves one composite frame over HTTP: left RGB with
detections, right RGB with detections, a left-camera range image of the
calibrated dToF cloud, and - when ``--stereo-panel`` is on - a left-camera range
image of the dense SGBM stereo depth between the two eyes, computed through the
same calibrated triangulation the production fallback uses.

With ``--grasp-point`` the preview also runs the production fit path on the frame
it is already holding - the dense stereo cloud first since 2026-10-16, with the
calibrated dToF cloud as fallback (``--depth-source lidar`` restores the old
precedence) - and marks the resulting candidate on the panel that produced it.
The head pose it uses is reported: the head endpoint when it answers, otherwise
the level-head assumption, which is stated in the status so a measured pose and
an assumed one cannot be confused.

There are no ROS publishers in this module - no poses, tasks, or motor traffic -
and every depth number is a descriptive preview statistic, not a grasp target.
Run on the application unit:
  python3 -m bucket_vision.stereo_annotate --assets "$PWD" --model bucket_pose_v4.pt
"""
import argparse
from collections import deque
import json
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import numpy as np

from .display import Display
from .geometry import Calibration, FishPoly, fit_grasp, transform
from .stereo import Stereo
from . import stereo_depth
from .node import choose_pair, cloud_points, deduplicate, pick_right, stamp


def finite_number(value, digits=3):
    """Round a scalar for JSON; non-finite or missing values become None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if np.isfinite(value) else None


def eye_result(prediction):
    """Per-eye detections after the same near-duplicate collapse node.py uses.

    Returns the raw count so a frame where the model reports two boxes for one
    bucket stays visible in the status numbers, and the kept list (box, conf,
    keypoint uv, keypoint conf) for annotation.
    """
    boxes, keypoints = prediction.boxes, prediction.keypoints
    kept = []
    if boxes is not None and len(boxes):
        for i in range(len(boxes)):
            kp_xy = (keypoints.xy[i, 0].cpu().numpy()
                     if keypoints is not None and keypoints.xy is not None else None)
            kp_conf = (float(keypoints.conf[i, 0])
                       if keypoints is not None and keypoints.conf is not None else 0.0)
            kept.append((boxes.xyxy[i].cpu().numpy(), float(boxes.conf[i]), kp_xy, kp_conf))
    raw = len(kept)
    return dict(raw=raw, kept=deduplicate(kept))


def nearest_cluster(ranges, bin_m=.05, min_points=5, shell=.35, pad=.03):
    """Nearest populated range bin and the points in its forward shell.

    Preview statistic only: 5 cm bins, the nearest bin holding at least
    min_points returns, then the median of the [near-pad, near+shell) points.
    This is a descriptive summary of the cloud inside the drawn box - the
    production service's residual-gated cylinder fit (from the dToF cloud or
    the stereo fallback, both through fit_grasp) remains the only code path
    allowed to produce a grasp candidate.
    """
    ranges = np.asarray(ranges, float)
    ranges = ranges[np.isfinite(ranges)]
    if len(ranges) < min_points:
        return None
    edges = np.arange(max(.1, ranges.min() - .01), ranges.max() + .06, bin_m)
    hist, edges = np.histogram(ranges, edges)
    hits = np.flatnonzero(hist >= min_points)
    if not len(hits):
        return None
    near = float(edges[hits[0]])
    window = ranges[(ranges >= near - pad) & (ranges < near + shell)]
    return dict(near_m=near, median_m=float(np.median(window)), points=int(len(window)))


def stereo_stats(mapped, box, keypoint, kp_window):
    """Box and handle-window statistics of a dense depth map.

    Same binning rule as ``nearest_cluster``, applied to the SGBM ranges whose
    raw pixels fall inside the drawn box / around the drawn keypoint. Descriptive
    preview numbers only - the panel never produces a grasp candidate, and the
    numbers are reported as None when the region is too sparse to define a shell.
    """
    stats = dict(stereo_map_matched=mapped['matched'],
                 stereo_map_samples=mapped['samples'],
                 stereo_map_step=mapped['sample_step'],
                 stereo_map_search_px=mapped['search_px'])
    notes = []
    if box is not None:
        u0, v0, u1, v1 = box
        inside = ((mapped['uv'][:, 0] >= u0) & (mapped['uv'][:, 0] <= u1) &
                  (mapped['uv'][:, 1] >= v0) & (mapped['uv'][:, 1] <= v1))
        cluster = nearest_cluster(mapped['ranges'][inside])
        if cluster is not None:
            stats.update(stereo_box_points=cluster['points'],
                         stereo_box_nearest_m=finite_number(cluster['near_m']),
                         stereo_box_median_m=finite_number(cluster['median_m']))
            notes.append('box near %.2f m | median %.2f m | %d pts' % (
                cluster['near_m'], cluster['median_m'], cluster['points']))
        else:
            stats.update(stereo_box_points=int(inside.sum()),
                         stereo_box_nearest_m=None, stereo_box_median_m=None)
            notes.append('box: no coherent shell (%d pts)' % int(inside.sum()))
    else:
        stats.update(stereo_box_points=None, stereo_box_nearest_m=None,
                     stereo_box_median_m=None)
        notes.append('no single left detection: box stats not computed')
    if keypoint is not None and np.isfinite(keypoint).all():
        near = np.linalg.norm(np.asarray(mapped['uv'], float)-keypoint, axis=1) <= kp_window
        cluster = nearest_cluster(mapped['ranges'][near], min_points=3)
        if cluster is not None:
            stats.update(stereo_handle_points=cluster['points'],
                         stereo_handle_nearest_m=finite_number(cluster['near_m']))
            notes.append('handle window near %.2f m | %d pts' % (
                cluster['near_m'], cluster['points']))
        else:
            stats.update(stereo_handle_points=int(near.sum()),
                         stereo_handle_nearest_m=None)
            notes.append('handle window: sparse (%d pts)' % int(near.sum()))
    else:
        stats.update(stereo_handle_points=None, stereo_handle_nearest_m=None)
    return stats, notes


def parse_head_response(payload, joints, max_age):
    """Joint angles from a head-endpoint payload: (values, age, reason).

    The preview does not trust a head pose it cannot date. A payload without the
    expected number of joints, or one older than ``max_age``, returns None with
    the reason so the caller can say why it fell back to the level-head
    assumption instead of silently using a stale pose.
    """
    q = payload.get('q')
    if not isinstance(q, list) or len(q) != len(joints):
        return None, None, 'head endpoint returned no usable joint angles'
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in q):
        return None, None, 'head endpoint returned non-finite joint angles'
    age = payload.get('age_s')
    if not isinstance(age, (int, float)) or not np.isfinite(age):
        return None, None, 'head endpoint returned no age'
    if age > max_age:
        return None, None, f'head feedback stale (age {float(age):.2f} s)'
    return dict(zip(joints, [float(v) for v in q])), float(age), None


def level_head_up(calibration):
    """Gravity direction in the sensor frame when every head joint reads zero.

    The standing task already assumes the waist z axis follows gravity; this is
    that assumption with the head level, taken from the same kinematic chain
    ``base_from_lidar`` uses rather than hardcoded. Only used when the head
    endpoint cannot answer, and the caller must report which basis it used.
    """
    T = calibration.base_from_lidar({j['name']: 0.0 for j in calibration.chain['joints']})
    return T[:3, :3].T @ np.array([0., 0, 1])


def grasp_fields(state, source, up_source, note, fit=None, T_base_lidar=None):
    """Status fields for one grasp attempt. Rejections keep the gate name.

    The preview reports a candidate, never a decision: ``candidate_only`` stays
    true and ``grasp_ready`` stays false whether the fit succeeded or not, and
    the waist-frame point is only reported when a head pose was actually used.
    """
    fields = dict(grasp_state=state, grasp_source=source, grasp_up_source=up_source,
                  grasp_note=note, candidate_only=True, grasp_ready=False)
    # A pose built on the level-head assumption is not a measured pose, so it is
    # reported under a different key rather than in the same one as the real one.
    key = 'grasp_point' if up_source == 'head_endpoint' else 'grasp_point_assumed_level_head'
    if fit is None:
        return dict(fields, grasp_sensor_point=None, **{key: None})
    point = np.asarray(fit['point'], float)
    return dict(fields,
                grasp_sensor_point=[round(float(x), 3) for x in point],
                **{key: ([round(float(x), 3) for x in transform(T_base_lidar, point)]
                         if T_base_lidar is not None else None)},
                grasp_radius_m=round(float(fit['radius_m']), 3),
                grasp_residual_mm=round(float(fit['residual_m'])*1000, 1),
                grasp_points_on_wall=int(fit['points_on_wall']),
                # fit_grasp reports which anchor the axis was pinned to, not a point.
                grasp_anchor=str(fit['anchor']))


def label(image, text, origin, colour=(240, 244, 248), scale=.5):
    """Outlined text so panel labels stay readable over any background."""
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def placeholder(size, text):
    panel = np.full((size[1], size[0], 3), 26, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 1)
    label(panel, text, ((size[0] - tw)//2, (size[1] + th)//2), (150, 165, 180), .6)
    return panel


def draw_grasp(image, pixel):
    """Candidate point marker, deliberately a different colour from the keypoint.

    The keypoint is what the model saw; this is where the fit put the handle
    centre. Keeping them visually separate is the point of drawing both.
    """
    centre = tuple(np.round(np.asarray(pixel, float)).astype(int))
    cv2.drawMarker(image, centre, (60, 60, 240), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
    return centre


def depth_image(points, camera, T_camera_lidar, size):
    """Range image of the cloud in one camera, nearest return wins per pixel.

    Points arrive in the sensor (lidar) frame and are projected through the
    factory FishPoly chain for the chosen eye. Invalid projections and
    out-of-view pixels stay NaN. Writes are ordered far-to-near so that a
    duplicated pixel keeps the closest surface - the same convention the
    offline depth previews use.
    """
    height, width = size[1], size[0]
    uv = camera.project(transform(T_camera_lidar, points))
    ranges = np.linalg.norm(points, axis=1)
    ok = np.isfinite(uv).all(axis=1)
    u = np.round(uv[ok, 0]).astype(int)
    v = np.round(uv[ok, 1]).astype(int)
    r = ranges[ok]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, r = u[inside], v[inside], r[inside]
    depth = np.full((height, width), np.nan, np.float32)
    if len(r):
        order = np.argsort(-r)
        depth[v[order], u[order]] = r[order]
    return depth


def colourbar(image, lo, hi, height=150, width=14, margin=12):
    """Fixed-window legend; a stable window beats per-frame autoscaling here."""
    h, w = image.shape[:2]
    strip = np.linspace(1, 0, height, dtype=np.float32)[:, None]
    bar = cv2.applyColorMap((strip*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bar = cv2.resize(bar, (width, height), interpolation=cv2.INTER_NEAREST)
    x, y = w - width - margin, h - height - margin
    image[y:y+height, x:x+width] = bar
    cv2.rectangle(image, (x-1, y-1), (x+width, y+height), (235, 240, 245), 1)
    for fraction, value in ((0., hi), (.5, (lo+hi)/2), (1., lo)):
        text = f'{value:.1f} m'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)
        label(image, text, (x-tw-6, int(y+fraction*height+th/2)), (235, 240, 245), .42)


def depth_panel(image, depth, depth_range=(.3, 3.), box=None, keypoint=None,
                kp_window=10, notes=(), eye=0, caption=None, point=None):
    """Range image over a dimmed camera frame, with box and preview statistics."""
    lo, hi = depth_range
    base = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base = (base*.35).astype(np.uint8)
    valid = np.isfinite(depth)
    if valid.any():
        scaled = np.clip((depth[valid]-lo)/(hi-lo), 0, 1).reshape(-1, 1)
        colour = cv2.applyColorMap((scaled*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        base[valid] = colour.reshape(-1, 3)
    label(base, caption or f'DEPTH | camera{eye} geometry | window {lo:.1f}-{hi:.1f} m',
          (10, 22))
    for index, text in enumerate(notes):
        label(base, text, (10, 44+18*index), (215, 225, 235), .48)
    if box is not None:
        x0, y0, x1, y1 = np.round(box).astype(int)
        cv2.rectangle(base, (x0, y0), (x1, y1), (60, 220, 255), 2)
    if keypoint is not None and np.isfinite(keypoint).all():
        centre = tuple(np.round(np.asarray(keypoint)).astype(int))
        cv2.circle(base, centre, kp_window, (120, 255, 120), 1)
        cv2.drawMarker(base, centre, (120, 255, 120), cv2.MARKER_CROSS, 9, 1)
    if point is not None and np.isfinite(point).all():
        draw_grasp(base, point)
    colourbar(base, lo, hi)
    return base


def eye_panel(frame, result, caption):
    """Model plot plus a compact caption; both eyes get their own detection."""
    panel = result['plot']
    label(panel, caption, (10, 22))
    kept = result['kept']
    if len(kept) == 1:
        _, conf, _, kp_conf = kept[0]
        line = f'conf {conf:.2f} | keypoint {kp_conf:.2f}'
    elif not kept:
        line = f'no bucket | raw boxes {result["raw"]}'
    else:
        line = f'{len(kept)} unique buckets | raw {result["raw"]}'
    label(panel, line, (10, 44), (215, 225, 235), .48)
    return panel


def compose(*panels):
    return cv2.hconcat(list(panels))


class Annotator:
    def __init__(self, assets, weights, conf=.4, threads=3, imgsz=640,
                 depth_range=(.3, 3.), kp_window=10, depth_eye=0,
                 stereo_panel=False, stereo_step=2, stereo_min_depth=.30,
                 grasp_point=False, head_url=None, head_timeout=1.0,
                 head_max_age=.5, head_ttl=5.0, depth_source='stereo'):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(threads)
        self.model = YOLO(str(weights))
        self.model_name = Path(weights).name
        self.conf, self.imgsz = conf, imgsz
        self.depth_range, self.kp_window = depth_range, kp_window
        self.depth_eye = depth_eye
        # Quadruple panel: the dense between-eyes depth joins the three panels
        # from 2026-10-15. Built lazily on the first pair so a preview-only run
        # without right frames never pays the calibration setup.
        self.stereo_panel = stereo_panel
        self.stereo_step = stereo_step
        self.stereo_min_depth = stereo_min_depth
        self.stereo = None
        import yaml
        config = yaml.safe_load((Path(assets)/'factory_camera.yaml').read_text())
        self.assets = assets
        self.eyes = [(FishPoly(config[f'cam_{side}_640_544']),
                      np.asarray(config[f'Tcl_{side}']).reshape(4, 4)) for side in range(2)]
        # Grasp candidate is opt-in and uses the same fit the production service
        # runs, so the validated hand-eye chain is needed; built lazily like the
        # stereo object. The head pose is re-queried at most every head_ttl
        # seconds so a dead endpoint does not add a timeout to every frame.
        self.grasp_point = grasp_point
        self.depth_source = depth_source
        self.head_url, self.head_timeout = head_url, head_timeout
        self.head_max_age, self.head_ttl = head_max_age, head_ttl
        self.calibration = None
        self.head_cache = None

    def stereo_depth_summary(self, left_frame, right_frame):
        """Dense SGBM depth of the pair, left raw grid, plus box/cloud stats.

        The same ``stereo_depth.depth_map`` the production fallback triangulates
        through: descriptive preview numbers here, the candidate path is separate
        (``grasp_summary``). Returns None (with a reason string) when the pair
        cannot support a map.
        """
        if self.stereo is None:
            self.stereo = Stereo(self.assets)
        if right_frame is None:
            return None, 'no synced right frame'
        try:
            mapped = stereo_depth.depth_map(self.stereo, left_frame, right_frame,
                                           step=self.stereo_step,
                                           min_depth=self.stereo_min_depth)
        except (ValueError, cv2.error) as exc:
            return None, f'depth map failed: {exc}'
        return mapped, None

    def head_pose(self):
        """Head joint angles, re-queried at most every ``head_ttl`` seconds.

        Returns (values, note). Values is None when the endpoint cannot answer or
        the payload is not fresh enough, and the note says which, so the status
        can tell a measured pose from the level-head assumption.
        """
        joints = [j['name'] for j in self.calibration.chain['joints']]
        now = time.monotonic()
        if self.head_cache is not None and now-self.head_cache[0] < self.head_ttl:
            cached = self.head_cache
            if cached[1] is None:
                return None, cached[3]
            return cached[1], f'head pose age {cached[2] + (now-cached[0]):.2f} s (cached)'
        head, age, reason = None, None, 'no head endpoint configured'
        if self.head_url:
            try:
                with urllib.request.urlopen(self.head_url, timeout=self.head_timeout) as r:
                    payload = json.load(r)
            except Exception as exc:
                reason = f'head endpoint unreachable: {type(exc).__name__}'
            else:
                head, age, reason = parse_head_response(payload, joints, self.head_max_age)
        self.head_cache = (now, head, age, reason)
        return (head, f'head pose age {age:.2f} s') if head else (None, reason)

    def grasp_summary(self, box, keypoint, points, left_frame, right_frame):
        """Grasp candidate through the production fit path, on the frame in hand.

        Same stage order as node.Pipeline._fit: the dense stereo cloud first
        (the deployed primary since 2026-10-16), the calibrated dToF cloud as
        fallback. Read-only - a candidate, never a command, and the status keeps
        candidate_only=true, grasp_ready=false. Returns (fields, pixel), where
        pixel is the candidate projected back into the camera the fit used, or
        None when it falls outside the calibrated view.
        """
        if self.calibration is None:
            self.calibration = Calibration(self.assets)
        if self.stereo is None:
            self.stereo = Stereo(self.assets)
        c = self.calibration
        joints = [j['name'] for j in c.chain['joints']]
        head, note = self.head_pose()
        if head is None:
            T = c.base_from_lidar({name: 0.0 for name in joints})
            up_source = 'level_head_assumption'
        else:
            T = c.base_from_lidar(head)
            up_source = 'head_endpoint'
        up = T[:3, :3].T @ np.array([0., 0, 1.])

        def from_stereo():
            if right_frame is None:
                return None, 'NO_SYNCED_RIGHT'
            try:
                fit = stereo_depth.fit_stereo(self.stereo, c, left_frame, right_frame,
                                              box, keypoint, up)
            except (ValueError, cv2.error) as exc:
                return None, str(exc)
            return fit, None

        def from_dtof():
            if points is None or not len(points):
                return None, 'NO_SYNCED_CLOUD'
            try:
                fit = fit_grasp(points, c.camera.project(transform(c.T_camera_lidar, points)),
                                box, keypoint, c.camera, c.T_camera_lidar, up)
            except (ValueError, cv2.error) as exc:
                return None, str(exc)
            return fit, None

        sources = {'stereo': ('stereo_sgbm', from_stereo), 'lidar': ('dtof_cloud', from_dtof)}
        failures = []
        fit = source = None
        for stage in (self.depth_source,
                      'lidar' if self.depth_source == 'stereo' else 'stereo'):
            source, attempt = sources[stage]
            fit, error = attempt()
            if fit is not None:
                break
            failures.append(error)
        if fit is None:
            # No fit exists, so no source is named - only the gates that rejected.
            return grasp_fields(' / '.join(failures), None, up_source, note), None
        fields = grasp_fields('OK', source, up_source, note, fit, T)
        pixel = c.camera.project(transform(c.T_camera_lidar, fit['point']))[0]
        return fields, (None if not np.isfinite(pixel).all() else tuple(np.round(pixel).astype(int)))

    def run(self, left_frame, right_frame, points):
        """Annotate one stereo pair (right may be None) plus an optional cloud."""
        frames = [left_frame] + ([right_frame] if right_frame is not None else [])
        started = time.monotonic()
        predictions = self.model.predict(frames, conf=self.conf, imgsz=self.imgsz,
                                         device='cpu', verbose=False)
        inference = time.monotonic()-started
        left = eye_result(predictions[0])
        left['plot'] = predictions[0].plot()
        right = eye_result(predictions[1]) if right_frame is not None else None
        if right is not None:
            right['plot'] = predictions[1].plot()
        # Detection state describes the pair; the depth summary is a separate
        # field so a missing cloud never masquerades as a detection failure.
        if right is None:
            state = ('NO_BUCKET' if not left['kept'] else
                     'MULTIPLE_BUCKETS' if len(left['kept']) > 1 else 'DETECTED_LEFT_ONLY')
        elif len(left['kept']) > 1 or len(right['kept']) > 1:
            state = 'MULTIPLE_BUCKETS'
        elif len(left['kept']) == 1 and len(right['kept']) == 1:
            state = 'DETECTED_STEREO'
        elif len(left['kept']) == 1:
            state = 'DETECTED_LEFT_ONLY'
        elif len(right['kept']) == 1:
            state = 'DETECTED_RIGHT_ONLY'
        else:
            state = 'NO_BUCKET'
        value = dict(state=state, pose_valid=False, inference_s=inference,
                     model_name=self.model_name, imgsz=self.imgsz,
                     depth_window=[self.depth_range[0], self.depth_range[1]],
                     depth_handle_window_px=self.kp_window,
                     left_detections=left['raw'], left_unique=len(left['kept']),
                     right_detections=None if right is None else right['raw'],
                     right_unique=None if right is None else len(right['kept']),
                     left_confidence=None, right_confidence=None,
                     left_keypoint=None, right_keypoint=None)
        if left['kept']:
            _, conf, kp, kp_conf = left['kept'][0]
            value.update(left_confidence=finite_number(conf),
                         left_keypoint=None if kp is None else [finite_number(kp[0], 1), finite_number(kp[1], 1)],
                         left_keypoint_confidence=finite_number(kp_conf))
        if right is not None and right['kept']:
            _, conf, kp, kp_conf = right['kept'][0]
            value.update(right_confidence=finite_number(conf),
                         right_keypoint=None if kp is None else [finite_number(kp[0], 1), finite_number(kp[1], 1)],
                         right_keypoint_confidence=finite_number(kp_conf))
        depth_eye = left if self.depth_eye == 0 else (right or left)
        depth_stats = self.depth_summary(points, depth_eye)
        depth = depth_stats.pop('depth_image', None)
        value.update(depth_stats)
        # Grasp candidate through the production fit path. The marker is drawn on a
        # camera-0 panel only, because that is the camera the fit projects through;
        # on a right-eye depth panel the numbers stay in the status.
        status = None
        pixel = None
        if self.grasp_point:
            if not left['kept']:
                status = grasp_fields('NO_SINGLE_DETECTION', None, None,
                                     'no single left detection')
            else:
                box, _, kp, _ = left['kept'][0]
                status, pixel = self.grasp_summary(box, kp, points, left_frame, right_frame)
            value.update(status)
        panels = [eye_panel(left_frame, left, 'L | camera0')]
        panels.append(eye_panel(right_frame, right, 'R | camera1') if right
                      else placeholder((640, 544), 'NO SYNCED RIGHT FRAME'))
        eye_name = 'left' if self.depth_eye == 0 else 'right'
        notes = []
        if depth_stats.get('depth_cloud_points') is None:
            notes.append('waiting for synced cloud')
        elif depth_stats.get('depth_box_points') is None:
            notes.append(f'no single {eye_name}-eye detection: box depth not computed')
        elif depth_stats.get('depth_box_nearest_m') is None:
            notes.append(f'box depth: sparse ({depth_stats["depth_box_points"]} pts)')
        else:
            notes.append('box near %.2f m | median %.2f m | %d pts' % (
                depth_stats['depth_box_nearest_m'], depth_stats['depth_box_median_m'],
                depth_stats['depth_box_points']))
        if depth_stats.get('depth_handle_points') is not None:
            if depth_stats.get('depth_handle_nearest_m') is None:
                notes.append(f'handle window: sparse ({depth_stats["depth_handle_points"]} pts)')
            else:
                notes.append('handle window near %.2f m | %d pts' % (
                    depth_stats['depth_handle_nearest_m'], depth_stats['depth_handle_points']))
        if depth is None:
            depth = np.full(left_frame.shape[:2], np.nan, np.float32)
        depth_frame = left_frame if self.depth_eye == 0 else (right_frame if right_frame is not None else left_frame)
        if self.grasp_point:
            line = 'grasp %s | %s | %s' % (status['grasp_state'],
                                           status['grasp_source'] or 'no source',
                                           status['grasp_up_source'])
            if pixel is not None:
                line += ' | px %d,%d' % pixel
        else:
            line = None
        on_depth = self.grasp_point and self.depth_eye == 0
        panels.append(depth_panel(depth_frame, depth, self.depth_range,
                                  box=depth_eye['kept'][0][0] if depth_eye['kept'] else None,
                                  keypoint=depth_eye['kept'][0][2] if depth_eye['kept'] else None,
                                  kp_window=self.kp_window,
                                  notes=notes+([line] if on_depth else []), eye=self.depth_eye,
                                  caption=f'DEPTH dToF | camera{self.depth_eye} geometry',
                                  point=pixel if on_depth else None))
        value['depth_state'] = 'SYNCED' if depth_stats.get('depth_cloud_points') else 'NO_SYNCED_CLOUD'
        if self.stereo_panel:
            panels.append(self.stereo_panel_frame(left_frame, right_frame, left, value,
                                                  point=pixel if (self.grasp_point and not on_depth) else None,
                                                  extra_note=line if (self.grasp_point and not on_depth) else None))
        return compose(*panels), value

    def stereo_panel_frame(self, left_frame, right_frame, left, value, point=None,
                           extra_note=None):
        """Fourth panel: dense SGBM depth in the left grid, with its statistics."""
        mapped, error = self.stereo_depth_summary(left_frame, right_frame)
        if mapped is None:
            value.update(stereo_panel_state='UNAVAILABLE', stereo_panel_error=error,
                         stereo_map_matched=None, stereo_map_samples=None)
            panel = placeholder((640, 544), 'STEREO SGBM: '+error.upper()[:38])
            return panel
        depth = mapped['depth']
        box = keypoint = None
        if left['kept']:
            box, _, keypoint, _ = left['kept'][0]
        stats, notes = stereo_stats(mapped, box, keypoint, self.kp_window)
        if not notes:
            notes.append('no detection on left eye')
        if extra_note:
            notes.append(extra_note)
        value.update(stereo_panel_state='OK', stereo_panel_error=None, **stats)
        return depth_panel(left_frame, depth, self.depth_range, box=box,
                           keypoint=keypoint, kp_window=self.kp_window,
                           notes=notes, eye=0, point=point,
                           caption=f'DEPTH SGBM | step {mapped["sample_step"]} px | window '
                                   f'{self.depth_range[0]:.1f}-{self.depth_range[1]:.1f} m')

    def depth_summary(self, points, eye):
        """Cloud statistics inside one eye's detection and handle window."""
        summary = dict(depth_cloud_points=None, depth_box_points=None,
                       depth_box_nearest_m=None, depth_box_median_m=None,
                       depth_handle_points=None, depth_handle_nearest_m=None,
                       depth_handle_median_m=None)
        if points is None or not len(points):
            return summary
        camera, T_camera_lidar = self.eyes[self.depth_eye]
        depth = depth_image(points, camera, T_camera_lidar, (640, 544))
        summary['depth_cloud_points'] = int(len(points))
        summary['depth_image'] = depth
        summary['depth_eye'] = self.depth_eye
        if not eye['kept']:
            return summary
        box, _, keypoint, _ = eye['kept'][0]
        uv = camera.project(transform(T_camera_lidar, points))
        finite = np.isfinite(uv).all(axis=1)
        ranges = np.linalg.norm(points, axis=1)
        x0, y0, x1, y1 = box
        inside = finite & (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
        summary['depth_box_points'] = int(inside.sum())
        cluster = nearest_cluster(ranges[inside])
        if cluster is not None:
            summary.update(depth_box_nearest_m=finite_number(cluster['near_m']),
                           depth_box_median_m=finite_number(cluster['median_m']))
        if keypoint is not None:
            near = finite & (np.linalg.norm(uv-keypoint, axis=1) <= self.kp_window)
            summary['depth_handle_points'] = int(near.sum())
            cluster = nearest_cluster(ranges[near], min_points=3)
            if cluster is not None:
                summary.update(depth_handle_nearest_m=finite_number(cluster['near_m']),
                               depth_handle_median_m=finite_number(cluster['median_m']))
        return summary


def live(args, display, annotator):
    """Subscribe to both eyes and the cloud; serve annotated composites."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, PointCloud2

    rclpy.init()
    node = Node('bucket_stereo_annotate')
    lock = threading.Lock()
    images = [deque(maxlen=40), deque(maxlen=40)]
    clouds = deque(maxlen=20)
    seen = dict(image=[0., 0.], cloud=0.)
    stats = dict(images_left=0, images_right=0, clouds=0, rejected_clouds=0)

    def on_image(msg, side):
        now = time.monotonic()
        ts = stamp(msg)
        with lock:
            if ts <= seen['image'][side]:
                return
            seen['image'][side] = ts
            images[side].append((ts, now, bytes(msg.data)))
            stats['images_left' if side == 0 else 'images_right'] += 1

    def on_cloud(msg):
        now = time.monotonic()
        ts = stamp(msg)
        try:
            p = cloud_points(msg)
        except (ValueError, TypeError, BufferError):
            with lock: stats['rejected_clouds'] += 1
            return
        with lock:
            if ts <= seen['cloud']:
                return
            seen['cloud'] = ts
            clouds.append((ts, now, p, msg.header.frame_id))
            stats['clouds'] += 1

    node.create_subscription(CompressedImage, args.left_topic,
                             lambda m: on_image(m, 0), qos_profile_sensor_data)
    node.create_subscription(CompressedImage, args.right_topic,
                             lambda m: on_image(m, 1), qos_profile_sensor_data)
    node.create_subscription(PointCloud2, args.cloud_topic, on_cloud, qos_profile_sensor_data)
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    print(f'Stereo annotate on {args.host}:{args.port}; model {annotator.model_name}', flush=True)
    try:
        last = 0.
        while rclpy.ok():
            now = time.monotonic()
            with lock:
                left, cloud = choose_pair(list(images[0]), list(clouds), now, last,
                                          args.max_skew, args.max_age)
                right = pick_right(list(images[1]), left[0], now, args.max_age) if left else None
                counters = dict(stats)
            if left is None or left[0] == last:
                time.sleep(.02)
                continue
            last = left[0]
            left_frame = cv2.imdecode(np.frombuffer(left[2], np.uint8), cv2.IMREAD_COLOR)
            if left_frame is None:
                continue
            right_frame = None
            if right is not None:
                decoded = cv2.imdecode(np.frombuffer(right[2], np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape == left_frame.shape:
                    right_frame = decoded
            if left_frame.shape[:2] != (544, 640):
                value = dict(state='IMAGE_CALIBRATION_SIZE_MISMATCH', pose_valid=False,
                             image_size=list(left_frame.shape[:2]))
                display.update(value, left[2], left[1])
                print(json.dumps(value), flush=True)
                continue
            try:
                composite, value = annotator.run(left_frame, right_frame,
                                                 None if cloud is None else cloud[2])
            except Exception as exc:
                composite, value = left_frame, dict(state='ANNOTATE_ERROR: '+type(exc).__name__,
                                                    pose_valid=False)
                node.get_logger().error(str(exc))
            value.update(mode='live', image_stamp=finite_number(left[0]),
                         cloud_stamp=None if cloud is None else finite_number(cloud[0]),
                         cloud_points=None if cloud is None else int(len(cloud[2])),
                         stereo_skew_s=None if right is None else finite_number(abs(left[0]-right[0]), 6),
                         cloud_skew_s=None if cloud is None else finite_number(abs(left[0]-cloud[0])),
                         right_available=right_frame is not None, counters=counters)
            ok, jpg = cv2.imencode('.jpg', composite, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                display.update(value, jpg.tobytes(), left[1])
            print(json.dumps(value), flush=True)
    finally:
        rclpy.try_shutdown()
        spin.join(timeout=2)
        node.destroy_node()


def replay(args, annotator):
    """Annotate saved left/right/npz triplets; export mode never serves HTTP."""
    prefixes = sorted(Path(args.replay).glob('*.left.jpg'))
    if not prefixes:
        raise ValueError('No *.left.jpg pairs in replay directory')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    display = None if args.out else Display(args.host, args.port, args.display_max_age)
    try:
        while True:
            for path in prefixes:
                left_frame = cv2.imread(str(path))
                if left_frame is None or left_frame.shape[:2] != (544, 640):
                    # Evidence directories also hold derived crops and overlays;
                    # only a calibrated 640x544 capture can be replayed.
                    print(path.name, 'skipped: not a 640x544 capture', flush=True)
                    continue
                right_path = path.with_suffix('').with_suffix('.right.jpg')
                if not right_path.exists():
                    print(path.name, 'skipped: not a left/right triplet', flush=True)
                    continue
                right_frame = cv2.imread(str(right_path))
                if right_frame is not None and right_frame.shape[:2] != left_frame.shape[:2]:
                    right_frame = None
                data_path = path.with_suffix('').with_suffix('.npz')
                points = np.load(data_path)['points'] if data_path.exists() else None
                composite, value = annotator.run(left_frame, right_frame, points)
                value.update(mode='replay', filename=path.name, pose_valid=False,
                             right_available=right_frame is not None)
                value['state'] += ' (replay)'
                ok, jpg = cv2.imencode('.jpg', composite, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                if args.out:
                    out = args.out/path.name.replace('.left.jpg', '.annotated.jpg')
                    cv2.imwrite(str(out), composite)
                    out.with_suffix('.json').write_text(json.dumps(value, indent=2)+'\n')
                    print(out.name, json.dumps(value), flush=True)
                else:
                    display.update(value, jpg.tobytes(), time.monotonic())
                    print(json.dumps(value), flush=True)
                    time.sleep(.5)
            if args.once:
                return
    finally:
        if display is not None:
            display.close()


def main():
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=18779)
    ap.add_argument('--model', type=Path, help='Checkpoint; default bucket_pose_v4.pt in assets')
    ap.add_argument('--conf', type=float, default=.4)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--max-age', type=float, default=3.0)
    ap.add_argument('--max-skew', type=float, default=.065)
    ap.add_argument('--display-max-age', type=float, default=5.0)
    ap.add_argument('--depth-min', type=float, default=.3)
    ap.add_argument('--depth-max', type=float, default=3.0)
    ap.add_argument('--kp-window', type=int, default=10)
    ap.add_argument('--depth-eye', type=int, choices=(0, 1), default=0,
                    help='Camera whose calibrated projection carries the depth panel')
    ap.add_argument('--stereo-panel', action='store_true',
                    help='Add a fourth panel with the dense between-eyes (SGBM) depth')
    ap.add_argument('--stereo-step', type=int, default=2,
                    help='Subsampling step in rectified pixels for the stereo panel')
    ap.add_argument('--stereo-min-depth', type=float, default=.30,
                    help='Nearest depth the stereo panel searches, in metres')
    ap.add_argument('--grasp-point', action='store_true',
                    help='Run the production fit path on the frame and mark the candidate')
    ap.add_argument('--depth-source', choices=('stereo', 'lidar'), default='stereo',
                    help='Stage the grasp candidate is fitted from first; the other '
                         'runs as fallback (mirrors node.Pipeline._fit)')
    ap.add_argument('--head-url', help='Head endpoint for the joint angles; without it, or when '
                                       'it cannot answer, the level-head assumption is used and '
                                       'the status says which')
    ap.add_argument('--head-timeout', type=float, default=1.0)
    ap.add_argument('--head-max-age', type=float, default=.5)
    ap.add_argument('--head-ttl', type=float, default=5.0,
                    help='Seconds between head endpoint queries')
    ap.add_argument('--left-topic', default='/manifold/ODIN2/device0/camera0/compressed')
    ap.add_argument('--right-topic', default='/manifold/ODIN2/device0/camera1/compressed')
    ap.add_argument('--cloud-topic', default='/manifold/ODIN2/device0/cloud/raw')
    ap.add_argument('--replay', type=Path, help='Directory of captured *.left/.right/.npz triplets')
    ap.add_argument('--out', type=Path, help='With --replay: write annotated composites here and exit')
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()
    weights = args.model or (args.assets/'bucket_pose_v4.pt')
    if not weights.exists():
        raise SystemExit(f'Checkpoint not found: {weights}')
    print('Loading bucket pose model on CPU for stereo annotation...', flush=True)
    annotator = Annotator(args.assets, weights, args.conf, args.threads, args.imgsz,
                          (args.depth_min, args.depth_max), args.kp_window, args.depth_eye,
                          args.stereo_panel, args.stereo_step, args.stereo_min_depth,
                          args.grasp_point, args.head_url, args.head_timeout,
                          args.head_max_age, args.head_ttl)
    print('Model ready.', flush=True)
    try:
        if args.replay:
            replay(args, annotator)
        else:
            display = Display(args.host, args.port, args.display_max_age)
            try:
                live(args, display, annotator)
            finally:
                display.close()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
