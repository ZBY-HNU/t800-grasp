"""Odin2 bucket vision with synchronized display and candidate ROS outputs.

No publishers to task commands, MPC targets, robot modes, or motors exist here.
Run: python3 -m bucket_vision.node --assets /path/to/vision
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .display import Display
from .geometry import Calibration, fit_grasp, handle_rotation, transform, verify_handle_anchor
from .gravity import gravity_for_cloud, load_head_pitch_calibration
from .stereo import Stereo
from . import apriltag_pose
from . import stereo_depth


def stamp(message):
    return message.header.stamp.sec+message.header.stamp.nanosec*1e-9


def cloud_points(msg):
    """Respect PointCloud2 field offsets, endian, and row padding."""
    fields = {f.name: f for f in msg.fields}
    if any(n not in fields or fields[n].datatype != 7 or fields[n].count != 1 for n in ('x', 'y', 'z')):
        raise ValueError('Require float32 xyz point fields')
    endian = '>' if msg.is_bigendian else '<'
    dtype = np.dtype(dict(names=['x', 'y', 'z'], formats=[endian+'f4']*3,
                         offsets=[fields[n].offset for n in ('x', 'y', 'z')], itemsize=msg.point_step))
    data = np.ndarray((msg.height, msg.width), dtype, buffer=msg.data,
                      strides=(msg.row_step, msg.point_step))
    p = np.column_stack([data[n].ravel() for n in ('x', 'y', 'z')]).astype(float)
    r = np.linalg.norm(p, axis=1)
    return p[np.isfinite(p).all(axis=1) & (r > .25) & (r < 4)]


def choose_cloud(image_stamp, image_received, clouds, now, max_skew=.065, max_age=1.5):
    if image_stamp <= 0 or now-image_received > max_age: return None
    candidates = [c for c in clouds if c[0] > 0 and now-c[1] <= max_age]
    if not candidates: return None
    c = min(candidates, key=lambda c: abs(c[0]-image_stamp))
    if abs(c[0]-image_stamp) > max_skew or abs(c[1]-image_received) > .2: return None
    return c


def choose_pair(images, clouds, now, last, max_skew=.065, max_age=1.5):
    # dToF processing delivers its source timestamp later than RGB. Search the
    # RGB history against source stamps instead of pairing latest receipts.
    for image in reversed(images):
        if image[0] <= last: continue
        cloud = choose_cloud(image[0], image[1], clouds, now, max_skew, max_age)
        if cloud is not None: return image, cloud
    fallback = next((i for i in reversed(images) if i[0]>last and now-i[1]>=.3), None)
    return fallback, None


def pick_right(images, left_stamp, now, max_age=1.5):
    """Nearest right-eye frame in source time among locally fresh receipts.

    The pair skew is reported, not required: the device stamps both eyes from
    one clock (measured microsecond-level skew on hardware), and a preview
    should keep showing frames even if that property degrades.
    """
    candidates = [i for i in images if i[0] > 0 and now - i[1] <= max_age]
    if not candidates:
        return None
    return min(candidates, key=lambda i: abs(i[0] - left_stamp))


# Head-feedback gate bounds. The SDK stamps the joint source at zero, so every
# check is receipt-time based. Samples must bracket the image receipt within
# HEAD_BRACKET_S and agree to HEAD_VEL_MAX / HEAD_PTP_MAX; the feed must be
# alive within HEAD_FRESH_S of the decision. The 0.3 s poll timeout leaves
# holes up to ~0.35 s when the endpoint runs slow under load (measured on the
# camera unit 2026-10-16: holes 0.21-0.33 s against a 26 Hz feed), so the
# liveness bound is deliberately wider than one poll interval: the bracket
# window, not the liveness margin, is what pins a pose to its image.
HEAD_BRACKET_S = .15
HEAD_FRESH_S = .5
HEAD_VEL_MAX = .02
HEAD_PTP_MAX = .005
HEAD_JOINTS = ('J41_HEAD_PITCH', 'J42_HEAD_YAW')


def head_for_image(heads, image_received, now):
    """Joint pair backing one image, or None when the feedback cannot date it.

    ``heads`` holds (source_time, q, v) samples appended by the poller and
    ``image_received`` is the camera frame's local receipt time. Returns the
    sample closest to the image receipt when the bracket window holds
    stationary samples and the feed is still alive, None otherwise.
    """
    near = [h for h in heads if abs(h[0]-image_received) < HEAD_BRACKET_S]
    if not near or not heads or now-heads[-1][0] >= HEAD_FRESH_S:
        return None
    if (max(float(np.max(np.abs(h[2]))) for h in near) >= HEAD_VEL_MAX or
            float(np.max(np.ptp(np.array([h[1] for h in near]), axis=0))) >= HEAD_PTP_MAX):
        return None
    return dict(zip(HEAD_JOINTS, min(near, key=lambda h: abs(h[0]-image_received))[1]))


def resolve_max_age(value, stereo_primary):
    """Publish-age ceiling in seconds; None selects the deployment default.

    The dToF path publishes in ~0.7 s, so 1.5 s still means "the feed stalled".
    The stereo stage costs 1.3-1.9 s per frame on the camera unit (measured
    2026-10-16: inference 0.39-0.54 s, dense fit 0.63-0.78 s, handle rotation
    0.19-0.28 s; worst observed publish age 2.9 s), so a stereo-primary
    deployment gets 3.5 s - still refusing frames the feed outpaced.
    """
    if value is not None:
        return value
    return 3.5 if stereo_primary else 1.5


def deduplicate(detections, overlap=0.8):
    """Collapse detections that describe one object; keep the model's best score.

    The deployed checkpoint intermittently returns two boxes for this bucket - one
    around the body and one that additionally includes the base and its shadow -
    whose boxes overlap by 99% of the smaller area, just under the model's own
    IoU=0.7 NMS threshold. Measured on hardware 2026-10-14: IoU 0.679-0.700 with
    inter/min(area) 0.993-0.996 across 12 frames. Treating "one box almost entirely
    inside another" as one object fixes that without relaxing the genuine
    two-buckets rejection: two separate buckets produce boxes that overlap far
    less, so they still leave two detections and still reject.
    """
    kept = []
    for index, detection in sorted(enumerate(detections), key=lambda d: -d[1][1]):
        x0, y0, x1, y1 = detection[0]
        area = max(x1-x0, 0)*max(y1-y0, 0)
        duplicate = False
        for other in kept:
            ox0, oy0, ox1, oy1 = other[0]
            inter = (max(0, min(x1, ox1)-max(x0, ox0)) *
                     max(0, min(y1, oy1)-max(y0, oy0)))
            smaller = min(area, max(ox1-ox0, 0)*max(oy1-oy0, 0))
            if smaller > 0 and inter/smaller >= overlap:
                duplicate = True
                break
        if not duplicate: kept.append(detection)
    return kept


class Pipeline:
    def __init__(self, assets, model=None, conf=.4, threads=4, weights=None,
                 stereo_depth_enabled=False, stereo_min_depth=.30, stereo_block=5,
                 depth_order=('stereo', 'lidar')):
        self.calibration = Calibration(assets)
        self.conf = conf
        if model is None:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            model = YOLO(str(weights or Path(assets)/'bucket_pose_v1.pt'))
        self.model = model
        # Two depth stages share the same fit_grasp gates. The dense stereo cloud
        # is the primary source since 2026-10-16: it was the only stage that fit
        # the tested close-range placements where the pitched dToF sees the rim
        # but not the body (10/10 vs 0/10), and where both fit it landed on the
        # bail top while the dToF candidate hovered above the rim. The dToF
        # stage stays as the fallback; depth_order=('lidar','stereo') restores
        # the old precedence.
        self.depth_order = tuple(depth_order)
        if sorted(self.depth_order) != ['lidar', 'stereo']:
            raise ValueError('depth_order must be a permutation of (stereo, lidar)')
        self.stereo = (Stereo(assets, size=(640, 544))
                       if stereo_depth_enabled else None)
        self.stereo_min_depth = stereo_min_depth
        self.stereo_block = stereo_block
        # Measured J41 travel (vision/head_pitch_calibration.json). The encoder does not
        # report head motion on this firmware, so a floor-derived pitch is the only pose
        # signal; the calibration says whether that pitch is physically reachable and what
        # command would produce it. Absent the file, the old behaviour is unchanged.
        self.head_calibration = load_head_pitch_calibration()

    def process(self, image, points=None, head=None, right=None):
        started = time.monotonic()
        result = dict(state='NO_BUCKET', pose_valid=False, handle_pose=None,
                      point=None, frame_id=None, candidate_only=True, grasp_ready=False)
        c = self.calibration
        if image.shape[:2] != (c.camera.c['image_height'], c.camera.c['image_width']):
            return image, dict(result, state='IMAGE_CALIBRATION_SIZE_MISMATCH')
        prediction = self.model.predict(image, conf=self.conf, device='cpu', verbose=False)[0]
        annotated = prediction.plot()
        result['inference_s'] = time.monotonic()-started
        boxes = prediction.boxes
        keypoints = prediction.keypoints
        if boxes is None or not len(boxes):
            result['detections'] = 0
            return annotated, result
        detections = []
        for i in range(len(boxes)):
            kp_xy = (keypoints.xy[i, 0].cpu().numpy()
                     if keypoints is not None and keypoints.xy is not None else np.zeros(2))
            kp_conf = (float(keypoints.conf[i, 0])
                       if keypoints is not None and keypoints.conf is not None else 0.0)
            detections.append((boxes.xyxy[i].cpu().numpy(), float(boxes.conf[i]), kp_xy, kp_conf))
        raw_count = len(detections)
        detections = deduplicate(detections)
        result['detections'] = raw_count
        result['detections_unique'] = len(detections)
        if len(detections) != 1:
            return annotated, dict(result, state='MULTIPLE_BUCKETS')
        box, conf, kp, kp_conf = detections[0]
        result['confidence'] = conf
        result['keypoint_confidence'] = kp_conf
        result['keypoint_uv'] = kp.tolist()
        if kp_conf < .5:
            return annotated, dict(result, state='KEYPOINT_LOW_CONFIDENCE')
        if head is None: return annotated, dict(result, state='HEAD_FEEDBACK_MISSING')
        try:
            # The head encoder on this robot has been frozen at zero while the head
            # is physically pitched down (2026-10-18), so gravity is measured from
            # the floor in the same dToF cloud whenever that plane is visible. The
            # waist transform uses the pitch implied by that plane; the provenance
            # is reported so an assumed pose never looks measured.
            gravity = gravity_for_cloud(c, points, head, self.head_calibration)
            T = c.base_from_lidar(gravity['head'])
            # Standing task assumes the waist z axis approximately follows gravity.
            up = gravity['up']
            result.update({k: gravity[k] for k in (
                'up_source', 'floor_inliers', 'head_pitch_rad',
                'head_pitch_residual_deg', 'head_pitch_source',
                'head_pitch_implied_command_rad', 'head_pitch_within_travel',
                'head_pitch_calibrated_max_rad')})
            grasp, source = self._fit(image, points, right, box, kp, T, up, result)
            p = grasp.pop('point'); up = grasp.pop('up')
            result.update(grasp)
            result.update(depth_source=source,
                          point=transform(T, p).tolist(), sensor_point=p.tolist(),
                          frame_id=c.base_frame, state='ORIENTATION_UNCERTAIN')
            projected = c.camera.project(transform(c.T_camera_lidar, p))[0]
            cv2.drawMarker(annotated, tuple(np.round(projected).astype(int)), (50, 230, 100),
                           cv2.MARKER_CROSS, 18, 2)
            R = handle_rotation(image, kp, p, up, c.camera, c.T_camera_lidar)
            if R is not None:
                # waist-frame bar direction; PoseStability aggregates it over a window
                # because the Hough method succeeds on only a minority of frames
                result.update(orientation_source='image_hough',
                              bar_direction_waist=(T[:3, :3] @ R[:, 0]).tolist(),
                              up_waist=(T[:3, :3] @ up).tolist())
        except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
            result['state'] = str(exc)
        return annotated, result

    def _fit(self, image, points, right, box, kp, T, up, result):
        """Bucket fit through the configured depth stages, in order.

        Each attempted stage either returns a fit or records its rejection in
        ``result`` under ``<stage>_state`` ('OK' or the gate name); a stage
        skipped because an earlier one succeeded leaves no key. When every
        attempted stage fails, the raised message joins their rejections in
        stage order, so the headline state names both gates that stood between
        the frame and a candidate. The returned point stays in the sensor frame.
        """
        c = self.calibration
        errors = []
        for stage in self.depth_order:
            if stage == 'stereo':
                if self.stereo is None:
                    continue
                if right is None:
                    result['stereo_state'] = 'NO_SYNCED_RIGHT'
                    errors.append('NO_SYNCED_RIGHT')
                    continue
                try:
                    grasp = stereo_depth.fit_stereo(self.stereo, c, image, right, box, kp, up,
                                                    min_depth=self.stereo_min_depth,
                                                    block=self.stereo_block)
                    verify_handle_anchor(grasp)
                except ValueError as exc:
                    result['stereo_state'] = str(exc)
                    errors.append(str(exc))
                    continue
                result['stereo_state'] = 'OK'
                return grasp, 'stereo_sgbm'
            if stage == 'lidar':
                if points is None:
                    result['lidar_state'] = 'NO_SYNCED_CLOUD'
                    errors.append('NO_SYNCED_CLOUD')
                    continue
                uv = c.camera.project(transform(c.T_camera_lidar, points))
                try:
                    grasp = fit_grasp(points, uv, box, kp, c.camera, c.T_camera_lidar, up)
                    verify_handle_anchor(grasp)
                except ValueError as exc:
                    result['lidar_state'] = str(exc)
                    errors.append(str(exc))
                    continue
                result['lidar_state'] = 'OK'
                return grasp, 'lidar'
        raise ValueError(' / '.join(errors) or 'NO_DEPTH_SOURCE')


class AprilTagPipeline:
    """AprilTag bucket pose, expressed in the same contract as the YOLO pipeline.

    The tag yields a full 6-DOF pose, so the handle point and the bar direction
    come from the mounting transform rather than from a cylinder/bail fit. The
    output is deliberately the same shape the rest of the chain consumes:
    ``point`` (handle centre, LINK_WAIST_YAW), ``handle_pose`` (position +
    quaternion whose x axis is the bar), plus tag diagnostics. No depth stage
    runs at all, which also removes the 1.3-1.9 s stereo latency from the path.
    """

    def __init__(self, assets, tag, camera=None, max_constrained_residual_px=3.0):
        self.calibration = Calibration(assets)
        self.camera = camera or self.calibration.camera
        self.tag = tag
        self.max_constrained_residual_px = max_constrained_residual_px
        # bucket Z in the tag frame; used only to check the bucket is upright
        if tag.get('detail') and tag['detail'].get('T_bucket_tag') is not None:
            T_bucket_tag = np.asarray(tag['detail']['T_bucket_tag'], float)
            self.T_bucket_tag = T_bucket_tag
            self.up_in_tag = T_bucket_tag[:3, :3].T @ np.array([0., 0., 1.])
        else:
            self.T_bucket_tag = None
            self.up_in_tag = None

    def process(self, image, head):
        started = time.monotonic()
        result = dict(state='NO_BUCKET', pose_valid=False, handle_pose=None,
                      point=None, frame_id=None, candidate_only=True,
                      grasp_ready=False, source='apriltag', tag_id=self.tag['tag_id'])
        c = self.calibration
        if image.shape[:2] != (c.camera.c['image_height'], c.camera.c['image_width']):
            return image, dict(result, state='IMAGE_CALIBRATION_SIZE_MISMATCH')
        if head is None:
            return image, dict(result, state='HEAD_FEEDBACK_MISSING')
        try:
            estimate = apriltag_pose.detect_grasp_fisheye(
                image, self.camera, self.tag['tag_size_m'], self.tag['T_tag_grasp'],
                tag_id=self.tag['tag_id'], dictionary=self.tag['dictionary'])
        except ValueError as exc:
            message = str(exc)
            # "no tag" and "one tag among several" are the ordinary not-found
            # cases; everything else is a measured tag the gates refused.
            state = 'NO_BUCKET' if message == 'TAG_NOT_UNIQUE_OR_MISSING' else message
            return image, dict(result, state=state, tag_state=message)
        annotation = self._annotate(image, estimate)
        T_base_camera = c.base_from_lidar(head) @ np.linalg.inv(c.T_camera_lidar)
        branches = [estimate] + list(estimate.get('alternatives') or [])
        up_world = np.array([0., 0., 1.])
        measured = []
        for branch in branches:
            T_base_tag = T_base_camera @ branch['T_camera_tag']
            T_base_grasp = T_base_camera @ branch['T_camera_grasp']
            bar = T_base_grasp[:3, 0]
            if abs(float(bar @ up_world)) > .34:      # a bar must be horizontal
                continue
            score = 1.0
            if self.up_in_tag is not None:
                # The tag is mounted flat on the bucket top (or inner bottom), so
                # its normal is the bucket's up axis. This is what separates the
                # two IPPE solutions: the mirror branch tilts the normal away from
                # vertical by roughly twice the incidence angle.
                score = float((T_base_tag[:3, :3] @ self.up_in_tag) @ up_world)
            measured.append(dict(point=T_base_grasp[:3, 3], bar=bar,
                                 branch=branch, score=score,
                                 T_base_tag=T_base_tag))
        # Pick the IPPE branch whose normal is closest to vertical. The mirror
        # branch is about twice the incidence angle away (60-80 deg here), so a
        # loose prefilter is enough to separate them; the free solution's own
        # tilt is noisy at small tag sizes and the constrained re-solve below is
        # what actually enforces uprightness. Gating on the free tilt here
        # would reject tags that the constrained solve can still measure.
        upright = [m for m in measured
                   if m['score'] >= math.cos(math.radians(35.))]
        if not upright:
            best = max(measured, key=lambda m: m['score']) if measured else None
            return annotation, dict(result, state='BUCKET_TILTED',
                                    tag_upright_score=round(best['score'], 5)
                                    if best else None,
                                    tag_distance_m=estimate['distance_m'])
        upright.sort(key=lambda m: -m['score'])
        best = upright[0]
        if self.up_in_tag is None:
            return annotation, dict(result, state='TAG_MOUNT_HAS_NO_BUCKET_FRAME',
                                    tag_distance_m=estimate['distance_m'])
        try:
            T_base_tag, constrained_residual, yaw = apriltag_pose.refine_upright(
                T_base_camera, self.camera, estimate['corners_px'],
                self.tag['tag_size_m'], best['branch']['T_camera_tag'],
                T_bucket_tag=self.T_bucket_tag)
        except ValueError as exc:
            return annotation, dict(result, state=str(exc),
                                    tag_distance_m=estimate['distance_m'])
        result['tag_constrained_reprojection_rms_px'] = constrained_residual
        if constrained_residual > self.max_constrained_residual_px:
            return annotation, dict(result, state='BUCKET_TILTED',
                                    tag_upright_score=round(best['score'], 5),
                                    tag_constrained_reprojection_rms_px=constrained_residual,
                                    tag_distance_m=estimate['distance_m'])
        T_base_grasp = T_base_tag @ self.tag['T_tag_grasp']
        bar = T_base_grasp[:3, 0]
        bar = bar - up_world * float(bar @ up_world)
        norm = np.linalg.norm(bar)
        if norm < 1e-6:
            return annotation, dict(result, state='TAG_ORIENTATION_UNSTABLE',
                                    tag_distance_m=estimate['distance_m'])
        bar /= norm
        point = T_base_grasp[:3, 3]
        result.update(
            point=point.tolist(), handle_pose=None,
            frame_id=c.base_frame, state='TAG_POSE_ACCUMULATING',
            bar_direction_waist=bar.tolist(), up_waist=[0., 0., 1.],
            tag_upright_score=best['score'],
            tag_branch_margin=(upright[0]['score'] - upright[1]['score']
                               if len(upright) > 1 else None),
            tag_branch_count=len(measured),
            tag_yaw_rad=yaw,
            tag_distance_m=estimate['distance_m'],
            tag_side_px=estimate['side_px'],
            tag_reprojection_rms_px=estimate['reprojection_rms_px'],
            tag_virtual_reprojection_rms_px=estimate['virtual_reprojection_rms_px'],
            tag_corners_px=estimate['corners_px'].tolist(),
            tag_size_m=self.tag['tag_size_m'],
            tag_mounting=self.tag['mounting'],
            tag_mount_measured=self.tag['measured'],
            T_camera_tag=estimate['T_camera_tag'].tolist(),
            T_base_tag=T_base_tag.tolist(),
            bucket_up_waist=(T_base_tag[:3, :3] @ self.up_in_tag).tolist(),
            inference_s=time.monotonic() - started)
        return annotation, result

    def _annotate(self, image, estimate):
        annotated = image.copy()
        corners = estimate['corners_px'].astype(np.int32).reshape(1, 4, 2)
        cv2.polylines(annotated, corners, True, (0, 220, 0), 2)
        center = corners.reshape(4, 2).mean(axis=0).astype(int)
        cv2.drawMarker(annotated, tuple(center), (0, 220, 0),
                       cv2.MARKER_CROSS, 16, 2)
        text = 'tag %d  %.2f m  %.1f px' % (self.tag['tag_id'],
                                            estimate['distance_m'],
                                            estimate['side_px'])
        cv2.putText(annotated, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (0, 220, 0), 1)
        return annotated


class TagStability:
    """Require a repeatable tag pose before publishing it as a candidate.

    A single tag frame already gives position and orientation, so this gate is
    the lightweight counterpart of PoseStability: four consecutive frames whose
    handle points agree within ``position_spread_m`` and whose bar directions
    agree within ``angle_spread_deg``. The IPPE mirror branch is not handled
    here - the pipeline rejects it geometrically with the tag-normal/vertical
    prior before this gate sees the sample - so a wrong branch cannot be
    averaged in. A jump clears the window instead of averaging across it.
    """

    def __init__(self, count=4, position_spread_m=.008, angle_spread_deg=4.0,
                 max_gap_s=.8, jump_m=.05):
        self.count = count
        self.position_spread_m = position_spread_m
        self.angle_limit = math.cos(math.radians(angle_spread_deg))
        self.max_gap_s = max_gap_s
        self.jump_m = jump_m
        self.samples = []

    def _clear(self):
        self.samples.clear()

    def update(self, result, now):
        if result.get('point') is None or result.get('bar_direction_waist') is None:
            self._clear()
            return result
        if result.get('state') == 'TAG_POSE_AMBIGUOUS':
            self._clear()
            result.update(pose_valid=False, handle_pose=None)
            return result
        point = np.asarray(result['point'], float)
        bar = np.asarray(result['bar_direction_waist'], float)
        bar /= max(np.linalg.norm(bar), 1e-12)
        if self.samples:
            last_time, last_point, _ = self.samples[-1]
            if (now - last_time > self.max_gap_s or
                    np.linalg.norm(point - last_point) > self.jump_m):
                self._clear()
        self.samples.append((now, point, bar))
        del self.samples[:-max(self.count, 1)]
        points = np.array([s[1] for s in self.samples])
        bars = np.array([s[2] for s in self.samples])
        spread = float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)))
        step = float(np.max(np.linalg.norm(np.diff(points, axis=0), axis=1))) \
            if len(points) > 1 else 0.
        result['position_spread_m'] = spread
        result['max_step_m'] = step
        result['stable_frames'] = len(self.samples)
        if len(self.samples) < self.count or step > self.jump_m:
            result.update(state='TAG_POSE_UNSTABLE', pose_valid=False, handle_pose=None)
            return result
        if spread > self.position_spread_m:
            result.update(state='TAG_POSE_UNSTABLE', pose_valid=False, handle_pose=None)
            return result
        # The bar is symmetric: a tag read upside-down reports the same grasp
        # with the opposite sign, so align before averaging.
        bars = np.where((bars @ bars[0])[:, None] < 0, -bars, bars)
        consensus = bars.mean(axis=0)
        consensus /= max(np.linalg.norm(consensus), 1e-12)
        worst = float(np.min(bars @ consensus))
        result['bar_spread_deg'] = float(np.degrees(np.arccos(np.clip(worst, -1., 1.))))
        if worst < self.angle_limit:
            result.update(state='TAG_ORIENTATION_UNSTABLE', pose_valid=False,
                          handle_pose=None)
            return result
        mean_point = points.mean(axis=0)
        up = np.array([0., 0., 1.])
        bar = consensus - up * float(consensus @ up)
        norm = np.linalg.norm(bar)
        if norm < 1e-6:
            result.update(state='TAG_ORIENTATION_UNSTABLE', pose_valid=False,
                          handle_pose=None)
            return result
        bar /= norm
        lateral = np.cross(up, bar)
        lateral /= np.linalg.norm(lateral)
        quaternion = Rotation.from_matrix(
            np.column_stack((bar, lateral, up))).as_quat()
        result.update(point=mean_point.tolist(),
                      handle_pose=mean_point.tolist() + quaternion.tolist(),
                      state='TAG_CANDIDATE_POSE', pose_valid=True)
        return result


def gate_unverified_tag(result, tag):
    """Keep an uncalibrated tag visible in status without exporting a grasp pose."""
    if result.get('source') != 'apriltag' or result.get('point') is None:
        return result
    if tag['measured'] and tag['metric_accuracy_verified']:
        return result
    result['tag_candidate_point'] = result['point']
    result.update(state='TAG_CALIBRATION_REQUIRED', point=None,
                  handle_pose=None, pose_valid=False)
    return result


class PoseStability:
    """Require repeatable candidates before publishing an orientation.

    The position must repeat over consecutive frames. The bar direction is
    aggregated over a time window instead: the Hough measurement succeeds on only
    about 40% of live frames (measured 2026-10-14), so requiring four consecutive
    successes would effectively never publish, while requiring a single arbitrary
    success would publish an outlier. The largest group of measurements agreeing
    within 20 degrees, at least bar_count of them and at least 1.5x the runner-up
    group, defines the bar; a bucket that moved (position jump) clears the window.
    """
    def __init__(self, count=4, bar_count=6, bar_window=30.0):
        self.samples=deque(maxlen=count)
        self.bars=deque()
        self.bar_count=bar_count
        self.bar_window=bar_window

    def _bar_consensus(self):
        directions=[d for _,d in self.bars]
        if len(directions)<self.bar_count:return None
        limit=np.cos(np.deg2rad(20))
        groups=[[c for c in directions if abs(seed@c)>=limit] for seed in directions]
        dominant=max(groups,key=len)
        others=[c for c in directions
                if not any(abs(c@d)>=limit for d in dominant)]
        runner=max((sum(abs(c@d)>=limit for d in others) for c in others),default=0)
        if len(dominant)<self.bar_count or len(dominant)<1.5*runner:return None
        mean=np.mean(dominant,axis=0);mean/=np.linalg.norm(mean)
        spread=max(np.degrees(np.arccos(np.clip(abs(mean@c),-1,1))) for c in dominant)
        # A dominant group whose members span most of the gate has a meaningless mean;
        # live windows that mixed the two direction families reached 65-86 deg spread
        # (2026-10-14), so refuse to publish above 25 deg rather than average across.
        if spread>25.0:return None
        return mean,float(spread),len(dominant)

    def update(self, result, now):
        while self.bars and now-self.bars[0][0]>self.bar_window:
            self.bars.popleft()
        direction=result.get('bar_direction_waist')
        if direction is not None:
            d=np.asarray(direction,float);d=d/max(np.linalg.norm(d),1e-12)
            if d[np.argmax(abs(d))]<0:d=-d
            self.bars.append((now,d))
        if result.get('point') is None:
            # A missing depth observation makes earlier Hough directions stale.
            # Otherwise a later four-frame position run can reuse six bars from
            # before a handle/rim anchor dropout and publish a spurious pose.
            self.samples.clear();self.bars.clear();return result
        pose=np.asarray(result['point'])
        if self.samples and now-self.samples[-1][0]>1.5:self.samples.clear()
        self.samples.append((now,pose))
        p=np.array([v for _,v in self.samples])
        spread=float(np.max(np.linalg.norm(p-p.mean(axis=0),axis=1)))
        result['position_spread_m']=spread
        result['stable_frames']=len(self.samples)
        if spread>.015:
            # the bucket moved: measurements from before the jump are not comparable
            self.bars.clear()
        consensus=self._bar_consensus()
        result['bar_samples']=len(self.bars)
        if consensus is None:
            # position samples keep accumulating while the bar direction is still
            # gathering agreement; they are only reset by a missing point or a jump
            result.update(state='ORIENTATION_ACCUMULATING',pose_valid=False,handle_pose=None)
            return result
        mean,bar_spread,members=consensus
        result.update(orientation_spread_deg=bar_spread,bar_consensus_samples=members)
        if len(self.samples)<self.samples.maxlen or spread>.015:
            result.update(state='POSE_UNSTABLE',pose_valid=False,handle_pose=None)
            return result
        up=np.asarray(result.get('up_waist') or [0.,0.,1.],float)
        up=up/np.linalg.norm(up)
        x=mean-up*float(mean@up)
        if np.linalg.norm(x)<1e-6:return result
        x/=np.linalg.norm(x)
        y=np.cross(up,x);y/=np.linalg.norm(y)
        x=np.cross(y,up)
        q=Rotation.from_matrix(np.column_stack((x,y,up))).as_quat()
        result.update(handle_pose=result['point']+q.tolist(),
                      pose_valid=True,state='CANDIDATE_POSE')
        return result


def live(args, display):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    from sensor_msgs.msg import PointCloud2
    from geometry_msgs.msg import PoseStamped, PointStamped
    from std_msgs.msg import String
    from rosidl_runtime_py.utilities import get_message

    rclpy.init()
    node = Node('bucket_vision_v2')
    lock = threading.Lock()
    images, clouds, heads = deque(maxlen=40), deque(maxlen=20), deque(maxlen=200)
    head_samples = deque(maxlen=2000)
    rights = deque(maxlen=40)
    seen = dict(image=0., cloud=0., right=0.)
    stats = dict(images=0, clouds=0, heads=0, rejected_clouds=0, rights=0)
    pipeline_ready = threading.Event()

    def on_image(msg):
        now = time.monotonic(); ts = stamp(msg)
        with lock:
            if ts <= seen['image']: return
            seen['image'] = ts
            images.append((ts, now, bytes(msg.data), node.get_clock().now().to_msg()))
            stats['images'] += 1
        if not pipeline_ready.is_set():
            display.update(dict(state='MODEL_LOADING', mode='live', pose_valid=False,
                                point=None, handle_pose=None, image_stamp=ts), msg.data, now)

    def on_right(msg):
        now = time.monotonic(); ts = stamp(msg)
        with lock:
            if ts <= seen['right']: return
            seen['right'] = ts
            rights.append((ts, now, bytes(msg.data)))
            stats['rights'] += 1

    def on_cloud(msg):
        now = time.monotonic(); ts = stamp(msg)
        try: p = cloud_points(msg)
        except (ValueError, TypeError, BufferError):
            with lock: stats['rejected_clouds'] += 1
            return
        with lock:
            if ts <= seen['cloud']: return
            seen['cloud'] = ts
            clouds.append((ts, now, p, msg.header.frame_id))
            stats['clouds'] += 1

    def on_head(msg):
        # Official serial_t800pro 43-joint wire order, verified by SDK contract.
        # The vendor velocity for J41/J42 is a frozen field on this firmware
        # (measured 2026-10-18: positions constant, velocity fixed bit-for-bit at
        # (0.0054, -0.0805)), so the stationary gate uses position differences
        # over a ~0.1 s window instead of msg.velocity.
        if len(msg.position) != 43 or len(msg.velocity) != 43: return
        q = np.asarray(msg.position[41:43], float)
        if not np.isfinite(q).all(): return
        now = time.monotonic()
        with lock:
            head_samples.append((now, q))
            old = head_samples[0]
            for sample in head_samples:
                if now-sample[0] >= .1: old = sample
                else: break
            dt = now-old[0]
            v = (q-old[1])/dt if dt > 1e-3 else np.zeros(2)
            heads.append((now, q, v))
            stats['heads'] += 1

    node.create_subscription(CompressedImage, args.image_topic, on_image, qos_profile_sensor_data)
    tag_pipeline = args.source == 'apriltag'
    if tag_pipeline:
        tag = apriltag_pose.load_config(args.tag_config)
        print('AprilTag source: id=%d size=%.1f mm dictionary=%s mounting=%s measured=%s'
              % (tag['tag_id'], 1000 * tag['tag_size_m'], tag['dictionary'],
                 tag['mounting'], tag['measured']), flush=True)
    else:
        if args.stereo_depth:
            node.create_subscription(CompressedImage, args.right_topic, on_right,
                                     qos_profile_sensor_data)
        node.create_subscription(PointCloud2, args.cloud_topic, on_cloud,
                                 qos_profile_sensor_data)
    node.create_subscription(get_message('interface_protocol/msg/JointState'),
                             '/hardware/joint_state', on_head, qos_profile_sensor_data)
    stop_head = threading.Event()
    if args.head_url:
        def poll_head():
            from urllib.request import urlopen
            last_sequence = None
            while not stop_head.is_set():
                try:
                    before=time.monotonic()
                    with urlopen(args.head_url,timeout=.3) as response: value=json.load(response)
                    now=time.monotonic()
                    q,v=np.asarray(value['q']),np.asarray(value['v'])
                    age=value['age_s']+now-before
                    if (value['sequence']!=last_sequence and 0 <= age < .1 and
                            q.shape==(2,) and v.shape==(2,) and np.isfinite(np.r_[q,v]).all()):
                        with lock:
                            heads.append((now-age,q,v));stats['heads']+=1
                        last_sequence=value['sequence']
                except (OSError,ValueError,KeyError,TypeError): pass
                stop_head.wait(.03)
        threading.Thread(target=poll_head,daemon=True).start()
    pose_pub = node.create_publisher(PoseStamped, '/t800/vision/handle_pose', 1)
    point_pub = node.create_publisher(PointStamped, '/t800/vision/handle_point', 1)
    status_pub = node.create_publisher(String, '/t800/vision/status', 1)
    image_pub = node.create_publisher(CompressedImage, '/t800/vision/annotated/compressed', 1)
    node.create_timer(.2, lambda: status_pub.publish(String(data=json.dumps(display.snapshot()[0]))))
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    if tag_pipeline:
        pipeline = AprilTagPipeline(args.assets, tag)
        stability = TagStability(count=args.tag_stable_frames)
        model_name = 'apriltag_%s_%dmm' % (tag['mounting'], round(1000 * tag['tag_size_m']))
        print('AprilTag pipeline ready (no YOLO, no depth stage).', flush=True)
    else:
        print('Loading bucket pose model on CPU...', flush=True)
        if args.depth_source == 'stereo' and not args.stereo_depth:
            print('WARNING: --depth-source stereo without --stereo-depth; the stereo '
                  'stage is disabled and every frame uses the lidar stage', flush=True)
        pipeline = Pipeline(args.assets, conf=args.conf, threads=args.threads,
                            weights=args.model, stereo_depth_enabled=args.stereo_depth,
                            stereo_min_depth=args.stereo_min_depth,
                            stereo_block=args.stereo_block,
                            depth_order=(args.depth_source,
                                         'lidar' if args.depth_source == 'stereo' else 'stereo'))
        stability = PoseStability()
        model_name = (Path(pipeline.model.ckpt_path).name
                      if hasattr(pipeline.model, 'ckpt_path') else 'unknown')
    pipeline_ready.set()
    print('Model ready; waiting for camera frames.', flush=True)
    last = 0.
    try:
        while rclpy.ok():
            with lock:
                if tag_pipeline:
                    image = next((i for i in reversed(images) if i[0] > last), None)
                    cloud = None
                    right_frame_msg = None
                else:
                    image,cloud=choose_pair(list(images),list(clouds),time.monotonic(),last,args.max_skew,args.max_age)
                    right_frame_msg=(pick_right(list(rights),image[0],time.monotonic(),args.max_age)
                                     if (pipeline.stereo is not None and image is not None) else None)
                hs = list(heads); counters = dict(stats)
            if image is None or image[0] == last:
                time.sleep(.02); continue
            last = image[0]
            head = head_for_image(hs, image[1], time.monotonic())
            frame = cv2.imdecode(np.frombuffer(image[2], np.uint8), cv2.IMREAD_COLOR)
            if frame is None: continue
            right = None
            if right_frame_msg is not None:
                decoded = cv2.imdecode(np.frombuffer(right_frame_msg[2], np.uint8),
                                       cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape == frame.shape:
                    right = decoded
            try:
                if tag_pipeline:
                    ann, value = pipeline.process(frame, head)
                else:
                    ann, value = pipeline.process(frame, cloud[2] if cloud else None, head, right)
                value = stability.update(value, time.monotonic())
                if tag_pipeline:
                    value = gate_unverified_tag(value, tag)
            except Exception as exc:
                ann, value = frame, dict(state='INFERENCE_ERROR: '+type(exc).__name__, pose_valid=False,
                                        handle_pose=None, point=None)
                node.get_logger().error(str(exc))
            value.update(mode='live', image_stamp=image[0], cloud_stamp=cloud[0] if cloud else None,
                         skew_s=abs(image[0]-cloud[0]) if cloud else None,
                         sensor_frame=cloud[3] if cloud else None, counters=counters,
                         right_available=right is not None,
                         stereo_skew_s=(abs(image[0]-right_frame_msg[0])
                                        if right_frame_msg is not None else None),
                         head_sync='stationary_receipt_time_only', calibration_date='2026-10-07',
                         source='apriltag' if tag_pipeline else 'yolo',
                         model_name=model_name)
            if tag_pipeline:
                value.update(tag_config=str(args.tag_config),
                             tag_mount_measured=tag['measured'],
                             metric_accuracy_verified=tag['metric_accuracy_verified'])
            if time.monotonic()-image[1] > args.max_age:
                value.update(state='STALE_CAMERA', pose_valid=False,
                             handle_pose=None, point=None, tag_candidate_point=None)
            if value.get('point') is not None:
                msg = PointStamped(); msg.header.frame_id = value['frame_id']; msg.header.stamp = image[3]
                msg.point.x, msg.point.y, msg.point.z = value['point']; point_pub.publish(msg)
            if value.get('pose_valid'):
                msg = PoseStamped(); msg.header.frame_id = value['frame_id']; msg.header.stamp = image[3]
                p = value['handle_pose']; msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = p[:3]
                msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = p[3:]
                pose_pub.publish(msg)
            cv2.putText(ann, value['state'][:65], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 200, 255), 2)
            ok, jpg = cv2.imencode('.jpg', ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                display.update(value, jpg.tobytes(), image[1])
                msg = CompressedImage(); msg.header.stamp = image[3]; msg.header.frame_id = 'device0/camera0'
                msg.format = 'jpeg'; msg.data = jpg.tobytes(); image_pub.publish(msg)
            print(json.dumps(dict(value, age_s=time.monotonic()-image[1])), flush=True)
    finally:
        stop_head.set()
        rclpy.try_shutdown(); spin.join(timeout=2); node.destroy_node()


def replay(args, display):
    """Archived images are explicitly labelled replay, never publish ROS poses."""
    pipeline = Pipeline(args.assets, conf=args.conf, threads=args.threads, weights=args.model)
    files = sorted(Path(args.replay).glob('*.jpg'))
    if not files: raise ValueError('No replay images')
    while True:
        for path in files:
            image = cv2.imread(str(path))
            ann, result = pipeline.process(image)
            result.update(mode='replay', filename=path.name, pose_valid=False)
            _, jpg = cv2.imencode('.jpg', ann)
            display.update(result, jpg.tobytes(), time.monotonic())
            time.sleep(.5)
        if args.once: return


def main():
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=18777)
    ap.add_argument('--conf', type=float, default=.4)
    ap.add_argument('--model', type=Path, help='Explicit checkpoint; default is preserved bucket_pose_v1.pt')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-age', type=float, default=None,
                    help='Publish-age ceiling in seconds; default 1.5, or 3.5 when the '
                         'stereo stage is primary (measured stereo latency fits inside it)')
    ap.add_argument('--max-skew', type=float, default=.065)
    ap.add_argument('--head-url', help='Optional read-only motion-unit endpoint, e.g. http://192.168.0.163:18778/head')
    ap.add_argument('--image-topic', default='/manifold/ODIN2/device0/camera0/compressed')
    ap.add_argument('--cloud-topic', default='/manifold/ODIN2/device0/cloud/raw')
    ap.add_argument('--stereo-depth', action='store_true',
                    help='Enable the dense SGBM stereo depth stage (camera0+camera1); '
                         'it is tried first unless --depth-source lidar')
    ap.add_argument('--depth-source', choices=('stereo', 'lidar'), default='stereo',
                    help='Stage tried first; the other runs as fallback when enabled. '
                         'stereo needs --stereo-depth and a synced right frame')
    ap.add_argument('--right-topic', default='/manifold/ODIN2/device0/camera1/compressed')
    ap.add_argument('--stereo-min-depth', type=float, default=.30,
                    help='Nearest depth the disparity search must cover, metres')
    ap.add_argument('--stereo-block', type=int, default=5)
    ap.add_argument('--source', choices=('yolo', 'apriltag'), default='yolo',
                    help='Perception source. yolo keeps the trained keypoint + depth '
                         'cylinder pipeline (default); apriltag measures a printed tag '
                         'and needs --tag-config. The output contract is identical.')
    ap.add_argument('--tag-config', type=Path, default=Path('apriltag_bucket.json'),
                    help='AprilTag size, id, dictionary and tag->grasp mounting '
                         '(relative paths are resolved next to --assets)')
    ap.add_argument('--tag-stable-frames', type=int, default=4,
                    help='Consecutive agreeing tag frames required before a pose is '
                         'published')
    ap.add_argument('--replay', type=Path)
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()
    if args.source == 'apriltag':
        if args.replay:
            ap.error('--replay needs head feedback, which archived frames do not carry; '
                     'use --source yolo for replay or the offline tag validator')
        if not args.tag_config.exists():
            candidate = args.assets / args.tag_config
            if candidate.exists():
                args.tag_config = candidate
            else:
                ap.error('--source apriltag requires --tag-config (default: '
                         'apriltag_bucket.json next to the assets)')
        args.max_age = 1.0 if args.max_age is None else args.max_age
    else:
        args.max_age = resolve_max_age(args.max_age,
                                       args.stereo_depth and args.depth_source == 'stereo')
    display = Display(args.host, args.port, args.max_age)
    print(f'Bucket vision: http://{args.host}:{args.port}', flush=True)
    try:
        if args.replay: replay(args, display)
        else: live(args, display)
    except KeyboardInterrupt: pass
    finally: display.close()


if __name__ == '__main__': main()
