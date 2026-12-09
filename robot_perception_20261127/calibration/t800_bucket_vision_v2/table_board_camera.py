#!/usr/bin/env python3
"""Table top AprilTag board localization from the real head camera.

This is the real-robot counterpart of ``standing_bucket_apriltag_camera.py``: it
consumes the factory Odin camera stream, detects the three 72 mm 16h5 tags on the
table, and publishes the bucket pose in the same shape the standing task server
already consumes. Nothing here renders or knows a ground-truth bucket pose; the
estimate comes only from detected corners, the factory FishPoly calibration, the
known board layout and the head joint feedback.

Run it on the camera unit (192.168.0.162) where the Odin driver publishes
``/manifold/ODIN2/device0/camera0/compressed``, or on the motion unit with the
camera stream bridged over the robot DDS.

Topics
  in   /manifold/ODIN2/device0/camera0/compressed   CompressedImage
  in   /hardware/joint_state                        interface_protocol/JointState
  out  /t800/bucket_camera/apriltag                 String (JSON, task-server format)

The board pose is reported in LINK_WAIST_YAW, the same frame the factory camera
extrinsic is calibrated in. There is no fallback to a stale pose or to a scene
coordinate: every frame either produces a fresh estimate or an explicit reason.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CompressedImage, PointCloud2
from std_msgs.msg import String

from bucket_vision import table_bucket_tags as tags
from bucket_vision.geometry import Calibration
from bucket_vision.gravity import gravity_for_cloud, load_head_pitch_calibration
from bucket_vision.node import cloud_points
from bucket_vision.table_apriltag import Camera

DEFAULT_ASSETS = '/bucket_vision'
# The factory head travels J41 in [-0.523, 0.523] and J42 in [-1.222, 1.222].
# Outside that the calibration's kinematic chain is being fed an invalid pose.
HEAD_LIMITS = {'J41_HEAD_PITCH': (-0.523, 0.523), 'J42_HEAD_YAW': (-1.222, 1.222)}
# Frames in the position median window. Planar PnP depth noise on a 72 mm tag is
# a few millimetres per frame; the task server plans on one sample and rejects the
# run if the next moves more than 5 mm, so unsmoothed output looks like a moving
# scene. Rotation comes from the newest frame, position from the median.
#
# 11 instead of 5. Measured 2026-11-10 with the bucket untouched: the published
# waist-frame z moved between -0.4216 and -0.4816, a 60 mm spread, while x and y
# stayed within a few millimetres. A 5-frame window turns over in about half a
# second, so a run of bad depth solutions became a run of published values. The
# wider window averages the run out and still follows real motion, which the task
# gates at 20 mm anyway.
POSE_MEDIAN = 11
# Samples further than this from the window's own median are dropped before the
# median is recomputed. A single bad planar-PnP frame can otherwise shift the
# published position by tens of millimetres and drag the planner with it.
POSE_OUTLIER_M = 0.02
# The bucket cannot move by itself while the task waits to grasp it, so a
# solution far from the running reference is a bad depth solve rather than
# motion. Deliberately looser than the median window: this catches gross
# outliers only, and a bucket that really was moved is re-adopted after
# POSE_RELOCK_AFTER consecutive frames agree on the new place.
POSE_TRACK_GAP_M = 0.04
POSE_RELOCK_AFTER = 6
# Measured 2026-10-24 on this camera: a properly pitched-down view (J41 commanded
# 0.35 rad) fits the floor with 7500-7620 inliers, while a grazing transition frame
# produced 5648 and a head-level view produced no usable fit at all. floor_normal()
# itself accepts anything above 300, so it will happily return a number from a
# mostly-wall or mostly-distorted cloud. Require the fit to look like the real
# floor before its derived pitch is allowed to move the waist->world transform.
HEAD_PITCH_MIN_FLOOR_INLIERS = 6500
# The planar-PnP mirror branch sits tens of millimetres from the correct one
# (measured span 76 mm in z). A frame further than this from the held branch is
# treated as having flipped rather than as real motion, because the bucket does
# not move by itself while the task is waiting to grasp it.
BRANCH_TRACK_GAP_M = 0.03
# After this many consecutive flipped frames, accept the new branch instead of
# rejecting forever - that many frames in a row means the tag genuinely moved.
BRANCH_RELOCK_AFTER = 15


def decode_image(message):
    data = np.frombuffer(message.data, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError('IMAGE_DECODE_FAILED')
    return image


def transform(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix
    return result


class TableBoardCamera(Node):
    def __init__(self, assets, image_topic, cloud_topic, supersample, min_side_px,
                 tick_period, head_url=None, grasp_config=None, status_port=18777, fixed_tag_id=None):
        super().__init__('table_board_camera')
        self.calibration = Calibration(assets)
        # Preserve the existing PnP pixel grid and quality thresholds. Detection
        # runs on native pixels; enlarging a live image adds no sensor detail.
        self.fish = (self.calibration.scaled_camera(supersample)
                     if supersample != 1 else self.calibration.camera)
        self.estimator_camera = Camera({
            'model': 'fishpoly',
            'image_size': [self.fish.c['image_width'], self.fish.c['image_height']],
            'parameters': self.fish.c})
        config = tags.board_config()
        config['min_side_px'] = float(min_side_px)
        self.tag_config = config
        self.fixed_tag_id = fixed_tag_id
        self.head = None
        self.head_stamp = 0.0
        self.frame_sequence = 0
        self.history = []
        # Last accepted tag pose in LINK_WAIST_YAW; keeps the planar-PnP mirror
        # solution from alternating between branches frame to frame.
        self.branch_reference = None
        # Running reference for the depth gate, plus a counter of consecutive
        # frames that disagreed with it. See POSE_TRACK_GAP_M.
        self.pose_reference = None
        self.pose_rejections = 0
        self.cloud = None
        self.cloud_stamp = 0.0
        self.head_calibration = load_head_pitch_calibration(
            str(Path(assets, 'head_pitch_calibration.json')))
        # Handle transform from the same config the task server uses, so the point
        # this node publishes cannot drift from the one the pick planner consumes.
        config_path = Path(grasp_config) if grasp_config else Path(assets, 'bucket_config.json')
        self.grasp_config = json.loads(config_path.read_text())
        self.last_tick = 0.0
        self.tick_period = tick_period
        self.last_record = dict(state='WAITING_FOR_CAMERA', pose_valid=False,
                                candidate_only=True, grasp_ready=False,
                                source='apriltag_table_board')
        self.pose_pub = self.create_publisher(String, '/t800/bucket_camera/apriltag', 10)
        self.create_subscription(CompressedImage, image_topic, self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, cloud_topic, self.on_cloud,
                                 qos_profile_sensor_data)
        try:
            from interface_protocol.msg import JointState
        except ImportError:
            JointState = None
        # Only fall back to joint_state when no HTTP head source is configured. The
        # robot's JointState uses `joint_name`, not the std_msgs `name`, and a callback
        # exception here terminates the whole node (measured 2026-10-21 after a reboot:
        # AttributeError on message.name took the vision service down).
        if JointState is not None and not head_url:
            self.create_subscription(JointState, '/hardware/joint_state',
                                     self.on_joint_state, qos_profile_sensor_data)
        if head_url:
            # The factory encoder does not report head motion on this firmware: J41/J42
            # stay near 0.012 rad while the head physically pitches by ~0.39 rad
            # (vision/head_pitch_calibration.json). The HTTP mirror runs
            # head_feedback.py on the motion unit and reports the angles actually
            # commanded and measured, so it is the only usable source when present.
            import threading
            self.create_thread = threading.Thread(
                target=self.poll_head, args=(head_url,), daemon=True)
            self.create_thread.start()
            self.get_logger().info('head feedback: %s (preferred over joint_state)' % head_url)
        self.get_logger().info(
            'table board: tags=%d size=%.1fmm table_yaw=%.0fdeg image=%dx%d'
            % (len(tags.TAG_IDS), 1000 * tags.TAG_SIZE_M, tags.TABLE_YAW_DEG,
               self.fish.c['image_width'], self.fish.c['image_height']))

    def poll_head(self, url):
        """Read the head mirror until shutdown; ignore transient failures."""
        from urllib.request import urlopen
        while rclpy.ok():
            try:
                with urlopen(url, timeout=.3) as response:
                    value = json.load(response)
                q = np.asarray(value.get('q'), float)
                age = float(value.get('age_s'))
                sequence = value.get('sequence')
                if (q.shape == (2,) and np.isfinite(q).all() and 0 <= age < .1
                        and sequence != getattr(self, 'head_sequence', None)):
                    self.head = {'J41_HEAD_PITCH': float(q[0]),
                                 'J42_HEAD_YAW': float(q[1])}
                    self.head_sequence = sequence
                    self.head_stamp = time.monotonic() - age
            except (OSError, ValueError, KeyError, TypeError):
                pass
            time.sleep(.03)

    def on_joint_state(self, message):
        # The robot's interface_protocol/JointState calls the field `joint_name`; the
        # std_msgs one calls it `name`. Accept either, and never raise: an exception
        # in a subscription callback tears down the whole node.
        names = getattr(message, 'name', None)
        if names is None:
            names = getattr(message, 'joint_name', None)
        if names is None:
            return
        names = list(names)
        values = list(message.position)
        head = {}
        for name, value in zip(names, values):
            if name in HEAD_LIMITS:
                low, high = HEAD_LIMITS[name]
                if not math.isfinite(value) or not low <= value <= high:
                    return
                head[name] = float(value)
        if len(head) != len(HEAD_LIMITS):
            return
        self.head = head
        self.head_stamp = time.monotonic()

    def on_cloud(self, message):
        self.cloud = message
        self.cloud_stamp = time.monotonic()

    def head_pose(self, now):
        """Head angles plus the source that produced them.

        The factory encoder is frozen on this firmware (J41/J42 stay near 0.012 rad
        while the head physically pitches), so the reported values are used only as
        a fallback. The dToF cloud sees the floor, and ``gravity_for_cloud`` turns
        that plane into the pitch the head must actually have. The same mechanism
        already drives the YOLO pipeline (vision/bucket_vision/gravity.py).

        The floor estimate is only meaningful when the cloud actually contains the
        floor. With the head level the camera looks along the floor plane, the fit
        locks onto a few grazing returns and still returns a number, and this
        function used to accept it unconditionally. Measured 2026-10-24: the derived
        pitch claimed 0.35 rad while the commanded/measured joint pair read 0.0111,
        and the resulting waist->world transform moved the bucket 69 mm in z between
        runs with the bucket untouched - enough to alternate between a reachable and
        an unreachable grasp. ``gravity_for_cloud`` reports the fit's inlier count;
        require enough of them for the plane to be real.
        """
        reported = self.head
        if self.cloud is not None and now - self.cloud_stamp < 1.0:
            try:
                gravity = gravity_for_cloud(
                    self.calibration, cloud_points(self.cloud), reported,
                    self.head_calibration)
                if gravity.get('up_source') == 'floor_plane':
                    inliers = int(gravity.get('floor_inliers') or 0)
                    # Publish the fit quality so the threshold can be set from
                    # measurement rather than assumption.
                    self.last_floor_fit = dict(inliers=inliers,
                                               pitch=gravity.get('head_pitch_rad'))
                    if inliers >= HEAD_PITCH_MIN_FLOOR_INLIERS:
                        # Remember a good fit. The dToF stream drops out for a
                        # second at a time on this hardware, and when it does the
                        # old code fell through to the factory encoder - which is
                        # frozen on this firmware, so the pitch it returned was
                        # the head-level value while the head was pitched 0.35.
                        # The resulting waist->world transform then put the bucket
                        # out of reach, and the task aborted with
                        # BUCKET_POSE_LOST_DURING_PLANNING (measured 2026-11-09:
                        # 85 such frames across one session). A standing robot's
                        # head does not move in two seconds, so the last good
                        # reading is a far better estimate than a frozen encoder.
                        self.last_good_head = dict(head=gravity['head'],
                                                   stamp=now,
                                                   inliers=inliers)
                        return gravity['head'], 'floor_plane'
                    self.head_pose_rejections = getattr(self, 'head_pose_rejections', 0) + 1
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
                pass
        # A recent good floor fit outranks the frozen encoder, but only for as
        # long as the head could plausibly be stationary. Two seconds covers the
        # observed cloud gaps; anything longer means the pose is genuinely
        # unknown and a stale reading would hide that.
        cached = getattr(self, 'last_good_head', None)
        if cached is not None and now - cached['stamp'] < 2.0:
            return cached['head'], 'floor_plane_cached'
        if reported is not None and now - self.head_stamp <= .25:
            return reported, 'reported'
        return None, 'unavailable'

    def on_image(self, message):
        now = time.monotonic()
        if now - self.last_tick < self.tick_period:
            return
        self.last_tick = now
        self.frame_sequence += 1
        record = {'valid': False, 'source': 'apriltag_table_board', 'tag_ids': [],
                  'sequence': self.frame_sequence,
                  'pose_convention': 'xyz_wxyz',
                  'corner_detector': 'native_apriltag',
                  'estimation_mode': 'joint_board' if self.fixed_tag_id is None else 'fixed_single_tag',
                  'fixed_tag_id': self.fixed_tag_id,
                  'capture_stamp': [message.header.stamp.sec, message.header.stamp.nanosec],
                  'processing_image_size': [self.fish.c['image_width'], self.fish.c['image_height']]}
        try:
            image = decode_image(message)
            record['native_image_size'] = list(image.shape[1::-1])
            head, pitch_source = self.head_pose(now)
            if head is None:
                raise ValueError('HEAD_FEEDBACK_STALE')
            T_waist_camera = (self.calibration.base_from_lidar(head)
                              @ np.linalg.inv(self.calibration.T_camera_lidar))
            result = tags.estimate(image, self.estimator_camera, T_waist_camera,
                                   self.tag_config, native_detection=True,
                                   fixed_tag_id=self.fixed_tag_id,
                                   branch_reference=self.branch_reference)
            T_waist_bucket = result['T_base_bucket']
            # Hold the accepted tag branch across frames. The reference must NOT
            # simply follow every solution: a frame that lands on the mirror
            # branch would then drag the reference to that branch and the next
            # frame would stay there, which reproduces the alternating output.
            # A solution far from the held branch is dropped for this frame
            # instead of being published, so the smoke test of "did it flip"
            # cannot leak into the pose the planner consumes.
            candidate = np.array(result['T_base_board'], float, copy=True)
            if self.branch_reference is None:
                self.branch_reference = candidate
                self.branch_rejections = 0
            else:
                gap = float(np.linalg.norm(candidate[:3, 3] - self.branch_reference[:3, 3]))
                if gap > BRANCH_TRACK_GAP_M:
                    self.branch_rejections = getattr(self, 'branch_rejections', 0) + 1
                    if self.branch_rejections < BRANCH_RELOCK_AFTER:
                        raise ValueError('TAG_BRANCH_FLIP')
                    # The tag really moved (or the first lock was wrong): accept
                    # the new branch rather than rejecting every frame forever.
                    self.branch_reference = candidate
                    self.branch_rejections = 0
                else:
                    self.branch_reference = candidate
                    self.branch_rejections = 0
            quat = Rotation.from_matrix(T_waist_bucket[:3, :3]).as_quat()
            # Median over recent positions; rotation from the newest frame. A
            # single-frame planar PnP jitters a few millimetres in depth, and the
            # task server plans on one sample then gates the next against it, so
            # unsmoothed output looks like a moving scene.
            #
            # A plain median over POSE_MEDIAN frames steps as a whole when the
            # window turns over, and one bad frame can drag it tens of
            # millimetres. Measured 2026-10-24: the published z jumped 0.7155 ->
            # 0.6572 in one tick (58 mm) while the bucket never moved; the
            # planner planned on the low value and the resulting handle height
            # was outside the arm's reach. Drop samples far from the window
            # median before taking it, so one bad frame cannot move the output.
            self.history.append(T_waist_bucket[:3, 3].copy())
            del self.history[:-POSE_MEDIAN]
            samples = np.asarray(self.history)
            if len(samples) >= 3:
                coarse = np.median(samples, axis=0)
                keep = np.linalg.norm(samples - coarse, axis=1) <= POSE_OUTLIER_M
                if keep.sum() >= 3:
                    samples = samples[keep]
            position = np.median(samples, axis=0)
            # Reject a depth solution that jumped away from where the bucket has
            # been sitting. The bucket is static while the task waits to grasp
            # it, so a 40 mm step is a planar-PnP depth failure, not motion -
            # measured 2026-11-10 the waist-frame z wandered 60 mm in a few
            # seconds with x and y steady. A genuine move is adopted after
            # POSE_RELOCK_AFTER consecutive frames agree, which is the same
            # pattern the mirror-branch tracker above uses.
            if self.pose_reference is not None:
                gap = float(np.linalg.norm(position - self.pose_reference))
                if gap > POSE_TRACK_GAP_M:
                    self.pose_rejections += 1
                    if self.pose_rejections < POSE_RELOCK_AFTER:
                        record.update(valid=False, reason='POSE_DEPTH_JUMP',
                                      tag_ids=result['tag_ids'],
                                      pose_gap_m=round(gap, 4))
                        raise ValueError('POSE_DEPTH_JUMP')
                    self.pose_reference = position.copy()
                    self.pose_rejections = 0
                else:
                    self.pose_reference = position.copy()
                    self.pose_rejections = 0
            record.update(
                valid=True, reason='', tag_ids=result['tag_ids'],
                tag_count=len(result['tag_ids']),
                reprojection_rms_px=result['quality']['reprojection_rms_px'],
                reprojection_max_px=result['quality']['reprojection_max_px'],
                max_reprojection_px=self.tag_config['max_reprojection_px'],
                raw_bucket_pose=[*position.tolist(), quat[3], *quat[:3].tolist()],
                frame_id=self.calibration.base_frame,
                head_pitch_source=pitch_source,
                floor_fit=getattr(self, 'last_floor_fit', None))
            # The live chain grafts onto the YOLO module's status contract:
            # onboard_grasp_full.sh reads ``point`` (and optionally
            # ``bar_direction_waist``) from this JSON, and vision_to_grasp_pose.py
            # turns it into a wrist target. Board localisation knows the bucket pose
            # exactly, so the handle is T_bucket_grasp applied to it -- the same
            # transform bucket_task uses, not a second definition.
            T_bucket_handle = np.asarray(self.grasp_config['T_bucket_grasp'], float)
            # The board lies FLAT on the table, so the bucket's out-of-plane tilt is
            # not a real degree of freedom: it is PnP noise. Using the full solved
            # rotation amplifies that noise through T_bucket_grasp's 365 mm lever arm
            # -- 11-17 deg of apparent tilt, measured on this camera, moved the
            # published handle 70-107 mm along x and made the chain back-derive a
            # bucket origin 64-107 mm away from the one it was given. Project the
            # solved rotation onto the vertical axis (yaw only) before applying the
            # handle transform, and record how much tilt was discarded.
            bucket_rotation = T_waist_bucket[:3, :3]
            bar_axis = bucket_rotation @ T_bucket_handle[:3, 0]
            bar_axis[2] = 0.0
            if np.linalg.norm(bar_axis) < 1e-6:
                raise ValueError('HANDLE_BAR_AXIS_VERTICAL')
            bar_axis /= np.linalg.norm(bar_axis)
            # `yaw` is the bucket's rotation about the vertical, taken from the bar
            # direction so it agrees exactly with vision_to_grasp_pose.py's
            # `yaw = atan2(axis[0], -axis[1])`. The chain then recovers this same
            # origin from `point`, which it cannot do if the two disagree.
            yaw = math.atan2(bar_axis[0], -bar_axis[1])
            Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                           [math.sin(yaw), math.cos(yaw), 0.0],
                           [0.0, 0.0, 1.0]])
            T_waist_bucket_yaw = np.eye(4)
            T_waist_bucket_yaw[:3, :3] = Rz
            T_waist_bucket_yaw[:3, 3] = position
            T_waist_handle = T_waist_bucket_yaw @ T_bucket_handle
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(
                np.clip(bucket_rotation[2, 2], -1.0, 1.0))))))
            bar = T_waist_handle[:3, 0]
            norm = np.linalg.norm(bar)
            bar_unit = bar / norm if norm > 1e-6 else None
            # The chain wants `handle_pose`: position followed by an xyzw quaternion
            # whose x axis is the bar (vision_to_grasp_pose.py reads it that way).
            # A three-tag PnP recovers the full orientation from geometry, which is
            # strictly better than the single-tag Hough consensus the YOLO path
            # needs a 30 s window to reach -- there is no ambiguity to accumulate.
            handle_quat = Rotation.from_matrix(
                T_waist_handle[:3, :3]).as_quat()
            record.update(
                state='APRILTAG_BOARD_POSE',
                pose_valid=True,
                # Use the same upright bucket transform for both consumers;
                # raw PnP tilt remains available as a diagnostic above.
                bucket_pose=[*position.tolist(), math.cos(yaw/2), 0., 0., math.sin(yaw/2)],
                point=T_waist_handle[:3, 3].tolist(),
                handle_pose=[*T_waist_handle[:3, 3].tolist(),
                             *handle_quat.tolist()],
                axis=bar_unit.tolist() if bar_unit is not None else None,
                bar_direction_waist=bar_unit.tolist() if bar_unit is not None else None,
                up_waist=[0., 0., 1.],
                orientation_source='table_board_pnp' if self.fixed_tag_id is None else 'fixed_table_tag_pnp',
                # The raw PnP rotation's tilt away from vertical. A board lying flat
                # should read ~0; this is recorded so a bad head extrinsic is visible
                # instead of silently rotating the handle.
                board_tilt_deg=round(tilt_deg, 2),
                handle_frame='yaw_only',
                bar_samples=len(self.history),
                bar_consensus_samples=len(self.history),
                orientation_spread_deg=0.0,
                tag_mount_measured=False,
                metric_accuracy_verified=False,
                candidate_only=True,
                grasp_ready=False)
        except (ValueError, KeyError, TypeError, cv2.error) as error:
            self.history.clear()
            record.update(valid=False, pose_valid=False)
            record['reason'] = str(error)
            record.update(getattr(error, 'diagnostics', {}))
        except Exception as error:                      # noqa: BLE001 - never die silently
            self.history.clear()
            record.update(valid=False, pose_valid=False)
            record['reason'] = 'UNEXPECTED_' + type(error).__name__
            self.get_logger().error(str(error))
        self.pose_pub.publish(String(data=json.dumps(record)))
        # Store frame age with the record, atomically as one tuple. HTTP receipt
        # alone cannot establish freshness when the camera stream has stopped.
        self.status_frame = (now, record)
        self.last_record = record

    def start_status_server(self, host, port):
        """Serve the latest record the way onboard_grasp_full.sh expects to read it.

        The live chain polls http://<camera unit>:18777/status for ``point`` and
        ``bar_direction_waist``; without this endpoint a valid detection is
        invisible to it. JSON only - no image stream here, and no write path.
        """
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        node = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split('?')[0] != '/status':
                    self.send_error(404)
                    return
                captured, record = getattr(node, 'status_frame', (None, node.last_record))
                status = dict(record, age_s=time.monotonic()-captured if captured is not None else None)
                body = json.dumps(status, allow_nan=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer((host, port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.get_logger().info('status endpoint http://%s:%d/status' % (host, port))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', default=DEFAULT_ASSETS,
                        help='directory with factory_camera.yaml, head_chain.json '
                             'and camera_base_extrinsic_validated.json')
    parser.add_argument('--image-topic', default='/manifold/ODIN2/device0/camera0/compressed')
    parser.add_argument('--cloud-topic', default='/manifold/ODIN2/device0/cloud/raw')
    parser.add_argument('--supersample', type=int, default=2,
                        help='detect on an N-times finer sampling grid (1 = native)')
    parser.add_argument('--min-side-px', type=float, default=8.0)
    parser.add_argument('--tick-period', type=float, default=.5)
    parser.add_argument('--head-url', default=None,
                        help='read-only head pose mirror, e.g. '
                             'http://192.168.0.163:18778/head; preferred over the '
                             'factory encoder, which does not report head motion')
    parser.add_argument('--grasp-config', default=None,
                        help='bucket_config.json with T_bucket_grasp (default: '
                             '<assets>/bucket_config.json)')
    parser.add_argument('--status-host', default='0.0.0.0')
    parser.add_argument('--status-port', type=int, default=18777,
                        help='HTTP status port the live chain polls for `point`')
    parser.add_argument('--fixed-tag-id',type=int,choices=(0,1,2),
                        help='Explicit single-tag mode; no fallback or quality threshold changes')
    args = parser.parse_args()
    if args.supersample < 1:
        parser.error('--supersample must be >= 1')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = TableBoardCamera(args.assets, args.image_topic, args.cloud_topic,
                            args.supersample, args.min_side_px, args.tick_period,
                            args.head_url, args.grasp_config, args.status_port, args.fixed_tag_id)
    if args.status_port > 0:
        node.start_status_server(args.status_host, args.status_port)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
