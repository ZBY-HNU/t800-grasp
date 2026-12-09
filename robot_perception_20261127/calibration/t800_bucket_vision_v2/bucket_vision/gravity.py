"""Gravity direction in the lidar frame, measured from the observed floor.

The head joint feedback on this robot is not usable as a pose source: measured
2026-10-18 on the T800, J41/J42 positions read exactly 0.0 for the whole session
while the head was physically parked about 0.51 rad down (the floor plane in the
same point cloud disagrees with the level-head assumption by 29 deg, consistently
over five placements). The encoder velocity field is frozen too. A handle point
computed with the level-head up vector therefore sits 10-25 cm away from the real
bar, and it projects 30-40 px above it in the image.

The floor is directly observable in the same dToF cloud that feeds the bucket
fit, so this module measures gravity there instead of trusting the head. It never
moves anything and returns None when the floor is not visible, so the caller can
fall back to the kinematic estimate and say which source it used.
"""
import numpy as np

from .geometry import Calibration


def floor_normal(points, camera_origin, *, min_range=.35, max_range=3.0,
                 threshold=.02, iterations=400, seed=0, min_inliers=300):
    """Unit gravity direction (points up) in the cloud frame, or None.

    RANSAC over 3-point plane hypotheses, then one least-squares refit on the
    inliers. The sign is chosen so the normal points from the floor toward
    ``camera_origin``; the bucket itself is a small part of the cloud compared
    with the floor, so the dominant plane in front of a standing robot is the
    floor. Returns ``(normal, inlier_count, plane_offset)`` or ``None``.
    """
    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 50:
        return None
    rng = np.linalg.norm(P, axis=1)
    Q = P[(rng > min_range) & (rng < max_range)]
    if len(Q) < min_inliers:
        return None
    generator = np.random.default_rng(seed)
    best = None
    for _ in range(int(iterations)):
        idx = generator.choice(len(Q), 3, replace=False)
        a, b, c = Q[idx]
        normal = np.cross(b-a, c-a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        offset = float(normal @ a)
        inliers = np.abs(Q @ normal-offset) < threshold
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, normal, offset, inliers)
    if best is None:
        return None
    count, normal, offset, inliers = best
    subset = Q[inliers]
    center = subset.mean(axis=0)
    _, _, vt = np.linalg.svd(subset-center, full_matrices=False)
    normal = vt[-1]
    offset = float(normal @ center)
    count = int((np.abs(Q @ normal-offset) < threshold).sum())
    if count < min_inliers:
        return None
    origin = np.asarray(camera_origin, float)
    if float(normal @ (origin-center)) < 0:
        normal = -normal
        offset = -offset
    return normal, count, offset


def head_pitch_for_up(calibration, target_up, yaw=0.0, samples=211):
    """Head pitch whose kinematic up vector best matches ``target_up``.

    NOTE - what this number is and is not. ``target_up`` is the LIDAR frame's attitude with
    respect to gravity, i.e. head pitch AND body attitude together. This function attributes
    all of it to the head. Measured 2026-10-19: with the arm at rest the same commanded J41
    of 0.44 rad gives an up vector this function reads as 0.407 rad where the clamp is
    valid, while with the arm extended and the MPC leaning the torso it reads 0.503-0.513.
    The 0.10 rad (5.7 deg) difference is body lean, not head motion. Use the value to place
    the head in a standing, arm-at-rest configuration; do not invert it into a head command
    while the body attitude is unknown.

    The pitch range is the joint's own URDF limit. The up vector is a smooth,
    monotonic function of pitch over that range, so a dense table plus nearest
    sample is enough (the residual is reported by the caller). Returns
    ``(pitch, residual_deg)``; yaw does not rotate the vertical direction much
    (it spins about it) and is passed through unchanged.
    """
    joint = next(j for j in calibration.chain['joints']
                 if j['name'] == 'J41_HEAD_PITCH')
    grid = np.linspace(joint['lower'], joint['upper'], int(samples))
    target = np.asarray(target_up, float)
    target = target/np.linalg.norm(target)
    best = None
    for pitch in grid:
        T = calibration.base_from_lidar({'J41_HEAD_PITCH': float(pitch),
                                         'J42_HEAD_YAW': float(yaw)})
        up = T[:3, :3].T @ np.array([0., 0., 1.])
        cosine = float(np.clip(up @ target, -1., 1.))
        error = float(np.degrees(np.arccos(cosine)))
        if best is None or error < best[0]:
            best = (error, float(pitch))
    return best[1], best[0]


def load_head_pitch_calibration(path=None):
    """Measured J41 travel, from vision/head_pitch_calibration.json (or None).

    The encoder does not report head motion on this firmware, so the pitch fed to the
    kinematic chain comes from the floor plane. The calibration says what commanded J41
    produces which floor-derived pitch:

        floor_pitch = gain * commanded + offset

    measured on 2026-10-19 over a 0..0.50 rad ladder (gain 0.819, offset 0.045, rms
    0.012 rad). Two uses:
      * turn a derived pitch back into the command that would have produced it, so a
        physically impossible pitch is visible instead of silently trusted;
      * report how far the derived pitch sits from the measured travel.
    """
    import json
    from pathlib import Path
    candidate = Path(path) if path else Path(__file__).resolve().parents[1]/'head_pitch_calibration.json'
    if not candidate.is_file():
        return None
    try:
        doc = json.loads(candidate.read_text())
    except (OSError, ValueError):
        return None
    fit = doc.get('fit') or {}
    gain, offset = fit.get('gain'), fit.get('offset')
    if not isinstance(gain, (int, float)) or not isinstance(offset, (int, float)) or gain <= 0:
        return None
    doc['_gain'] = float(gain)
    doc['_offset'] = float(offset)
    return doc


def pitch_from_command(commanded, calibration):
    """Floor-derived pitch expected at this commanded J41 value (None without calibration)."""
    if not calibration:
        return None
    return calibration['_gain'] * float(commanded) + calibration['_offset']


def command_from_pitch(pitch, calibration):
    """Commanded J41 that would produce this floor-derived pitch (None without calibration)."""
    if not calibration:
        return None
    return (float(pitch) - calibration['_offset']) / calibration['_gain']


def gravity_for_cloud(calibration, points, reported_head=None, head_calibration=None):
    """Best available (up, head_q) for one frame, with provenance.

    ``reported_head`` is the joint pair from the feedback endpoint; it is used
    only when the floor cannot be measured, because the head encoder has been
    observed frozen. The returned dict always states which source produced the
    up vector and the waist-frame transform.

    With ``head_calibration`` (see ``load_head_pitch_calibration``) the result also
    carries the commanded J41 that the derived pitch implies and whether that command is
    inside the joint's travel. A derived pitch above the measured reach means the floor
    plane and the head kinematics disagree: the transform must not be trusted silently.
    """
    result = dict(up_source='head_kinematics', floor_inliers=0,
                  head_pitch_rad=None, head_pitch_residual_deg=None,
                  head_pitch_source='reported',
                  head_pitch_implied_command_rad=None,
                  head_pitch_within_travel=None,
                  head_pitch_calibrated_max_rad=None)
    if head_calibration:
        result['head_pitch_calibrated_max_rad'] = float(
            head_calibration.get('fit', {}).get('implied_max_pitch_rad')
            or (head_calibration['_gain'] * 0.523 + head_calibration['_offset']))
    reported = dict(reported_head or {'J41_HEAD_PITCH': 0., 'J42_HEAD_YAW': 0.})
    origin = calibration.T_camera_lidar[:3, 3]
    floor = floor_normal(points, origin) if points is not None else None
    if floor is None:
        T = calibration.base_from_lidar(reported)
        return dict(result, up=T[:3, :3].T @ np.array([0., 0., 1.]),
                    head=reported)
    up, inliers, _ = floor
    pitch, residual = head_pitch_for_up(calibration, up,
                                        yaw=float(reported.get('J42_HEAD_YAW', 0.)))
    head = {'J41_HEAD_PITCH': pitch, 'J42_HEAD_YAW': float(reported.get('J42_HEAD_YAW', 0.))}
    result.update(up_source='floor_plane', floor_inliers=inliers,
                  head_pitch_rad=pitch, head_pitch_residual_deg=residual,
                  head_pitch_source='floor_plane')
    if head_calibration:
        implied = command_from_pitch(pitch, head_calibration)
        result['head_pitch_implied_command_rad'] = implied
        joint = next(j for j in calibration.chain['joints']
                     if j['name'] == 'J41_HEAD_PITCH')
        result['head_pitch_within_travel'] = bool(
            joint['lower'] <= implied <= joint['upper'])
    return dict(result, up=up, head=head)
