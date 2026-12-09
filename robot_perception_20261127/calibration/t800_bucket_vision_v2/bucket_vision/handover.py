"""Continuous control handover for the arm smoke channel. No IO, no ROS.

Why this exists
---------------
On 2026-10-12 the factory `pd_stand` arm target was read back from
`/hardware/joint_command_feedback` and is identically **zero** for all 43
joints, while the published `torque` field equals ``kp*(0-q) + kd*(0-v) + ff``
reconstructed at the measured state (see
`experiments/arm_tracking/handover_repeatability_pregrasp/` evidence). The arm
rests near that zero pose, so the factory PD is producing a nonzero holding
torque (e.g. J14 +1.52 Nm) purely from the position error against the *factory*
target.

The bridge's `hold` frame sets every target to the *measured* position instead.
Because `kp` stays the same, the position-error term is replaced by zero and
the holding torque disappears at the instant `joint_bridge` engages -- a real
torque step that was measured in the 2026-10-12 trial (up to -1.54 Nm on the
arm, -12 Nm on an ankle).

The functions here make that step explicit and let the executor inherit the
factory command instead: the same position target, the same gains, the same
feed-forward, so the actuator command is continuous by construction rather than
by adding gain or relaxing a tolerance.

All functions are pure; nothing here publishes or sends.
"""
from __future__ import annotations

import math

CORE_FIELDS = ("position", "velocity", "stiffness", "damping",
               "feed_forward_torque")


class HandoverError(ValueError):
    """A factory command record cannot be used for a continuous handover."""


def _vector(values, n=43, what="vector"):
    if values is None:
        raise HandoverError(f"{what} missing")
    out = [float(v) for v in values]
    if len(out) != n:
        raise HandoverError(f"{what} must have {n} entries, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise HandoverError(f"{what} contains non-finite values")
    return out


def factory_command(record):
    """Extract and validate the 43-joint factory command from a record.

    `record` is a mapping with the JointCommand field names (as broadcast by a
    bridge `factory_cmd` frame or as read from `/hardware/joint_command_feedback`).
    """
    out = {}
    for field in CORE_FIELDS:
        out[field] = _vector(record.get(field), what=f"factory {field}")
    for field in ("torque",):
        if record.get(field) is not None:
            out[field] = _vector(record[field], what=f"factory {field}")
    return out


def check_factory_record(record, now, max_age_s):
    """Return None when the record is usable, else a human-readable reason."""
    if not isinstance(record, dict):
        return "no factory command captured"
    for field in CORE_FIELDS:
        if record.get(field) is None:
            return f"factory command missing {field}"
    age = record.get("age_s")
    if age is None or not math.isfinite(float(age)) or not (0.0 <= float(age) <= max_age_s):
        return f"factory command stale (age {age})"
    if record.get("mode") not in (None, "pd_stand"):
        return f"factory command captured in mode {record.get('mode')!r}, not pd_stand"
    return None


def pd_torque(command, q, v, indices=None):
    """PD+FF torque the actuator would apply for `command` at measured (q, v)."""
    q = _vector(q, what="measured position")
    v = _vector(v, what="measured velocity")
    kp = command["stiffness"]
    kd = command["damping"]
    ff = command["feed_forward_torque"]
    pos = command["position"]
    vel = command["velocity"]
    tau = [kp[i] * (pos[i] - q[i]) + kd[i] * (vel[i] - v[i]) + ff[i]
           for i in range(43)]
    if indices is None:
        return tau
    return [tau[i] for i in indices]


def torque_step(factory, replacement, q, v, indices=None):
    """Step in applied torque caused by replacing `factory` with `replacement`.

    Evaluated at one common measured state, so this is the discontinuity the
    hardware sees at the ownership change -- not a pose difference.
    """
    before = pd_torque(factory, q, v, indices)
    after = pd_torque(replacement, q, v, indices)
    return [a - b for a, b in zip(after, before)]


def continuity_report(factory, replacement, q, v, indices=None, joint_names=None):
    """Per-joint continuity summary between two commands at one measured state."""
    if indices is None:
        indices = list(range(43))
    if joint_names is None:
        joint_names = ["J%02d" % i for i in range(43)]
    before = pd_torque(factory, q, v, indices)
    after = pd_torque(replacement, q, v, indices)
    rows = []
    for slot, index in enumerate(indices):
        rows.append({
            "index": index, "name": joint_names[index],
            "target_before_rad": factory["position"][index],
            "target_after_rad": replacement["position"][index],
            "target_step_rad": replacement["position"][index] - factory["position"][index],
            "kp_before": factory["stiffness"][index],
            "kp_after": replacement["stiffness"][index],
            "kd_before": factory["damping"][index],
            "kd_after": replacement["damping"][index],
            "ff_before_Nm": factory["feed_forward_torque"][index],
            "ff_after_Nm": replacement["feed_forward_torque"][index],
            "tau_before_Nm": before[slot],
            "tau_after_Nm": after[slot],
            "tau_step_Nm": after[slot] - before[slot],
        })
    worst = max(rows, key=lambda row: abs(row["tau_step_Nm"])) if rows else None
    return {
        "scope": "actuator-command continuity at one measured state; not a robot motion result",
        "max_abs_target_step_rad": max((abs(r["target_step_rad"]) for r in rows), default=0.0),
        "max_abs_tau_step_Nm": max((abs(r["tau_step_Nm"]) for r in rows), default=0.0),
        "worst_joint": worst["name"] if worst else None,
        "gain_changed": any(r["kp_before"] != r["kp_after"] or r["kd_before"] != r["kd_after"]
                            for r in rows),
        "joints": rows,
    }


def inherit_hold(factory, arm_targets=None, arm_indices=range(13, 20)):
    """Factory-faithful hold: factory targets and gains, arm optionally overridden.

    `arm_targets` maps joint index -> desired arm position. Every other joint
    keeps the factory position target exactly, so the leg/torso/head actuator
    command is bit-for-bit what the factory was already applying. The gains and
    feed-forward are always inherited, never re-derived.
    """
    arm_indices = list(arm_indices)
    out = {"position": list(factory["position"]),
           "velocity": list(factory["velocity"]),
           "stiffness": list(factory["stiffness"]),
           "damping": list(factory["damping"]),
           "feed_forward_torque": list(factory["feed_forward_torque"])}
    if arm_targets:
        for index, value in arm_targets.items():
            index = int(index)
            if index not in arm_indices:
                raise HandoverError(
                    f"inherit hold refuses to retarget joint {index}: outside the "
                    "task arm; non-task joints must stay on the factory command")
            value = float(value)
            if not math.isfinite(value):
                raise HandoverError("non-finite arm target")
            out["position"][index] = value
    return out


def over_limit(factory, replacement, q, v, limits, indices=None):
    """Existing torque bound (same form as the runtime guard) applied pre-engagement."""
    if indices is None:
        indices = list(range(43))
    taus = pd_torque(replacement, q, v, indices)
    return [{"index": i, "name": "J%02d" % i, "tau_Nm": t,
             "limit_Nm": limits[i]}
            for i, t in zip(indices, taus)
            if limits[i] > 0 and abs(t) > limits[i]]


def relative_residual(record, q, v):
    """Field-semantics self-check for a captured factory command.

    The published `torque` field of `/hardware/joint_command_feedback` is only a
    PD reconstruction if ``torque - kp*(pos-q) - kd*(vel-v) - ff`` is ~0. This
    returns that residual so the claim is testable per joint instead of assumed.
    """
    if record.get("torque") is None:
        return None
    q = _vector(q, what="measured position")
    v = _vector(v, what="measured velocity")
    residual = [record["torque"][i]
                - (record["stiffness"][i] * (record["position"][i] - q[i])
                   + record["damping"][i] * (record["velocity"][i] - v[i])
                   + record["feed_forward_torque"][i])
                for i in range(43)]
    return residual
