"""Arm inverse kinematics on the MuJoCo model.

Damped least squares with the MuJoCo Jacobian of the wrist body, solved
closed-loop from the measured joint angles. The 7-dof arm has one redundant
degree of freedom; a weak posture term keeps the elbow near its nominal pose.
"""
from __future__ import annotations

import mujoco
import numpy as np

import config as C


def rot_error(rotation: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(rotation).flatten())
    vector = quaternion[1:]
    norm = np.linalg.norm(vector)
    return vector / norm * (2.0 * np.arctan2(norm, quaternion[0])) if norm > 1e-12 else np.zeros(3)


class ArmIK:
    def __init__(self, model: mujoco.MjModel, side: str, posture: dict):
        names = C.ARM_L if side == "L" else C.ARM_R
        joints = [model.joint(n) for n in names]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.lo = np.array([model.jnt_range[j.id][0] for j in joints]) + 0.05
        self.hi = np.array([model.jnt_range[j.id][1] for j in joints]) - 0.05
        self.wrist = model.body(C.WRIST_L if side == "L" else C.WRIST_R).id
        self.q_nominal = np.array([posture[n] for n in names])
        self.scratch = mujoco.MjData(model)
        self.model = model

    def solve(self, qpos: np.ndarray, position: np.ndarray, rotation: np.ndarray,
              max_iter: int = 40) -> tuple[np.ndarray, float, float]:
        """Joint angles for the wrist pose; returns (q, position error [m], rotation error [rad])."""
        data = self.scratch
        data.qpos[:] = qpos
        q = qpos[self.qadr].copy()
        data.qpos[self.qadr] = q
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        damping = 1e-4
        for _ in range(max_iter):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            err_pos = position - data.xpos[self.wrist]
            err_rot = rot_error(rotation @ data.xmat[self.wrist].reshape(3, 3).T)
            if np.linalg.norm(err_pos) < 1e-4 and np.linalg.norm(err_rot) < 1e-3:
                break
            mujoco.mj_jacBody(self.model, data, jacp, jacr, self.wrist)
            jac = np.vstack([jacp[:, self.dofs], jacr[:, self.dofs]])
            err = np.concatenate([err_pos, err_rot])
            jac_pinv = jac.T @ np.linalg.inv(jac @ jac.T + damping * np.eye(6))
            dq = jac_pinv @ err
            # The posture term only acts in the null space, but near a singularity (arm almost
            # straight) the projector is close to the identity and it would hold the task error
            # at a few mm. Fade it out with the task error so the pose is reached exactly.
            posture = 0.1 * min(1.0, float(np.linalg.norm(err)) / 0.02)
            dq += posture * (np.eye(len(q)) - jac_pinv @ jac) @ (self.q_nominal - q)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
            data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, data)
        err_rot = rot_error(rotation @ data.xmat[self.wrist].reshape(3, 3).T)
        return q, float(np.linalg.norm(position - data.xpos[self.wrist])), float(np.linalg.norm(err_rot))
