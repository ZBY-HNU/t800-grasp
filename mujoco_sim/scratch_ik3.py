"""Scratch: which hand orientations near the side-hook pose are actually reachable?"""
import json

import mujoco
import numpy as np

import config as C
import ik

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
base = model.qpos0.copy()
for name, value in home.items():
    base[model.jnt_qposadr[model.joint(name).id]] = value
data.qpos[:] = base
mujoco.mj_forward(model, data)
wrist = model.body(C.WRIST_L).id
names = C.ARM_L
adr = [model.jnt_qposadr[model.joint(n).id] for n in names]


def achieved(q):
    data.qpos[:] = base
    data.qpos[adr] = q
    mujoco.mj_forward(model, data)
    return data.xpos[wrist].copy(), data.xmat[wrist].reshape(3, 3).copy()


def axis_angle(R):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang) + 1e-12)
    return axis, ang


target = np.array([C.TABLE_XYZ[0] - 0.70, 0.324, 0.9094])
R0 = np.eye(3)
solver = ik.ArmIK(model, "L", home)
sol, ep, er = solver.solve(base, target, R0, max_iter=200)
p, Ra = achieved(sol)
axis, ang = axis_angle(Ra @ R0.T)  # rotation taking the target to what the arm can do
print(f"closest reachable orientation is the target rotated {np.degrees(ang):.1f} deg about "
      f"world axis {np.round(axis, 3)} (table frame, x forward / y left / z up)")
fingers = -Ra[:, 2]
palm = -Ra[:, 1]
print("  finger direction:", np.round(fingers, 3), " palm normal:", np.round(palm, 3))
print("  wrist:", np.round(p, 4), "target:", target)
