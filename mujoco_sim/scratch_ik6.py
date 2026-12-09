"""Scratch: lift along the arc the table actually follows (rotation about the far legs)."""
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
solver = {s: ik.ArmIK(model, s, home) for s in "LR"}
OFFSET = np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
PIVOT = np.array([0.705, 0.0, 0.0])  # far legs touch the ground here (table frame)


def hook_wrist(tilt, y_w, x_t, clearance=0.002):
    t = np.radians(tilt)
    R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
    tip_z = C.TABLE_TOP_Z - C.TABLE_HALF[2] - 0.011 - clearance
    base_z = tip_z + 0.039 * np.cos(t)
    wrist = np.array([x_t - 0.039 * np.sin(t) - (0.0378 * np.cos(t) - 0.0914 * np.sin(t)),
                      y_w, base_z + 0.0914 * np.cos(t) - 0.0378 * np.sin(t)])
    return wrist, R


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


for tilt in (30.0, 32.0, 34.0):
    for x_t in (-0.69, -0.70, -0.71, -0.72):
        wrist, R = hook_wrist(tilt, 0.334, x_t)
        line = f"tilt {tilt:4.1f} x_t {x_t:+.2f}:"
        for rise in (0.04, 0.06, 0.08):
            phi = np.arcsin(rise / (PIVOT[0] - x_t))  # negative: near end goes up
            Rp = rot_y(phi)
            for s in "LR":
                w = wrist.copy()
                w[1] = w[1] if s == "L" else -w[1]
                Rm = R if s == "L" else np.diag([1.0, -1.0, 1.0]) @ R @ np.diag([1.0, -1.0, 1.0])
                pos = Rp @ (w - PIVOT) + PIVOT + OFFSET
                _, ep, er = solver[s].solve(base, pos, Rp @ Rm, max_iter=200)
                line += f"  {s} rise {rise:.2f}: {ep * 1000:5.1f}mm {np.degrees(er):5.2f}deg"
        print(line, flush=True)
