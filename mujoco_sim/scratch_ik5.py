"""Scratch: reachability of the hook pose and of the pose 10 cm above it (the lift)."""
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
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])
OFFSET = np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])


def hook_wrist(tilt, y_w, x_t, clearance=0.002):
    t = np.radians(tilt)
    R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
    tip_z = C.TABLE_TOP_Z - C.TABLE_HALF[2] - 0.011 - clearance
    base_z = tip_z + 0.039 * np.cos(t)
    wrist = np.array([x_t - 0.039 * np.sin(t) - (0.0378 * np.cos(t) - 0.0914 * np.sin(t)),
                      y_w, base_z + 0.0914 * np.cos(t) - 0.0378 * np.sin(t)])
    return wrist, R


for tilt in (24.0, 26.5, 30.0):
    for x_t in (-0.66, -0.68, -0.70, -0.72, -0.74):
        wrist, R = hook_wrist(tilt, 0.334, x_t)
        line = f"tilt {tilt:4.1f} x_t {x_t:+.2f}:"
        for dz in (0.0, 0.10):
            for s in "LR":
                pos = np.array([wrist[0], wrist[1] if s == "L" else -wrist[1], wrist[2] + dz]) + OFFSET
                _, ep, er = solver[s].solve(base, pos, R, max_iter=200)
                line += f"  {s}{'+' if dz else ''} {ep * 1000:5.1f}mm {np.degrees(er):5.2f}deg"
        print(line, flush=True)
