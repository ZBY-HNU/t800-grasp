"""Scratch: reachable hook pose with the fingers leaning forward (wrist pitch limit is +-25 deg)."""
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


def hook_wrist(tilt, y_w, x_t, clearance=0.002):
    """Left wrist pose (table frame) for the side hook; the fingertip joint sits under the slab."""
    t = np.radians(tilt)
    R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
    tip_z = C.TABLE_TOP_Z - C.TABLE_HALF[2] - 0.011 - clearance  # distal capsule just under the slab
    base_z = tip_z + 0.039 * np.cos(t)
    wrist = np.array([x_t - (0.0378 * np.cos(t) - 0.0914 * np.sin(t)) - 0.039 * np.sin(t),
                      y_w, base_z + 0.0914 * np.cos(t) - 0.0378 * np.sin(t)])
    return wrist, R


for tilt in (20.0, 24.0, 26.5, 30.0):
    for x_t in (-0.66, -0.70, -0.74):
        wrist, R = hook_wrist(tilt, 0.334, x_t)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, wrist
        line = f"tilt {tilt:4.1f} x_t {x_t:+.2f} wrist {np.round(wrist, 3)}:"
        for s in "LR":
            Tm = T if s == "L" else MIRROR @ T @ MIRROR
            pos = Tm[:3, 3] + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
            _, ep, er = solver[s].solve(base, pos, Tm[:3, :3], max_iter=200)
            line += f"  {s} {ep * 1000:6.1f} mm {np.degrees(er):5.2f} deg"
        print(line, flush=True)
