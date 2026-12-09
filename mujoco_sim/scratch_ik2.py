"""Scratch: multi-start IK for the side-hook pose (is the orientation feasible at all?)."""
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
yaw = np.radians(C.TABLE_YAW)
base[:7] = [C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
data.qpos[:] = base
mujoco.mj_forward(model, data)
rng = np.random.default_rng(0)
target = np.array([C.TABLE_XYZ[0] - 0.70, 0.324, 0.9094])
R = np.eye(3)
best = None
for trial in range(300):
    q = base.copy()
    for n in C.ARM_L:
        jid = model.joint(n).id
        lo, hi = model.jnt_range[jid]
        q[model.jnt_qposadr[jid]] = rng.uniform(lo + 0.05, hi - 0.05)
    solver = ik.ArmIK(model, "L", home)
    sol, ep, er = solver.solve(q, target, R, max_iter=200)
    if best is None or ep + 0.1 * er < best[0] + 0.1 * best[1]:
        best = (ep, er, sol)
        print(f"trial {trial}: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg", flush=True)
print("best:", best[0] * 1000, "mm", np.degrees(best[1]), "deg")
for n, v in zip(C.ARM_L, best[2]):
    lo, hi = model.jnt_range[model.joint(n).id]
    print(f"  {n}: {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
