"""Scratch: is the side-hook wrist pose (fingers down, palm on the table side face) reachable?"""
import json

import mujoco
import numpy as np

import config as C
import ik

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
q = model.qpos0.copy()
for name, value in home.items():
    q[model.jnt_qposadr[model.joint(name).id]] = value
yaw = np.radians(C.TABLE_YAW)
q[:7] = [C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
data.qpos[:] = q
mujoco.mj_forward(model, data)
solver = {s: ik.ArmIK(model, s, home) for s in "LR"}
R = {"L": np.eye(3), "R": np.diag([-1.0, -1.0, 1.0])}
print("wrist z = TABLE_TOP_Z - 0.01 - 0.011 + 0.039 + 0.0914 =",
      round(C.TABLE_TOP_Z - 0.01 - 0.011 + 0.039 + 0.0914, 4))
for x_t in (-0.60, -0.64, -0.68, -0.70, -0.72, -0.74):
    for y_off in (0.324,):
        for dz in (-0.004, 0.0, 0.004):
            z = 0.9094 + dz
            line = f"x_t {x_t:+.2f} y {y_off} z {z:.4f}:"
            for s in "LR":
                pos = np.array([C.TABLE_XYZ[0] + x_t, y_off if s == "L" else -y_off, z])
                _, ep, er = solver[s].solve(data.qpos, pos, R[s])
                line += f"  {s} {ep * 1000:6.1f} mm {np.degrees(er):5.2f} deg"
            print(line, flush=True)

print()
names = C.ARM_L
sol, ep, er = solver["L"].solve(data.qpos, np.array([C.TABLE_XYZ[0] - 0.70, 0.324, 0.9094]), R["L"])
for n, v in zip(names, sol):
    jid = model.joint(n).id
    lo, hi = model.jnt_range[jid]
    flag = "  <-- at limit" if (v - lo < 0.06 or hi - v < 0.06) else ""
    print(f"  {n}: {v:+.3f}  range [{lo:+.3f}, {hi:+.3f}]{flag}")
