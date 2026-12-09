"""Scratch: is the LIFT pose reachable? Sweep the rise with and without the arc rotation."""
import json
import mujoco
import numpy as np
import config as C, ik

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
base = model.qpos0.copy()
for name, value in home.items():
    base[model.jnt_qposadr[model.joint(name).id]] = value
data.qpos[:] = base
mujoco.mj_forward(model, data)
solver = ik.ArmIK(model, "L", home)
OFFSET = np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
names = C.ARM_L
rng = np.array([model.jnt_range[model.joint(n).id] for n in names])

grasp = C.wrist_pose_in_table(0.0)
q_grasp, ep, er = solver.solve(base, grasp[:3, 3] + OFFSET, grasp[:3, :3], max_iter=200)
print(f"GRASP: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
for n, v, r in zip(names, q_grasp, rng):
    print(f"  {n:24s} {v:+.3f}  range [{r[0]:+.3f}, {r[1]:+.3f}]  margin {min(v - r[0], r[1] - v):.3f}")

seed = base.copy()
seed[solver.qadr] = q_grasp
for rise in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
    pose = C.wrist_pose_in_table(rise)
    q, ep, er = solver.solve(seed, pose[:3, 3] + OFFSET, pose[:3, :3], max_iter=200)
    sat = [n for n, v, r in zip(names, q, rng) if min(v - r[0], r[1] - v) < 0.06]
    print(f"arc rise {rise:.2f}: {ep * 1000:6.2f} mm {np.degrees(er):5.2f} deg  saturated: {sat}"
          f"  elbow {q[3]:+.3f} wrist_pitch {q[5]:+.3f}")
    flat = grasp.copy()
    flat[:3, 3] += np.array([0.0, 0.0, rise])
    q, ep, er = solver.solve(seed, flat[:3, 3] + OFFSET, flat[:3, :3], max_iter=200)
    sat = [n for n, v, r in zip(names, q, rng) if min(v - r[0], r[1] - v) < 0.06]
    print(f"  straight up {rise:.2f}: {ep * 1000:6.2f} mm {np.degrees(er):5.2f} deg  saturated: {sat}"
          f"  elbow {q[3]:+.3f} wrist_pitch {q[5]:+.3f}")
