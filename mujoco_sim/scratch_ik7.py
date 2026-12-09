"""Scratch: why does the tracking IK stall 9.4 mm short of the hook pose?"""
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
t = np.radians(32.0)
R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
wrist = np.array([-0.7043, 0.334, 0.8675]) + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
stuck = np.array([-0.5, 0.14, 0.03, -0.12, 0.05, 0.07, -0.12])
for label, q0 in (("home", None), ("stuck", stuck)):
    qpos = base.copy()
    if q0 is not None:
        qpos[solver.qadr] = q0
    for iters in (40, 200, 2000):
        q, ep, er = solver.solve(qpos, wrist, R, max_iter=iters)
        print(f"{label:6s} iters {iters:5d}: {ep * 1000:7.3f} mm {np.degrees(er):6.3f} deg  q={np.round(q, 2)}")
