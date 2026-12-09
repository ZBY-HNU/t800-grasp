"""Scratch: which hook grasp poses are inside the workspace (not just at its edge)?"""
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
shoulder = data.xpos[model.body("LINK_SHOULDER_YAW_L").id]
print("shoulder yaw link:", np.round(shoulder, 4))


def hook_wrist(tilt, y_w, x_t, clearance=0.002):
    t = np.radians(tilt)
    R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
    tip_z = C.TABLE_TOP_Z - C.TABLE_HALF[2] - 0.011 - clearance
    base_z = tip_z + 0.039 * np.cos(t)
    wrist = np.array([x_t - 0.039 * np.sin(t) - (0.0378 * np.cos(t) - 0.0914 * np.sin(t)),
                      y_w, base_z + 0.0914 * np.cos(t) - 0.0378 * np.sin(t)])
    return wrist, R


for tilt in (30.0, 32.0, 34.0, 36.0, 38.0):
    for x_t in (-0.69, -0.70, -0.71, -0.72, -0.74):
        wrist, R = hook_wrist(tilt, 0.334, x_t)
        pos = wrist + OFFSET
        line = f"tilt {tilt:4.1f} x_t {x_t:+.2f} reach {np.linalg.norm(pos - shoulder):.3f}:"
        for seed in (base, base.copy()):
            if seed is not base:
                seed[solver.qadr] = [-0.5, 0.14, 0.03, -0.12, 0.05, 0.07, -0.12]
            q, ep, er = solver.solve(seed, pos, R, max_iter=200)
            line += f"  {ep * 1000:6.2f}mm {np.degrees(er):5.2f}deg elbow {q[3]:+.2f}"
        print(line, flush=True)
