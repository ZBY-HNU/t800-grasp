"""Scratch: preview a clamp grasp at the table end (thumb on top, index+middle under the slab).

Kinematics only: no file of the pipeline is touched. Renders one picture per candidate.
"""
import json
import sys
import cv2
import mujoco
import numpy as np
import config as C
import ik

TILT = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
TIP_X = float(sys.argv[2]) if len(sys.argv) > 2 else -0.775
TIP_Y = float(sys.argv[3]) if len(sys.argv) > 3 else 0.20
TIP_Z = float(sys.argv[4]) if len(sys.argv) > 4 else 0.765
CURL = float(sys.argv[5]) if len(sys.argv) > 5 else 1.1
THUMB = (float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (-1.4, 0.5, 0.3)

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
q = model.qpos0.copy()
for name, value in home.items():
    q[model.jnt_qposadr[model.joint(name).id]] = value
fingers = {"J20_THUMB_BASE_L": THUMB[0], "J21_THUMB_MID_L": THUMB[1], "J22_THUMB_TIP_L": THUMB[2],
           "J23_INDEX_BASE_L": -CURL, "J24_INDEX_TIP_L": -CURL,
           "J25_MIDDLE_BASE_L": -CURL, "J26_MIDDLE_TIP_L": -CURL,
           "J34_THUMB_BASE_R": -THUMB[0], "J35_THUMB_MID_R": THUMB[1], "J36_THUMB_TIP_R": THUMB[2],
           "J37_INDEX_BASE_R": CURL, "J38_INDEX_TIP_R": CURL,
           "J39_MIDDLE_BASE_R": CURL, "J40_MIDDLE_TIP_R": CURL}
for name, value in fingers.items():
    q[model.jnt_qposadr[model.joint(name).id]] = value
data.qpos[:] = q
mujoco.mj_forward(model, data)

wrist = model.body(C.WRIST_L).id
tip = model.body("LINK_INDEX_TIP_L").id
p_tip_w = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[tip] - data.xpos[wrist])

ref = json.loads((C.PKG / "table_3/grasp_pose_080.json").read_text())["nominal"]["rotation_left"]
t = np.radians(TILT)
tilt = np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])
rot = tilt @ np.array(ref)
target_tip = np.array([TIP_X, TIP_Y, TIP_Z]) + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
pos = target_tip - rot @ p_tip_w
print("wrist pos (world)", np.round(pos, 4), " finger dir", np.round(rot @ np.array([0, 0, -1.0]), 3))

solver = ik.ArmIK(model, "L", home)
q_arm, ep, er = solver.solve(data.qpos, pos, rot, max_iter=200)
print(f"IK L: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
data.qpos[solver.qadr] = q_arm
mirror = np.diag([1.0, -1.0, 1.0, 1.0])
solver_r = ik.ArmIK(model, "R", home)
pos_r = mirror[:3, :3] @ pos
rot_r = mirror[:3, :3] @ rot @ mirror[:3, :3]
q_arm_r, ep, er = solver_r.solve(data.qpos, pos_r, rot_r, max_iter=200)
print(f"IK R: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
data.qpos[solver_r.qadr] = q_arm_r
mujoco.mj_forward(model, data)

table = model.body("table").id


def in_table(point):
    return np.linalg.inv(data.xmat[table].reshape(3, 3)) @ (point - data.xpos[table])


print("table frame: end face x=-0.75, slab z 0.78..0.80, |y|<=0.30; beam x -0.715..-0.695, |y|<=0.25, z 0.74..0.78")
for body, local in (("LINK_INDEX_BASE_L", (0, 0, 0)), ("LINK_INDEX_TIP_L", (0, 0, 0)), ("LINK_INDEX_TIP_L", (0, 0, -0.042)),
                    ("LINK_MIDDLE_BASE_L", (0, 0, 0)), ("LINK_MIDDLE_TIP_L", (0, 0, 0)),
                    ("LINK_MIDDLE_TIP_L", (0, 0, -0.042)), ("LINK_THUMB_BASE_L", (0, 0, 0)),
                    ("LINK_THUMB_MID_L", (0, 0, 0)), ("LINK_THUMB_TIP_L", (0, 0, 0)),
                    ("LINK_THUMB_TIP_L", (0.040, 0, 0)), ("LINK_WRIST_ROLL_L", (0.017, 0, -0.062))):
    b = model.body(body).id
    p = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(local, float)
    print(f"  {body:22s} {str(local):16s} {np.round(in_table(p), 4)}")

renderer = mujoco.Renderer(model, 720, 960)
renderer.update_scene(data, camera="hands")
out = C.HERE / f"preview_tilt{int(TILT)}.png"
cv2.imwrite(str(out), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
print("saved", out)
