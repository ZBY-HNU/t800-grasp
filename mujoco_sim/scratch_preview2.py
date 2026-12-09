"""Scratch: preview the delivery-package clamp grasp (palm up, thumb on top, fingers under the slab).

Kinematics only, no pipeline file is touched. Renders one picture.
"""
import json
import sys
import cv2
import mujoco
import numpy as np
import config as C
import ik

ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 63.0     # finger axis below horizontal [deg]
TIP = np.array([float(sys.argv[2]) if len(sys.argv) > 2 else -0.775,
                float(sys.argv[3]) if len(sys.argv) > 3 else 0.20,
                float(sys.argv[4]) if len(sys.argv) > 4 else 0.768])
CURL = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (0.5, 0.6)
THUMB = tuple(float(v) for v in sys.argv[7:10]) if len(sys.argv) > 9 else (-0.9, 0.6, 0.4)

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
q = model.qpos0.copy()
for name, value in home.items():
    q[model.jnt_qposadr[model.joint(name).id]] = value
left = {"J20_THUMB_BASE_L": THUMB[0], "J21_THUMB_MID_L": THUMB[1], "J22_THUMB_TIP_L": THUMB[2],
        "J23_INDEX_BASE_L": -CURL[0], "J24_INDEX_TIP_L": -CURL[1],
        "J25_MIDDLE_BASE_L": -CURL[0], "J26_MIDDLE_TIP_L": -CURL[1]}
for name, value in left.items():
    q[model.jnt_qposadr[model.joint(name).id]] = value
    right = "J" + str(int(name[1:3]) + 14) + name[3:-2] + "_R"
    q[model.jnt_qposadr[model.joint(right).id]] = -value
data.qpos[:] = q
mujoco.mj_forward(model, data)

wrist = model.body(C.WRIST_L).id
tip = model.body("LINK_INDEX_TIP_L").id
p_tip_w = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[tip] - data.xpos[wrist])

a = np.radians(ALPHA)
rot = np.array([[0.0, -np.sin(a), -np.cos(a)],
                [1.0, 0.0, 0.0],
                [0.0, -np.cos(a), np.sin(a)]])
target_tip = TIP + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
pos = target_tip - rot @ p_tip_w
print("wrist pos (world)", np.round(pos, 4), " finger axis", np.round(rot @ np.array([0, 0, -1.0]), 3),
      " palm normal", np.round(rot @ np.array([0, -1.0, 0]), 3))

solver = ik.ArmIK(model, "L", home)
q_arm, ep, er = solver.solve(data.qpos, pos, rot, max_iter=200)
print(f"IK L: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg  elbow {q_arm[3]:+.2f} wrist_pitch {q_arm[5]:+.2f}")
data.qpos[solver.qadr] = q_arm
mirror = np.diag([1.0, -1.0, 1.0])
solver_r = ik.ArmIK(model, "R", home)
q_arm_r, ep, er = solver_r.solve(data.qpos, mirror @ pos, mirror @ rot @ mirror, max_iter=200)
print(f"IK R: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
data.qpos[solver_r.qadr] = q_arm_r
mujoco.mj_forward(model, data)

table = model.body("table").id


def in_table(point):
    return np.linalg.inv(data.xmat[table].reshape(3, 3)) @ (point - data.xpos[table])


print("table frame: end x=-0.75, slab z 0.78..0.80; beam x -0.715..-0.695 z 0.74..0.78; leg (-0.705, 0.25) r=0.02")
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
out = C.HERE / f"preview_palmup_a{int(ALPHA)}.png"
cv2.imwrite(str(out), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
print("saved", out)
