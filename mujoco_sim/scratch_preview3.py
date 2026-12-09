"""Scratch: preview a top-down clamp grasp at the table end (no pipeline file touched).

Hand points straight down, palm faces the table end. The index finger curls under the
slab, the thumb swings over and presses the top face. Prints table-frame geometry and
clearances, runs the arm IK and renders one picture.
"""
import json
import sys
import cv2
import mujoco
import numpy as np
import config as C
import ik

BASE_X = float(sys.argv[1]) if len(sys.argv) > 1 else -0.795
BASE_Y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.285
B1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.05   # index base curl
B2 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.52   # index tip curl
MID = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (0.0, 0.0)
THUMB = tuple(float(v) for v in sys.argv[7:10]) if len(sys.argv) > 9 else (-1.5, 0.9, 0.5)

# hand down, palm facing +x (the table end): finger axis -z_W = -z, palm normal -y_W = +x
ROT = np.array([[0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0]])

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
for name, value in home.items():
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
left = {"J20_THUMB_BASE_L": THUMB[0], "J21_THUMB_MID_L": THUMB[1], "J22_THUMB_TIP_L": THUMB[2],
        "J23_INDEX_BASE_L": -B1, "J24_INDEX_TIP_L": -B2,
        "J25_MIDDLE_BASE_L": -MID[0], "J26_MIDDLE_TIP_L": -MID[1]}
for name, value in left.items():
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    data.qpos[model.jnt_qposadr[model.joint("J" + str(int(name[1:3]) + 14) + name[3:-2] + "_R").id]] = -value
mujoco.mj_forward(model, data)

wrist = model.body(C.WRIST_L).id
tip = model.body("LINK_INDEX_TIP_L").id
p_tip_w = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[tip] - data.xpos[wrist])
p_base_w = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[model.body("LINK_INDEX_BASE_L").id] - data.xpos[wrist])

# put the index base where we want it in the table frame
target_base = np.array([BASE_X, BASE_Y, C.TABLE_TOP_Z - 0.0115])
pos = target_base - ROT @ p_base_w + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
print("wrist pos (world)", np.round(pos, 4))

solver = ik.ArmIK(model, "L", home)
q_arm, ep, er = solver.solve(data.qpos, pos, ROT, max_iter=400)
print(f"IK L: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
for n, v, lo, hi in zip(C.ARM_L, q_arm, solver.lo, solver.hi):
    if abs(v - lo) < 2e-3 or abs(v - hi) < 2e-3:
        print(f"   {n} at limit {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
data.qpos[solver.qadr] = q_arm
mirror = np.diag([1.0, -1.0, 1.0])
solver_r = ik.ArmIK(model, "R", home)
q_arm_r, ep, er = solver_r.solve(data.qpos, mirror @ pos, mirror @ ROT @ mirror, max_iter=400)
print(f"IK R: {ep * 1000:.2f} mm {np.degrees(er):.2f} deg")
data.qpos[solver_r.qadr] = q_arm_r
mujoco.mj_forward(model, data)

table = model.body("table").id


def in_table(point):
    return np.linalg.inv(data.xmat[table].reshape(3, 3)) @ (point - data.xpos[table])


def world(body, local=(0, 0, 0)):
    b = model.body(body).id
    return in_table(data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(local, float))


print("table frame: end x=-0.75, slab z 0.78..0.80, beam x -0.715..-0.695 |y|<=0.25, leg (-0.705, 0.25) r 0.02")
pts = {}
for body, local in (("LINK_INDEX_BASE_L", (0, 0, 0)), ("LINK_INDEX_TIP_L", (0, 0, 0)), ("LINK_INDEX_TIP_L", (0, 0, -0.042)),
                    ("LINK_MIDDLE_BASE_L", (0, 0, 0)), ("LINK_MIDDLE_TIP_L", (0, 0, 0)),
                    ("LINK_MIDDLE_TIP_L", (0, 0, -0.042)), ("LINK_THUMB_BASE_L", (0, 0, 0)),
                    ("LINK_THUMB_MID_L", (0, 0, 0)), ("LINK_THUMB_TIP_L", (0, 0, 0)),
                    ("LINK_THUMB_TIP_L", (0.040, 0, 0)), ("LINK_WRIST_ROLL_L", (0.017, 0, -0.062))):
    p = world(body, local)
    pts[(body, local)] = p
    print(f"  {body:22s} {str(local):16s} {np.round(p, 4)}")

tipj, dist_end = pts[("LINK_INDEX_TIP_L", (0, 0, 0))], pts[("LINK_INDEX_TIP_L", (0, 0, -0.042))]
print(f"index distal top z {dist_end[2] + C.FINGER_R:.4f} (underside 0.7800), overlap under slab "
      f"{-0.75 - dist_end[0] - C.FINGER_R:+.4f} m, gap to beam/leg {(-0.725 - dist_end[0] - C.FINGER_R):+.4f} m")
print(f"thumb pad bottom z {pts[('LINK_THUMB_TIP_L', (0.040, 0, 0))][2] - C.FINGER_R:.4f} (top face 0.8000)")

renderer = mujoco.Renderer(model, 720, 960)
renderer.update_scene(data, camera="hands")
out = C.HERE / f"preview_down_x{int(abs(BASE_X) * 1000)}.png"
cv2.imwrite(str(out), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
print("saved", out)
