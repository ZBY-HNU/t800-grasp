"""Roll the hook hand about the finger axis so the middle finger also reaches the underside."""
import json, sys, mujoco, numpy as np
import config as C, ik
ROLL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
TILT = float(sys.argv[2]) if len(sys.argv) > 2 else 32.0
TIP = np.array([float(sys.argv[3]) if len(sys.argv) > 3 else -0.736,
                float(sys.argv[4]) if len(sys.argv) > 4 else 0.312,
                float(sys.argv[5]) if len(sys.argv) > 5 else 0.761])
CURL = (float(sys.argv[6]) if len(sys.argv) > 6 else C.INDEX_BASE_CURL,
        float(sys.argv[7]) if len(sys.argv) > 7 else C.INDEX_TIP_CURL)
model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
for n, v in home.items():
    data.qpos[model.jnt_qposadr[model.joint(n).id]] = v
for name, value in zip(C.HAND_L, (0, 0, 0, CURL[0], CURL[1], CURL[0], CURL[1])):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = -value
mujoco.mj_forward(model, data)
t = np.radians(TILT)
R0 = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
c, s_ = np.cos(ROLL), np.sin(ROLL)
R = R0 @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
wrist = model.body(C.WRIST_L).id
p_tip_w = data.xmat[wrist].reshape(3, 3).T @ (data.xpos[model.body("LINK_INDEX_TIP_L").id] - data.xpos[wrist])
pos = TIP + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0]) - R @ p_tip_w
slv = ik.ArmIK(model, "L", home)
q, ep, er = slv.solve(data.qpos, pos, R, max_iter=400)
print(f"roll {np.degrees(ROLL):+.0f} deg tilt {TILT:.0f}  IK {ep*1000:.2f} mm {np.degrees(er):.2f} deg")
for n, v, lo, hi in zip(C.ARM_L, q, slv.lo, slv.hi):
    if abs(v - lo) < 2e-3 or abs(v - hi) < 2e-3:
        print(f"   {n} at limit {v:+.3f}")
data.qpos[slv.qadr] = q
mujoco.mj_forward(model, data)
table = model.body("table").id
inv = np.linalg.inv(data.xmat[table].reshape(3, 3))
def tf(body, local=(0, 0, 0)):
    b = model.body(body).id
    return inv @ (data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(local, float) - data.xpos[table])
for body, local, tag in (("LINK_INDEX_BASE_L", (0, 0, 0), "index base"), ("LINK_INDEX_TIP_L", (0, 0, 0), "index tipj"),
                         ("LINK_INDEX_TIP_L", (0, 0, -0.042), "index end"),
                         ("LINK_MIDDLE_BASE_L", (0, 0, 0), "middle base"), ("LINK_MIDDLE_TIP_L", (0, 0, 0), "middle tipj"),
                         ("LINK_MIDDLE_TIP_L", (0, 0, -0.042), "middle end"),
                         ("LINK_THUMB_BASE_L", (0, 0, 0), "thumb base"), ("LINK_THUMB_TIP_L", (0.040, 0, 0), "thumb end")):
    p = tf(body, local)
    print(f"  {tag:12s} {np.round(p, 4)}  bottom z {p[2] - C.FINGER_R:.4f}")
