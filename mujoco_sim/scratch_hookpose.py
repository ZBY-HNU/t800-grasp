import json, mujoco, numpy as np
import config as C, ik
model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
for n, v in home.items():
    data.qpos[model.jnt_qposadr[model.joint(n).id]] = v
for name, value in zip(C.HAND_L, C.FINGER_CLOSE):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = -value
    data.qpos[model.jnt_qposadr[model.joint("J" + str(int(name[1:3]) + 14) + name[3:-2] + "_R").id]] = value
mujoco.mj_forward(model, data)
T = C.wrist_pose_in_table()
pos = T[:3, 3] + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
s = ik.ArmIK(model, "L", home)
q, ep, er = s.solve(data.qpos, pos, T[:3, :3], max_iter=400)
print(f"current hook IK {ep*1000:.2f} mm {np.degrees(er):.2f} deg")
data.qpos[s.qadr] = q
mujoco.mj_forward(model, data)
table = model.body("table").id
inv = np.linalg.inv(data.xmat[table].reshape(3, 3))
def tf(body, local=(0, 0, 0)):
    b = model.body(body).id
    return np.round(inv @ (data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(local, float) - data.xpos[table]), 4)
print("table frame (end x=-0.75, side y=0.30, slab 0.78..0.80)")
for body, local in (("LINK_WRIST_ROLL_L", (0, 0, 0)), ("LINK_INDEX_BASE_L", (0, 0, 0)), ("LINK_INDEX_TIP_L", (0, 0, 0)),
                    ("LINK_INDEX_TIP_L", (0, 0, -0.042)), ("LINK_MIDDLE_BASE_L", (0, 0, 0)),
                    ("LINK_MIDDLE_TIP_L", (0, 0, 0)), ("LINK_MIDDLE_TIP_L", (0, 0, -0.042)),
                    ("LINK_THUMB_BASE_L", (0, 0, 0)), ("LINK_THUMB_MID_L", (0, 0, 0)), ("LINK_THUMB_TIP_L", (0, 0, 0)),
                    ("LINK_THUMB_TIP_L", (0.040, 0, 0)), ("LINK_WRIST_ROLL_L", (0.017, 0, -0.062))):
    print(f"  {body:22s} {str(local):16s} {tf(body, local)}")
