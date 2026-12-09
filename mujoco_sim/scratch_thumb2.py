"""Refine thumb angles so the pad presses 4 mm into the top face (contact force builds)."""
import json, mujoco, numpy as np
import config as C, ik
model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
for n, v in home.items():
    data.qpos[model.jnt_qposadr[model.joint(n).id]] = v
for name, value in zip(C.HAND_L, C.FINGER_CLOSE):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = -value
mujoco.mj_forward(model, data)
T = C.wrist_pose_in_table()
pos = T[:3, 3] + np.array([C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0])
s = ik.ArmIK(model, "L", home)
q, _, _ = s.solve(data.qpos, pos, T[:3, :3], max_iter=400)
data.qpos[s.qadr] = q
table = model.body("table").id
mujoco.mj_forward(model, data)
inv = np.linalg.inv(data.xmat[table].reshape(3, 3))
adr = {n: model.jnt_qposadr[model.joint(n).id] for n in ("J20_THUMB_BASE_L", "J21_THUMB_MID_L", "J22_THUMB_TIP_L")}
bodies = {b: model.body(b).id for b in ("LINK_THUMB_MID_L", "LINK_THUMB_TIP_L")}

def pts():
    out = []
    for b, loc in (("LINK_THUMB_MID_L", (0, 0, 0)), ("LINK_THUMB_TIP_L", (0, 0, 0)), ("LINK_THUMB_TIP_L", (0.040, 0, 0))):
        i = bodies[b]
        out.append(inv @ (data.xpos[i] + data.xmat[i].reshape(3, 3) @ np.array(loc, float) - data.xpos[table]))
    return out

res = []
for a in np.arange(-1.4, -0.7, 0.05):
    for b in np.arange(0.4, 1.25, 0.05):
        for c in np.arange(0.0, 0.6, 0.1):
            data.qpos[adr["J20_THUMB_BASE_L"]] = a
            data.qpos[adr["J21_THUMB_MID_L"]] = b
            data.qpos[adr["J22_THUMB_TIP_L"]] = c
            mujoco.mj_kinematics(model, data)
            mid, tipj, tip = pts()
            if mid[2] - C.FINGER_R < 0.803 or tipj[2] - C.FINGER_R < 0.803:
                continue
            if not (0.8055 <= tip[2] <= 0.8085):
                continue
            if not (-0.735 <= tip[0] <= -0.70 and 0.235 <= tip[1] <= 0.29):
                continue
            axis = tip - tipj
            res.append((abs(axis[2]) / np.linalg.norm(axis), a, b, c, tip, mid, tipj))
res.sort(key=lambda r: r[0])
print(len(res), "candidates (tip centre z 0.8055..0.8085 = 3..6 mm press)")
for r in res[:10]:
    print(f"  slope {r[0]:.2f} J20 {r[1]:+.2f} J21 {r[2]:.2f} J22 {r[3]:.2f} tip {np.round(r[4], 4)} tipj {np.round(r[6], 4)} mid {np.round(r[5], 4)}")
