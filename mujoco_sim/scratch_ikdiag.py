import json, sys, mujoco, numpy as np
import config as C, ik
model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
data = mujoco.MjData(model)
home = json.loads((C.HERE / "poses.json").read_text())["home"]
for name, value in home.items():
    q = data.qpos; q[model.jnt_qposadr[model.joint(name).id]] = value
s = ik.ArmIK(model, "L", home)
a = np.radians(float(sys.argv[1]))
rot = np.array([[0.0, -np.sin(a), -np.cos(a)], [1.0, 0.0, 0.0], [0.0, -np.cos(a), np.sin(a)]])
pos = np.array([float(v) for v in sys.argv[2:5]])
for seed in ("home", "ref"):
    if seed == "ref":
        ref = json.loads((C.PKG / "table_3/grasp_pose_080.json").read_text())["joints_rad"]
        for n in C.ARM_L:
            data.qpos[model.jnt_qposadr[model.joint(n).id]] = ref[n]
    q, ep, er = s.solve(data.qpos, pos, rot, max_iter=400)
    print(seed, f"{ep*1000:.2f} mm {np.degrees(er):.2f} deg")
    for n, v, lo, hi in zip(C.ARM_L, q, s.lo, s.hi):
        flag = " <== limit" if (abs(v-lo) < 1e-3 or abs(v-hi) < 1e-3) else ""
        print(f"   {n:22s} {v:+.3f}  [{lo:+.3f}, {hi:+.3f}]{flag}")
