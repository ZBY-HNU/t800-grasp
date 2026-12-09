"""Scratch: full pipeline + thumb clamp, contact report through a 20 s hold (config.py untouched)."""
import argparse
import mujoco
import numpy as np
import config as C
C.FINGER_CLOSE = np.array([1.1, 0.7, 0.0, C.INDEX_BASE_CURL, C.INDEX_TIP_CURL, 0.0, 0.0])
import run_sim
import vision

args = argparse.Namespace(headless=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                          table_yaw_deg=0.0, output=str(C.HERE / "output_scratch"), render_every=5, speed=0.10)
demo = run_sim.Demo(args)
demo.camera = vision.FisheyeCamera(demo.model)
demo.detector = vision.TableDetector()
pose, _ = demo.detector.estimate(demo.camera.capture(demo.data))
seen = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.camera_pose_in_base(demo.model, demo.data) @ pose
demo.camera.close()
poses = run_sim.grasp_poses(seen)
table = demo.model.body("table").id


def in_table(point):
    return np.linalg.inv(demo.data.xmat[table].reshape(3, 3)) @ (point - demo.data.xpos[table])


def report(label):
    print(f"--- {label}")
    for i in range(demo.data.ncon):
        c = demo.data.contact[i]
        bodies = (demo.model.geom_bodyid[c.geom1], demo.model.geom_bodyid[c.geom2])
        if table not in bodies:
            continue
        other = bodies[0] if bodies[1] == table else bodies[1]
        name = demo.model.body(other).name
        if name == "world":
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(demo.model, demo.data, i, f6)
        print(f"  contact {name:22s} {np.linalg.norm(f6[:3]):6.2f} N at table-frame {np.round(in_table(c.pos), 3)}")
    print(f"  table end height {demo.table_height(-C.TABLE_HALF[0]):.4f}", flush=True)


demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
report("at grasp (fingers open)")
demo.close_fingers(1.5)
report("closed")
z0 = demo.table_height(-C.TABLE_HALF[0])
demo.move_to(poses["LIFT"])
report("lift target reached")
for step in range(10):
    for _ in range(50):
        demo.tick()
    print(f"  hold {2 * (step + 1):2d} s: end height {demo.table_height(-C.TABLE_HALF[0]):.4f}", flush=True)
report("after 20 s hold")
print(f"end rise {demo.table_height(-C.TABLE_HALF[0]) - z0:.3f} m")
