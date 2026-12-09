"""Scratch: the hook with the PERCEIVED table pose, with diagnostics."""
import argparse
import mujoco
import numpy as np
import config as C
import run_sim
import vision

args = argparse.Namespace(headless=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                          table_yaw_deg=0.0, output=str(C.HERE / "output_scratch"), render_every=5, speed=0.10)
demo = run_sim.Demo(args)
demo.camera = vision.FisheyeCamera(demo.model)
demo.detector = vision.TableDetector()
image = demo.camera.capture(demo.data)
pose, _ = demo.detector.estimate(image)
seen = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.camera_pose_in_base(demo.model, demo.data) @ pose
truth = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.true_table_pose(demo.model, demo.data)
print("perceived-vs-true [mm]:", np.round((np.linalg.inv(truth) @ seen)[:3, 3] * 1000, 2), flush=True)
demo.camera.close()
demo.detector = None

poses = run_sim.grasp_poses(seen)
tips = {s: demo.model.body(f"LINK_INDEX_TIP_{s}").id for s in "LR"}


def report(label):
    table = demo.model.body("table").id
    out = []
    for i in range(demo.data.ncon):
        c = demo.data.contact[i]
        bodies = (demo.model.geom_bodyid[c.geom1], demo.model.geom_bodyid[c.geom2])
        if table in bodies:
            other = bodies[0] if bodies[1] == table else bodies[1]
            f6 = np.zeros(6)
            mujoco.mj_contactForce(demo.model, demo.data, i, f6)
            out.append((demo.model.body(other).name, round(float(np.linalg.norm(f6[:3])), 1),
                        np.round(c.pos, 3).tolist()))
    print(f"{label}: tip joints L {np.round(demo.data.xpos[tips['L']], 3)} R {np.round(demo.data.xpos[tips['R']], 3)}")
    print("   contacts:", [c for c in out if c[0] != "world"], flush=True)


demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
report("at grasp")
demo.move_fingers(1.0, 1.5)
for _ in range(30):
    demo.tick()
report("closed")
z0 = demo.table_height(-C.TABLE_HALF[0])
demo.move_to(poses["LIFT"])
for _ in range(150):
    demo.tick()
report("after lift")
print(f"end rise {demo.table_height(-C.TABLE_HALF[0]) - z0:.3f} m")
