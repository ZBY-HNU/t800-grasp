"""Scratch: hook diagnostics in the TABLE frame (perceived pose, full pipeline)."""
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

poses = run_sim.grasp_poses(seen)
tips = {s: demo.model.body(f"LINK_INDEX_TIP_{s}").id for s in "LR"}
bases = {s: demo.model.body(f"LINK_INDEX_BASE_{s}").id for s in "LR"}
table = demo.model.body("table").id


def in_table(point):
    return np.linalg.inv(demo.data.xmat[table].reshape(3, 3)) @ (point - demo.data.xpos[table])


def report(label):
    print(f"--- {label}")
    for s in "LR":
        tip = in_table(demo.data.xpos[tips[s]])
        axis = demo.data.xmat[tips[s]].reshape(3, 3) @ np.array([0.0, 0.0, -0.042])
        axis_t = np.linalg.inv(demo.data.xmat[table].reshape(3, 3)) @ axis
        print(f"  {s} tip joint {np.round(tip, 4)}  distal axis {np.round(axis_t, 3)}"
              f"  distal end {np.round(tip + axis_t, 4)}")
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
        print(f"  contact {name:24s} {np.linalg.norm(f6[:3]):6.2f} N at table-frame "
              f"{np.round(in_table(c.pos), 3)}")
    print(f"  table end height {demo.table_height(-C.TABLE_HALF[0]):.4f}", flush=True)


demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
report("at grasp (fingers open)")
print("  design HOOK_TIP", np.round(C.HOOK_TIP, 4))
demo.close_fingers(1.5)
report("closed")
z0 = demo.table_height(-C.TABLE_HALF[0])
demo.move_to(poses["LIFT"])
report("lift target reached")
acts = {s: [demo.model.actuator("act_" + n).id for n in (C.HAND_L if s == "L" else C.HAND_R)]
        for s in "LR"}
for step in range(10):
    for _ in range(50):
        demo.tick()
    print(f"  hold {2 * (step + 1):2d} s: end height {demo.table_height(-C.TABLE_HALF[0]):.4f} "
          f"index base q {demo.data.qpos[demo.model.jnt_qposadr[demo.model.joint('J23_INDEX_BASE_L').id]]:+.3f} "
          f"tip q {demo.data.qpos[demo.model.jnt_qposadr[demo.model.joint('J24_INDEX_TIP_L').id]]:+.3f} "
          f"actuator force base {demo.data.actuator_force[acts['L'][3]]:+.2f} "
          f"tip {demo.data.actuator_force[acts['L'][4]]:+.2f}", flush=True)
report("after 20 s hold")
print(f"end rise {demo.table_height(-C.TABLE_HALF[0]) - z0:.3f} m")
