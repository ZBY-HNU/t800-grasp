"""Scratch: does a contact-only pinch hold the table? (no weld)"""
import argparse
import sys

import mujoco
import numpy as np

import config as C
import run_sim
import vision

push = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
args = argparse.Namespace(headless=True, no_weld=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                          table_yaw_deg=0.0, output=str(C.HERE / "output_scratch"), render_every=5, speed=0.10)
demo = run_sim.Demo(args)
demo.camera = demo.detector = demo.overview_renderer = None
truth = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.true_table_pose(demo.model, demo.data)
poses = run_sim.grasp_poses(truth)


def contacts():
    table = demo.model.body("table").id
    out = []
    for i in range(demo.data.ncon):
        c = demo.data.contact[i]
        bodies = (demo.model.geom_bodyid[c.geom1], demo.model.geom_bodyid[c.geom2])
        if table in bodies:
            f6 = np.zeros(6)
            mujoco.mj_contactForce(demo.model, demo.data, i, f6)
            out.append((demo.model.body(bodies[0]).name if bodies[0] != table else demo.model.body(bodies[1]).name,
                        round(float(np.linalg.norm(f6[:3])), 2)))
    return out


demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
print("at grasp:", contacts(), flush=True)

# close to the nominal pose, then keep pushing so the servos saturate at 1.1 Nm
demo.move_fingers(1.0, 1.5)
print("nominal closed:", contacts(), "tips", demo.tip_contacts(), flush=True)
for side in "LR":
    for ctrl, opened, gripped in demo.fingers[side]:
        lo, hi = demo.model.actuator_ctrlrange[ctrl]
        demo.data.ctrl[ctrl] = np.clip(demo.data.ctrl[ctrl] + push * np.sign(gripped - opened), lo, hi)
for _ in range(40):
    demo.tick()
print(f"pushed +{push}:", contacts(), flush=True)
for i in range(demo.model.nu):
    name = demo.model.actuator(i).name
    if any(k in name for k in ("THUMB", "INDEX", "MIDDLE")):
        jid = demo.model.actuator_trnid[i, 0]
        print(f"  {name}: ctrl {demo.data.ctrl[i]:+.2f} q {demo.data.qpos[demo.model.jnt_qposadr[jid]]:+.2f} "
              f"force {demo.data.actuator_force[i]:+.2f}")

z0 = demo.table_height(-C.TABLE_HALF[0])
demo.move_to(poses["LIFT"])
for _ in range(100):
    demo.tick()
z1 = demo.table_height(-C.TABLE_HALF[0])
print(f"after lift: end z {z0:.4f} -> {z1:.4f} (rise {z1 - z0:.3f} m)", contacts(), flush=True)
