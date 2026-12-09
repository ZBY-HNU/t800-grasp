"""Scratch: contact-only side hook (fingers under the slab, thumb on top). No weld."""
import argparse
import sys

import mujoco
import numpy as np

import config as C
import run_sim
import vision

thumb = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
middle_tip = float(sys.argv[2]) if len(sys.argv) > 2 else 1.15
push = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
TILT = np.radians(32.0)
HOOK_X = -0.735         # table frame x of the index fingertip joint (clear of the near leg)
HOOK_Y = 0.334          # table frame y of the left wrist
RISE = 0.06             # lift of the hook point
PIVOT = np.array([0.705, 0.0, 0.0])  # far table legs, table frame
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])

args = argparse.Namespace(headless=True, no_weld=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                          table_yaw_deg=0.0, output=str(C.HERE / "output_scratch"), render_every=5, speed=0.10)
demo = run_sim.Demo(args)
demo.camera = demo.detector = demo.overview_renderer = None


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def hook_wrist():
    """Left wrist pose in the table frame: fingers lean forward, palm faces the table side face."""
    t = TILT
    R = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])
    tip_z = C.TABLE_TOP_Z - C.TABLE_HALF[2] - 0.011 - 0.002
    base_z = tip_z + 0.039 * np.cos(t)
    wrist = np.array([HOOK_X - 0.039 * np.sin(t) - (0.0378 * np.cos(t) - 0.0914 * np.sin(t)),
                      HOOK_Y, base_z + 0.0914 * np.cos(t) - 0.0378 * np.sin(t)])
    return wrist, R


truth = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.true_table_pose(demo.model, demo.data)
wrist, R = hook_wrist()
phi = np.arcsin(RISE / (PIVOT[0] - HOOK_X))
lift_wrist = rot_y(phi) @ (wrist - PIVOT) + PIVOT
poses = {}
for name, (w, rot) in (("GRASP", (wrist, R)), ("PREGRASP", (wrist + np.array([0.0, 0.0, 0.06]), R)),
                       ("LIFT", (lift_wrist, rot_y(phi) @ R))):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, w
    by_side = {}
    for side in "LR":
        pose = T if side == "L" else MIRROR @ T @ MIRROR
        by_side[side] = (truth[:3, :3] @ pose[:3, 3] + truth[:3, 3], truth[:3, :3] @ pose[:3, :3])
    poses[name] = by_side


def contacts():
    table = demo.model.body("table").id
    out = []
    for i in range(demo.data.ncon):
        c = demo.data.contact[i]
        bodies = (demo.model.geom_bodyid[c.geom1], demo.model.geom_bodyid[c.geom2])
        if table in bodies:
            other = bodies[0] if bodies[1] == table else bodies[1]
            f6 = np.zeros(6)
            mujoco.mj_contactForce(demo.model, demo.data, i, f6)
            out.append((demo.model.body(other).name, round(float(np.linalg.norm(f6[:3])), 1)))
    return [c for c in out if c[0] != "world"]


# fingers: [thumb base, thumb mid, thumb tip, index base, index tip, middle base, middle tip] magnitudes
OPEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
CLOSE = [thumb, 0.9 * thumb, 0.3 * thumb, 0.52, 1.05, 0.52, middle_tip]
for side in "LR":
    entries = []
    for (ctrl, _, _), o, c in zip(demo.fingers[side], OPEN, CLOSE):
        rng = demo.model.jnt_range[demo.model.joint(demo.model.actuator(ctrl).name[4:]).id]
        sign = -1.0 if rng[1] <= 0.0 else 1.0
        entries.append((ctrl, sign * o, sign * c))
    demo.fingers[side] = entries

demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + np.array([0.0, 0.0, 0.10]), poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
for s in "LR":
    p, r = demo.wrist_pose(s)
    q, ep, er = demo.ik[s].solve(demo.data.qpos, *poses["GRASP"][s])
    print(f"  wrist {s} error vector [mm]:", np.round((p - poses['GRASP'][s][0]) * 1000, 1),
          " joints:", np.round(demo.data.ctrl[demo.arm_ctrl[s]], 2))
    print(f"  ik says {ep * 1000:.2f} mm {np.degrees(er):.2f} deg, q - ctrl:",
          np.round(q - demo.data.ctrl[demo.arm_ctrl[s]], 3),
          " forces:", np.round(demo.data.actuator_force[demo.arm_ctrl[s]], 1))
print("at grasp:", contacts(), flush=True)
demo.move_fingers(1.0, 1.5)
for _ in range(30):
    demo.tick()
print("closed:", contacts(), flush=True)
for side in "LR":
    for ctrl, opened, gripped in demo.fingers[side]:
        lo, hi = demo.model.actuator_ctrlrange[ctrl]
        demo.data.ctrl[ctrl] = np.clip(demo.data.ctrl[ctrl] + push * np.sign(gripped - opened), lo, hi)
for _ in range(30):
    demo.tick()
print(f"pushed +{push}:", contacts(), flush=True)
for i in range(demo.model.nu):
    name = demo.model.actuator(i).name
    if any(k in name for k in ("THUMB", "INDEX", "MIDDLE")) and name.endswith("_L"):
        jid = demo.model.actuator_trnid[i, 0]
        print(f"  {name}: ctrl {demo.data.ctrl[i]:+.2f} q {demo.data.qpos[demo.model.jnt_qposadr[jid]]:+.2f} "
              f"force {demo.data.actuator_force[i]:+.2f}")
z0 = demo.table_height(-C.TABLE_HALF[0])
demo.move_to(poses["LIFT"])
for _ in range(150):
    demo.tick()
z1 = demo.table_height(-C.TABLE_HALF[0])
table = demo.model.body("table").id
tilt = np.degrees(np.arctan2(demo.data.xmat[table].reshape(3, 3)[2, 0], demo.data.xmat[table].reshape(3, 3)[0, 0]))
print(f"after lift: end z {z0:.4f} -> {z1:.4f} (rise {z1 - z0:.3f} m) tilt {tilt:.2f} deg", contacts(), flush=True)
