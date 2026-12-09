"""Search for a wrist pose that hooks the crossbeam under the table.

Reports IK residual, saturated joints and table penetration for each candidate.
Research only: nothing here is imported by run_sim.py.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np

import config as C
import ik

model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
home = json.loads((C.HERE / "poses.json").read_text())["home"]

# --- table geometry in the table frame ----------------------------------------
data = mujoco.MjData(model)
q0 = model.qpos0.copy()
for name, value in home.items():
    q0[model.jnt_qposadr[model.joint(name).id]] = value
q0[:7] = [C.TABLE_XYZ[0], C.TABLE_XYZ[1], 0.0, 1.0, 0.0, 0.0, 0.0]
data.qpos[:] = q0
mujoco.mj_forward(model, data)

table = model.body("table").id
T = np.eye(4)
T[:3, :3] = data.xmat[table].reshape(3, 3)
T[:3, 3] = data.xpos[table]

print("table geoms (table frame):")
for g in range(model.ngeom):
    if model.geom_bodyid[g] != table:
        continue
    pos = T[:3, :3].T @ (data.geom_xpos[g] - T[:3, 3])
    size = model.geom_size[g]
    print(f"  {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g):20s} "
          f"type={model.geom_type[g]} pos={np.round(pos, 4)} size={np.round(size, 4)}")

BEAM_X = -0.705
BEAM_HALF_X, BEAM_HALF_Y, BEAM_HALF_Z = 0.01, 0.25, 0.02
BEAM_BOTTOM = 0.74


def finger_offsets(side: str, closed: np.ndarray) -> dict:
    """Positions of the index distal capsule in the wrist frame, for the closed finger pose."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = q0
    names = C.HAND_L if side == "L" else C.HAND_R
    for name, value in zip(names, closed):
        jid = model.joint(name).id
        rng = model.jnt_range[jid]
        sign = -1.0 if rng[1] <= 0.0 else 1.0
        scratch.qpos[model.jnt_qposadr[jid]] = sign * value
    mujoco.mj_kinematics(model, scratch)
    wrist = model.body(C.WRIST_L if side == "L" else C.WRIST_R).id
    rw = scratch.xmat[wrist].reshape(3, 3)
    out = {}
    tip_body = model.body(f"LINK_INDEX_TIP_{side}").id
    out["joint"] = rw.T @ (scratch.xpos[tip_body] - scratch.xpos[wrist])
    for g in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        if body != f"LINK_INDEX_TIP_{side}":
            continue
        out["centre"] = rw.T @ (scratch.geom_xpos[g] - scratch.xpos[wrist])
        out["axis"] = out["centre"] - out["joint"]
        out["axis"] /= np.linalg.norm(out["axis"])
        out["half"] = float(np.linalg.norm(rw.T @ (scratch.geom_xpos[g] - scratch.xpos[wrist])
                                           - out["joint"]))
        out["radius"] = float(model.geom_size[g][0])
    return out


def wrist_rotation(f: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Wrist rotation whose fingers point along f and curl towards d (f and d orthonormal)."""
    n = np.cross(d, f)
    a = -d
    z = -f
    return np.column_stack([n, a, z])


def solve(side: str, rot_table: np.ndarray, hook: np.ndarray, closed: np.ndarray, qpos: np.ndarray):
    off = finger_offsets(side, closed)
    wrist_table = hook - rot_table @ off["centre"]
    world_pos = T[:3, :3] @ wrist_table + T[:3, 3]
    world_rot = T[:3, :3] @ rot_table
    solver = ik.ArmIK(model, side, home)
    q, err_pos, err_rot = solver.solve(qpos, world_pos, world_rot, max_iter=200)
    names = C.ARM_L if side == "L" else C.ARM_R
    saturated = [n for n, v, lo, hi in zip(names, q, solver.lo, solver.hi) if abs(v - lo) < 1e-3 or abs(v - hi) < 1e-3]
    return dict(q=q, err_pos=err_pos, err_rot=err_rot, saturated=saturated,
                wrist_table=wrist_table, world_pos=world_pos, world_rot=world_rot)


def penetration(qpos: np.ndarray, side: str, closed: np.ndarray) -> float:
    """Deepest penetration (m) between the hand and the table at a static pose; <=0 means free."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = qpos
    names = C.HAND_L if side == "L" else C.HAND_R
    for name, value in zip(names, closed):
        jid = model.joint(name).id
        rng = model.jnt_range[jid]
        sign = -1.0 if rng[1] <= 0.0 else 1.0
        scratch.qpos[model.jnt_qposadr[jid]] = sign * value
    mujoco.mj_forward(model, scratch)
    worst = 0.0
    for i in range(scratch.ncon):
        contact = scratch.contact[i]
        bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
        if table not in bodies:
            continue
        other = contact.geom2 if bodies[0] == table else contact.geom1
        if model.geom_contype[other] != 4:
            continue
        worst = min(worst, contact.dist)
    return worst


def candidates():
    """(label, f, d, hook) in the table frame, left hand."""
    radius = 0.011
    clearance = 0.008
    z = BEAM_BOTTOM - radius - clearance
    out = []
    # end approach: fingers point +x (into the table), curl upwards
    for pitch in (-10.0, 0.0, 15.0, 30.0, 45.0):
        p = np.radians(pitch)
        f = np.array([np.cos(p), 0.0, -np.sin(p)])
        d = np.array([np.sin(p), 0.0, np.cos(p)])
        for y in (0.06, 0.10, 0.14, 0.18):
            for x in (BEAM_X - 0.02, BEAM_X, BEAM_X + 0.02):
                out.append((f"end pitch{pitch:+.0f} y{y:.2f} x{x:+.3f}", f, d, np.array([x, y, z])))
    # oblique end approach: yaw the hand about z
    for yaw in (15.0, 30.0, 45.0):
        for pitch in (0.0, 20.0):
            yw, p = np.radians(yaw), np.radians(pitch)
            f = np.array([np.cos(p) * np.cos(yw), np.cos(p) * np.sin(yw), -np.sin(p)])
            d = np.array([np.sin(p) * np.cos(yw), np.sin(p) * np.sin(yw), np.cos(p)])
            for y in (0.10, 0.16):
                out.append((f"oblique yaw{yaw:.0f} pitch{pitch:.0f} y{y:.2f}", f, d, np.array([BEAM_X, y, z])))
    # side approach: fingers point forward-down, curl towards -y (as in the edge mode)
    for pitch in (10.0, 25.0, 40.0):
        p = np.radians(pitch)
        f = np.array([np.cos(p), 0.0, -np.sin(p)])
        d = np.array([0.0, -1.0, 0.0])
        for y in (0.20, 0.24, 0.27):
            out.append((f"side pitch{pitch:.0f} y{y:.2f}", f, d, np.array([BEAM_X, y, z])))
    # end-on palm: fingers point down, palm faces the table end, distal curls +x under the beam.
    # This is the edge-mode hook rotated by 90 deg about z, and it was not covered before.
    for pitch in (-15.0, 0.0, 15.0, 30.0, 45.0):
        p = np.radians(pitch)
        f = np.array([np.sin(p), 0.0, -np.cos(p)])
        d = np.array([np.cos(p), 0.0, np.sin(p)])
        for y in (0.08, 0.12, 0.16):
            for x in (BEAM_X - 0.03, BEAM_X - 0.015, BEAM_X):
                out.append((f"endpalm pitch{pitch:+.0f} y{y:.2f} x{x:+.3f}", f, d, np.array([x, y, z])))
    # the same, yawed so the hand comes from the end corner instead of straight behind
    for yaw in (20.0, 35.0, 50.0):
        for pitch in (0.0, 20.0):
            yw, p = np.radians(yaw), np.radians(pitch)
            f = np.array([np.sin(p) * np.cos(yw), np.sin(p) * np.sin(yw), -np.cos(p)])
            d = np.array([np.cos(p) * np.cos(yw), np.cos(p) * np.sin(yw), np.sin(p)])
            for y in (0.10, 0.15):
                out.append((f"endpalm yaw{yaw:.0f} pitch{pitch:.0f} y{y:.2f}", f, d, np.array([BEAM_X, y, z])))
    return out


def validate() -> None:
    """Reproduce the working edge-mode wrist pose to check the parameterisation."""
    pose = C.wrist_pose_in_table(0.0, "edge")
    rot = pose[:3, :3]
    off = finger_offsets("L", C.FINGER_CLOSE)
    tip_joint = off["centre"] - off["axis"] * off["half"]
    print("edge rot:\n", np.round(rot, 4))
    print("edge wrist (table):", np.round(pose[:3, 3], 4))
    print("index tip joint from FK (table):", np.round(pose[:3, 3] + rot @ tip_joint, 4))
    print("config HOOK_TIP:", np.round(C.HOOK_TIP, 4))
    print("distal capsule centre (table):", np.round(pose[:3, 3] + rot @ off["centre"], 4))
    res = solve("L", rot, pose[:3, 3] + rot @ off["centre"], C.FINGER_CLOSE, q0)
    print(f"edge IK: {res['err_pos'] * 1000:.2f} mm / {np.degrees(res['err_rot']):.2f} deg, saturated {res['saturated']}")


def base_sweep() -> None:
    """How far the base has to move before the best crossbeam candidates become reachable."""
    base = model.body("LINK_BASE").id
    original = model.body_pos[base].copy()
    hooks = [("end pitch45 y0.10 x-0.725", *candidates()[12][1:]),
             ("side pitch40 y0.24", *candidates()[-5][1:])]
    for label, f, d, hook in hooks:
        rot = wrist_rotation(f, d)
        print(f"\nbase sweep for {label}")
        for dx, dz in itertools.product((0.0, 0.05, 0.10, 0.15, 0.20), (0.0, -0.05, -0.10)):
            model.body_pos[base] = original + np.array([dx, 0.0, dz])
            mujoco.mj_forward(model, data)
            res = solve("L", rot, hook, C.FINGER_CLOSE, q0)
            print(f"  base +x {dx:.2f} +z {dz:+.2f}: {res['err_pos'] * 1000:6.1f} mm "
                  f"{np.degrees(res['err_rot']):5.2f} deg  saturated {','.join(res['saturated']) or '-'}")
    model.body_pos[base] = original
    mujoco.mj_forward(model, data)


def refine() -> None:
    """Grid over the end-on-palm family, scored by the worst of grasp/pregrasp/lift residuals.

    The distal phalanx tilts upwards by `pitch`, so the hook point is placed from the top
    of the capsule (not its centre) and the fingertip is put under the middle of the beam.
    """
    radius, clearance = 0.011, 0.008
    closed = np.array([0.0, 0.0, 0.0, C.INDEX_BASE_CURL, C.INDEX_TIP_CURL, 0.0, 0.0])
    off = finger_offsets("L", closed)
    rows = []
    for pitch in (20.0, 25.0, 30.0, 35.0, 40.0, 45.0):
        p = np.radians(pitch)
        f = np.array([np.sin(p), 0.0, -np.cos(p)])
        d = np.array([np.cos(p), 0.0, np.sin(p)])
        rot = wrist_rotation(f, d)
        u = rot @ off["axis"]  # distal direction in the table frame
        for y in (0.10, 0.13, 0.16, 0.19):
            for tip_x in (BEAM_X, BEAM_X + 0.005):
                centre = np.array([tip_x - off["half"] * u[0], y,
                                   BEAM_BOTTOM - clearance - radius - off["half"] * u[2]])
                grasp = solve("L", rot, centre, closed, q0)
                if grasp["saturated"]:
                    continue
                for back, rise in itertools.product((0.03, 0.05), (0.03, 0.04, 0.06)):
                    pre = solve("L", rot, centre + np.array([-back, 0.0, 0.0]), closed, q0)
                    lift = solve("L", rot, centre + np.array([0.0, 0.0, rise]), closed, q0)
                    worst = max(grasp["err_pos"], pre["err_pos"], lift["err_pos"]) * 1000
                    worst_rot = max(np.degrees(grasp["err_rot"]), np.degrees(pre["err_rot"]),
                                    np.degrees(lift["err_rot"]))
                    rows.append((worst + 20.0 * worst_rot, worst, worst_rot, pitch, y, tip_x,
                                 back, rise, rot, centre, closed, grasp, pre, lift))
    rows.sort(key=lambda r: r[0])
    print(f"\n{'worst mm':>9} {'worst deg':>9} {'pen mm':>7}  pitch    y   tipx    back  rise")
    for row in rows[:10]:
        qpos = q0.copy()
        for name, value in zip(C.ARM_L, row[11]["q"]):
            qpos[model.jnt_qposadr[model.joint(name).id]] = value
        pen = -penetration(qpos, "L", row[10]) * 1000
        print(f"{row[1]:9.1f} {row[2]:9.2f} {pen:7.1f}  {row[3]:5.0f} {row[4]:5.2f} {row[5]:+.3f} "
              f"{row[6]:5.2f} {row[7]:5.2f}")
    row = rows[0]
    _, _, _, pitch, y, tip_x, back, rise, rot, centre, closed, grasp, pre, lift = row
    tip_joint = centre - rot @ off["axis"] * off["half"]
    print(f"\nbest: pitch {pitch} y {y} tip_x {tip_x} back {back} rise {rise}")
    print(f"  grasp {grasp['err_pos'] * 1000:.2f} mm / {np.degrees(grasp['err_rot']):.2f} deg")
    print(f"  pregrasp {pre['err_pos'] * 1000:.2f} mm / {np.degrees(pre['err_rot']):.2f} deg")
    print(f"  lift     {lift['err_pos'] * 1000:.2f} mm / {np.degrees(lift['err_rot']):.2f} deg")
    print("  rot (table frame):\n", np.round(rot, 6))
    print("  HOOK (tip joint, table frame):", np.round(tip_joint, 5))
    qpos = q0.copy()
    for name, value in zip(C.ARM_L, grasp["q"]):
        qpos[model.jnt_qposadr[model.joint(name).id]] = value
    probe = mujoco.MjData(model)
    probe.qpos[:] = qpos
    for name, value in zip(C.HAND_L, closed):
        jid = model.joint(name).id
        rng = model.jnt_range[jid]
        probe.qpos[model.jnt_qposadr[jid]] = (-1.0 if rng[1] <= 0.0 else 1.0) * value
    mujoco.mj_forward(model, probe)
    for i in range(probe.ncon):
        contact = probe.contact[i]
        if contact.dist < 0 and "table" in (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom1]),
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom2])):
            print(f"    penetrates {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom1])}"
                  f" / {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom2])}"
                  f" {-contact.dist * 1000:.1f} mm")


def main() -> None:
    validate()
    closed = C.FINGER_CLOSE
    rows = []
    for label, f, d, hook in candidates():
        rot = wrist_rotation(f, d)
        res = solve("L", rot, hook, closed, q0)
        qpos = q0.copy()
        names = C.ARM_L
        for name, value in zip(names, res["q"]):
            qpos[model.jnt_qposadr[model.joint(name).id]] = value
        pen = penetration(qpos, "L", closed)
        rows.append((res["err_pos"] * 1000, np.degrees(res["err_rot"]), pen * 1000, label, res["saturated"]))
    rows.sort(key=lambda r: (r[0] + 20.0 * r[1]))
    print(f"\n{'pos mm':>8} {'rot deg':>8} {'pen mm':>8}  candidate / saturated joints")
    for pos, rot, pen, label, sat in rows[:20]:
        print(f"{pos:8.1f} {rot:8.2f} {pen:8.1f}  {label:38s} {','.join(sat)}")


if __name__ == "__main__":
    main()
