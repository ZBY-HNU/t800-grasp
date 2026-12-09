"""Scratch: worst shell-into-table penetration over the whole motion (arm + hand links only)."""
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
pose, _ = demo.detector.estimate(demo.camera.capture(demo.data))
seen = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.camera_pose_in_base(demo.model, demo.data) @ pose
demo.camera.close()
poses = run_sim.grasp_poses(seen)
model, data = demo.model, demo.data
table = model.body("table").id
table_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == table]
ARM = ("SHOULDER", "ELBOW", "WRIST", "THUMB", "INDEX", "MIDDLE")
shell_geoms = []
for g in range(model.ngeom):
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_bodyid[g] == table:
        continue
    if any(tag in model.body(model.geom_bodyid[g]).name for tag in ARM):
        mesh = model.geom_dataid[g]
        n = model.mesh_vertnum[mesh]
        verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + n][::4]
        shell_geoms.append((g, model.body(model.geom_bodyid[g]).name, verts))
print("checking", len(shell_geoms), "arm/hand shell geoms", flush=True)
state = {"worst": {}, "phase": "start"}


def penetration():
    out = {}
    for g, name, verts in shell_geoms:
        world = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        for tg in table_geoms:
            pts = (world - data.geom_xpos[tg]) @ data.geom_xmat[tg].reshape(3, 3)
            size = model.geom_size[tg]
            if model.geom_type[tg] == mujoco.mjtGeom.mjGEOM_BOX:
                depth = np.min(size - np.abs(pts), axis=1)
            else:
                depth = np.minimum(size[0] - np.hypot(pts[:, 0], pts[:, 1]), size[1] - np.abs(pts[:, 2]))
            inside = depth > 0
            if inside.any():
                out[name] = max(out.get(name, 0.0), float(depth[inside].max()))
    return out


tick = demo.tick
count = {"n": 0}


def watched_tick():
    tick()
    count["n"] += 1
    if count["n"] % 3:
        return
    for name, depth in penetration().items():
        if depth > state["worst"].get(name, (0.0, ""))[0]:
            state["worst"][name] = (depth, state["phase"])


demo.tick = watched_tick
demo.move_fingers(0.0, 1.0)
for phase, action in (("RAISE", lambda: demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})),
                      ("APPROACH", lambda: demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})),
                      ("PREGRASP", lambda: demo.move_to(poses["PREGRASP"])),
                      ("GRASP", lambda: demo.move_to(poses["GRASP"])),
                      ("HAND_CLOSE", lambda: demo.close_fingers(1.5)),
                      ("LIFT", lambda: demo.move_to(poses["LIFT"])),
                      ("HOLD", lambda: demo.wait(2.0))):
    state["phase"] = phase
    action()
print("worst arm/hand shell-into-table penetration over the whole run:")
for name, (depth, phase) in sorted(state["worst"].items(), key=lambda kv: -kv[1][0]):
    print(f"  {name:26s} {depth * 1000:6.1f} mm during {phase}")
if not state["worst"]:
    print("  none")
