"""Scratch: arm/hand shell vertices against the rest of the robot's shell (self clipping)."""
import argparse
import mujoco
import numpy as np
from scipy.spatial import cKDTree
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
ARM = ("SHOULDER", "ELBOW", "WRIST", "THUMB", "INDEX", "MIDDLE")
arm, body = [], []
for g in range(model.ngeom):
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    name = model.body(model.geom_bodyid[g]).name
    mesh = model.geom_dataid[g]
    n = model.mesh_vertnum[mesh]
    verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + n][::3]
    (arm if any(t in name for t in ARM) else body).append((g, name, verts))


def world(entry):
    g, name, verts = entry
    return verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def report(label):
    tree = cKDTree(np.vstack([world(e) for e in body]))
    worst = {}
    for entry in arm:
        d, _ = tree.query(world(entry))
        if d.min() < 0.02:
            worst[entry[1]] = float(d.min())
    print(f"--- {label}")
    for name, d in sorted(worst.items(), key=lambda kv: kv[1]):
        print(f"  {name:26s} nearest body-shell vertex {d * 1000:6.1f} mm")
    if not worst:
        print("  every arm/hand vertex is > 20 mm from the body shell")
    print(flush=True)


demo.move_fingers(0.0, 1.0)
report("home (squat, fingers open)")
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
report("after RAISE")
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
report("at GRASP")
demo.close_fingers(1.5)
demo.move_to(poses["LIFT"])
demo.wait(2.0)
report("at LIFT + 2 s")
