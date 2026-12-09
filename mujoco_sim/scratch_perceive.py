"""Scratch: how far is the perceived table pose from the truth at the hook point?"""
import numpy as np
import mujoco
import config as C
import run_sim
import vision

args = run_sim.argparse.Namespace(headless=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                                   table_yaw_deg=0.0, output=str(C.HERE / "output_scratch"),
                                   render_every=5, speed=0.10)
demo = run_sim.Demo(args)
demo.camera = vision.FisheyeCamera(demo.model)
demo.detector = vision.TableDetector()
truth_world = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.true_table_pose(demo.model, demo.data)
image = demo.camera.capture(demo.data)
pose, _ = demo.detector.estimate(image)
seen = np.linalg.inv(vision.world_to_base(demo.model, demo.data)) @ vision.camera_pose_in_base(demo.model, demo.data) @ pose
err = np.linalg.inv(truth_world) @ seen  # perceived pose expressed in the true table frame
print("perceived-vs-true translation [mm]:", np.round(err[:3, 3] * 1000, 2))
print("perceived-vs-true rotation vector [deg]:", np.round(np.degrees(vision.np.arccos(np.clip((np.trace(err[:3, :3]) - 1) / 2, -1, 1))), 3))
for name, point in (("hook L", np.array([C.HOOK_X, C.HOOK_Y - 0.02, C.TABLE_TOP_Z])),
                    ("hook R", np.array([C.HOOK_X, -(C.HOOK_Y - 0.02), C.TABLE_TOP_Z])),
                    ("table centre", np.array([0.0, 0.0, C.TABLE_TOP_Z]))):
    p_true = truth_world[:3, :3] @ point + truth_world[:3, 3]
    p_seen = seen[:3, :3] @ point + seen[:3, 3]
    print(f"  {name:12s} error [mm]:", np.round((p_seen - p_true) * 1000, 2))
demo.camera.close()
