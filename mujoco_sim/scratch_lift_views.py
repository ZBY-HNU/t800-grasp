"""Scratch: several views of the LIFT state to look for visual clipping."""
import argparse
import cv2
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
renderer = mujoco.Renderer(demo.model, 720, 960)


def shot(name, lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    renderer.update_scene(demo.data, camera=cam)
    cv2.imwrite(str(C.HERE / f"liftview_{name}.png"), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
    print("saved", name, flush=True)


demo.move_fingers(0.0, 1.0)
demo.move_to({s: (demo.target[s][0] + C.RAISE_OFFSET, demo.target[s][1]) for s in "LR"})
demo.move_to({s: (poses["PREGRASP"][s][0] + C.APPROACH_OFFSET, poses["PREGRASP"][s][1]) for s in "LR"})
demo.move_to(poses["PREGRASP"])
demo.move_to(poses["GRASP"])
demo.close_fingers(1.5)
demo.move_to(poses["LIFT"])
demo.wait(2.0)
shot("a_front", [-0.25, 0.0, 0.95], 1.3, 180.0, -20.0)
shot("b_left", [-0.30, 0.30, 0.85], 0.55, 270.0, -10.0)
shot("c_top", [-0.30, 0.30, 0.85], 0.6, 200.0, -75.0)
shot("d_right", [-0.30, -0.30, 0.85], 0.55, 90.0, -10.0)
