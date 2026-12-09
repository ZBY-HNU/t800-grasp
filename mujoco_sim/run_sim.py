"""MuJoCo demo of the T800 Pro table-grasp pipeline.

WAIT -> PERCEIVE (lock the table pose from the head camera) -> HAND_OPEN ->
RAISE -> APPROACH -> PREGRASP -> GRASP -> HAND_CLOSE -> LIFT -> DONE.

Interactive (default): mujoco.viewer plus a window with the head camera.
Headless (--headless): saves a snapshot of every state under output/.

Every run mirrors stdout and stderr into output/run.log (--log to change, --log "" to disable).

Nothing welds the table to the robot: the index fingers hook under the slab
and the table is lifted by contact alone.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")  # the head camera is rendered offscreen

import cv2
import mujoco
import numpy as np

import config as C
import ik
import vision

DT_CONTROL = 0.02  # control period: 10 physics steps of 2 ms
CARTESIAN_SPEED = 0.10  # m/s, straight-line speed of the wrist
CARTESIAN_OMEGA = 0.6  # rad/s, orientation speed of the wrist
MIRROR_Y = np.diag([1.0, -1.0, 1.0, 1.0])  # left-hand pose -> right-hand pose in the table frame
HEAD_WINDOW = "head camera (fisheye)"

# --- tactile closed loop --------------------------------------------------------
FINGERS = ("THUMB", "INDEX", "MIDDLE")
HOOK_FINGER = "INDEX"  # the finger that carries the table
TACTILE_THRESHOLD = 1.0  # N of contact force on the hook finger of each hand
TACTILE_STABLE_TICKS = 8  # consecutive control ticks above the threshold
TACTILE_EXTRA_STEPS = 40  # squeeze attempts after the nominal closing ramp
REACH_TOLERANCE = 0.010  # m, wrist residual above which a target counts as out of reach
REACH_TOLERANCE_ROT = np.radians(3.0)


def window_on_screen(title: str) -> bool:
    """Restore the window if Windows minimized it; False while it does not exist yet."""
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    return True


def slerp(r0: np.ndarray, r1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, np.ascontiguousarray(r0).flatten())
    mujoco.mju_mat2Quat(q1, np.ascontiguousarray(r1).flatten())
    q1 = -q1 if q0 @ q1 < 0.0 else q1
    angle = np.arccos(np.clip(q0 @ q1, -1.0, 1.0))
    if angle < 1e-6:
        out = q0
    else:
        out = (np.sin((1.0 - s) * angle) * q0 + np.sin(s * angle) * q1) / np.sin(angle)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, out)
    return mat.reshape(3, 3)


def grasp_poses(table_pose: np.ndarray, mode: str) -> dict:
    """Wrist poses in the MuJoCo world frame: {state: {side: (position, rotation)}}."""
    params = C.MODE_PARAMS[mode]
    grasp = C.wrist_pose_in_table(0.0, mode)
    pregrasp = grasp.copy()
    pregrasp[:3, 3] += params["pregrasp_offset"]
    poses = {}
    for state, pose in (("GRASP", grasp), ("PREGRASP", pregrasp),
                        ("LIFT", C.wrist_pose_in_table(params["lift_rise"], mode))):
        by_side = {}
        for side in "LR":
            pose_side = pose if side == "L" else MIRROR_Y @ pose @ MIRROR_Y
            by_side[side] = (table_pose[:3, :3] @ pose_side[:3, 3] + table_pose[:3, 3],
                             table_pose[:3, :3] @ pose_side[:3, :3])
        poses[state] = by_side
    return poses


class Demo:
    def __init__(self, args):
        self.args = args
        self.mode = args.mode
        self.params = C.MODE_PARAMS[self.mode]
        self.model = mujoco.MjModel.from_xml_path(str(C.HERE / "t800_vision_grasp.xml"))
        self.data = mujoco.MjData(self.model)
        self.home = json.loads((C.HERE / "poses.json").read_text())["home"]
        q_home = self.model.qpos0.copy()
        for name, value in self.home.items():
            q_home[self.model.jnt_qposadr[self.model.joint(name).id]] = value
        yaw = np.radians(args.table_yaw_deg)
        q_home[:7] = [args.table_x, args.table_y, 0.0, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qpos[:] = q_home
        self.data.ctrl[:] = [q_home[self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]]]
                             for i in range(self.model.nu)]
        self.home_qpos = q_home.copy()

        self.ik = {side: ik.ArmIK(self.model, side, self.home) for side in "LR"}
        arm_ctrl = {}
        for side, names in (("L", C.ARM_L), ("R", C.ARM_R)):
            arm_ctrl[side] = np.array([self.model.actuator("act_" + n).id for n in names])
        self.arm_ctrl = arm_ctrl
        self.wrist = {s: self.model.body(C.WRIST_L if s == "L" else C.WRIST_R).id for s in "LR"}
        fingers = {}
        for side in "LR":
            entries = []
            for name, opened, gripped in zip(C.HAND_L if side == "L" else C.HAND_R,
                                             self.params["finger_open"], self.params["finger_close"]):
                rng = self.model.jnt_range[self.model.joint(name).id]
                sign = -1.0 if rng[1] <= 0.0 else 1.0
                entries.append((self.model.actuator("act_" + name).id, sign * opened, sign * gripped))
            fingers[side] = entries
        self.fingers = fingers
        mujoco.mj_forward(self.model, self.data)
        self.target = {s: self.wrist_pose(s) for s in "LR"}
        self.track_err = {s: (0.0, 0.0) for s in "LR"}
        self.state = "WAIT"
        self.ticks = 0
        self.monitoring = False
        self.force_log = {side: [] for side in "LR"}

    # --- simulation ---------------------------------------------------------
    def wrist_pose(self, side: str):
        body = self.wrist[side]
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def tick(self) -> None:
        for side in "LR":
            q, err_pos, err_rot = self.ik[side].solve(self.data.qpos, *self.target[side])
            self.data.ctrl[self.arm_ctrl[side]] = q
            self.track_err[side] = (err_pos, err_rot)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self.ticks += 1
        if self.monitoring:
            forces = self.finger_forces()
            for side in "LR":
                self.force_log[side].append(forces[side][HOOK_FINGER])
        self.on_tick()

    def set_state(self, state: str, **info) -> None:
        self.state = state
        print(f"[{self.data.time:6.2f} s] {state}", " ".join(f"{k}={v}" for k, v in info.items()), flush=True)

    def wait(self, seconds: float) -> None:
        for _ in range(int(round(seconds / DT_CONTROL))):
            self.tick()

    def move_to(self, targets: dict) -> None:
        starts = {s: self.wrist_pose(s) for s in targets}
        dist = max(np.linalg.norm(targets[s][0] - starts[s][0]) for s in targets)
        ang = max(np.linalg.norm(ik.rot_error(starts[s][1].T @ targets[s][1])) for s in targets)
        n = max(int(round((max(dist / CARTESIAN_SPEED, ang / CARTESIAN_OMEGA) + 1.0) / DT_CONTROL)), 2)
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)
            for side, (position, rotation) in targets.items():
                p0, r0 = starts[side]
                self.target[side] = (p0 + s * (position - p0), slerp(r0, rotation, s))
            self.tick()
        for side, (position, rotation) in targets.items():
            pose = self.wrist_pose(side)
            self.track_err[side] = (float(np.linalg.norm(pose[0] - position)),
                                    float(np.linalg.norm(ik.rot_error(rotation @ pose[1].T))))
        print("  wrist pose error [mm / deg]:",
              " ".join(f"{side} {err[0] * 1000:.1f} / {np.degrees(err[1]):.2f}" for side, err in self.track_err.items()),
              flush=True)

    def move_fingers(self, closed: float, seconds: float) -> None:
        """Ramp the fingers to the open (0) or closed (1) pose over `seconds`."""
        start = {ctrl: self.data.ctrl[ctrl] for entries in self.fingers.values()
                 for ctrl, _, _ in entries}
        steps = max(int(round(seconds / DT_CONTROL)), 1)
        for i in range(1, steps + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / steps)
            for entries in self.fingers.values():
                for ctrl, opened, gripped in entries:
                    target = opened + closed * (gripped - opened)
                    self.data.ctrl[ctrl] = start[ctrl] + s * (target - start[ctrl])
            self.tick()

    def reach_error(self, targets: dict) -> tuple[float, float]:
        """Largest wrist residual (m, rad) the arm would leave if it tried to reach `targets` now.

        The solver can diverge from an awkward starting configuration, so the best of a few
        restarts is taken; a pose that only one restart reaches is not really reachable.
        """
        worst_pos, worst_rot = 0.0, 0.0
        for side, (position, rotation) in targets.items():
            best = (np.inf, np.inf)
            for start in (self.data.qpos, self.home_qpos):
                _, err_pos, err_rot = self.ik[side].solve(start, position, rotation, max_iter=200)
                if err_pos + err_rot < best[0] + best[1]:
                    best = (err_pos, err_rot)
            worst_pos, worst_rot = max(worst_pos, best[0]), max(worst_rot, best[1])
        return worst_pos, worst_rot

    def reachable(self, targets: dict) -> bool:
        """Refuse to lift on a pose the arm cannot actually reach: the wrist would stall and
        the table would be dragged over instead of carried."""
        err_pos, err_rot = self.reach_error(targets)
        if err_pos > REACH_TOLERANCE or err_rot > REACH_TOLERANCE_ROT:
            print(f"  unreachable target: {err_pos * 1000:.1f} mm / {np.degrees(err_rot):.2f} deg", flush=True)
            return False
        return True

    def finger_forces(self) -> dict:
        """Contact force between the table and each finger, in newtons: {side: {finger: N}}.

        This is the tactile feedback a real dexterous hand would report; the
        hooking finger has to carry the table, so the lift is gated on it.
        """
        table = self.model.body("table").id
        forces = {side: {finger: 0.0 for finger in FINGERS} for side in "LR"}
        buffer = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            if table not in bodies:
                continue
            other = contact.geom2 if bodies[0] == table else contact.geom1
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[other]) or ""
            parts = name.split("_")  # LINK_<FINGER>_<PART>_<SIDE>
            if len(parts) == 4 and parts[0] == "LINK" and parts[1] in FINGERS and parts[3] in "LR":
                mujoco.mj_contactForce(self.model, self.data, i, buffer)
                forces[parts[3]][parts[1]] += float(np.linalg.norm(buffer[:3]))
        return forces

    @staticmethod
    def format_forces(forces: dict) -> str:
        return " | ".join(f"{side} " + " ".join(f"{finger.lower()} {forces[side][finger]:.2f}"
                                                for finger in FINGERS) for side in "LR")

    def close_fingers(self, seconds: float) -> dict:
        """Close the fingers until both hands report a stable contact force.

        The perceived table pose is a few mm off, so the nominal closed pose can
        leave the fingers short of the slab; squeezing a little further is what a
        real hand does when its tactile sensors stay silent. Returns the tactile
        reading of both hands.
        """
        self.move_fingers(1.0, seconds)
        stable = {side: 0 for side in "LR"}
        forces = self.finger_forces()
        for _ in range(TACTILE_EXTRA_STEPS):
            stable = {side: stable[side] + 1 if forces[side][HOOK_FINGER] >= TACTILE_THRESHOLD else 0
                      for side in "LR"}
            if all(ticks >= TACTILE_STABLE_TICKS for ticks in stable.values()):
                break
            for entries in self.fingers.values():
                for ctrl, opened, gripped in entries:
                    lo, hi = self.model.actuator_ctrlrange[ctrl]
                    self.data.ctrl[ctrl] = np.clip(self.data.ctrl[ctrl] + 0.01 * np.sign(gripped - opened),
                                                   lo, hi)
            for _ in range(3):
                self.tick()
            forces = self.finger_forces()
        return forces

    def tactile_ok(self, forces: dict) -> bool:
        """Both hands hold the table with a stable force on the hooking finger."""
        return all(forces[side][HOOK_FINGER] >= TACTILE_THRESHOLD for side in "LR")

    def tip_contacts(self) -> int:
        """Contacts between the index/middle fingertips and the table."""
        table = self.model.body("table").id
        tips = {self.model.body(f"LINK_{name}_{side}").id
                for side in "LR" for name in ("INDEX_TIP", "MIDDLE_TIP")}
        count = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            if table in bodies and tips.intersection(bodies):
                count += 1
        return count

    def table_height(self, x_table: float = 0.0) -> float:
        """World height of a point on the tabletop centre line (x in the table frame)."""
        body = self.model.body("table").id
        point = np.array([x_table, 0.0, C.TABLE_TOP_Z])
        return float((self.data.xmat[body].reshape(3, 3) @ point + self.data.xpos[body])[2])

    # --- perception and grasp -------------------------------------------------
    def perceive(self) -> np.ndarray:
        fisheye = self.camera.capture(self.data)
        pose, _ = self.detector.estimate(fisheye)
        if pose is None:
            raise RuntimeError("no AprilTag detected in the head camera image")
        table_pose = vision.camera_pose_in_base(self.model, self.data) @ pose
        truth = vision.true_table_pose(self.model, self.data)
        err = np.linalg.inv(truth) @ table_pose
        self.set_state("PERCEIVE", tags=len(self.detector.object_points),
                       pos_err_mm=f"{np.linalg.norm(err[:3, 3]) * 1000:.1f}",
                       yaw_err_deg=f"{np.degrees(np.arctan2(err[1, 0], err[0, 0])):.2f}")
        rvec = cv2.Rodrigues(pose[:3, :3])[0]
        corners = np.ascontiguousarray(np.vstack([c for c in self.detector.object_points.values()]),
                                      np.float32).reshape(1, -1, 3)
        pixels = cv2.fisheye.projectPoints(corners, rvec, pose[:3, 3], self.detector.K, self.detector.D)[0]
        for p in pixels.reshape(-1, 2):
            cv2.circle(fisheye, tuple(int(v) for v in p), 3, (0, 0, 255), -1)
        self.last_detection = fisheye
        return np.linalg.inv(vision.world_to_base(self.model, self.data)) @ table_pose

    def hand_contacts(self) -> int:
        """Contacts between the finger capsules and the table."""
        table = self.model.body("table").id
        count = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            if table in bodies and any(self.model.geom_contype[g] == 4
                                       for g in (contact.geom1, contact.geom2)):
                count += 1
        return count

    # --- output ---------------------------------------------------------------
    def on_tick(self) -> None:
        if self.args.headless or self.ticks % self.args.render_every:
            return
        image = self.camera.capture(self.data)
        cv2.putText(image, self.state, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(HEAD_WINDOW, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
        window_on_screen(HEAD_WINDOW)  # keep the head view visible: Windows tends to minimize it
        self.viewer.sync()
        lag = self.data.time - self.ticks * DT_CONTROL - (time.perf_counter() - self.wall_start)
        if lag > 0:
            time.sleep(lag)

    def snapshot(self, name: str) -> None:
        """Headless only: overview, hand close-up and head-camera image of one state."""
        if not self.args.headless:
            return
        path = Path(self.args.output)
        path.mkdir(parents=True, exist_ok=True)
        for cam in ("overview", "hands"):
            self.overview_renderer.update_scene(self.data, camera=cam, scene_option=self.view_option)
            cv2.imwrite(str(path / f"{name}_{cam}.png"),
                        cv2.cvtColor(self.overview_renderer.render(), cv2.COLOR_RGB2BGR))
        head = self.camera.capture(self.data)
        if name == "1_perceive":
            head = self.last_detection
        cv2.imwrite(str(path / f"{name}_head_camera.png"), cv2.cvtColor(head, cv2.COLOR_RGB2BGR))
        print("  saved", path / f"{name}_overview.png")

    # --- sequence -------------------------------------------------------------
    def run(self) -> None:
        self.camera = vision.FisheyeCamera(self.model)
        self.detector = vision.TableDetector()
        self.overview_renderer = mujoco.Renderer(self.model, 720, 960)
        # The head shell sits in geom group 3 and MuJoCo hides groups 3-5 by default,
        # so both the viewer and the snapshots would show a headless robot. Only the
        # head camera renderer (vision.py) keeps the shell hidden, it is inside it.
        self.view_option = mujoco.MjvOption()
        self.view_option.geomgroup[3] = 1
        self.last_detection = None
        self.wall_start = time.perf_counter()
        if self.args.headless:
            self.viewer = None
        else:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data)
            self.viewer.opt.geomgroup[3] = 1
            self.viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
            self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 3.4, 135.0, -18.0
            cv2.namedWindow(HEAD_WINDOW, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(HEAD_WINDOW, cv2.WND_PROP_TOPMOST, 1)
            cv2.moveWindow(HEAD_WINDOW, 40, 40)
            print(f"second window: '{HEAD_WINDOW}' (top-left, always on top)", flush=True)

        self.wait(1.0)
        self.snapshot("0_wait")
        poses = grasp_poses(self.perceive(), self.mode)
        self.snapshot("1_perceive")
        self.set_state("HAND_OPEN")
        self.move_fingers(0.0, 1.0)
        self.set_state("RAISE")
        self.move_to({s: (self.target[s][0] + self.params["raise_offset"], self.target[s][1]) for s in "LR"})
        self.set_state("APPROACH")
        self.move_to({s: (poses["PREGRASP"][s][0] + self.params["approach_offset"],
                          poses["PREGRASP"][s][1]) for s in "LR"})
        self.set_state("PREGRASP")
        self.move_to(poses["PREGRASP"])
        self.snapshot("2_pregrasp")
        self.set_state("GRASP")
        self.move_to(poses["GRASP"])
        self.snapshot("3_grasp")
        self.set_state("HAND_CLOSE")
        forces = self.close_fingers(1.5)
        contacts = self.hand_contacts()
        print("  tactile [N]:", self.format_forces(forces), flush=True)
        if not self.tactile_ok(forces):
            self.set_state("GRASP_FAILED", contacts=contacts,
                           reason=f"{HOOK_FINGER.lower()} force under {TACTILE_THRESHOLD:.1f} N on a hand")
            self.snapshot("3_grasp_failed")
            self.hold()
            return
        if not self.reachable(poses["LIFT"]):
            self.set_state("GRASP_FAILED", contacts=contacts,
                           reason=f"lift pose out of reach (>{REACH_TOLERANCE * 1000:.0f} mm / "
                                  f"{np.degrees(REACH_TOLERANCE_ROT):.0f} deg)")
            self.snapshot("3_grasp_failed")
            self.hold()
            return
        z0 = self.table_height(-C.TABLE_HALF[0])
        self.set_state("LIFT", grasped_end_z=f"{z0:.4f}", contacts=contacts)
        self.monitoring = True
        self.move_to(poses["LIFT"])
        self.snapshot("4_lift")
        self.wait(2.0)
        self.monitoring = False
        z1 = self.table_height(-C.TABLE_HALF[0])
        print("  hook force during lift [N]:",
              " ".join(f"{side} min {np.min(v):.2f} mean {np.mean(v):.2f}"
                       for side, v in self.force_log.items()), flush=True)
        slipped = [side for side, values in self.force_log.items() if np.min(values) < TACTILE_THRESHOLD]
        self.set_state("DONE", grasped_end_z=f"{z0:.4f}->{z1:.4f}",
                       end_rise_m=f"{z1 - z0:.3f}",
                       slip=slipped or "none",
                       wrist_err=" ".join(f"{s}:{self.track_err[s][0] * 1000:.1f}mm/"
                                          f"{np.degrees(self.track_err[s][1]):.2f}deg" for s in "LR"))
        self.snapshot("5_done")
        self.hold()

    def hold(self) -> None:
        """Keep both windows alive after the last state so the result can be inspected.

        A failed run ends here too: without this the process returns and the viewer
        closes the moment the failure is printed.
        """
        while self.viewer is not None and self.viewer.is_running():
            self.tick()
        self.camera.close()


def main() -> None:
    global CARTESIAN_SPEED, CARTESIAN_OMEGA
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="no windows; save a snapshot per state")
    parser.add_argument("--mode", choices=C.MODES, default=C.DEFAULT_MODE,
                        help="grasp mode: crossbeam hooks the beam under the table, edge the long side")
    parser.add_argument("--table-x", type=float, default=C.TABLE_XYZ[0])
    parser.add_argument("--table-y", type=float, default=C.TABLE_XYZ[1])
    parser.add_argument("--table-yaw-deg", type=float, default=C.TABLE_YAW)
    parser.add_argument("--output", default=str(C.HERE / "output"))
    parser.add_argument("--log", default=None,
                        help="run log path (default <output>/run.log); pass an empty string to disable")
    parser.add_argument("--speed", type=float, default=CARTESIAN_SPEED,
                        help="wrist speed in m/s (default 0.10); lower is slower")
    parser.add_argument("--render-every", type=int, default=5,
                        help="refresh the windows every N control ticks (1 tick = 20 ms of sim time)")
    args = parser.parse_args()
    if args.speed <= 0.0:
        parser.error("--speed must be positive")
    CARTESIAN_SPEED = args.speed
    CARTESIAN_OMEGA = 6.0 * args.speed
    with open_log(args.log or str(Path(args.output) / "run.log")):
        demo = Demo(args)
        try:
            demo.run()
        except KeyboardInterrupt:
            pass


class _Tee:
    """Duplicate a stream so the run log keeps what the terminal shows."""

    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle

    def write(self, data):
        self.stream.write(data)
        self.handle.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.handle.flush()


@contextlib.contextmanager
def open_log(path: str):
    """Mirror stdout and stderr into `path` for the duration of the run."""
    if not path:
        yield
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", errors="replace") as handle:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(stdout, handle), _Tee(stderr, handle)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = stdout, stderr


if __name__ == "__main__":
    main()
