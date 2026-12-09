"""Shared parameters for the MuJoCo vision-grasp demo.

Robot, camera and tag numbers all come from the delivery package so the MuJoCo
scene matches the Isaac Sim one; only the grasp offsets are MuJoCo-specific.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent

BASE_XYZ = np.array([-0.55, 0.0, 0.90])  # LINK_BASE, same x/y as Isaac, z = squat
HEAD_PITCH = 0.3686

TABLE_XYZ = (0.45, 0.0, 0.0)
TABLE_YAW = 0.0
# The table itself is built from table_3/table_3.usda; these two numbers describe
# the same table for the pipeline (tag texture, grasp pose, lift height).
TABLE_HALF = (0.75, 0.30, 0.01)  # tabletop: 1.5 m x 0.6 m x 2 cm
TABLE_TOP_Z = 0.80

# --- camera (Odin2 left RGB, factory fisheye fit, 640x544) -------------------
_stereo = json.loads((PKG / "stereo_vision/stereo_config.json").read_text())
_cam = _stereo["camera"]
CAM_W, CAM_H = _cam["resolution"]
CAM_FX = _cam["left"]["fx"]
CAM_CX = _cam["left"]["cx"]
CAM_CY = _cam["left"]["cy"]
CAM_D = np.array([_cam["left"][k] for k in ("k1", "k2", "k3", "k4")])
T_HEAD_CAM = np.array(_stereo["rig"]["T_head_cam_left"])  # LINK_HEAD_YAW -> optical

# MuJoCo only renders pinhole images. We render a wide pinhole and remap it to
# the fisheye model, so the detector sees what the real camera would give.
SRC_SCALE = 2  # source render = 1280x1088 for a 640x544 fisheye image
SRC_FOCAL = 140.0  # pinhole focal (px at 640 width) that covers the fisheye corners
SRC_FOVY_DEG = float(np.degrees(2 * np.arctan((CAM_H / 2) / SRC_FOCAL)))

# --- AprilTags ---------------------------------------------------------------
_layout = json.loads((PKG / "vision_grasp/apriltag_layout.json").read_text())
TAG_DICT = _layout["dictionary"]
TAG_SIZE = _layout["tag_size_m"]
TAG_Z = _layout["tag_plane_z_m"]
TAGS = {int(t["id"]): np.array(t["center_xy_m"]) for t in _layout["tags"]}

# --- joints --------------------------------------------------------------------
ARM_L = ["J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
         "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L", "J18_WRIST_PITCH_L", "J19_WRIST_ROLL_L"]
ARM_R = ["J27_SHOULDER_PITCH_R", "J28_SHOULDER_ROLL_R", "J29_SHOULDER_YAW_R",
         "J30_ELBOW_PITCH_R", "J31_ELBOW_YAW_R", "J32_WRIST_PITCH_R", "J33_WRIST_ROLL_R"]
HAND_L = ["J20_THUMB_BASE_L", "J21_THUMB_MID_L", "J22_THUMB_TIP_L", "J23_INDEX_BASE_L",
          "J24_INDEX_TIP_L", "J25_MIDDLE_BASE_L", "J26_MIDDLE_TIP_L"]
HAND_R = ["J34_THUMB_BASE_R", "J35_THUMB_MID_R", "J36_THUMB_TIP_R", "J37_INDEX_BASE_R",
          "J38_INDEX_TIP_R", "J39_MIDDLE_BASE_R", "J40_MIDDLE_TIP_R"]
WRIST_L = "LINK_WRIST_ROLL_L"
WRIST_R = "LINK_WRIST_ROLL_R"

# --- grasp (wrist frame = LINK_WRIST_ROLL, expressed in the table frame) -----
# Left-hand numbers; the right hand is the mirror image (y -> -y).
# The slab is 2 cm thick and a crossbeam sits 4.5 cm behind the end of the table,
# so no finger fits under the end. The long sides have 5 cm of free underside:
# each hand comes down beside the long side, close to the end, and hooks the index
# finger under the slab. The table then hangs on the fingertips; there is no weld
# and the weight is not carried by friction.
#
# Hand geometry taken from the URDF, in the wrist frame: the index base joint, the
# index tip joint relative to it (the proximal phalanx leans 12 deg towards the thumb
# side), and the radius of the finger capsules.
INDEX_BASE = np.array([0.0378, -0.0033, -0.0914])
INDEX_PROXIMAL = np.array([0.0086, 0.0002, -0.0391])
FINGER_R = 0.011

# The wrist pitch joint only has +-25 deg, and the forearm comes from behind and
# above, so the fingers cannot point straight down: they lean forward by 32 deg.
# The palm still faces the side face, so the fingers still curl straight inwards.
HAND_TILT = np.radians(32.0)
INDEX_BASE_CURL = 0.52  # base joint angle of the hooking finger
INDEX_TIP_CURL = 1.05  # tip joint angle: base + tip = 90 deg, the distal lies flat
# Table-frame position of the index tip joint once the finger is closed. The slab
# spans TABLE_TOP_Z - 2 * TABLE_HALF[2] .. TABLE_TOP_Z, so this puts the tip joint
# 8 mm (capsule radius + clearance) below the underside: the distal then swings in
# under the slab, and close_fingers() curls it up against the underside.
HOOK_CLEARANCE = 0.008
HOOK_TIP = np.array([-0.735, 0.312, TABLE_TOP_Z - 2 * TABLE_HALF[2] - FINGER_R - HOOK_CLEARANCE])
# The wrist rises straight up. The hooked fingertip points along the long side of the
# table, which is also the axis the table turns about while its far legs stay on the
# floor, so the finger stays flat under the slab and the wrist does not have to follow
# the tilt: J18 has only +-25 deg and is already close to it at the grasp.
LIFT_RISE = 0.06

# [thumb base, thumb mid, thumb tip, index base, index tip, middle base, middle tip]
# Magnitudes only: run_sim.py gives each joint the sign of its own range.
# The slab is clamped between the index finger (hooked under it) and the thumb (pressed
# on the top face). At the grasp the thumb base sits 1.9 cm above the tabletop and 3.1 cm
# outside the long side, so the thumb swings over the edge and its pad lands 1.7 cm inside
# the end edge; the closed pose asks for 3 mm more than the top face allows, which is what
# produces the clamping force.
# The middle finger stays open: its base joint is 2.5 cm lower than the index one at every
# wrist orientation the arm can reach (J18 stops at +-25 deg), so its tip cannot get up to
# the underside of a 2 cm slab and it would only hang beside the table.
THUMB_BASE_SWING = 1.1
THUMB_MID_CURL = 0.7
FINGER_OPEN = np.zeros(7)
FINGER_CLOSE = np.array([THUMB_BASE_SWING, THUMB_MID_CURL, 0.0,
                         INDEX_BASE_CURL, INDEX_TIP_CURL, 0.0, 0.0])

PREGRASP_OFFSET = np.array([0.0, 0.0, 0.06])  # straight above the grasp: the fingers pass the side face
# Going straight from the home pose to the pre-grasp drags the fingertips through
# the table edge, so the hand rises in place first and only then turns towards
# the table.
RAISE_OFFSET = np.array([0.0, 0.0, 0.15])
APPROACH_OFFSET = np.array([0.0, 0.0, 0.10])  # above the pre-grasp, already in the grasp orientation

# --- crossbeam grasp ------------------------------------------------------------
# The near crossbeam is a 2 cm x 4 cm bar flush under the slab, 3.5 cm in from the end
# edge, with the table legs standing right at its two ends. The only way in is from the
# robot's side of the table end: the palm faces the end face, the fingers point down and
# the distal phalanx swings in +x under the beam. The hand stays entirely behind the
# table end, only the fingertip goes under the beam.
CROSSBEAM_TILT = np.radians(30.0)
CROSSBEAM_FINGER_CLOSE = np.array([0.0, 0.0, 0.0, INDEX_BASE_CURL, INDEX_TIP_CURL, 0.0, 0.0])
# Position of the index tip joint (table frame) with the finger closed: the fingertip
# ends up under the middle of the beam with 8 mm of clearance under its underside.
CROSSBEAM_HOOK = np.array([-0.73638, 0.19475, 0.70228])
CROSSBEAM_PREGRASP_OFFSET = np.array([-0.03, 0.0, 0.0])  # pulled back, so the finger enters from outside
CROSSBEAM_APPROACH_OFFSET = np.array([-0.03, 0.0, 0.08])
CROSSBEAM_LIFT_RISE = 0.03


def _tilt_rotation(tilt: float) -> np.ndarray:
    """Wrist orientation in the table frame for a hand pitched forward by `tilt`."""
    return np.array([[np.cos(tilt), 0.0, -np.sin(tilt)],
                     [0.0, 1.0, 0.0],
                     [np.sin(tilt), 0.0, np.cos(tilt)]])


def _palm_rotation(tilt: float) -> np.ndarray:
    """Wrist orientation for a hand whose fingers point down (leaning `tilt` towards +x)
    and whose palm faces the table end, so the fingers curl in +x."""
    return np.array([[0.0, -np.cos(tilt), -np.sin(tilt)],
                     [1.0, 0.0, 0.0],
                     [0.0, -np.sin(tilt), np.cos(tilt)]])


# --- grasp modes --------------------------------------------------------------
# Every mode is one entry here; run_sim.py reads all of its grasp parameters from
# it, so adding a mode never touches the state machine.
MODE_PARAMS = {
    "edge": dict(
        hook=HOOK_TIP,  # table-frame position of the hooked fingertip joint
        rot=_tilt_rotation(HAND_TILT),
        index_base_curl=INDEX_BASE_CURL,
        index_tip_curl=INDEX_TIP_CURL,
        finger_open=FINGER_OPEN,
        finger_close=FINGER_CLOSE,
        pregrasp_offset=PREGRASP_OFFSET,
        approach_offset=APPROACH_OFFSET,
        raise_offset=RAISE_OFFSET,
        lift_rise=LIFT_RISE,
    ),
    "crossbeam": dict(
        hook=CROSSBEAM_HOOK,
        rot=_palm_rotation(CROSSBEAM_TILT),
        index_base_curl=INDEX_BASE_CURL,
        index_tip_curl=INDEX_TIP_CURL,
        finger_open=FINGER_OPEN,
        finger_close=CROSSBEAM_FINGER_CLOSE,
        pregrasp_offset=CROSSBEAM_PREGRASP_OFFSET,
        approach_offset=CROSSBEAM_APPROACH_OFFSET,
        raise_offset=RAISE_OFFSET,
        lift_rise=CROSSBEAM_LIFT_RISE,
    ),
}
MODES = tuple(MODE_PARAMS)
DEFAULT_MODE = "edge"


def wrist_pose_in_table(rise: float = 0.0, mode: str = DEFAULT_MODE) -> np.ndarray:
    """Left wrist pose (4x4) in the table frame, with the hook point `rise` metres up."""
    params = MODE_PARAMS[mode]
    rot = params["rot"]
    angle = -params["index_base_curl"]  # the left hand closes with negative angles
    cos, sin = np.cos(angle), np.sin(angle)
    proximal = np.array([INDEX_PROXIMAL[0],
                         INDEX_PROXIMAL[1] * cos - INDEX_PROXIMAL[2] * sin,
                         INDEX_PROXIMAL[1] * sin + INDEX_PROXIMAL[2] * cos])
    wrist = params["hook"] - rot @ (INDEX_BASE + proximal)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, wrist + np.array([0.0, 0.0, rise])
    return pose
