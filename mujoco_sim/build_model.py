#!/usr/bin/env python3
"""Build the MuJoCo model of the T800 Pro vision-grasp scene.

The delivery package only ships Isaac Sim USD assets plus a URDF whose mesh
files are missing, so this script derives a MuJoCo model from the package:

  * joint tree, origins, axes, limits and link inertials come from the URDF;
  * links are drawn with the shell meshes that ``export_meshes.py`` writes from
    the USD into ``assets/meshes``; links without a shell fall back to capsule
    "bones" plus a few URDF collision primitives;
  * table_3 comes from ``table_3/table_3.usda`` (geometry, materials, mass), with
    a tabletop texture that carries the four AprilTag 16h5 stickers at the
    positions of ``vision_grasp/apriltag_layout.json``;
  * the floor texture and the ceiling spot lights come from ``bucket_task_usd``;
  * the Odin2 left camera is placed with the validated head extrinsic.

Needs ``usd-core``.

Outputs (next to this script):
  t800_vision_grasp.xml, t800pro_ik.urdf, poses.json, assets/table_top.png,
  assets/floor_tile.png

Run:
    python build_model.py [--table-x 0.45] [--table-yaw-deg 0]
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

import config as C

URDF = C.PKG / "t800pro_43dof/urdf/serial_t800pro.urdf"
GRASP_SEED = C.PKG / "table_3/grasp_pose_080.json"
TABLE_USD = C.PKG / "table_3/table_3.usda"
LIGHTS_USD = C.PKG / "bucket_task_usd/lighting/ceiling_spots.usda"
FLOOR_TEX = C.PKG / "bucket_task_usd/textures/floor_tile_70cm.png"
XML_OUT = C.HERE / "t800_vision_grasp.xml"
URDF_OUT = C.HERE / "t800pro_ik.urdf"
POSES_OUT = C.HERE / "poses.json"
TEXTURE_OUT = C.HERE / "assets" / "table_top.png"
FLOOR_TEX_OUT = C.HERE / "assets" / "floor_tile.png"
FLOOR_HALF = 8.0  # half extent of the floor plane, metres
FLOOR_TILE = 0.7  # metres covered by one repeat of the floor texture
LIGHT_GAIN = 0.6  # diffuse of one ceiling spot; MuJoCo lights do not attenuate
MAX_LIGHTS = 7  # MuJoCo renders eight lights, one of them the headlight

# Tabletop texture orientation inside MuJoCo's box mapping (fixed by the
# top-down check in README): texture right = +x, texture up = +y, marker image
# rotated by this many 90 deg steps.
TEX_ROT90 = 0

RADIUS = {
    "LINK_BASE": 0.10, "LINK_WAIST_YAW": 0.12,
    "LINK_HIP_PITCH_L": 0.055, "LINK_HIP_PITCH_R": 0.055,
    "LINK_HIP_ROLL_L": 0.05, "LINK_HIP_ROLL_R": 0.05,
    "LINK_HIP_YAW_L": 0.07, "LINK_HIP_YAW_R": 0.07,
    "LINK_KNEE_PITCH_L": 0.065, "LINK_KNEE_PITCH_R": 0.065,
    "LINK_ANKLE_PITCH_L": 0.04, "LINK_ANKLE_PITCH_R": 0.04,
    "LINK_ANKLE_ROLL_L": 0.04, "LINK_ANKLE_ROLL_R": 0.04,
    "LINK_FOOT_L": 0.03, "LINK_FOOT_R": 0.03,
    "LINK_SHOULDER_PITCH_L": 0.055, "LINK_SHOULDER_PITCH_R": 0.055,
    "LINK_SHOULDER_ROLL_L": 0.06, "LINK_SHOULDER_ROLL_R": 0.06,
    "LINK_SHOULDER_YAW_L": 0.045, "LINK_SHOULDER_YAW_R": 0.045,
    "LINK_ELBOW_PITCH_L": 0.05, "LINK_ELBOW_PITCH_R": 0.05,
    "LINK_ELBOW_YAW_L": 0.04, "LINK_ELBOW_YAW_R": 0.04,
    "LINK_WRIST_PITCH_L": 0.032, "LINK_WRIST_PITCH_R": 0.032,
    "LINK_WRIST_ROLL_L": 0.028, "LINK_WRIST_ROLL_R": 0.028,
    "LINK_HEAD_PITCH": 0.06, "LINK_HEAD_YAW": 0.07,
}
for _side in ("L", "R"):
    for _name, _r in (("THUMB_BASE", 0.010), ("THUMB_MID", 0.009), ("THUMB_TIP", 0.008),
                      ("INDEX_BASE", 0.009), ("INDEX_TIP", 0.008),
                      ("MIDDLE_BASE", 0.009), ("MIDDLE_TIP", 0.008)):
        RADIUS[f"LINK_{_name}_{_side}"] = _r
FINGER_LINKS = {name for name in RADIUS if any(k in name for k in ("THUMB", "INDEX", "MIDDLE"))}
# Contact geometry of the hand (hidden group 4): capsules about as thick as the real
# fingers, and the distal pad beyond the tip joint.
FINGER_R = 0.011
# The index distal pad carries the table, and its shell mesh is about 5 mm fatter than
# the capsule, so the fingertip was drawn inside the slab while the capsule held it off.
TIP_RADIUS = {"LINK_INDEX_TIP_L": 0.016, "LINK_INDEX_TIP_R": 0.016}
TIP_CAPSULE = {f"LINK_{name}_{side}": vec for side in ("L", "R")
               for name, vec in (("THUMB_TIP", (0.040, 0.0, 0.0)), ("INDEX_TIP", (0.0, 0.0, -0.042)),
                                 ("MIDDLE_TIP", (0.0, 0.0, -0.042)))}
# Shell meshes written by export_meshes.py: link -> [{"file", "color", "tris"}, ...]
SHELLS = json.loads((C.HERE / "assets" / "meshes" / "meshes.json").read_text()) \
    if (C.HERE / "assets" / "meshes" / "meshes.json").exists() else {}

ARM_GAINS = {  # kp, kv per arm joint; wrist pitch/roll have 5 Nm effort in the URDF
    "J18_WRIST_PITCH_L": (120, 4), "J19_WRIST_ROLL_L": (120, 4),
    "J32_WRIST_PITCH_R": (120, 4), "J33_WRIST_ROLL_R": (120, 4),
}
FINGER_KP, FINGER_KV = 3.0, 0.06


def f(x: float) -> str:
    return f"{float(x):.6g}"


def vec(v) -> str:
    return " ".join(f(x) for x in v)


def rpy_to_quat(rpy) -> list[float]:
    r, p, y = (float(v) for v in rpy)
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return [cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


def mat_to_quat(m: np.ndarray) -> list[float]:
    m = m / np.linalg.norm(m, axis=0).max()
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    if i == 1:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]


def parse_urdf():
    root = ET.parse(URDF).getroot()
    links, joints, children = {}, {}, {}
    for link in root.findall("link"):
        name = link.get("name")
        inert = link.find("inertial")
        col = []
        for c in link.findall("collision"):
            o = c.find("origin")
            xyz = [0, 0, 0] if o is None else [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [0, 0, 0] if o is None else [float(v) for v in o.get("rpy", "0 0 0").split()]
            g = c.find("geometry")
            if g.find("box") is not None:
                col.append(("box", xyz, rpy, [float(v) / 2 for v in g.find("box").get("size").split()]))
            elif g.find("sphere") is not None:
                col.append(("sphere", xyz, rpy, [float(g.find("sphere").get("radius"))]))
            elif g.find("cylinder") is not None:
                col.append(("cylinder", xyz, rpy, [float(g.find("cylinder").get("radius")),
                                                   float(g.find("cylinder").get("length")) / 2]))
        if inert is not None:
            o = inert.find("origin")
            mass = float(inert.find("mass").get("value"))
            com = [0, 0, 0] if o is None else [float(v) for v in o.get("xyz", "0 0 0").split()]
            d = {k: float(inert.find("inertia").get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
            inertia = np.array([[d["ixx"], d["ixy"], d["ixz"]],
                                [d["ixy"], d["iyy"], d["iyz"]],
                                [d["ixz"], d["iyz"], d["izz"]]])
        else:
            mass, com, inertia = 0.0, [0, 0, 0], None
        links[name] = {"collisions": col, "mass": mass, "com": com, "inertia": inertia}
    for joint in root.findall("joint"):
        name = joint.get("name")
        o = joint.find("origin")
        xyz = [0, 0, 0] if o is None else [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [0, 0, 0] if o is None else [float(v) for v in o.get("rpy", "0 0 0").split()]
        axis_el = joint.find("axis")
        axis = [1.0, 0.0, 0.0] if axis_el is None else [float(v) for v in axis_el.get("xyz").split()]
        limit = joint.find("limit")
        joints[name] = {
            "type": joint.get("type"), "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"), "xyz": xyz, "rpy": rpy, "axis": axis,
            "lo": float(limit.get("lower")) if limit is not None and limit.get("lower") else None,
            "hi": float(limit.get("upper")) if limit is not None and limit.get("upper") else None,
            "effort": float(limit.get("effort")) if limit is not None else None,
            "vel": float(limit.get("velocity")) if limit is not None else None,
        }
        children.setdefault(joints[name]["parent"], []).append(name)
    return links, joints, children


def make_table_texture(path: Path) -> None:
    ppm = 2400  # texture pixels per metre
    w, h = int(2 * C.TABLE_HALF[0] * ppm), int(2 * C.TABLE_HALF[1] * ppm)
    image = np.full((h, w, 3), 232, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.TAG_DICT))
    code_px = int(round(C.TAG_SIZE * ppm))
    quiet = code_px // 6  # 16h5 markers are 6 modules wide incl. the black border
    for tag_id, centre in C.TAGS.items():
        patch = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(dictionary, tag_id, code_px),
                                   quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
        patch = np.ascontiguousarray(np.rot90(patch, TEX_ROT90))
        cx, cy = int(round((centre[0] + C.TABLE_HALF[0]) * ppm)), int(round((C.TABLE_HALF[1] - centre[1]) * ppm))
        half = patch.shape[0] // 2
        image[cy - half:cy - half + patch.shape[0], cx - half:cx - half + patch.shape[1]] = patch[:, :, None]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"cannot write {path}")


def camera_xml() -> str:
    # MuJoCo cameras look down their -z with +y up; the optical frame has +z
    # forward and +y down, i.e. it differs by a 180 deg roll about x.
    t_cam_mj = C.T_HEAD_CAM @ np.diag([1.0, -1.0, -1.0, 1.0])
    quat = mat_to_quat(t_cam_mj[:3, :3])
    return (f'    <camera name="head_cam" pos="{vec(t_cam_mj[:3, 3])}" quat="{vec(quat)}" '
            f'fovy="{f(C.SRC_FOVY_DEG)}" resolution="{C.CAM_W * C.SRC_SCALE} {C.CAM_H * C.SRC_SCALE}"/>\n')


def inertial_xml(link: dict, ind: str) -> list[str]:
    if link["mass"] <= 0:
        return []
    w, x, y, z = mat_to_quat(link["inertia"])
    diag = np.linalg.eigvalsh(link["inertia"])
    return [f'{ind}<inertial pos="{vec(link["com"])}" quat="{vec([w, x, y, z])}" '
            f'mass="{f(link["mass"])}" diaginertia="{vec(diag)}"/>\n']


def geom_xml(kind, xyz, rpy, size, attrs: str) -> str:
    pos = f'pos="{vec(xyz)}"'
    rot = f'quat="{vec(rpy_to_quat(rpy))}"' if any(rpy) else ""
    if kind == "box":
        return f'{attrs} type="box" {pos} {rot} size="{vec(size)}"/>'
    if kind == "cylinder":
        return f'{attrs} type="cylinder" {pos} {rot} size="{vec(size)}"/>'
    return f'{attrs} type="sphere" {pos} size="{vec(size)}"/>'


def body_xml(link, links, joints, children, foot, ind, out,
             joint_name=None, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0)) -> None:
    info = links[link]
    out.append(f'{ind}<body name="{link}" pos="{vec(pos)}" quat="{vec(rpy_to_quat(rot))}" gravcomp="1">\n')
    if joint_name is not None:
        joint = joints[joint_name]
        is_arm = name_is_arm(joint_name)
        rng = f'range="{f(joint["lo"])} {f(joint["hi"])}"' if joint["lo"] is not None else ""
        out.append(f'{ind}  <joint name="{joint_name}" type="hinge" axis="{vec(joint["axis"])}" {rng} '
                   f'damping="{0.3 if is_arm else 0.5}" armature="{0.01 if is_arm else 0.05}"/>\n')
    out.extend(inertial_xml(info, ind + "  "))
    if link not in SHELLS:
        for kind, xyz, rpy, size in info["collisions"]:
            if link == "LINK_WAIST_YAW":
                out.append("  " + ind + geom_xml(kind, xyz, rpy, size, 'class="robot_vis" material="white"') + "\n")
            elif link in ("LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R"):
                out.append("  " + ind + geom_xml(kind, xyz, rpy, size, 'class="robot_vis" material="dark"') + "\n")
    if link == "LINK_HEAD_YAW":
        if link not in SHELLS:
            # Smaller than the URDF sphere so the camera lens sits outside the shell.
            out.append(f'  {ind}<geom class="head_shell" type="sphere" pos="0 0 0.088" size="0.088" material="white"/>\n')
            out.append(f'  {ind}<geom class="head_shell" type="box" pos="0.05 -0.03 0.031" size="0.04 0.05 0.018" material="dark"/>\n')
        out.append("  " + ind + camera_xml())
    if link in SHELLS:
        cls = "shell_head" if link.startswith("LINK_HEAD") else "shell"
        for part in SHELLS[link]:
            out.append(f'  {ind}<geom class="{cls}" type="mesh" mesh="shell_{part["file"][:-4]}" '
                       f'rgba="{vec([*part["color"], 1.0])}"/>\n')
    if link in (C.WRIST_L, C.WRIST_R):
        if link not in SHELLS:
            out.append(f'  {ind}<geom class="robot_vis" type="box" pos="0.017 0 -0.048" size="0.03 0.014 0.048" material="dark"/>\n')
        out.append(f'  {ind}<geom class="hand" type="box" pos="0.017 0 -0.062" size="0.032 0.020 0.040"/>\n')
    if link in TIP_CAPSULE:
        out.append(f'  {ind}<geom class="hand" type="capsule" fromto="0 0 0 {vec(TIP_CAPSULE[link])}" '
                   f'size="{f(TIP_RADIUS.get(link, FINGER_R))}"/>\n')
    if link in foot:
        out.append(f'  {ind}<geom class="foot" type="box" pos="0.04 0 {f(foot[link]["zc"])}" '
                   f'size="0.13 0.055 {f(foot[link]["hz"])}" material="dark"/>\n')
    for child_joint in children.get(link, []):
        joint = joints[child_joint]
        child = joint["child"]
        if child.startswith("LINK_O2S"):
            continue
        finger = child in FINGER_LINKS
        if child not in SHELLS:
            radius = RADIUS.get(child, 0.04)
            bone_r = radius if finger else 0.8 * min(RADIUS.get(link, radius), radius)
            if np.linalg.norm(joint["xyz"]) > 1e-3:
                out.append(f'  {ind}<geom class="robot_vis" type="capsule" fromto="0 0 0 {vec(joint["xyz"])}" '
                           f'size="{f(bone_r)}" material="white"/>\n')
            out.append(f'  {ind}<geom class="robot_vis" type="sphere" pos="{vec(joint["xyz"])}" size="{f(radius)}" '
                       f'material="dark"/>\n')
        if finger:
            out.append(f'  {ind}<geom class="hand" type="capsule" fromto="0 0 0 {vec(joint["xyz"])}" size="{f(FINGER_R)}"/>\n')
            out.append(f'  {ind}<geom class="hand" type="sphere" pos="{vec(joint["xyz"])}" size="{f(FINGER_R)}"/>\n')
        body_xml(child, links, joints, children, foot, ind + "  ", out, child_joint, joint["xyz"], joint["rpy"])
    out.append(f'{ind}</body>\n')


def name_is_arm(name: str) -> bool:
    return name[:2] in ("J1", "J2", "J3") and not name.startswith(("J18", "J19", "J32", "J33"))


def robot_xml(links, joints, children, foot) -> str:
    out: list[str] = []
    body_xml("LINK_BASE", links, joints, children, foot, "    ", out, pos=C.BASE_XYZ)
    return "".join(out)


def actuators_xml(joints) -> str:
    out = ["  <actuator>\n"]
    for name, joint in joints.items():
        if joint["type"] == "fixed" or joint["child"].startswith("LINK_O2S"):
            continue
        prefix = name[:3]
        if prefix in ("J13", "J14", "J15", "J16", "J17", "J27", "J28", "J29", "J30", "J31"):
            kp, kv = ARM_GAINS.get(name, (1500, 25))
        elif prefix in ("J18", "J19", "J32", "J33"):
            kp, kv = ARM_GAINS[name]
        elif prefix >= "J20":
            kp, kv = FINGER_KP, FINGER_KV
        elif prefix in ("J00", "J01", "J02", "J03", "J04", "J05", "J06", "J07", "J08", "J09", "J10", "J11"):
            kp, kv = 4000, 150
        elif prefix == "J12":
            kp, kv = 2000, 100
        else:
            kp, kv = 60, 4
        out.append(f'    <position name="act_{name}" joint="{name}" kp="{kp}" kv="{kv}" '
                   f'forcerange="{-joint["effort"]} {joint["effort"]}" '
                   f'ctrlrange="{f(joint["lo"])} {f(joint["hi"])}"/>\n')
    out.append("  </actuator>\n")
    return "".join(out)


def overview_camera_xml(pos, target, name: str = "overview") -> str:
    forward = np.array(target) - np.array(pos)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return (f'    <camera name="{name}" pos="{vec(pos)}" xyaxes="{vec(right)} {vec(up)}" '
            f'fovy="45"/>\n')


def xform_ops(prim) -> tuple[np.ndarray, np.ndarray]:
    pos, scale = np.zeros(3), np.ones(3)
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpName() == "xformOp:translate":
            pos = np.array(op.Get(), float)
        elif op.GetOpName() == "xformOp:scale":
            scale = np.array(op.Get(), float)
    return pos, scale


def parse_table_usd():
    """table_3 from the delivery package: geoms, materials and mass properties."""
    stage = Usd.Stage.Open(str(TABLE_USD))
    root = stage.GetPrimAtPath("/Table")
    inertial = {key: root.GetAttribute(f"physics:{key}").Get() for key in ("mass", "centerOfMass", "diagonalInertia")}
    materials = {}
    for material in root.GetPrimAtPath("Looks").GetChildren():
        shader = material.GetChild("PreviewSurface")
        if not shader.IsValid():
            continue
        roughness = shader.GetAttribute("inputs:roughness").Get()
        materials[material.GetName()] = (
            [float(v) for v in shader.GetAttribute("inputs:diffuseColor").Get()],
            float(shader.GetAttribute("inputs:metallic").Get() or 0.0),
            0.5 if roughness is None else float(roughness))
    geoms = []
    for prim in root.GetChildren():
        if not (prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder)):
            continue
        pos, scale = xform_ops(prim)
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial().GetPrim().GetName()
        if prim.IsA(UsdGeom.Cube):
            size = np.array(UsdGeom.Cube(prim).GetSizeAttr().Get(), float) * scale / 2
            geoms.append((prim.GetName(), "box", pos, size, material))
        else:
            cylinder = UsdGeom.Cylinder(prim)
            size = np.array([cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get() / 2], float)
            geoms.append((prim.GetName(), "cylinder", pos, size, material))
    return geoms, materials, inertial


def lights_xml() -> str:
    """The ceiling spot lights of the Isaac Sim scene.

    MuJoCo renders eight lights and the headlight takes one slot, so only the
    seven ceiling spots nearest to the workspace are kept; the closest one casts
    the shadows.
    """
    stage = Usd.Stage.Open(str(LIGHTS_USD))
    spots = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "SphereLight":
            continue
        pos = xform_ops(prim)[0]
        spots.append((float(np.linalg.norm(pos[:2])), prim.GetName(), pos,
                      np.array(prim.GetAttribute("inputs:color").Get(), float),
                      float(prim.GetAttribute("inputs:shaping:cone:angle").Get())))
    out = []
    for index, (_, name, pos, color, cone) in enumerate(sorted(spots)[:MAX_LIGHTS]):
        out.append(f'    <light name="{name}" type="spot" pos="{vec(pos)}" dir="0 0 -1" '
                   f'cutoff="{f(cone / 2)}" exponent="1" diffuse="{vec(LIGHT_GAIN * color)}" '
                   f'specular="{vec(0.25 * LIGHT_GAIN * color)}" castshadow="{str(index == 0).lower()}"/>\n')
    return "".join(out)


def table_xml(table_xyz, table_yaw_deg: float, geoms, inertial) -> str:
    hx, hy, _ = C.TABLE_HALF
    parts = "".join(f'      <geom name="{name}" class="table" type="{kind}" pos="{vec(pos)}" '
                    f'size="{vec(size)}" material="table_{material}"/>\n'
                    for name, kind, pos, size, material in geoms)
    return (
        f'    <body name="table" pos="{vec(table_xyz[:2])} 0" euler="0 0 {f(np.radians(table_yaw_deg))}">\n'
        f'      <freejoint name="table_free"/>\n'
        f'      <inertial pos="{vec(inertial["centerOfMass"])}" mass="{f(inertial["mass"])}" '
        f'diaginertia="{vec(inertial["diagonalInertia"])}"/>\n'
        f'{parts}'
        f'      <geom name="tabletop_tags" class="deco" type="box" pos="0 0 {f(C.TAG_Z)}" '
        f'size="{hx} {hy} 0.0002" material="table_top"/>\n'
        f'    </body>\n')


def write_meshless_urdf() -> None:
    tree = ET.parse(URDF)
    root = tree.getroot()
    for link in list(root.findall("link")):
        for visual in link.findall("visual"):
            link.remove(visual)
        if link.get("name").startswith("LINK_O2S"):
            root.remove(link)
    for joint in list(root.findall("joint")):
        if joint.find("child").get("link").startswith("LINK_O2S"):
            root.remove(joint)
    tree.write(URDF_OUT, encoding="utf-8", xml_declaration=True)


def write_poses(joints) -> None:
    seed = json.loads(GRASP_SEED.read_text())["joints_rad"]
    home = {name: 0.0 for name, joint in joints.items() if joint["type"] != "fixed"}
    for name, value in seed.items():
        if name[:3] in ("J00", "J01", "J02", "J03", "J04", "J05", "J06", "J07", "J08", "J09", "J10", "J11"):
            home[name] = value
    home["J41_HEAD_PITCH"] = C.HEAD_PITCH
    home["J16_ELBOW_PITCH_L"] = home["J30_ELBOW_PITCH_R"] = -0.3  # arms slightly bent
    POSES_OUT.write_text(json.dumps({"home": home}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-x", type=float, default=C.TABLE_XYZ[0])
    parser.add_argument("--table-y", type=float, default=C.TABLE_XYZ[1])
    parser.add_argument("--table-yaw-deg", type=float, default=C.TABLE_YAW)
    args = parser.parse_args()

    links, joints, children = parse_urdf()
    table_geoms, table_materials, table_inertial = parse_table_usd()
    TEXTURE_OUT.parent.mkdir(parents=True, exist_ok=True)
    make_table_texture(TEXTURE_OUT)
    shutil.copyfile(FLOOR_TEX, FLOOR_TEX_OUT)
    write_meshless_urdf()
    write_poses(joints)

    # Feet are sized from forward kinematics so the soles rest on the floor.
    foot = {"LINK_FOOT_L": {"zc": -0.04, "hz": 0.02}, "LINK_FOOT_R": {"zc": -0.04, "hz": 0.02}}

    def assemble() -> str:
        return (
            '<mujoco model="t800pro_vision_grasp">\n'
            '  <compiler angle="radian" autolimits="true" balanceinertia="true"/>\n'
            '  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>\n'
            '  <visual>\n'
            '    <global offwidth="1280" offheight="1088"/>\n'
            '    <headlight ambient="0.35 0.35 0.35" diffuse="0.25 0.25 0.25" specular="0.1 0.1 0.1"/>\n'
            '    <quality shadowsize="4096"/>\n'
            '    <map znear="0.01" zfar="60"/>\n'
            '  </visual>\n'
            '  <default>\n'
            '    <default class="robot_vis"><geom contype="0" conaffinity="0" group="1"/></default>\n'
            '    <default class="shell"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>\n'
            '    <default class="shell_head"><geom contype="0" conaffinity="0" group="3" mass="0"/></default>\n'
            '    <default class="head_shell"><geom contype="0" conaffinity="0" group="2"/></default>\n'
            '    <default class="deco"><geom contype="0" conaffinity="0" group="1"/></default>\n'
            '    <default class="hand"><geom contype="4" conaffinity="1" group="4" friction="1.0 0.9 0.02" solref="0.004 1"/></default>\n'
            '    <default class="foot"><geom contype="1" conaffinity="1" group="1" friction="0.9 0.8 0.02"/></default>\n'
            '    <default class="table"><geom contype="1" conaffinity="7" group="1" mass="0" friction="0.6 0.5 0.02" solref="0.004 1"/></default>\n'
            '  </default>\n'
            '  <asset>\n'
            '    <texture name="table_top" type="2d" file="assets/table_top.png"/>\n'
            '    <texture name="floor" type="2d" file="assets/floor_tile.png"/>\n'
            + "".join(f'    <mesh name="shell_{part["file"][:-4]}" file="assets/meshes/{part["file"]}"/>\n'
                      for link in sorted(SHELLS) for part in SHELLS[link])
            + "".join(f'    <material name="table_{name}" rgba="{vec([*color, 1.0])}" '
                      f'specular="{f(0.5 + 0.5 * metallic)}" shininess="{f(1.0 - roughness)}"/>\n'
                      for name, (color, metallic, roughness) in table_materials.items())
            + '    <material name="table_top" texture="table_top" specular="0.3" shininess="0.4"/>\n'
            '    <material name="white" rgba="0.90 0.90 0.88 1"/>\n'
            '    <material name="dark" rgba="0.13 0.13 0.15 1"/>\n'
            f'    <material name="floor" texture="floor" texrepeat="{f(2 * FLOOR_HALF / FLOOR_TILE)} '
            f'{f(2 * FLOOR_HALF / FLOOR_TILE)}" specular="0.2" shininess="0.3" reflectance="0.05"/>\n'
            '  </asset>\n'
            '  <worldbody>\n'
            f'    <geom name="floor" type="plane" size="{f(FLOOR_HALF)} {f(FLOOR_HALF)} 0.1" material="floor" '
            'contype="1" conaffinity="1" friction="0.8 0.7 0.02"/>\n'
            + lights_xml()
            + overview_camera_xml((1.1, -2.6, 1.7), (-0.1, 0.0, 0.75))
            + overview_camera_xml((0.0, 1.05, 1.25), (-0.33, 0.14, 0.86), name="hands")
            + table_xml((args.table_x, args.table_y, 0.0), args.table_yaw_deg, table_geoms, table_inertial)
            + robot_xml(links, joints, children, foot)
            + '  </worldbody>\n'
            + actuators_xml(joints)
            + '</mujoco>\n')

    import mujoco

    assets = {"assets/table_top.png": TEXTURE_OUT.read_bytes(), "assets/floor_tile.png": FLOOR_TEX_OUT.read_bytes()}
    assets.update({f"assets/meshes/{part['file']}": (C.HERE / "assets" / "meshes" / part["file"]).read_bytes()
                   for link in SHELLS for part in SHELLS[link]})
    model = mujoco.MjModel.from_xml_string(assemble(), assets=assets)
    data = mujoco.MjData(model)
    home = json.loads(POSES_OUT.read_text())["home"]
    for name, value in home.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_forward(model, data)
    for side in ("L", "R"):
        top = float(data.xpos[model.body(f"LINK_ANKLE_ROLL_{side}").id][2]) + 0.02
        foot[f"LINK_FOOT_{side}"] = {"zc": top / 2 - (top - 0.02), "hz": top / 2}
    XML_OUT.write_text(assemble())
    print(f"wrote {XML_OUT}")
    print(f"wrote {URDF_OUT}")
    print(f"wrote {TEXTURE_OUT}")
    print(f"wrote {FLOOR_TEX_OUT}")
    print(f"wrote {POSES_OUT}")
    print("ankle-roll height:", [round(float(data.xpos[model.body(f'LINK_ANKLE_ROLL_{s}').id][2]), 4) for s in "LR"])


if __name__ == "__main__":
    main()
