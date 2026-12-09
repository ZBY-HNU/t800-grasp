"""Run the demo and log every contact between the arms/hands and the table or the robot itself.

Research only: nothing here is imported by run_sim.py.
"""
from __future__ import annotations

import argparse
import collections
import os

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np

import config as C
import run_sim

TABLE = "table"
ARM_PREFIXES = ("LINK_SHOULDER", "LINK_ELBOW", "LINK_WRIST", "LINK_THUMB", "LINK_INDEX", "LINK_MIDDLE",
                "LINK_UPPER", "LINK_FOREARM")


def body_name(model, gid: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ""


class Probe(run_sim.Demo):
    def __init__(self, args):
        super().__init__(args)
        self.log = collections.defaultdict(lambda: collections.defaultdict(float))
        self.self_hits = collections.Counter()
        self.shell_gap = collections.defaultdict(lambda: collections.defaultdict(float))
        self.shell_geoms = [g for g in range(self.model.ngeom)
                            if self.model.geom_type[g] == 7
                            and body_name(self.model, g).startswith(ARM_PREFIXES)]
        self.table_geoms = [self.model.geom(name).id for name in ("Tabletop", "CrossBeamNear")]

    def tick(self) -> None:
        super().tick()
        if self.ticks % 5 == 0 and self.state in ("RAISE", "APPROACH", "PREGRASP", "GRASP", "HAND_CLOSE", "LIFT"):
            fromto = np.zeros(6)
            for g in self.shell_geoms:
                for t in self.table_geoms:
                    dist = mujoco.mj_geomDistance(self.model, self.data, g, t, 0.5, fromto)
                    body = body_name(self.model, g)
                    if -dist > self.shell_gap[self.state][body]:
                        self.shell_gap[self.state][body] = -dist
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            names = (body_name(self.model, contact.geom1), body_name(self.model, contact.geom2))
            if TABLE not in names:
                if any(n.startswith(ARM_PREFIXES) for n in names) and contact.dist < 0.0:
                    self.self_hits[" / ".join(sorted(names))] += 1
                continue
            other = names[0] if names[1] == TABLE else names[1]
            if not other.startswith(ARM_PREFIXES):
                continue
            depth = -contact.dist
            if depth > self.log[self.state][other]:
                self.log[self.state][other] = depth


def main() -> None:
    args = argparse.Namespace(headless=True, table_x=C.TABLE_XYZ[0], table_y=C.TABLE_XYZ[1],
                              table_yaw_deg=C.TABLE_YAW, output=str(C.HERE / "output_probe"),
                              speed=0.10, render_every=1000, mode="edge")
    demo = Probe(args)
    demo.run()
    print("\ndeepest table penetration per state [mm] (only > 0.05 mm shown)")
    for state in ("WAIT", "PERCEIVE", "HAND_OPEN", "RAISE", "APPROACH", "PREGRASP", "GRASP",
                  "HAND_CLOSE", "LIFT", "DONE"):
        for body, depth in sorted(demo.log[state].items(), key=lambda kv: -kv[1]):
            if depth > 5e-5:
                print(f"  {state:10s} {body:24s} {depth * 1000:6.2f}")
    print("\nself-collision contacts (hand/arm against the robot's own body):")
    print("  none" if not demo.self_hits else demo.self_hits)
    print("\nvisual shell mesh overlapping the table (negative gap, mm):")
    for state in ("RAISE", "APPROACH", "PREGRASP", "GRASP", "HAND_CLOSE", "LIFT"):
        for body, gap in sorted(demo.shell_gap[state].items(), key=lambda kv: -kv[1])[:3]:
            if gap > 1e-4:
                print(f"  {state:10s} {body:24s} {-gap * 1000:7.2f}")


if __name__ == "__main__":
    main()
