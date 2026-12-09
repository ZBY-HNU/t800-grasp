#!/usr/bin/env python3
"""Export the T800 Pro shell meshes from the delivery package USD for MuJoCo.

The shells live in ``bucket_task_usd/t800pro/configuration/serial_t800pro_base.usd``
under ``/visuals/<link>/.../mesh``, already expressed in the link frame. MuJoCo
gives one colour per mesh, so every link is split by material into
``assets/meshes/<link>__<k>.obj``; ``assets/meshes/meshes.json`` lists the parts
of each link with their colour.

Needs ``usd-core``; ``--simplify`` additionally needs ``fast-simplification``.

Run:
    python export_meshes.py [--simplify 0.3]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

import config as C

USD = C.PKG / "bucket_task_usd/t800pro/configuration/serial_t800pro_base.usd"
OUT = C.HERE / "assets" / "meshes"
DEFAULT_COLOR = (0.6, 0.6, 0.6)
WELD_GRID = 1e-5  # metres; the USD meshes store three unshared points per face


def subset_color(subset, mesh) -> tuple[float, float, float]:
    binding = UsdShade.MaterialBindingAPI(subset).GetDirectBinding().GetMaterial()
    if binding:
        for shader in binding.GetPrim().GetChildren():
            attr = shader.GetAttribute("inputs:diffuse_color_constant")
            if attr and attr.Get() is not None and max(attr.Get()[:3]) > 0.0:
                return tuple(float(v) for v in attr.Get()[:3])
    colors = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor").Get()
    if colors is not None:
        indices = subset.GetIndicesAttr().Get()
        return tuple(float(v) for v in colors[indices[0] if indices else 0][:3])
    return DEFAULT_COLOR


def weld(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident vertices so that a simplifier sees a connected surface."""
    _, first, inverse = np.unique(np.round(points / WELD_GRID).astype(np.int64), axis=0,
                                  return_index=True, return_inverse=True)
    return points[first], inverse.reshape(-1)[tris]


def write_obj(path, points: np.ndarray, tris: np.ndarray) -> None:
    with path.open("w") as obj:
        obj.writelines(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n" for p in points)
        obj.writelines(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n" for t in tris)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simplify", type=float, default=0.0,
                        help="keep this fraction of the triangles (0 = keep all)")
    args = parser.parse_args()
    simplify = None
    if args.simplify > 0.0:
        from fast_simplification import simplify
    stage = Usd.Stage.Open(str(USD))
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in (*OUT.glob("*.obj"), *OUT.glob("*.mtl")):
        stale.unlink()
    links, total = {}, 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not str(prim.GetPath()).startswith("/visuals/"):
            continue
        link = str(prim.GetPath()).split("/")[2]
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
        corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
        polygons = np.split(corners, np.cumsum(counts)[:-1])
        face_material = np.zeros(len(counts), int)
        colors = [DEFAULT_COLOR]
        for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
            color = subset_color(subset, mesh)
            if color not in colors:
                colors.append(color)
            face_material[np.unique(np.asarray(subset.GetIndicesAttr().Get(), int))] = colors.index(color)
        parts = []
        for material, color in enumerate(colors):
            pick = np.flatnonzero(face_material == material)
            if len(pick) == 0:
                continue
            fans = np.concatenate([np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], -1)
                                   for f in (polygons[i] for i in pick)])
            used, local = np.unique(fans.ravel(), return_inverse=True)
            pts, tris = points[used], local.reshape(-1, 3)
            if simplify is not None and len(tris) > 60:
                pts, tris = weld(pts, tris)
                pts, tris = simplify(pts, tris.astype(np.int32), target_reduction=1.0 - args.simplify)
                tris = np.asarray(tris, int)
                tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
            name = f"{link}__{len(parts)}"
            write_obj(OUT / f"{name}.obj", pts, tris)
            parts.append({"file": f"{name}.obj", "color": [round(c, 4) for c in color], "tris": int(len(tris))})
            total += len(tris)
        if parts:
            links[link] = parts
    (OUT / "meshes.json").write_text(json.dumps(links, indent=2) + "\n")
    print(f"wrote {sum(len(p) for p in links.values())} meshes for {len(links)} links, "
          f"{total} triangles -> {OUT}")


if __name__ == "__main__":
    main()
