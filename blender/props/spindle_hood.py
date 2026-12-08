"""A stone-spindle canvas hood (shape: hood_shape.py), appended to a bmesh in world coordinates."""
from __future__ import annotations

import math

import bmesh
from mathutils import Vector

from mill import v4
from props import hood_shape as HS


def add_hood(bm: bmesh.types.BMesh, hood: dict, center_xy, face0_rad: float, half: float, floor_z: float,
             mats: dict[str, int]) -> None:
    """Append `hood` round the spindle at `center_xy`, its face 0 on the spindle face whose normal points at `face0_rad`.

    `half` is the model's half-section and `floor_z` its drive floor; the shape is measured in v4, so it is made there
    and converted here. `mats` maps the cloth names ("grey", "yellow"), the stud kinds ("snap", "snap-lower",
    "eyelet") and the seam's dark edge ("seam") to slot indices. Shading is smooth except at the hard lines (the upper
    tier's square corners above the waist, the waist and top hems, the lower tier's tied edge); cloth UVs are metric
    (round the hood, up it).
    """
    verts, faces, face_mats, uvs, sharp = HS.build_mesh(hood, half / v4.SCALE)
    verts = v4.local_verts(verts, floor_z)
    uvs = [None if c is None else [(v4.length(a), v4.on_floor(b, floor_z)) for a, b in c] for c in uvs]
    uv = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    cyl = bm.faces.layers.int.get("cyl_uv") or bm.faces.layers.int.new("cyl_uv")
    ca, sa = math.cos(face0_rad), math.sin(face0_rad)
    cx, cy = center_xy
    bv = [bm.verts.new(Vector((cx + x * ca - y * sa, cy + x * sa + y * ca, z))) for x, y, z in verts]
    for idx, key, coords in zip(faces, face_mats, uvs):
        f = bm.faces.new([bv[i] for i in idx])
        f.material_index = mats[key]
        f.smooth = True
        if coords is not None:
            f[cyl] = 1
            for lp, val in zip(f.loops, coords):
                lp[uv].uv = val
    for a, b in sharp:
        e = bm.edges.get((bv[a], bv[b]))
        if e is not None:
            e.smooth = False
