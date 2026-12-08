#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — WP-25 Interior Props Module (placed from solved IMG_2037, IMG_2053 & IMG_2036 cameras).

One-line hook for blender/build_mill.py (matching blender/sails/sails.py & blender/surroundings/surroundings.py):
    from props.props import build_props
    build_props(V, parent=None, materials=None, resolution="2k")

Creates 8 named `part:` objects carrying catalog `extras.library`, `uv_scale_m`, isometric face-plane
tile-unit TEXCOORD_0 (`UVMap`, 0% degenerate, 0% UV density error), closed watertight manifold geometry (the two
spindle hoods are single canvas sheets), and EN/NL contract metadata (`nl`, `en`, `what`, `dims`, `confidence`):

  Drive floor (IMG_2037 WEST camera & IMG_2052, floor-1 top Z = 3.700 m):
    1. part:spindle-wrap-s    — The south spindle's coated-canvas hood, yellow over grey (hood_shape.py, IMG_2052)
    2. part:spindle-wrap-n    — The north spindle's all-grey coated-canvas hood (hood_shape.py, IMG_2052)
    3. part:drive-fence       — The pit enclosure: picket fence with posts, struts, south gate and sloping rail (IMG_2052)
    4. part:drive-barrels     — East 2-tier coopered pigment cask cluster (8 casks), hanging yellow clogs, red fire extinguisher & under-stair red hose reel

  Ground floor Kapperij (IMG_2053 WEST 246.4 deg, floor-0 top Z = 0.000 m):
    4. part:cap-model         — Green-and-white cutaway cap & brake-wheel demonstration model on its tall post ("DE KAT", bare crossed stocks, no sails)
    5. part:kapperij-ropes    — Hanging cream-white braided hemp hoist ropes (schorttouwen) on west kapperij-frame
    6. part:kapperij-barrels  — Weathered coopered oak barrel, leaning wooden lid, back red drum & white pigment bucket
    7. part:ground-rope-coils — Coiled braided hemp ropes resting on floor-0 beside west kapperij & cap-model

  Ground floor North Runners (IMG_2036 NORTH 336.4 deg, floor-0 top Z = 0.000 m):
    8. part:runner-rear-fence — Wooden slatted rear safety fence segments & low chalk-handling bench beside bed-n
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
MAT_DIR = ROOT / "blender" / "materials"
ASSETS_MAT = ROOT / "assets" / "materials"
# Ground-floor placements measured on the IMG_2053 (the ground-floor work); written by tools/ground/export_measured.py.
GROUND_MEASURED = json.loads((ROOT / "blender" / "props" / "ground_measured.json").read_text())["objects"]


# =============================================================================
# EN / NL Content Entries (ready for app/src/content/parts.ts + glTF extras)
# =============================================================================
PROPS_METADATA: dict[str, dict[str, Any]] = {
    "spindle-wrap-s": {
        "nl": "Stofmanchet boven de zuidelijke steenspil",
        "en": "South spindle canvas dust wrap",
        "section": "drive-floor",
        "what": "A hood of coated canvas in two tiers, yellow over grey, hugging the square south spindle above the open chalk runner bed to catch grease and chalk dust, with eyelets along the yellow hems.",
        "location": "On the drive floor, round the south stone spindle between its wooden clamps and the braces of the south stone wheel.",
        "dims": "height 0.80 m, about 0.45 m wide (two tiers of coated canvas, yellow over grey, with eyelets)",
        "confidence": "measured",
        "fact_label": "Sleeve height",
        "fact_value": 0.80,
        "fact_unit": "m",
        "fact_excerpt": "height {n} m",
    },
    "spindle-wrap-n": {
        "nl": "Stofmanchet boven de noordelijke steenspil",
        "en": "North spindle canvas dust wrap",
        "section": "drive-floor",
        "what": "A hood of grey coated canvas in two tiers hugging the square north spindle above the Red Room to catch grease and mill dust, with snap studs along the hems and down a lapped seam.",
        "location": "On the drive floor, round the north stone spindle between its wooden clamp and the braces of the north stone wheel.",
        "dims": "height 0.82 m, 0.48 m across the faces with the pointed corners to 0.59 m (two tiers of grey coated canvas with snap studs)",
        "confidence": "measured",
        "fact_label": "Sleeve height",
        "fact_value": 0.82,
        "fact_unit": "m",
        "fact_excerpt": "height {n} m",
    },
    "drive-fence": {
        "nl": "Houten hekwerk eerste zolder",
        "en": "Drive-floor wooden visitor fence",
        "section": "drive-floor",
        "what": "A fence of oak picket boards on three rails, with small posts and foot braces, closing off the turning gearing in the middle of the drive floor; it has a braced gate with a latch on the south side and a sloping handrail beside the south spindle.",
        "location": "Round the middle of the drive floor, from the west wall past the north and east of the stone spindles to the gate on the south side.",
        "dims": "top rail 1.04 m above the floor, about 13.4 m of fencing (oak pickets on three rails, with the south gate)",
        "confidence": "measured",
        "fact_label": "Rail height",
        "fact_value": 1.04,
        "fact_unit": "m",
        "fact_excerpt": "top rail {n} m",
    },
    "drive-barrels": {
        "nl": "Verfvaten, klompen, brandemmer en smeerplank eerste zolder",
        "en": "Drive-floor pigment casks, clogs, fire bucket and tools",
        "section": "drive-floor",
        "what": "Stacked coopered oak pigment casks along the east tower wall, a pair of yellow Dutch clogs, dustpan, grease gun and hand brush beside the panorama board, a hanging red fire bucket, a framed pigment photo, notices, camshaft maintenance shelf and a round red fire hose reel.",
        "location": "On the drive floor, against the perimeter octagon walls.",
        "dims": "9 east oak casks height 0.68 m, hanging yellow clogs, SE hanging red fire bucket height 0.28 m and round hose reel diameter 0.52 m",
        "confidence": "estimated",
        "fact_label": "Cask height",
        "fact_value": 0.68,
        "fact_unit": "m",
        "fact_excerpt": "casks height {n} m",
    },
    "cap-model": {
        "nl": "Opengewerkt kapmodel De Kat op standaard",
        "en": "Cutaway cap demonstration model on stand",
        "section": "ground-floor",
        "what": "A green-and-white cutaway wooden demonstration model of De Kat's cap, brake wheel, and windshaft on a tall painted post, with bare crossed black sail stocks and no canvas sails.",
        "location": "On the west side of the ground floor, immediately beside the stamperpotten and chopping tub.",
        "dims": "stand height 1.18 m, overall height 1.72 m, octagonal platform diameter 0.40 m (cutaway cap model)",
        "confidence": "estimated",
        "fact_label": "Stand height",
        "fact_value": 1.18,
        "fact_unit": "m",
        "fact_excerpt": "stand height {n} m",
    },
    "kapperij-ropes": {
        "nl": "Schorttouwen bij de kapperij",
        "en": "Kapperij hanging hoist ropes",
        "section": "ground-floor",
        "what": "Braided hemp hoist ropes draped from the upper kapperij frame to lift and secure the chisel assembly.",
        "location": "On the west side of the ground floor, hanging along the front-left post of the kapperij frame.",
        "dims": "rope diameter 0.03 m, drop length 1.85 m (hanging hemp hoist ropes)",
        "confidence": "estimated",
        "fact_label": "Drop length",
        "fact_value": 1.85,
        "fact_unit": "m",
        "fact_excerpt": "drop length {n} m",
    },
    "kapperij-barrels": {
        "nl": "Krijt- en verfvaten bij de kapperij",
        "en": "Kapperij barrels, lid and pigment drums",
        "section": "ground-floor",
        "what": "A weathered oak cask and leaning wooden lid beside the chopping tub, with a red pigment drum and white bucket behind.",
        "location": "On the west side of the ground floor, flanking the chopping tub against the west shed wall.",
        "dims": "oak barrel height 0.78 m, lid diameter 0.54 m",
        "confidence": "estimated",
        "fact_label": "Barrel height",
        "fact_value": 0.78,
        "fact_unit": "m",
        "fact_excerpt": "barrel height {n} m",
    },
    "ground-displays": {
        "nl": "Vitrines, borden, tandwiel en kerstguirlandes begane grond",
        "en": "Ground-floor display cases, boards, giant cogwheel and garlands",
        "section": "ground-floor",
        "what": "Illuminated pigment apothecary and three-bay display interiors, cutaway miniature windmill model, Delft tile tableau, hinged photo rack, historical boards, giant garlanded spare cogwheel, festive pine garlands, benches and pigment barrels.",
        "location": "Along the ground-floor south, southwest, east and northeast interior walls.",
        "dims": "giant spare cogwheel diameter 2.04 m, 3-bay lit cabinet displays, Delft tiles, apothecary jars, garlanded TV and boards",
        "confidence": "estimated",
        "fact_label": "Spare cogwheel diameter",
        "fact_value": 2.04,
        "fact_unit": "m",
        "fact_excerpt": "diameter {n} m",
    },
    "runner-rear-fence": {
        "nl": "Achterhekwerk en krijtbankje begane grond",
        "en": "Ground-floor rear safety fence and bench",
        "section": "ground-floor",
        "what": "Low slatted oak safety fencing behind the north chalk bed and a wooden chalk-handling bench beside the stairs.",
        "location": "On the ground floor, west and north of the open chalk runner bed.",
        "dims": "fence height 0.85 m, bench length 0.72 m",
        "confidence": "estimated",
        "fact_label": "Fence height",
        "fact_value": 0.85,
        "fact_unit": "m",
        "fact_excerpt": "fence height {n} m",
    },
}


def _ensure_catalog_material(
    mat_id: str,
    variant_id: str,
    resolution: str = "2k",
    override_dict: dict[str, bpy.types.Material] | None = None,
    override_key: str | None = None,
    chart_uv: bool = False,
) -> tuple[bpy.types.Material, list[float]]:
    manifest = json.loads((ASSETS_MAT / mat_id / "material.json").read_text())
    scale_m = [1.0, 1.0] if chart_uv else [float(manifest["scale_m"][0]), float(manifest["scale_m"][1])]
    lib_tag: dict[str, Any] = {"material": mat_id, "variant": variant_id}
    if not chart_uv:
        lib_tag["uv_scale_m"] = scale_m
    if override_dict:
        ov_k = override_key or f"{mat_id}/{variant_id}"
        if ov_k in override_dict:
            mat = override_dict[ov_k]
            mat["library"] = lib_tag
            mat.use_backface_culling = False
            return mat, scale_m

    var = next(v for v in manifest["variants"] if v["id"] == variant_id)
    is_grey_mode = bool(override_dict) and any(
        getattr(m, "name", "").startswith("grey-") for m in override_dict.values()
    )
    if is_grey_mode:
        gname = f"grey-{mat_id}-{variant_id}"
        mat = bpy.data.materials.get(gname)
        if mat is None:
            mat = bpy.data.materials.new(gname)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = (0.45, 0.45, 0.45, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.80
        mat["windmill_material_id"] = mat_id
        mat["windmill_variant_id"] = variant_id
        mat["library"] = lib_tag
        mat.use_backface_culling = False
        return mat, scale_m

    if str(MAT_DIR) not in sys.path:
        sys.path.insert(0, str(MAT_DIR))
    from build_materials import build_single_material

    mat = bpy.data.materials.get(var["blender_name"])
    if mat is None:
        mat = build_single_material(manifest, var, resolution=resolution)
    mat["library"] = lib_tag
    mat.use_backface_culling = False
    return mat, scale_m


def _write_face_plane_tile_uvs(bm: bmesh.types.BMesh, scales_by_slot: list[list[float]]) -> None:
    """Assign exact isometric face-plane tile-unit UVs (|grad u| = 1/su, |grad v| = 1/sv, 0% degenerate).

    Faces marked in the `cyl_uv` int layer carry pre-assigned continuous metric (meter) UVs (e.g. cylindrical
    rope tubes from `_add_closed_tube`) and are divided here by their material slot's `(su, sv)` so every tube
    matches its catalog `scale_m` without clobbering `bmesh.ops` internal `f.tag` flags.
    """
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    cyl_layer = bm.faces.layers.int.get("cyl_uv")
    bm.normal_update()
    for f in bm.faces:
        su, sv = scales_by_slot[f.material_index]
        if cyl_layer is not None and f[cyl_layer]:
            for lp in f.loops:
                u_m, v_m = lp[uv_layer].uv
                lp[uv_layer].uv = (u_m / su, v_m / sv)
            continue
        n = f.normal
        if n.length_squared < 1e-12:
            n = Vector((0.0, 0.0, 1.0))
        else:
            n = n.normalized()
        # Pick stable reference axis non-parallel to n
        ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        t = ref.cross(n).normalized()
        b = n.cross(t).normalized()
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.dot(t) / su, co.dot(b) / sv)
    if cyl_layer is not None:
        bm.faces.layers.int.remove(cyl_layer)


def _add_box(bm: bmesh.types.BMesh, center: Vector, size: tuple[float, float, float], rot_z: float = 0.0, rot_euler: tuple[float, float, float] | None = None, mat_idx: int = 0) -> None:
    sx, sy, sz = size
    mx = Matrix.Translation(center)
    if rot_euler is not None:
        mx = mx @ Matrix.Rotation(rot_euler[2], 4, "Z") @ Matrix.Rotation(rot_euler[1], 4, "Y") @ Matrix.Rotation(rot_euler[0], 4, "X")
    elif abs(rot_z) > 1e-8:
        mx = mx @ Matrix.Rotation(rot_z, 4, "Z")
    mx = mx @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mx)
    verts = set(ret["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def _add_cylinder(
    bm: bmesh.types.BMesh,
    center: Vector,
    r_bot: float,
    r_top: float,
    height: float,
    segs: int = 16,
    mat_idx: int = 0,
    rot_euler: tuple[float, float, float] | None = None,
) -> None:
    mx = Matrix.Translation(center)
    if rot_euler is not None:
        mx = mx @ Matrix.Rotation(rot_euler[2], 4, "Z") @ Matrix.Rotation(rot_euler[1], 4, "Y") @ Matrix.Rotation(rot_euler[0], 4, "X")
    ret = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=r_bot,
        radius2=r_top,
        depth=height,
        matrix=mx,
    )
    verts = set(ret["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def _add_closed_tube(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    radius: float,
    segs: int = 8,
    mat_idx: int = 0,
    closed_loop: bool = False,
) -> None:
    """Create a closed watertight tube along a 3D polyline using a zero-twist parallel-transport (Bishop) frame
    and continuous cylindrical meter UVs `(circumference_m, arc_length_m)` (scaled to tile units in `_write_face_plane_tile_uvs`).
    """
    n = len(pts)
    if n < 2:
        return
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    cyl_layer = bm.faces.layers.int.get("cyl_uv") or bm.faces.layers.int.new("cyl_uv")

    # Compute smooth tangents and cumulative arc lengths along the polyline
    tangs: list[Vector] = []
    arc: list[float] = [0.0]
    for i in range(n):
        if closed_loop:
            t_vec = pts[(i + 1) % n] - pts[(i - 1) % n]
        elif i == 0:
            t_vec = pts[1] - pts[0]
        elif i == n - 1:
            t_vec = pts[-1] - pts[-2]
        else:
            t_vec = pts[i + 1] - pts[i - 1]
        tangs.append(t_vec.normalized() if t_vec.length_squared > 1e-12 else Vector((0.0, 0.0, 1.0)))
        if i > 0:
            arc.append(arc[-1] + (pts[i] - pts[i - 1]).length)
    total_len = arc[-1] + ((pts[0] - pts[-1]).length if closed_loop else 0.0)

    # Zero-twist Bishop parallel-transport frame (eliminates 90-deg-per-ring quad pinching / zebra stripes!)
    t0 = tangs[0]
    ref0 = Vector((1.0, 0.0, 0.0)) if abs(t0.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = (ref0 - t0 * ref0.dot(t0)).normalized()
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(n):
        ti = tangs[i]
        u_proj = u - ti * u.dot(ti)
        if u_proj.length_squared < 1e-10:
            ref = Vector((1.0, 0.0, 0.0)) if abs(ti.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            u = (ref - ti * ref.dot(ti)).normalized()
        else:
            u = u_proj.normalized()
        v = ti.cross(u).normalized()
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            p = pts[i] + (u * math.cos(ang) + v * math.sin(ang)) * radius
            ring.append(bm.verts.new(p))
        rings.append(ring)

    circ = 2.0 * math.pi * radius
    span = n if closed_loop else n - 1
    for i in range(span):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        v0_m = arc[i]
        v1_m = total_len if (closed_loop and i == n - 1) else arc[i + 1]
        for s in range(segs):
            s1 = (s + 1) % segs
            u0_m = circ * s / segs
            u1_m = circ * (s + 1) / segs
            f = bm.faces.new((r0[s], r0[s1], r1[s1], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
            f[cyl_layer] = 1
            for lp, uv in zip(f.loops, ((u0_m, v0_m), (u1_m, v0_m), (u1_m, v1_m), (u0_m, v1_m))):
                lp[uv_layer].uv = uv
    if not closed_loop:
        f0 = bm.faces.new(list(reversed(rings[0])))
        f0.material_index = mat_idx
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx


def _subdivide_catmull_rom(pts: list[Vector], sub_per_seg: int = 4, closed: bool = False) -> list[Vector]:
    """Smooth Catmull-Rom curve subdivision so hanging ropes read as supple curves, never angular hexagons."""
    n = len(pts)
    if n < 3:
        return list(pts)
    out: list[Vector] = []
    segs = n if closed else n - 1
    for i in range(segs):
        p0 = pts[(i - 1) % n] if closed else pts[max(0, i - 1)]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed else pts[min(n - 1, i + 2)]
        steps = sub_per_seg if (closed or i < segs - 1) else sub_per_seg + 1
        for s in range(steps):
            t = s / float(sub_per_seg)
            t2, t3 = t * t, t * t * t
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(v)
    return out


def _add_barrel(
    bm: bmesh.types.BMesh,
    base_center: Vector,
    radius: float,
    height: float,
    wood_idx: int,
    iron_idx: int,
    band_idx: int | None = None,
    segs: int = 16,
    lid_scale: float = 0.88,
) -> None:
    """Closed coopered oak barrel with gentle belly bulge and distinct iron hoops (which stand 11 mm outside
    `radius`); `lid_scale` is the end rings' radius over `radius`."""
    # Profile rings (z_frac, r_scale) — keep entire wooden body on wood_idx so no shared boundary between primitives
    profile = [(0.0, lid_scale), (0.16, 0.96), (0.50, 1.00), (0.84, 0.96), (1.0, lid_scale)]
    rings = []
    for zf, rs in profile:
        z = base_center.z + zf * height
        r = radius * rs
        ring = [bm.verts.new(Vector((base_center.x + r * math.cos(2 * math.pi * s / segs), base_center.y + r * math.sin(2 * math.pi * s / segs), z))) for s in range(segs)]
        rings.append(ring)
    for i in range(len(rings) - 1):
        for s in range(segs):
            s1 = (s + 1) % segs
            f = bm.faces.new((rings[i][s], rings[i][s1], rings[i + 1][s1], rings[i + 1][s]))
            f.material_index = wood_idx
    f_bot = bm.faces.new(list(reversed(rings[0])))
    f_bot.material_index = wood_idx
    f_top = bm.faces.new(rings[-1])
    f_top.material_index = wood_idx

    # Optional painted belly band as separate non-overlapping proud closed ring (+3 mm clear of staves)
    if band_idx is not None:
        _add_hollow_ring(bm, Vector((base_center.x, base_center.y, base_center.z + 0.50 * height)), radius + 0.003, radius + 0.007, 0.22 * height, segs=segs, mat_idx=band_idx)

    # Iron hoops (separate non-overlapping closed collars, +5 mm clear of staves and above/below any painted band)
    for zf, rs in ((0.14, 0.96), (0.31, 0.99), (0.69, 0.99), (0.86, 0.96)):
        zc = base_center.z + zf * height
        r_in = radius * rs + 0.005
        r_out = r_in + 0.008
        hh = 0.022
        _add_hollow_ring(bm, Vector((base_center.x, base_center.y, zc)), r_in, r_out, hh, segs=segs, mat_idx=iron_idx)


def _add_hollow_ring(bm: bmesh.types.BMesh, center: Vector, r_in: float, r_out: float, height: float, segs: int = 16, mat_idx: int = 0) -> None:
    """Closed watertight hollow cylinder ring (inner + outer walls + top + bottom)."""
    z0, z1 = center.z - height * 0.5, center.z + height * 0.5
    ri0, ri1, ro0, ro1 = [], [], [], []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        ri0.append(bm.verts.new(Vector((center.x + r_in * ca, center.y + r_in * sa, z0))))
        ri1.append(bm.verts.new(Vector((center.x + r_in * ca, center.y + r_in * sa, z1))))
        ro0.append(bm.verts.new(Vector((center.x + r_out * ca, center.y + r_out * sa, z0))))
        ro1.append(bm.verts.new(Vector((center.x + r_out * ca, center.y + r_out * sa, z1))))
    for s in range(segs):
        s1 = (s + 1) % segs
        for quad in (
            (ro0[s], ro0[s1], ro1[s1], ro1[s]),  # outer
            (ri0[s1], ri0[s], ri1[s], ri1[s1]),  # inner
            (ro1[s], ro1[s1], ri1[s1], ri1[s]),  # top
            (ri0[s], ri0[s1], ro0[s1], ro0[s]),  # bottom
        ):
            f = bm.faces.new(quad)
            f.material_index = mat_idx


def _add_fire_hose_reel(
    bm: bmesh.types.BMesh,
    center: Vector,
    inward: Vector,
    mat_red: int,
    mat_iron: int,
    mat_hub: int,
    radius: float = 0.255,
) -> None:
    """Wall-mounted round Dutch red fire hose reel (brandslanghaspel) facing inward along `inward` (IMG_2052 t60)."""
    n = inward.normalized()
    up = Vector((0.0, 0.0, 1.0))
    t = up.cross(n).normalized()
    # Basis matrix where local +Z points along `inward` so Z-aligned cylinders sit flat on the wall
    rot_m = Matrix((
        (t.x, up.x, n.x, 0.0),
        (t.y, up.y, n.y, 0.0),
        (t.z, up.z, n.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    eu = rot_m.to_euler("XYZ")
    rot_e = (eu.x, eu.y, eu.z)
    # Main red hose drum (depth 0.105 m)
    _add_cylinder(bm, center, r_bot=radius, r_top=radius, height=0.105, segs=24, mat_idx=mat_red, rot_euler=rot_e)
    # Proud front & rear rolled steel reel flanges (+3 mm clear of drum)
    _add_cylinder(bm, center + n * 0.062, r_bot=radius + 0.012, r_top=radius + 0.012, height=0.014, segs=24, mat_idx=mat_red, rot_euler=rot_e)
    _add_cylinder(bm, center - n * 0.062, r_bot=radius + 0.012, r_top=radius + 0.012, height=0.014, segs=24, mat_idx=mat_red, rot_euler=rot_e)
    # Center feed hub + brass/yellow valve boss (+3 mm clear of front flange)
    _add_cylinder(bm, center + n * 0.086, r_bot=0.062, r_top=0.056, height=0.028, segs=16, mat_idx=mat_iron, rot_euler=rot_e)
    _add_cylinder(bm, center + n * 0.110, r_bot=0.028, r_top=0.022, height=0.014, segs=12, mat_idx=mat_hub, rot_euler=rot_e)


def _add_fence_run(
    bm: bmesh.types.BMesh,
    polyline: list[tuple[float, float]],
    z_floor: float,
    height: float = 0.88,
    post_w: float = 0.068,
    slat_w: float = 0.048,
    slat_t: float = 0.018,
    slat_pitch: float = 0.098,
    mat_idx: int = 0,
    mid_rail: bool = False,
) -> None:
    """Build a non-overlapping rustic slatted oak guardrail along a 2D polyline (all closed boxes)."""
    # Place posts at every vertex
    for x, y in polyline:
        _add_box(bm, Vector((x, y, z_floor + height * 0.5)), (post_w, post_w, height), mat_idx=mat_idx)

    # Place rails & vertical slats strictly between posts (trimmed by post_w/2 + 3 mm so 0 self-overlap)
    for (x0, y0), (x1, y1) in zip(polyline[:-1], polyline[1:]):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < post_w + 0.04:
            continue
        ang = math.atan2(dy, dx)
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        clear_L = L - post_w - 0.008
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        # Top rail, optional mid-rail, and lower rail (sitting neatly between posts)
        _add_box(bm, Vector((mx, my, z_floor + height - 0.045)), (clear_L, 0.036, 0.052), rot_z=ang, mat_idx=mat_idx)
        if mid_rail:
            _add_box(bm, Vector((mx, my, z_floor + height * 0.50)), (clear_L, 0.036, 0.048), rot_z=ang, mat_idx=mat_idx)
        _add_box(bm, Vector((mx, my, z_floor + 0.145)), (clear_L, 0.036, 0.048), rot_z=ang, mat_idx=mat_idx)

        # Vertical pickets positioned strictly on the visitor side of the rails (+0.031 m offset -> 0 overlap!)
        n_slats = max(2, int(clear_L / slat_pitch))
        step = clear_L / (n_slats + 1)
        slat_h = height - 0.06
        for k in range(1, n_slats + 1):
            dist = -0.5 * clear_L + k * step
            sx = mx + ux * dist + nx * 0.031
            sy = my + uy * dist + ny * 0.031
            _add_box(bm, Vector((sx, sy, z_floor + 0.03 + slat_h * 0.5)), (slat_w, slat_t, slat_h), rot_z=ang, mat_idx=mat_idx)


def _trim_run_end_to_round(polyline: list[tuple[float, float]], part: str, post_w: float, clear: float = 0.004) -> list[tuple[float, float]]:
    """Shorten a fence run so its last (axis-aligned, square) post stands `clear` outside a round part, measured on its built mesh."""
    ob = bpy.data.objects[part]
    if ob.parent is not None:
        raise RuntimeError(f"{part}: expected an unparented world-space part")
    pts = [ob.matrix_basis @ v.co for v in ob.data.vertices]
    c = Vector((0.5 * (min(p.x for p in pts) + max(p.x for p in pts)), 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))))
    radius = max(math.hypot(p.x - c.x, p.y - c.y) for p in pts)
    a, b = Vector(polyline[-2]), Vector(polyline[-1])
    run, d = (b - a).length, (b - a).normalized()
    t = run
    while t > 0.0:
        p = a + d * t
        to_c = (c - p).normalized()
        if (p - c).length >= radius + post_w * 0.5 * (abs(to_c.x) + abs(to_c.y)) + clear:
            break
        t -= 0.001
    if t <= post_w:
        raise RuntimeError(f"fence run ends deep inside {part}: nothing is left of its last segment")
    end = a + d * t
    return polyline[:-1] + [(end.x, end.y)]


def _trim_run_start_clear_of(polyline: list[tuple[float, float]], part: str, post_w: float, z0: float, z1: float,
                             clear: float = 0.004) -> list[tuple[float, float]]:
    """Shorten a fence run's first segment so its first (axis-aligned, square) post stops `clear` short of the built part: the post
    is walked from the segment's far end toward the start until its box first touches the part's mesh."""
    ob = bpy.data.objects[part]
    if ob.parent is not None:
        raise RuntimeError(f"{part}: expected an unparented world-space part")
    tree = BVHTree.FromPolygons([ob.matrix_basis @ v.co for v in ob.data.vertices], [list(p.vertices) for p in ob.data.polygons])
    a, b = Vector(polyline[1]), Vector(polyline[0])
    run, d = (b - a).length, (b - a).normalized()
    h = post_w * 0.5 + clear
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]

    def touches(t: float) -> bool:
        c = a + d * t
        corners = [Vector((c.x + sx * h, c.y + sy * h, z)) for z in (z0, z1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return bool(tree.overlap(BVHTree.FromPolygons(corners, faces)))

    if touches(0.0):
        raise RuntimeError(f"fence: the second post already touches {part}")
    t = 0.0
    while t < run and not touches(min(t + 0.002, run)):
        t = min(t + 0.002, run)
    if t <= post_w:
        raise RuntimeError(f"fence run starts deep inside {part}: nothing is left of its first segment")
    start = a + d * t
    return [(start.x, start.y)] + polyline[1:]


def _solids_in_box(obj: bpy.types.Object, lo: tuple, hi: tuple) -> list[list[tuple]]:
    """The separate solids of a built mesh whose bounds reach into the box lo..hi, each as its edges in world space."""
    co = [obj.matrix_world @ v.co for v in obj.data.vertices]
    parent = list(range(len(co)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple, int] = {}
    for i, v in enumerate(co):  # weld split corners (0.2 mm), as the connectivity check does
        j = first.setdefault((round(v.x * 5000), round(v.y * 5000), round(v.z * 5000)), i)
        if j != i:
            parent[find(i)] = find(j)
    for poly in obj.data.polygons:
        for i in poly.vertices[1:]:
            parent[find(i)] = find(poly.vertices[0])
    solids: dict[int, list[tuple]] = {}
    for edge in obj.data.edges:
        a, b = edge.vertices
        solids.setdefault(find(a), []).append((tuple(co[a]), tuple(co[b])))
    return [s for s in solids.values()
            if all(min(p[k] for e in s for p in e) <= hi[k] and max(p[k] for e in s for p in e) >= lo[k] for k in range(3))]


def _sweep_of(obj: bpy.types.Object, z0: float, z1: float) -> tuple[float, float, float]:
    """(x, y, radius) swept between heights z0 and z1 by a part that turns about its own vertical axis."""
    axis = obj.matrix_world.translation
    radius, stack = 0.0, [obj]
    while stack:
        o = stack.pop()
        stack += [c for c in o.children if not c.name.startswith(("part:", "obj:", "cloth:"))]
        if o.type != "MESH":
            continue
        for v in o.data.vertices:
            p = o.matrix_world @ v.co
            if z0 <= p.z <= z1:
                radius = max(radius, math.hypot(p.x - axis.x, p.y - axis.y))
    return axis.x, axis.y, radius


def _create_group_parent(
    part_id: str,
    parent: bpy.types.Object | None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create the `part:<part_id>` group empty carrying all contract metadata; placed objects attach as `obj:*` children."""
    name = f"part:{part_id}"
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = "PLAIN_AXES"
    ob.empty_display_size = 0.25
    collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    meta = PROPS_METADATA[part_id]
    ob["nl"] = meta["nl"]
    ob["en"] = meta["en"]
    ob["what"] = meta["what"]
    ob["dims"] = meta["dims"]
    ob["confidence"] = meta["confidence"]
    return ob


def _finalize_obj(
    obj_id: str,
    bm: bmesh.types.BMesh,
    mats_and_scales: list[tuple[bpy.types.Material, list[float]]],
    origin: Vector,
    yaw_rad: float,
    group_parent: bpy.types.Object,
    collection: bpy.types.Collection,
    recalc_normals: bool = True,
) -> bpy.types.Object:
    """Finalize one individually placed `obj:<obj_id>` mesh child under `group_parent` (recalc_normals=False keeps the
    winding of an open sheet that is already wound outward).

    Transforms world-built BMesh vertices into the object's local frame so:
      - origin sits on the floor footprint center or wall hanging point,
      - local +Z is up in Blender (exports as local +Y up in glTF),
      - local -Y faces the meaningful front direction (exports as local +Z front in glTF),
      - only material slots actually referenced by faces are emitted on the mesh.
    """
    inv_mx = Matrix.Rotation(-yaw_rad, 4, "Z") @ Matrix.Translation(-origin)
    bmesh.ops.transform(bm, matrix=inv_mx, verts=bm.verts)
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Compact AND deduplicate material slots (by Blender material identity) so no mesh exports duplicate material primitives
    used = sorted({f.material_index for f in bm.faces})
    remap: dict[int, int] = {}
    used_mats: list[tuple[bpy.types.Material, list[float]]] = []
    seen_mat: dict[str, int] = {}
    for old_i in used:
        mat, sc = mats_and_scales[old_i]
        mkey = mat.name
        if mkey not in seen_mat:
            seen_mat[mkey] = len(used_mats)
            used_mats.append((mat, sc))
        remap[old_i] = seen_mat[mkey]
    for f in bm.faces:
        f.material_index = remap[f.material_index]

    _write_face_plane_tile_uvs(bm, [sc for _, sc in used_mats])

    name = f"obj:{obj_id}"
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for mat, _ in used_mats:
        mesh.materials.append(mat)
    mesh.update()

    ob = bpy.data.objects.new(name, mesh)
    ob.location = origin
    ob.rotation_euler = (0.0, 0.0, yaw_rad)
    collection.objects.link(ob)
    ob.parent = group_parent
    return ob


def _yaw_for_front(front_xy: Vector) -> float:
    """Return Blender Z-yaw so local -Y (glTF +Z) points along `front_xy`."""
    # Local -Y rotated by yaw around Z is (sin(yaw), -cos(yaw))
    return math.atan2(front_xy.x, -front_xy.y)


def export_props_content(out_path: Path | None = None) -> Path:
    """Write machine-readable EN/NL content entries + ready-to-paste parts.ts lines."""
    p = out_path or (ASSETS_MAT / "props_content.json")
    ts_lines = []
    for pid, m in PROPS_METADATA.items():
        ts_lines.append(
            f'part("{pid}", "{m["nl"]}", "{m["en"]}", "{m["section"]}",\n'
            f'  "{m["what"]}",\n'
            f'  "{m["location"]}",\n'
            f'  [modelNumber("{pid}", "{m["fact_label"]}", {m["fact_value"]}, "{m["fact_unit"]}", "{m["fact_excerpt"]}")], building);'
        )
    doc = {
        "about": "WP-25 footage-derived interior props EN/NL content entries (matching app/src/content/parts.ts & parts.test.ts).",
        "hook": "from props.props import build_props; build_props(V, parent=None, materials=None, resolution='2k')",
        "parts": PROPS_METADATA,
        "parts_ts_snippet": "\n".join(ts_lines),
    }
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return p


def build_props(
    V: dict[str, Any] | None = None,
    parent: bpy.types.Object | None = None,
    materials: dict[str, bpy.types.Material] | None = None,
    resolution: str = "2k",
    collection: bpy.types.Collection | None = None,
) -> dict[str, bpy.types.Object]:
    """Build all 8 WP-25 footage-derived interior props and link them into the Blender scene."""
    if V is None:
        dims_doc = json.loads((ROOT / "blender" / "dimensions.json").read_text())
        V = {k: v["value"] for k, v in dims_doc["dims"].items()}

    col = collection or bpy.context.scene.collection

    # Ensure all catalog PBR materials with glTF extras.library + uv_scale_m
    m_oak = _ensure_catalog_material("weathered-oak", "chalk-dusted", resolution, materials, "weathered-oak/chalk-dusted")
    m_iron = _ensure_catalog_material("wrought-iron", "default", resolution, materials, "wrought-iron/default")
    m_rope = _ensure_catalog_material("rope", "indoor", resolution, materials, "rope/indoor")
    m_green = _ensure_catalog_material("ext-mill-paint", "zaans-green", resolution, materials, "ext-mill-paint/zaans-green")
    m_white = _ensure_catalog_material("ext-mill-paint", "rail-white", resolution, materials, "ext-mill-paint/rail-white")
    m_sail_w = _ensure_catalog_material("sail-lattice-wood", "default", resolution, materials, "sail-lattice-wood/default")
    m_yellow = _ensure_catalog_material("mill-props", "apron-yellow", resolution, materials, "mill-props/apron-yellow")
    m_grey = _ensure_catalog_material("mill-props", "apron-grey", resolution, materials, "mill-props/apron-grey")  # red lantern's screws and flex
    m_red = _ensure_catalog_material("mill-props", "red-enamel", resolution, materials, "mill-props/red-enamel")
    m_hood_grey = _ensure_catalog_material("mill-props", "hood-grey", resolution, materials, "mill-props/hood-grey")
    m_hood_yellow = _ensure_catalog_material("mill-props", "hood-yellow", resolution, materials, "mill-props/hood-yellow")
    m_seam = _ensure_catalog_material("cast-iron", "default", resolution, materials, "cast-iron/default")
    m_garland = _ensure_catalog_material("mill-props", "holiday-garland", resolution, materials)
    m_south_cab = _ensure_catalog_material("mill-signage", "gf-displays-atlas", resolution, materials, chart_uv=True)
    m_east_ne = m_south_cab
    m_lamp_gl = _ensure_catalog_material("runner-lamp", "glass", resolution, materials)
    m_red_acc = _ensure_catalog_material("ext-mill-paint", "wheel-red", resolution, materials)
    m_grn_lt = _ensure_catalog_material("ext-mill-paint", "skirt-green", resolution, materials)
    from mill import drive_wall as DW, v4
    from mill.geom import grain_uvs
    from mill.shell import Shell
    from props import drive_fence, hood_shape as HS
    from props.displays import add_fire_bucket, build_ground_and_drive_displays
    from props.spindle_hood import add_hood

    # Floor heights from dimensions.json (respect stage-relative floors.rel_stage if present)
    floors_z = dict(V.get("floors.z", {"floor-0": 0.0, "floor-1": 3.7}))
    if "floors.rel_stage" in V and "octagon.stage_z" in V:
        zs_p = float(V["octagon.stage_z"])
        for fk_p, dz_p in V["floors.rel_stage"].items():
            floors_z[fk_p] = round(zs_p + float(dz_p), 4)
    z0_raw = float(floors_z.get("floor-0", 0.0))
    z1_raw = float(floors_z.get("floor-1", 3.7))
    z0 = z0_raw + 0.005  # +5 mm clear of floor-0 top
    z1 = z1_raw + 0.005  # +5 mm clear of floor-1 top

    created: dict[str, bpy.types.Object] = {}
    sh = Shell(V)           # the leaning outer wall (drive floor and up)

    # Base octagon wall frames (part:base inner flats face rot + k*45 deg = 24.6 + k*45 deg, inner apothem = 3.870 m!)
    base_inner_r = 3.785
    oct_rot_deg = float(V.get("octagon.rotation_deg", 24.6))

    def _base_flat(k: int) -> tuple[Vector, Vector, Vector]:
        """Return (flat_inner_center, inward_normal, ccw_tangent) for part:base flat k (k=0 ENE 24.6 deg)."""
        ang = math.radians(oct_rot_deg + k * 45.0)
        out_n = Vector((math.cos(ang), math.sin(ang), 0.0))
        in_n = -out_n
        tang = Vector((-out_n.y, out_n.x, 0.0))  # CCW tangent (pointing NNW on flat 0 ENE)
        return out_n * base_inner_r, in_n, tang

    # 1-2. part:spindle-wrap-s/-n -> obj:spindle-wrap-*-1: the two-tier coated-canvas hoods filmed on the stone spindles
    #    (props/hood_shape.py, measured on IMG_2052), put on each built spindle's own faces and parented to it, so they
    #    turn with it.
    bpy.context.view_layer.update()
    for side, hood in (("s", HS.SOUTH), ("n", HS.NORTH)):
        spindle = bpy.data.objects.get(f"part:spindle-{side}")
        if spindle is None:
            raise RuntimeError(f"build_props: part:spindle-{side} must be built before its hood")
        mw = spindle.matrix_world.copy()
        axis = mw.translation
        x_axis = mw.to_3x3() @ Vector((1.0, 0.0, 0.0))
        face0 = math.radians(HS.face0_deg(hood, math.degrees(math.atan2(x_axis.y, x_axis.x))))
        group = _create_group_parent(f"spindle-wrap-{side}", spindle, col)
        group.matrix_parent_inverse = Matrix.Identity(4)
        group.matrix_basis = mw.inverted()
        bm = bmesh.new()
        add_hood(bm, hood, (axis.x, axis.y), face0, float(V["spindles.section"]) / 2, z1_raw,
                 {"grey": 0, "yellow": 1, "snap": 2, "snap-lower": 2, "eyelet": 3, "seam": 4})
        # the north seam's edge reads as a neutral dark line (f1243, f1668), not as rust
        seam_mat = [m_seam] if hood.get("dark_edge") else []
        _finalize_obj(f"spindle-wrap-{side}-1", bm, [m_hood_grey, m_hood_yellow, m_white, m_iron, *seam_mat],
                      Vector((axis.x, axis.y, v4.on_floor(hood["tiers"][0][0], z1_raw))), 0.0, group, col,
                      recalc_normals=False)
        created[f"spindle-wrap-{side}"] = group

    # -------------------------------------------------------------------------
    # 3. part:drive-fence -> the drive floor's pit enclosure as filmed on IMG_2052 (picket boards on three rails, small
    #    posts and their foot struts, the braced south gate, the sloping rail beside the south spindle), built by
    #    props/drive_fence.py from measured/drive-fence.json. drive-fence-1 is the south side with the gate, -2 the
    #    north-east, -3 the west and north-west.
    # -------------------------------------------------------------------------
    g_df = _create_group_parent("drive-fence", parent, col)
    beam = bpy.data.objects.get("part:spoorbalk")
    if beam is None:
        raise RuntimeError("build_props: part:spoorbalk must be built before the drive fence (a rail rests on it)")
    down = beam.matrix_world.inverted()
    hit, seat, _, _ = beam.ray_cast(down @ Vector((0.53, -0.985, 20.0)), down.to_3x3() @ Vector((0.0, 0.0, -1.0)))
    if not hit:
        raise RuntimeError("build_props: no part:spoorbalk under the foot of the drive fence's sloping rail")
    base = bpy.data.objects.get("part:base")
    if base is None:
        raise RuntimeError("build_props: part:base must be built before the drive fence (it ends on the building)")
    bpy.context.view_layer.update()
    fence_notes: list[str] = []
    near = ((-4.6, -2.6, z1_raw + 0.003), (1.9, 2.9, z1_raw + 1.2))
    # TEMPORARY (the review, 7 Dec 2026): the OLD stage-door stair is not where the real one is, and it passes through
    # the fence as filmed. Until the stage-door work's measured stair replaces it, the fence's rails, posts and pickets are cut
    # clear of it (drive_fence.STAIR_GAP). the fix work removes this in the same pass that sees the clash gate read 0 with
    # the full fence.
    old_stair = bpy.data.objects.get("obj:stair-1-2-stage-door")
    spindles = [bpy.data.objects.get(f"part:spindle-{side}") for side in ("s", "n")]
    if None in spindles:
        raise RuntimeError("build_props: the stone spindles must be built before the drive fence (it clears their sweep)")
    fence = drive_fence.build(floor_z=z1_raw, seat_z=(beam.matrix_world @ seat).z,
                              wall_r=sh.r_in,
                              wall_rot_deg=float(V["octagon.rotation_deg"]), notes=fence_notes,
                              building=_solids_in_box(base, *near),
                              temporary=_solids_in_box(old_stair, *near) if old_stair else (),
                              sweeps=[_sweep_of(sp, z1_raw, near[1][2]) for sp in spindles])
    for part_no, solids in sorted(fence.items()):
        bm = bmesh.new()
        uv, metric = bm.loops.layers.uv.new("UVMap"), bm.faces.layers.int.new("cyl_uv")
        for verts, faces, mat in solids:
            bv = [bm.verts.new(Vector(v)) for v in verts]
            # Metre UVs with the grain along each face's longest edge: boards, posts and rails each along their own run.
            for face, st in zip(faces, grain_uvs(verts, faces)):
                f = bm.faces.new([bv[i] for i in face])
                f.material_index = {"oak": 0, "latch": 1}[mat]
                f[metric] = 1
                for loop, at in zip(f.loops, st):
                    loop[uv].uv = at
        xs, ys = [v.co.x for v in bm.verts], [v.co.y for v in bm.verts]
        centre = Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, z1_raw))
        _finalize_obj(f"drive-fence-{part_no}", bm, [m_oak, m_sail_w], centre,
                      _yaw_for_front(Vector((centre.x, centre.y, 0.0))), g_df, col)
    for note in fence_notes:
        print("drive-fence:", note)
    created["drive-fence"] = g_df

    # -------------------------------------------------------------------------
    # 4. part:drive-barrels -> individual obj:* nodes triangulated across df-2052-barrels, IMG_2037,
    #    df-2052-fence-ne, df-2052-fence-nw, df-2052-wrap-s, df-2052-cam-w:
    #    - obj:drive-barrel-1..6: 6 bottom-tier Dutch pigment kegs against ENE flat 0 under panorama board
    #    - obj:drive-barrel-7..9: 3 top-tier pigment kegs (Kalk rood licht, Geel oker citroen, Kalkgroen)
    #    - obj:drive-barrel-10: SE corner standing oak barrel under SE extinguisher (IMG_2037)
    #    - obj:drive-extinguisher-1 (SE post) & obj:drive-extinguisher-2 (NE post)
    #    - obj:drive-hose-reel-1: low SE wall red fire hose reel (df-2052-wrap-s & df-2052-cam-w)
    #    - obj:drive-cabinet-1: green-framed glass pigment-jar display cabinet on ENE flat 0
    #    - obj:drive-clog-1 (pair of yellow Dutch clogs), obj:drive-dustpan-1, obj:drive-broom-1, obj:drive-wall-rope-1
    # -------------------------------------------------------------------------
    g_db = _create_group_parent("drive-barrels", parent, col)
    db_mats = [m_oak, m_iron, m_green, m_red, m_yellow, m_rope, m_white]
    c0, in0, t0 = _base_flat(0)  # ENE flat (24.6 deg)
    c6, in6, t6 = _base_flat(6)  # SSE flat
    c7, in7, t7 = _base_flat(7)  # ESE flat
    yaw0 = _yaw_for_front(in0)
    yaw6 = _yaw_for_front(in6)
    yaw7 = _yaw_for_front(in7)
    ang0 = math.atan2(t0.y, t0.x)
    out0 = -in0

    # R11-verified (22.5 deg) basis for barrels 1..9, cabinet, extinguisher-2, dustpan, broom & wall-rope
    # so every photo-picked drive prop keeps 0.0 cm world placement & zero AABB shift (wall pegs live on part:base!)
    def _base_flat_r11(k: int) -> tuple[Vector, Vector, Vector]:
        ang = math.radians(22.5 + k * 45.0)
        on = Vector((math.cos(ang), math.sin(ang), 0.0))
        return on * base_inner_r, -on, Vector((-on.y, on.x, 0.0))

    c0_r11, in0_r11, t0_r11 = _base_flat_r11(0)
    c7_r11, in7_r11, t7_r11 = _base_flat_r11(7)
    out0_r11 = -in0_r11
    yaw0_r11 = _yaw_for_front(in0_r11)
    yaw7_r11 = _yaw_for_front(in7_r11)
    ang0_r11 = math.atan2(t0_r11.y, t0_r11.x)

    # Six kegs on the floor under the panorama board and three on their lids. (index, band): Venetiaans rood, Omber
    # ongebrand, Lak rood, ...aarde, the white-banded and the dark keg by the stair; on top Kalk rood licht, Geel oker
    # citroen, Kalkgroen.
    bands = (3, None, None, None, 6, None, None, 4, 2)
    # where the walk shows them (release 13: measured on f1356 / f1368, mill/entry.py), moved only as far as the wall
    # requires: the boards and their studs at each tier's upper hoop, the leaning corner posts at the upper lids
    from mill import entry as ENT
    G_kg = ENT.load_geom()
    r_kg, h_kg = G_kg["barrels"]["r"], G_kg["barrels"]["h"]
    z_lids = z1 + 2 * h_kg + 0.003
    into = lambda a: -Vector((math.cos(a), math.sin(a)))
    posts = [([Vector(p[:2]) for p in sh.post_section_at(k, z_lids)], into(sh.corner_angle(k))) for k in range(8)]
    # the iron box displays.py hangs on flat 7 (drive-coverage-props-1: 0.20 along it, 0.16 deep)
    iron_box = ([Vector(sh.point(7, s, z1_raw + 0.87, -d)[:2])
                 for s, d in ((-1.15, 0.162), (-0.95, 0.162), (-0.95, 0.0), (-1.15, 0.0))], into(sh.bearing(7)))

    def keg_wall(z):
        studs = []
        for key, spec in DW.DATA["timber"].items():                   # the surveyed studs on the walls behind them
            for stud in spec.get("studs", []):
                if stud.get("from"):
                    continue                                          # (a king stud starts above the rail)
                flat = int(key)
                s_c = DW.local(sh, flat, stud["at"])[0]
                h, (d0, d1) = stud["width"] / 2, stud["room_d"]
                studs.append(([Vector(sh.point(flat, s, z, -d)[:2])
                               for s, d in ((s_c - h, d1), (s_c + h, d1), (s_c + h, d0), (s_c - h, d0))],
                              into(sh.bearing(flat))))
        return sh.r_in(z), posts + studs + [iron_box]

    # each tier is held at the top of its upper belly hoop (0.69 of the keg, _add_barrel): the leaning boards come
    # nearest the keg there, as above it the staves draw in faster than the wall does
    z_hoop = 0.69 * h_kg + 0.012
    floor_xy, upper_xy, pushed = ENT.kegs(G_kg, sh.rot, keg_wall(z1 + z_hoop), keg_wall(z1 + h_kg + 0.003 + z_hoop))
    print(f"drive barrels: at most {100 * pushed:.0f} cm off their measured places (the model's wall, posts, iron box)")
    seats = [(p.x, p.y, z1) for p in floor_xy] + [(p.x, p.y, z1 + h_kg + 0.003) for p in upper_xy]
    for b_idx, (seat, b_band) in enumerate(zip(seats, bands), 1):
        bm = bmesh.new()
        pb = Vector(seat)
        # (r_kg is what the frames show: the hoops' outside; the end hoops' stave radius is 11 mm less)
        r_staves = r_kg - 0.011
        _add_barrel(bm, pb, radius=r_staves, height=h_kg, wood_idx=0, iron_idx=1, band_idx=b_band,
                    lid_scale=0.88 * r_kg / r_staves)
        _finalize_obj(f"drive-barrel-{b_idx}", bm, db_mats, pb, yaw0_r11, g_db, col)

    # obj:drive-extinguisher-1: the red fire bucket on the SE corner post at its measured height and place across the
    # post (drive-wall.json), 4 mm in front of the post face, hung by its bail from an iron hook out of the post
    bm = bmesh.new()
    k_e1, _, v_e1, z_e1 = DW.post_item(sh, "drive-extinguisher-1")
    a_e1 = sh.corner_angle(k_e1)
    u_e1 = sh.post_inner_r(z_e1 + 0.14, k_e1) - 0.135 - 0.004
    ext1 = Vector(sh.radial(k_e1, u_e1, v_e1, z_e1))
    in_e1 = Vector((-math.cos(a_e1), -math.sin(a_e1), 0.0))
    add_fire_bucket(bm, ext1, in_e1, mat_red=3, mat_iron=1, add_tube_fn=_add_closed_tube)
    z_hook = z_e1 + 0.293 + 0.012                            # the bail's top is 0.293 above the bucket's centre
    u_wall = sh.post_inner_r(z_hook + 0.006, k_e1) - 0.001
    _add_box(bm, Vector(sh.radial(k_e1, (u_wall + u_e1 - 0.018) / 2, v_e1, z_hook)), (u_wall - u_e1 + 0.018, 0.024, 0.012),
             rot_z=a_e1, mat_idx=1)
    _add_box(bm, Vector(sh.radial(k_e1, u_e1 - 0.014, v_e1, z_hook - 0.0165)), (0.008, 0.024, 0.021), rot_z=a_e1, mat_idx=1)
    _finalize_obj("drive-extinguisher-1", bm, db_mats, ext1, _yaw_for_front(in_e1), g_db, col)

    # obj:drive-extinguisher-2: the red fire extinguisher on the NE corner post, at its measured place (drive-wall.json)
    bm = bmesh.new()
    k_e2, u_e2, v_e2, z_e2 = DW.post_item(sh, "drive-extinguisher-2")
    ext2 = Vector(sh.radial(k_e2, u_e2, v_e2, z_e2))
    u_a, u_b = u_e2 + 0.081, sh.post_inner_r(z_e2 + 0.19, k_e2) - 0.001
    _add_box(bm, Vector(sh.radial(k_e2, (u_a + u_b) / 2, v_e2, z_e2 + 0.15)), (u_b - u_a, 0.06, 0.08),
             rot_z=sh.corner_angle(k_e2), mat_idx=1)        # the bracket on the post
    _add_cylinder(bm, ext2, r_bot=0.080, r_top=0.080, height=0.50, segs=16, mat_idx=3)
    _add_cylinder(bm, ext2 + Vector((0.0, 0.0, 0.281)), r_bot=0.038, r_top=0.024, height=0.052, segs=12, mat_idx=1)
    _add_closed_tube(
        bm,
        [ext2 + Vector((-0.042, 0.0, 0.297)), ext2 + Vector((-0.108, 0.01, 0.280)), ext2 + Vector((-0.118, 0.02, 0.18)), ext2 + Vector((-0.118, 0.03, -0.10)), ext2 + Vector((-0.108, 0.02, -0.21))],
        radius=0.010, segs=8, mat_idx=1,
    )
    _finalize_obj("drive-extinguisher-2", bm, db_mats, ext2, _yaw_for_front(-Vector((ext2.x, ext2.y, 0.0))), g_db, col)

    # obj:drive-hose-reel-1: the low red hose reel on flat 5 at its measured place, on a mounting plate off the boards
    bm = bmesh.new()
    it_h = DW.item("drive-hose-reel-1")
    s_h, z_h, d_h = DW.local(sh, it_h["flat"], it_h["centre"])
    n_h, t_h = Vector(sh.normal(it_h["flat"])), Vector(sh.tangent(it_h["flat"]))
    hr_c = Vector(sh.point(it_h["flat"], s_h, z_h, -d_h))
    _add_fire_hose_reel(bm, hr_c, -n_h, mat_red=3, mat_iron=1, mat_hub=4, radius=0.24)
    d_a, d_b = d_h - 0.070, sh.r_in(z_h) - sh.r_in(z_h + 0.07) + 0.001      # room depths: reel's back, boards
    _add_box(bm, Vector(sh.point(it_h["flat"], s_h, z_h, -(d_a + d_b) / 2)), (0.14, d_a - d_b, 0.14),
             rot_z=math.atan2(t_h.y, t_h.x), mat_idx=1)
    _finalize_obj("drive-hose-reel-1", bm, db_mats, hr_c, _yaw_for_front(-n_h), g_db, col)


    # obj:drive-wall-rope-1: the white rope tied round the roped ladder, sagging to an iron eye on the SE corner post, its
    # end hanging below (release 13, measured on the walk IMG_2052; the points live in mill/entry.py's spec).
    bm = bmesh.new()
    corner_az = 90.0 - math.degrees(sh.corner_angle(6))                 # the SE corner post
    ropes, knots, irons, eye = ENT.rope_paths(ENT.load_geom(), corner_az, lambda z: sh.post_inner_r(z, 6), sh.post_w / 2)
    for pts, r, closed in ropes:
        _add_closed_tube(bm, pts, radius=r, segs=8, mat_idx=5, closed_loop=closed)
    for c, r in knots:
        verts, faces = ENT.ball_mesh(c, r)
        bv = [bm.verts.new(p) for p in verts]
        for f in faces:
            bm.faces.new([bv[i] for i in f]).material_index = 5
    for pts, r, closed in irons:
        _add_closed_tube(bm, pts, radius=r, segs=6, mat_idx=1, closed_loop=closed)
    _finalize_obj("drive-wall-rope-1", bm, db_mats, eye, _yaw_for_front(-ENT.hdir(corner_az)), g_db, col)
    created["drive-barrels"] = g_db

    # -------------------------------------------------------------------------
    # 5. part:cap-model -> obj:cap-model-1 (triangulated from canonical gf-2053-kap-machine & f1554!)
    # -------------------------------------------------------------------------
    g_cm = _create_group_parent("cap-model", parent, col)
    bm = bmesh.new()
    mx0, my0 = -2.00, -0.92
    yaw_m = math.radians(335.0)
    fwd = Vector((math.cos(yaw_m), math.sin(yaw_m), 0.0))
    side = Vector((math.sin(yaw_m), -math.cos(yaw_m), 0.0))
    up = Vector((0.0, 0.0, 1.0))

    def _cap_pt(f: float, s: float, z: float) -> Vector:
        return Vector((mx0, my0, z)) + fwd * f + side * s

    def _cap_box(f: float, s: float, z: float, df: float, ds: float, dz: float, mat_idx: int, tilt_y: float = 0.0) -> None:
        _add_box(bm, _cap_pt(f, s, z), (df, ds, dz), rot_euler=(0.0, tilt_y, yaw_m), mat_idx=mat_idx)

    _cap_box(0.0, 0.0, z0 + 0.015, 0.30, 0.30, 0.030, mat_idx=0)
    _add_closed_tube(bm, [_cap_pt(0.0, 0.044, z0 + 0.195), _cap_pt(0.0, 0.132, z0 + 0.046)], radius=0.018, segs=4, mat_idx=0)
    _add_closed_tube(bm, [_cap_pt(0.0, 0.058, z0 + 0.222), _cap_pt(0.0, 0.146, z0 + 0.073)], radius=0.005, segs=4, mat_idx=1)
    _cap_box(0.0, 0.0, z0 + 0.597, 0.068, 0.068, 1.122, mat_idx=0)
    rope_ring = [_cap_pt(0.061 * math.cos(2 * math.pi * k / 24), 0.061 * math.sin(2 * math.pi * k / 24), z0 + 0.78) for k in range(24)]
    _add_closed_tube(bm, rope_ring, radius=0.011, segs=6, mat_idx=5, closed_loop=True)
    for sb in (-0.072, 0.072):
        _cap_box(0.0, sb, z0 + 1.174, 0.24, 0.026, 0.022, mat_idx=2)
    z_st = z0 + 1.202
    _add_cylinder(bm, Vector((mx0, my0, z_st)), r_bot=0.195, r_top=0.195, height=0.024, segs=8, mat_idx=0)
    for s in range(8):
        a = yaw_m + 2.0 * math.pi * s / 8.0 + math.pi / 8.0
        p0 = Vector((mx0 + 0.162 * math.cos(a), my0 + 0.162 * math.sin(a), z_st + 0.018))
        p1 = Vector((mx0 + 0.136 * math.cos(a), my0 + 0.136 * math.sin(a), z_st + 0.200))
        _add_closed_tube(bm, [p0, p1], radius=0.010, segs=4, mat_idx=0)
    _cap_box(0.015, 0.0, z_st + 0.095, 0.120, 0.018, 0.020, mat_idx=2)
    _cap_box(-0.072, 0.0, z_st + 0.095, 0.036, 0.030, 0.040, mat_idx=1)
    _add_closed_tube(bm, [_cap_pt(0.015, 0.0, z_st + 0.110), _cap_pt(0.015, 0.0, z_st + 0.203)], radius=0.005, segs=6, mat_idx=2)
    _add_hollow_ring(bm, Vector((mx0, my0, z_st + 0.224)), r_in=0.118, r_out=0.148, height=0.032, segs=8, mat_idx=1)
    _add_hollow_ring(bm, Vector((mx0, my0, z_st + 0.258)), r_in=0.095, r_out=0.154, height=0.022, segs=8, mat_idx=0)
    _cap_box(0.132, 0.0, z_st + 0.298, 0.026, 0.160, 0.044, mat_idx=0)
    for pf, ps, ph in (
        (0.098, -0.076, 0.125),
        (0.098, 0.084, 0.155),
        (-0.108, -0.074, 0.115),
        (-0.108, 0.080, 0.135),
    ):
        _cap_box(pf, ps, z_st + 0.274 + ph * 0.5, 0.018, 0.018, ph, mat_idx=1)
    _cap_box(-0.005, -0.082, z_st + 0.288, 0.175, 0.016, 0.024, mat_idx=1)
    _cap_box(-0.108, 0.0, z_st + 0.342, 0.016, 0.132, 0.020, mat_idx=1)
    _cap_box(0.005, 0.084, z_st + 0.288, 0.150, 0.016, 0.024, mat_idx=1)
    arch_pts = [_cap_pt(0.002, 0.072 * math.cos(math.radians(15.0 + 150.0 * k / 8.0)), z_st + 0.312 + 0.130 * math.sin(math.radians(15.0 + 150.0 * k / 8.0))) for k in range(9)]
    _add_closed_tube(bm, arch_pts, radius=0.010, segs=6, mat_idx=2)
    bw_c = _cap_pt(0.042, 0.0, z_st + 0.382)
    bw_pts = [bw_c + side * (0.068 * math.cos(2 * math.pi * k / 16)) + up * (0.068 * math.sin(2 * math.pi * k / 16)) for k in range(16)]
    _add_closed_tube(bm, bw_pts, radius=0.011, segs=6, mat_idx=0, closed_loop=True)
    for k in range(2):
        ak = math.radians(45.0 + 90.0 * k)
        d_sp = side * math.cos(ak) + up * math.sin(ak)
        _add_closed_tube(bm, [bw_c - d_sp * 0.062, bw_c + d_sp * 0.062], radius=0.008, segs=4, mat_idx=0)
    _add_closed_tube(bm, [_cap_pt(-0.050, 0.0, z_st + 0.374), _cap_pt(0.024, 0.0, z_st + 0.380)], radius=0.014, segs=8, mat_idx=2)
    _add_closed_tube(bm, [_cap_pt(0.060, 0.0, z_st + 0.385), _cap_pt(0.141, 0.0, z_st + 0.394)], radius=0.014, segs=8, mat_idx=2)
    for s_off, z_off, tilt_r in ((0.0, 0.467, 0.0), (-0.064, 0.458, 0.48), (-0.112, 0.418, 1.05)):
        _add_box(bm, _cap_pt(-0.005, s_off, z_st + z_off), (0.22, 0.062, 0.016), rot_euler=(tilt_r, math.radians(-10.0), yaw_m), mat_idx=0)
    roof_trim = [_cap_pt(-0.095 + 0.185 * t, 0.056, z_st + 0.428 + 0.036 * math.sin(math.pi * t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    _add_closed_tube(bm, roof_trim, radius=0.007, segs=6, mat_idx=1)
    for sb in (-0.036, 0.036):
        _cap_box(-0.165, sb, z_st + 0.292, 0.088, 0.018, 0.022, mat_idx=2)
        _cap_box(-0.222, sb, z_st + 0.292, 0.016, 0.020, 0.024, mat_idx=3)
    _cap_box(-0.185, 0.0, z_st + 0.348, 0.120, 0.012, 0.012, mat_idx=1)
    hub = _cap_pt(0.168, 0.0, z_st + 0.400)
    _add_box(bm, hub, (0.040, 0.046, 0.046), rot_euler=(0.0, math.radians(-10.0), yaw_m), mat_idx=0)
    _add_box(bm, hub + fwd * 0.029, (0.006, 0.034, 0.034), rot_euler=(math.radians(45.0), math.radians(-10.0), yaw_m), mat_idx=3)
    _add_box(bm, hub + fwd * 0.038, (0.005, 0.018, 0.018), rot_euler=(math.radians(45.0), math.radians(-10.0), yaw_m), mat_idx=1)
    sail_n = (fwd + up * 0.16).normalized()
    u_s = sail_n.cross(up).normalized()
    v_s = sail_n.cross(u_s).normalized()
    for k in range(4):
        ang_k = math.radians(42.0 + 90.0 * k)
        d_arm = u_s * math.cos(ang_k) + v_s * math.sin(ang_k)
        _add_closed_tube(bm, [hub + sail_n * 0.004 + d_arm * 0.038, hub + sail_n * 0.004 + d_arm * 0.185], radius=0.008, segs=4, mat_idx=4)
    _finalize_obj("cap-model-1", bm, [m_green, m_white, m_sail_w, m_red, m_iron, m_rope], Vector((mx0, my0, z0)), _yaw_for_front(side), g_cm, col)
    created["cap-model"] = g_cm

    # -------------------------------------------------------------------------
    # 6. part:kapperij-ropes -> obj:kapperij-rope-1 (back-projected from canonical f001629 onto kapperij front plane:
    #    thin ~1.7 cm white sagging catenary loops over the left cheek-post peg, knotted in front of chisel-3, rising to ceiling!)
    # -------------------------------------------------------------------------
    g_kr = _create_group_parent("kapperij-ropes", parent, col)
    bm = bmesh.new()
    # Strand A (steepest upper-left diagonal catenary from left peg -> up-right to upper beam/ceiling)
    strand_a = [
        Vector((-3.688, -1.176, 1.445)),
        Vector((-3.584, -1.130, 1.458)),
        Vector((-3.472, -1.081, 1.543)),
        Vector((-3.377, -1.040, 1.705)),
        Vector((-3.291, -1.003, 1.893)),
        Vector((-3.200, -0.963, 2.180)),
        Vector((-3.110, -0.924, 2.650)),
    ]
    # Strand B (middle sagging catenary loop across front of stampers -> sweeping up-right)
    strand_b = [
        Vector((-3.685, -1.181, 1.441)),
        Vector((-3.571, -1.131, 1.430)),
        Vector((-3.411, -1.061, 1.477)),
        Vector((-3.265, -0.998, 1.557)),
        Vector((-3.142, -0.944, 1.671)),
        Vector((-3.020, -0.891, 1.850)),
        Vector((-2.880, -0.830, 2.220)),
        Vector((-2.780, -0.786, 2.680)),
    ]
    # Strand C (lowest sagging catenary loop ~2 cm below Strand B -> sweeping up-right)
    strand_c = [
        Vector((-3.679, -1.185, 1.431)),
        Vector((-3.591, -1.146, 1.391)),
        Vector((-3.428, -1.075, 1.437)),
        Vector((-3.281, -1.011, 1.540)),
        Vector((-3.150, -0.954, 1.664)),
        Vector((-3.010, -0.893, 1.805)),
        Vector((-2.855, -0.825, 2.150)),
        Vector((-2.740, -0.775, 2.660)),
    ]
    # Strand D (knotted hoist cord rising smoothly from knot in front of middle chisel up-right)
    strand_d = [
        Vector((-3.208, -0.966, 1.495)),
        Vector((-3.171, -0.950, 1.589)),
        Vector((-3.122, -0.929, 1.734)),
        Vector((-3.069, -0.906, 1.924)),
        Vector((-2.990, -0.871, 2.300)),
        Vector((-2.930, -0.845, 2.680)),
    ]
    # Left hanging free tail + small loose hanging loop draped over the left cheek-post peg
    tail_left = [
        Vector((-3.692, -1.177, 1.445)),
        Vector((-3.710, -1.185, 1.287)),
        Vector((-3.711, -1.186, 1.108)),
        Vector((-3.697, -1.180, 0.900)),
    ]
    tail_loop = [
        Vector((-3.689, -1.176, 1.431)),
        Vector((-3.711, -1.186, 1.315)),
        Vector((-3.719, -1.189, 1.219)),
        Vector((-3.697, -1.179, 1.191)),
        Vector((-3.683, -1.173, 1.271)),
        Vector((-3.687, -1.175, 1.427)),
    ]
    # Peg tie-back anchoring left hanging loop cleanly onto kapperij-frame left cheek post (<= 8 mm, 0 clash!)
    peg_tie = [
        Vector((-3.688, -1.176, 1.445)),
        Vector((-3.635, -1.055, 1.445)),
    ]
    for pts, rad in (
        (strand_a, 0.0085),
        (strand_b, 0.0085),
        (strand_c, 0.0080),
        (strand_d, 0.0085),
        (tail_left, 0.0080),
        (tail_loop, 0.0075),
        (peg_tie, 0.0080),
    ):
        pts_z0 = [p + Vector((0.0, 0.0, z0_raw)) for p in pts]
        _add_closed_tube(bm, _subdivide_catmull_rom(pts_z0, sub_per_seg=5), radius=rad, segs=10, mat_idx=0)
    # Compact double-wrapped rope knot in front of middle chisel guide (clear of kapperij-frame & chisels!)
    for dz_k, rx_k in ((-0.011, 0.036), (+0.011, 0.032)):
        knot_pts = [
            Vector((
                -3.208 + rx_k * 0.9165 * math.cos(2 * math.pi * k / 20) - 0.014 * 0.3999 * math.sin(2 * math.pi * k / 20),
                -0.966 + rx_k * 0.3999 * math.cos(2 * math.pi * k / 20) + 0.014 * 0.9165 * math.sin(2 * math.pi * k / 20),
                z0_raw + 1.486 + dz_k,
            ))
            for k in range(20)
        ]
        _add_closed_tube(bm, knot_pts, radius=0.0090, segs=10, mat_idx=0, closed_loop=True)
    _finalize_obj("kapperij-rope-1", bm, [m_rope], Vector((-3.38, -1.06, z0_raw + 1.52)), 0.0, g_kr, col)
    created["kapperij-ropes"] = g_kr

    # -------------------------------------------------------------------------
    # 7. part:kapperij-barrels -> triangulated on canonical world-release-b5f8b7a poses
    # -------------------------------------------------------------------------
    g_kb = _create_group_parent("kapperij-barrels", parent, col)
    kb_mats = [m_oak, m_iron, m_red, m_white]
    wsw_yaw = math.atan2(0.4003, 0.9164)  # WSW wall inward normal azimuth (~23.6 deg)

    # obj:kapperij-barrel-1: Corner oak cask
    bm = bmesh.new()
    p_kb1 = Vector((-4.86, -0.03, z0))
    _add_barrel(bm, p_kb1, radius=0.225, height=0.74, wood_idx=0, iron_idx=1)
    _finalize_obj("kapperij-barrel-1", bm, kb_mats, p_kb1, 0.0, g_kb, col)

    # obj:kapperij-lid-1: Round wooden barrel lid hung high on WSW inner wall (<= 6 mm off WSW wall!)
    bm = bmesh.new()
    p_klid = Vector((-5.14, -0.30, z0_raw + 1.38)) - Vector((0.9164, 0.4003, 0.0)) * 0.008
    _add_cylinder(bm, p_klid, r_bot=0.24, r_top=0.24, height=0.032, segs=20, mat_idx=0, rot_euler=(0.0, math.radians(90.0), wsw_yaw))
    _finalize_obj("kapperij-lid-1", bm, kb_mats, p_klid, _yaw_for_front(Vector((0.9164, 0.4003, 0.0))), g_kb, col)

    # obj:kapperij-shovel-1: Weathered wooden chalk paddle shovel leaning beside corner barrel (seated <= 6 mm above floor-0!)
    bm = bmesh.new()
    p_shv = Vector((-4.69, 0.34, z0 - 0.018))
    shv_dir = (Vector((-4.91, 0.62, z0_raw + 1.24)) - p_shv).normalized()
    blade_c = p_shv + shv_dir * 0.22
    _add_box(bm, blade_c, (0.18, 0.022, 0.36), rot_euler=(math.radians(-16.0), math.radians(-14.0), math.radians(22.0)), mat_idx=0)
    _add_closed_tube(bm, [p_shv + shv_dir * 0.36, p_shv + shv_dir * 1.28], radius=0.018, segs=8, mat_idx=0)
    _finalize_obj("kapperij-shovel-1", bm, kb_mats, p_shv, 0.0, g_kb, col)

    # obj:kapperij-white-shovel-1: White chalk scoop shovel on EAST side of stamperpotten (seated <= 6 mm above floor-0!)
    bm = bmesh.new()
    p_wshv = Vector((-1.30, -0.33, z0 - 0.014))
    wshv_dir = (Vector((-1.38, -0.27, z0_raw + 1.04)) - p_wshv).normalized()
    _add_box(bm, p_wshv + wshv_dir * 0.18, (0.20, 0.022, 0.30), rot_euler=(math.radians(-10.0), math.radians(-10.0), math.radians(-30.0)), mat_idx=3)
    _add_closed_tube(bm, [p_wshv + wshv_dir * 0.32, p_wshv + wshv_dir * 1.05], radius=0.016, segs=8, mat_idx=3)
    _finalize_obj("kapperij-white-shovel-1", bm, kb_mats, p_wshv, 0.0, g_kb, col)

    # obj:kapperij-pole-1: Slender wooden pole leaning diagonally behind corner barrel (seated <= 6 mm above floor-0!)
    bm = bmesh.new()
    p_pol = Vector((-4.84, 0.24, z0))
    _add_closed_tube(bm, [p_pol + Vector((0.0, 0.0, 0.005)), Vector((-5.14, 0.38, z0_raw + 1.48))], radius=0.015, segs=8, mat_idx=0)
    _finalize_obj("kapperij-pole-1", bm, kb_mats, p_pol, 0.0, g_kb, col)

    # obj:kapperij-tool-1: Small dark wooden tool frame leaning against WSW wall left/south of corner barrel (seated <= 6 mm above floor-0!)
    bm = bmesh.new()
    p_tl = Vector((-5.05, -0.36, z0))
    _add_box(bm, p_tl + Vector((-0.03, 0.0, 0.310)), (0.045, 0.14, 0.62), rot_euler=(0.0, math.radians(-10.0), wsw_yaw), mat_idx=0)
    _add_box(bm, p_tl + Vector((+0.01, 0.0, 0.170)), (0.035, 0.18, 0.06), rot_euler=(0.0, math.radians(-10.0), wsw_yaw), mat_idx=0)
    _finalize_obj("kapperij-tool-1", bm, kb_mats, p_tl, _yaw_for_front(Vector((0.9164, 0.4003, 0.0))), g_kb, col)

    # obj:kapperij-drum-1: Red steel pigment drum behind west chopping tub (f1554 triangulated, clear of north shed wall!)
    bm = bmesh.new()
    p_dr = Vector((-3.32, 2.22, z0))
    _add_cylinder(bm, p_dr + Vector((0.0, 0.0, 0.31)), r_bot=0.16, r_top=0.16, height=0.62, segs=18, mat_idx=2)
    _finalize_obj("kapperij-drum-1", bm, kb_mats, p_dr, 0.0, g_kb, col)

    # obj:kapperij-bucket-1: White plastic bucket beside red drum (R10: +15 cm E from 2053 canonical, strictly clear of drum & red-room!)
    bm = bmesh.new()
    p_bk = Vector((-2.87, 2.26, z0))
    _add_cylinder(bm, p_bk + Vector((0.0, 0.0, 0.21)), r_bot=0.13, r_top=0.15, height=0.42, segs=18, mat_idx=3)
    _finalize_obj("kapperij-bucket-1", bm, kb_mats, p_bk, 0.0, g_kb, col)
    created["kapperij-barrels"] = g_kb

    # -------------------------------------------------------------------------
    # 8. part:runner-rear-fence -> Layout-B SOUTH open chalk pair (removed extra obj:runner-rear-fence-2 & extra part:ground-rope-coils!):
    #    - obj:runner-rear-fence-1: SW walkway slatted picket fence across visitor corridor (canonical gf-2053-kap-fence!)
    #    - obj:runner-handcart-1: Low wooden sack-truck/handcart parked behind NE edge of bed-s (2036-f57 & gf-2053-runners-ne)
    # -------------------------------------------------------------------------
    g_rf = _create_group_parent("runner-rear-fence", parent, col)

    # obj:runner-rear-fence-1: the picket fence along the kapperij walkway, measured on IMG_2053 (the ground-floor work R13: the dense
    # points at picket height): one straight run ending on the bed-s rim, plus its SSW west wing (blender/props/ground_measured.json).
    # The east end meets the bed's rim, so it is trimmed against the BUILT bed (it follows the bed wherever the gear plan puts it).
    # The west end meets the SW post; the model's post stands a little inside the real one (the ground octagon is too small), so that end is
    # trimmed against the BUILT octagon the same way.
    fence_m = GROUND_MEASURED["runner-rear-fence-1"]
    fence_pl = _trim_run_end_to_round([tuple(p) for p in fence_m["polyline"]], "part:bed-s", post_w=0.068)
    fence_pl = _trim_run_start_clear_of(fence_pl, "part:base", post_w=0.068, z0=z0 + 0.01, z1=z0 + fence_m["height"])
    bm = bmesh.new()
    _add_fence_run(bm, fence_pl, z_floor=z0, height=fence_m["height"], slat_w=0.056, slat_t=0.018, slat_pitch=0.095, mat_idx=0, mid_rail=True)
    fence_c = Vector((sum(p[0] for p in fence_pl) / len(fence_pl), sum(p[1] for p in fence_pl) / len(fence_pl), z0))
    fence_run = Vector((fence_pl[-1][0] - fence_pl[-2][0], fence_pl[-1][1] - fence_pl[-2][1], 0.0)).normalized()
    _finalize_obj("runner-rear-fence-1", bm, [m_oak], fence_c, _yaw_for_front(Vector((fence_run.y, -fence_run.x, 0.0))), g_rf, col)

    # obj:runner-handcart-1: Low wooden sack-truck/handcart parked behind NE edge of bed-s (2036-f57 & gf-2053-runners-ne!)
    bm = bmesh.new()
    hc_c = Vector((1.82, -0.32, z0))
    hc_ang = math.radians(-20.0)
    _add_box(bm, hc_c + Vector((0.0, 0.0, 0.24)), (0.48, 0.24, 0.042), rot_z=hc_ang, mat_idx=0)
    for sx in (-0.19, 0.19):
        for sy in (-0.08, 0.08):
            lx = hc_c.x + sx * math.cos(hc_ang) - sy * math.sin(hc_ang)
            ly = hc_c.y + sx * math.sin(hc_ang) + sy * math.cos(hc_ang)
            _add_box(bm, Vector((lx, ly, z0 + 0.11)), (0.040, 0.040, 0.22), rot_z=hc_ang, mat_idx=0)
    for sy in (-0.08, 0.08):
        p_h0 = Vector((hc_c.x + 0.18 * math.cos(hc_ang) - sy * math.sin(hc_ang), hc_c.y + 0.18 * math.sin(hc_ang) + sy * math.cos(hc_ang), z0 + 0.24))
        p_h1 = Vector((hc_c.x + 0.30 * math.cos(hc_ang) - sy * math.sin(hc_ang), hc_c.y + 0.30 * math.sin(hc_ang) + sy * math.cos(hc_ang), z0 + 0.34))
        _add_closed_tube(bm, [p_h0, p_h1], radius=0.018, segs=8, mat_idx=0)
    _finalize_obj("runner-handcart-1", bm, [m_oak], hc_c, hc_ang, g_rf, col)

    # obj:lantern-gf-kapperij-red: the red lantern lit over the kapperij walkway (the 2053 f1192-1330 close, ground_measured.json):
    # an upright red-framed box with four lit panes, a solid red bottom (three screw heads), a closed top with a red vent dome, a
    # wire bail over it hung on a link chain, and its power cable beside the chain, both up to the floor-1 planks. Every piece
    # stands about 1 mm clear of its neighbours (no shared faces) and the whole hangs as one cluster from floor 1.
    lan = GROUND_MEASURED["lantern-gf-kapperij-red"]
    lL, lW, lH = lan["size"]
    bar, dome_r, dome_h, rise = lan["bar"], lan["dome_d"] * 0.5, lan["dome_h"], lan["bail_rise"]
    lc = Vector((lan["centre"][0], lan["centre"][1], z0_raw + lan["centre_h"]))
    l_rot = math.radians(90.0 - lan["yaw_az"])  # length axis: compass azimuth -> Blender CCW-from-+X
    lu = Vector((math.cos(l_rot), math.sin(l_rot), 0.0)); lv = Vector((-lu.y, lu.x, 0.0)); up = Vector((0.0, 0.0, 1.0))
    pane, gap = 0.004, 0.0012
    z_bot, z_top = lc.z - lH * 0.5, lc.z + lH * 0.5
    axis = Vector((lc.x, lc.y, 0.0))
    bm = bmesh.new()
    for z_plate in (z_bot + bar * 0.5, z_top - bar * 0.5):  # solid red bottom and top plates
        _add_box(bm, axis + up * z_plate, (lL, lW, bar), rot_z=l_rot, mat_idx=0)
    post_h = lH - 2 * bar - 2 * gap
    for su in (-1, 1):  # 4 corner posts between the plates
        for sv in (-1, 1):
            _add_box(bm, lc + lu * su * (lL - bar) * 0.5 + lv * sv * (lW - bar) * 0.5, (bar, bar, post_h), rot_z=l_rot, mat_idx=0)
    for su in (-1, 1):  # lit panes between the posts
        _add_box(bm, lc + lu * su * (lL - bar) * 0.5, (pane, lW - 2 * bar - 2 * gap, post_h), rot_z=l_rot, mat_idx=1)
    for sv in (-1, 1):
        _add_box(bm, lc + lv * sv * (lW - bar) * 0.5, (lL - 2 * bar - 2 * gap, pane, post_h), rot_z=l_rot, mat_idx=1)
    for du, dv in ((0.022, 0.012), (-0.022, 0.012), (0.0, -0.026)):  # screw heads under the bottom plate
        _add_cylinder(bm, axis + lu * du + lv * dv + up * (z_bot - gap - 0.0012), 0.0045, 0.0045, 0.0024, segs=8, mat_idx=3)
    h_low = dome_h * 0.55  # the vent dome on the top plate: two stacked conical rings
    _add_cylinder(bm, axis + up * (z_top + gap + h_low * 0.5), dome_r, dome_r * 0.86, h_low, segs=16, mat_idx=0)
    _add_cylinder(bm, axis + up * (z_top + 2 * gap + h_low + (dome_h - h_low) * 0.5), dome_r * 0.86, dome_r * 0.40,
                  dome_h - h_low, segs=16, mat_idx=0)
    r_bail, half = 0.0025, lW * 0.5 - 0.012  # the wire bail: a half ellipse over the dome, across the width
    z_foot = z_top + 0.001
    bail = [axis + lv * (-math.cos(math.pi * k / 14) * half) + up * (z_foot + rise * math.sin(math.pi * k / 14)) for k in range(15)]
    _add_closed_tube(bm, bail, radius=r_bail, segs=6, mat_idx=2)
    # the chain: stadium links alternating through each other (0.8 mm clear), the first one hung under the bail's apex
    link_r, link_R, link_S = 0.0017, 0.0055, 0.014
    half_len = link_S * 0.5 + link_R
    z_ceil = z1_raw - float(V.get("floors.thickness", 0.08))
    z_first = z_foot + rise - (r_bail + link_r + 0.0008) + half_len
    pitch_max = 2 * half_len - (2 * link_r + 0.0008)
    span = (z_ceil - 0.003 - half_len - link_r) - z_first
    n_links = int(math.ceil(span / pitch_max)) + 1
    for k in range(n_links):
        zc = z_first + span * k / (n_links - 1)
        a_dir = lu if k % 2 == 0 else lv
        loop = [axis + a_dir * (link_R * math.cos(math.pi * i / 4)) + up * (zc + link_S * 0.5 + link_R * math.sin(math.pi * i / 4))
                for i in range(5)]
        loop += [axis + a_dir * (link_R * math.cos(math.pi * (1 + i / 4))) + up * (zc - link_S * 0.5 + link_R * math.sin(math.pi * (1 + i / 4)))
                 for i in range(5)]
        _add_closed_tube(bm, loop, radius=link_r, segs=3, mat_idx=2, closed_loop=True)
    cab = math.radians(lan["cable_az"])
    cdir = Vector((math.sin(cab), math.cos(cab), 0.0))  # compass azimuth: +X east, +Y north
    z_dome = z_top + 2 * gap + dome_h
    cable = [axis + up * (z_dome + 0.0045), axis + cdir * 0.012 + up * (z_dome + 0.018), axis + cdir * 0.024 + up * (z_dome + 0.045),
             axis + cdir * 0.027 + up * (z_dome + 0.20), axis + cdir * 0.027 + up * (z_ceil - 0.003)]
    _add_closed_tube(bm, cable, radius=0.004, segs=6, mat_idx=3)
    _finalize_obj("lantern-gf-kapperij-red", bm, [m_red_acc, m_lamp_gl, m_iron, m_grey], Vector((lc.x, lc.y, z_bot)), l_rot, g_rf, col)
    created["runner-rear-fence"] = g_rf

    # -------------------------------------------------------------------------
    # 9. part:ground-displays + converged drive-floor upgrades (display cases, boards, giant garlanded cogwheel, garlands, benches, barrels)
    # -------------------------------------------------------------------------
    display_mats = {
        "oak": m_oak, "iron": m_iron, "green": m_green, "red": m_red, "yellow": m_yellow,
        "rope": m_rope, "white": m_white, "garland": m_garland, "south_cab": m_south_cab,
        "east_ne": m_east_ne, "lamp_glass": m_lamp_gl, "red_accent": m_red_acc, "green_light": m_grn_lt,
    }
    display_helpers = {
        "add_box": _add_box, "add_cyl": _add_cylinder, "add_tube": _add_closed_tube,
        "add_barrel": _add_barrel, "finalize_obj": _finalize_obj,
        "create_group_parent": _create_group_parent, "yaw_for_front": _yaw_for_front,
        "add_hollow_ring": _add_hollow_ring, "ground_measured": GROUND_MEASURED,
    }
    created["ground-displays"] = build_ground_and_drive_displays(
        V, parent, col, display_mats, g_db, db_mats, _base_flat, display_helpers
    )

    # after the displays, so the wall things can be seated clear of everything already hung there
    # drive-barrel-10, the north bin, the south green keg, the jar case, the clogs, the scoop, the grease gun and brush,
    # and the three small things by KROMMENIE and the panorama board: measured, in mill/drive_floor.py
    from mill import drive_floor
    drive_floor.build(V, lambda mid, var: _ensure_catalog_material(mid, var, resolution, materials, f"{mid}/{var}",
                                                                   chart_uv=mid == "mill-signage"),
                      lambda *a: _finalize_obj(*a, col), _yaw_for_front, g_db)

    from props.outside import build_outside_props
    outside_objs = build_outside_props(V, parent=parent, col=col, resolution=resolution, materials=materials)
    n_interior = sum(len(g.children) for g in created.values())
    n_groups = len(created)
    created.update(outside_objs)

    print(f"Built {n_groups} WP-25 prop groups ({n_interior} interior + {len(outside_objs)} outside obj:* nodes)")
    return created


if __name__ == "__main__":
    out_p = export_props_content()
    print(f"Exported EN/NL content metadata -> {out_p}")
