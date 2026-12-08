#!/usr/bin/env python3
"""Build WP-15 Batch 4: low-poly modelled Zaanse Schans horizon backdrop (NO photo textures).

Includes:
  - Zaan river horizon water sheet (outside De Kat's local site, extending +-800 m N/S)
  - Far west bank (Zaandijk / Koog aan de Zaan): low-poly Dutch riverside houses, gable warehouses, winter tree silhouettes
  - East Kalverpolder: flat meadow strips, glistening drainage ditches (sloten), Kalverringdijk path, distant farm/tree lines
  - 5 neighbouring Zaanse Schans windmills at real OSM positions relative to De Kat (0, 0):
      * De Zoeker              (-18.5, +113.1 m) — iconic orange + dark sails (IMG_2043/2044/2068)
      * Het Jonge Schaap       (-46.0, +173.0 m) — wood-sawing smock mill (IMG_2043)
      * De Bonte Hen          (-169.0, +373.0 m) — distant northern oil mill silhouette
      * De Gekroonde Poelenburg (-15.3,  -87.1 m) — green paltrok sawmill south of De Kat (IMG_2051)
      * De Huisman             (-29.0, -189.0 m) — green octagonal spice mill south

Outputs:
  - blender/props/backdrop.blend                        (tracked lightweight .blend)
  - assets/env/backdrop.json                            (tracked manifest: landmark coords & tri budget)
  - app/public/env/backdrop/zaanse_schans_backdrop.glb  (phone-friendly <200 KB GLB, out of git)
  - review/env/backdrop_horizon_side_by_side.png        (stage view vs IMG_2043 + elevated overview)

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill wp15 horizon backdrop" --kind stills -- \
    blender -b -P blender/props/build_backdrop.py
  python3 blender/props/build_backdrop.py --compose-only
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_ASSETS = ROOT / "assets" / "env"
BACKDROP_WEB = ROOT / "app" / "public" / "env" / "backdrop"
BLEND_OUT = Path(__file__).resolve().parent / "backdrop.blend"
GLB_OUT = BACKDROP_WEB / "zaanse_schans_backdrop.glb"
REVIEW_DIR = ROOT / "review" / "env"


def compose_review() -> None:
    from PIL import Image, ImageDraw, ImageFont

    im_ref = Image.open(ROOT / "local" / "frames" / "IMG_2043_sheet.jpg").convert("RGB")
    rw, rh = im_ref.size
    # Top-center tile of IMG_2043_sheet shows De Zoeker + Het Jonge Schaap + Zaan + polder + far bank!
    ref_crop = im_ref.crop((rw // 3, 0, 2 * rw // 3, rh // 2))
    im_stage = Image.open(REVIEW_DIR / "backdrop_stage_nnw.png").convert("RGB")
    im_over = Image.open(REVIEW_DIR / "backdrop_overview.png").convert("RGB")

    pw, ph = 640, 380
    canvas = Image.new("RGB", (pw * 3 + 32, ph + 122), (18, 20, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 21)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except Exception:
        f_title = f_sub = ImageFont.load_default()

    meta = json.loads((ENV_ASSETS / "backdrop.json").read_text())
    draw.text(
        (14, 12),
        f"WP-15 Batch 4 — Modelled Low-Poly Zaanse Schans Horizon Backdrop ({meta['total_tris']} tris total, {meta['glb_kb']:.1f} KB GLB)",
        fill=(242, 244, 246),
        font=f_title,
    )
    draw.text(
        (14, 40),
        "Modelled silhouettes only (zero photo textures) at real OSM positions relative to De Kat (0, 0). Lit by overcast_30nov HDRI.",
        fill=(185, 195, 205),
        font=f_sub,
    )

    panels = [
        ("IMG_2043 (stage looking NNW: De Zoeker, Zaan, polder)", ref_crop.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("Modelled backdrop from De Kat stage (z=8.6 m, NNW)", im_stage.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("Elevated SW overview (far bank, Zaan, 5 mills, Kalverpolder)", im_over.resize((pw, ph), Image.Resampling.LANCZOS)),
    ]
    for i, (lbl, im) in enumerate(panels):
        x = 8 + i * (pw + 8)
        canvas.paste(im, (x, 72))
        draw.rectangle((x, 72, x + pw - 1, 72 + ph - 1), outline=(76, 80, 86))
        draw.text((x + 6, 72 + ph + 10), lbl, fill=(230, 235, 240), font=f_sub)

    out_p = REVIEW_DIR / "backdrop_horizon_side_by_side.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p}")


if "--compose-only" in sys.argv:
    compose_review()
    sys.exit(0)

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def make_mat(name: str, rgb_srgb: tuple[float, float, float], roughness: float = 0.88, metallic: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    lin = tuple((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb_srgb)
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    mat.use_fake_user = True
    return mat


def add_box(bm: bmesh.types.BMesh, size: tuple[float, float, float], center: tuple[float, float, float], mat_idx: int, rot_z: float = 0.0, rot_x: float = 0.0, rot_y: float = 0.0) -> None:
    m = Matrix.Translation(center) @ Euler((rot_x, rot_y, rot_z), "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((*size, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    vset = set(res["verts"])
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_idx


def add_gable_house(bm: bmesh.types.BMesh, cx: float, cy: float, z0: float, length: float, width: float, wall_h: float, roof_h: float, yaw: float, wall_mat: int, roof_mat: int) -> None:
    """Low-poly pitched-roof Dutch house/shed/warehouse silhouette (18 tris)."""
    hl, hw = length * 0.5, width * 0.5
    local_pts = [
        (-hl, -hw, 0.0), (hl, -hw, 0.0), (hl, hw, 0.0), (-hl, hw, 0.0),
        (-hl, -hw, wall_h), (hl, -hw, wall_h), (hl, hw, wall_h), (-hl, hw, wall_h),
        (-hl, 0.0, wall_h + roof_h), (hl, 0.0, wall_h + roof_h),
    ]
    R = Matrix.Rotation(yaw, 4, "Z")
    T = Matrix.Translation((cx, cy, z0))
    M = T @ R
    vs = [bm.verts.new(M @ Vector(p)) for p in local_pts]

    wall_quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for q in wall_quads:
        bm.faces.new([vs[i] for i in q]).material_index = wall_mat
    # Gable triangles
    bm.faces.new([vs[4], vs[7], vs[8]]).material_index = wall_mat
    bm.faces.new([vs[6], vs[5], vs[9]]).material_index = wall_mat
    # Roof slopes
    bm.faces.new([vs[4], vs[5], vs[9], vs[8]]).material_index = roof_mat
    bm.faces.new([vs[6], vs[7], vs[8], vs[9]]).material_index = roof_mat


def add_frustum(bm: bmesh.types.BMesh, cx: float, cy: float, z0: float, z1: float, r0: float, r1: float, segs: int, mat_idx: int) -> None:
    b_ring = [bm.verts.new((cx + r0 * math.cos(math.tau * s / segs), cy + r0 * math.sin(math.tau * s / segs), z0)) for s in range(segs)]
    t_ring = [bm.verts.new((cx + r1 * math.cos(math.tau * s / segs), cy + r1 * math.sin(math.tau * s / segs), z1)) for s in range(segs)]
    bm.faces.new(t_ring).material_index = mat_idx
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((b_ring[s], b_ring[sn], t_ring[sn], t_ring[s])).material_index = mat_idx


def add_neighbour_mill(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z0: float,
    kind: str,
    shed_yaw: float,
    sail_yaw: float,
    sail_roll: float,
    mats: dict[str, int],
) -> None:
    """Build a crisp, iconic low-poly Zaanse Schans mill silhouette (~130-180 tris)."""
    if kind == "paltrok":
        # De Gekroonde Poelenburg: green timber paltrok sawmill (rectangular green body + pitched roof + sails)
        add_box(bm, (6.5, 11.5, 4.2), (cx, cy, z0 + 2.1), mats["shed_green"], rot_z=shed_yaw)
        add_gable_house(bm, cx, cy, z0 + 4.2, 6.2, 5.4, 5.2, 2.2, shed_yaw, mats["shed_green"], mats["roof_red"])
        hub_z = z0 + 11.2
        span = 18.5
        sail_mat = mats["sail_dark"]
    elif kind == "spice_small":
        # De Huisman: compact green octagonal spice mill on low dark-green shed
        add_gable_house(bm, cx, cy, z0, 12.0, 7.5, 3.0, 2.6, shed_yaw, mats["shed_green"], mats["roof_red"])
        add_frustum(bm, cx, cy, z0 + 3.0, z0 + 11.0, 3.0, 1.9, 8, mats["shed_green"])
        add_frustum(bm, cx, cy, z0 + 11.0, z0 + 13.0, 2.1, 0.7, 8, mats["thatch"])
        hub_z = z0 + 12.1
        span = 15.0
        sail_mat = mats["sail_dark"]
    else:
        # Classic Zaan octagonal stage mill (De Zoeker, Het Jonge Schaap, De Bonte Hen)
        # Attached shed with red pantile roof (offset slightly south-east along dyke)
        sx = cx + math.cos(shed_yaw) * 4.5
        sy = cy + math.sin(shed_yaw) * 4.5
        add_gable_house(bm, sx, sy, z0, 18.5, 9.5, 3.6, 4.2, shed_yaw, mats["shed_dark"], mats["roof_red"])
        # Stage deck ring (z = 6.8 m)
        add_frustum(bm, cx, cy, z0 + 6.5, z0 + 7.1, 7.2, 7.2, 8, mats["stage_green"])
        # Base & tapered octagonal thatched body (z = 0..16.2 m)
        add_frustum(bm, cx, cy, z0, z0 + 7.0, 4.4, 4.2, 8, mats["shed_dark"])
        add_frustum(bm, cx, cy, z0 + 7.0, z0 + 16.0, 4.5, 2.5, 8, mats["thatch"])
        # Thatched boat cap (z = 16.0..18.8 m)
        add_frustum(bm, cx, cy, z0 + 16.0, z0 + 18.8, 2.9, 0.9, 8, mats["thatch"])
        # Tail struts silhouette on back of cap
        bx = cx - math.cos(sail_yaw) * 3.2
        by = cy - math.sin(sail_yaw) * 3.2
        add_box(bm, (0.35, 0.35, 10.5), (bx, by, z0 + 12.2), mats["stage_green"], rot_z=sail_yaw, rot_y=0.22)
        hub_z = z0 + 17.4
        span = 22.0
        sail_mat = mats["sail_orange"] if kind == "zoeker" else mats["sail_dark"]

    # Four iconic windmill sails (stocks + cloth blades)
    fwd = Vector((math.cos(sail_yaw), math.sin(sail_yaw), 0.0))
    right = Vector((-math.sin(sail_yaw), math.cos(sail_yaw), 0.0))
    up = Vector((0.0, 0.0, 1.0))
    hub = Vector((cx, cy, hub_z)) + fwd * 3.1

    for k in range(4):
        ang = sail_roll + k * (math.pi * 0.5)
        r_dir = right * math.cos(ang) + up * math.sin(ang)
        t_dir = -right * math.sin(ang) + up * math.cos(ang)
        blade_len = span * 0.5
        # Stock + sail cloth quad (two-sided slab 0.12 m thick)
        p0 = hub + r_dir * 1.4
        p1 = hub + r_dir * blade_len
        w_lead = 0.35
        w_trail = 1.35
        # Alternating orange cloth on 2 opposite sails for De Zoeker (as seen in IMG_2044!)
        smat = mats["sail_orange"] if (kind == "zoeker" and k % 2 == 0) else (mats["sail_dark"] if kind == "zoeker" else sail_mat)
        corners = [
            p0 - t_dir * w_lead,
            p1 - t_dir * w_lead,
            p1 + t_dir * w_trail,
            p0 + t_dir * w_trail,
        ]
        vs_f = [bm.verts.new(c + fwd * 0.06) for c in corners]
        vs_b = [bm.verts.new(c - fwd * 0.06) for c in corners]
        bm.faces.new(vs_f).material_index = smat
        bm.faces.new(list(reversed(vs_b))).material_index = smat


def add_winter_tree_cluster(bm: bmesh.types.BMesh, cx: float, cy: float, z0: float, height: float, radius: float, mat_idx: int) -> None:
    """Ultra-light faceted low-poly winter tree silhouette (16 tris)."""
    res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    vset = set(res["verts"])
    for v in res["verts"]:
        v.co.x = cx + v.co.x * radius
        v.co.y = cy + v.co.y * radius
        v.co.z = z0 + height * 0.55 + v.co.z * (height * 0.45)
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_idx


def zaan_center_x(y: float) -> float:
    """Approximate centerline X (m east of De Kat) of the Zaan river curving gently NNW."""
    # At y=0 (De Kat), east bank is x=-14, west bank is x=-135 -> center ~ -75 m; shifts gently west heading north
    return -78.0 - 0.14 * y - 14.0 * math.sin(y / 220.0)


def build_backdrop_meshes() -> tuple[list[bpy.types.Object], dict]:
    # Muted overcast 30 Nov silhouette palette (linearized via make_mat)
    mat_list = [
        ("bg_zaan_water", (0.34, 0.37, 0.40), 0.14),     # 0: distant reflective Zaan sheet
        ("bg_polder_grass", (0.28, 0.33, 0.21), 0.94),   # 1: Kalverpolder wet olive winter grass
        ("bg_polder_meadow2", (0.34, 0.37, 0.25), 0.94), # 2: lighter winter meadow strip
        ("bg_ditch_water", (0.24, 0.28, 0.29), 0.14),    # 3: glistening polder drainage ditches (sloten)
        ("bg_dyke_path", (0.28, 0.31, 0.23), 0.92),      # 4: grassy Kalverringdijk embankment + footpath
        ("bg_reed_belt", (0.35, 0.30, 0.20), 0.95),      # 5: distant winter reed belt silhouette along banks
        ("bg_thatch", (0.26, 0.23, 0.19), 0.94),         # 6: neighbouring mill reed thatch
        ("bg_shed_dark", (0.11, 0.12, 0.12), 0.72),      # 7: tarred dark mill sheds
        ("bg_shed_green", (0.14, 0.31, 0.25), 0.65),     # 8: Zaans dark green mill/house wood
        ("bg_stage_green", (0.18, 0.42, 0.34), 0.60),    # 9: stage/tail green
        ("bg_roof_red", (0.44, 0.22, 0.16), 0.82),       # 10: red pantile roofs
        ("bg_sail_dark", (0.18, 0.15, 0.14), 0.88),      # 11: brown/dark sails
        ("bg_sail_orange", (0.68, 0.37, 0.16), 0.86),    # 12: De Zoeker orange winter sails (IMG_2044!)
        ("bg_farbank_wall", (0.38, 0.40, 0.43), 0.86),   # 13: misty distant Zaandijk facades
        ("bg_farbank_roof", (0.30, 0.29, 0.31), 0.88),   # 14: misty slate/industrial roofs
        ("bg_winter_trees", (0.28, 0.30, 0.28), 0.95),   # 15: bare hazy winter treeline
    ]
    mats = [make_mat(n, c, r) for n, c, r in mat_list]
    M = {
        "water": 0, "grass": 1, "meadow2": 2, "ditch": 3, "dyke": 4, "reeds": 5,
        "thatch": 6, "shed_dark": 7, "shed_green": 8, "stage_green": 9, "roof_red": 10,
        "sail_dark": 11, "sail_orange": 12, "far_wall": 13, "far_roof": 14, "trees": 15,
    }

    objs = []
    stats = {}

    def finish(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["tris"] = len(me.polygons)
        stats[name] = len(me.polygons)
        objs.append(ob)
        return ob

    # ------------------------------------------------------------------
    # 1. Horizon water channel + East Kalverpolder + Far West Zaandijk bank (continuous curved shoreline!)
    # ------------------------------------------------------------------
    bm_terr = bmesh.new()
    # Curving Zaan river channel following zaan_center_x(y), -850..+850 m N/S, at z = -0.37 m (1 cm below local water_z)
    n_riv = 28
    for i in range(n_riv):
        ya = -840.0 + 1680.0 * i / n_riv
        yb = -840.0 + 1680.0 * (i + 1) / n_riv
        # River west edge to east bank edge
        xa_w, xa_e = zaan_center_x(ya) - 70.0, zaan_center_x(ya) + 64.0
        xb_w, xb_e = zaan_center_x(yb) - 70.0, zaan_center_x(yb) + 64.0
        # Water ribbon
        bm_terr.faces.new([
            bm_terr.verts.new((xa_w, ya, -0.37)),
            bm_terr.verts.new((xa_e + 4.0, ya, -0.37)),
            bm_terr.verts.new((xb_e + 4.0, yb, -0.37)),
            bm_terr.verts.new((xb_w, yb, -0.37)),
        ]).material_index = M["water"]

        # Far West Bank (Zaandijk / Koog aan de Zaan embankment)
        bm_terr.faces.new([
            bm_terr.verts.new((xa_w - 560.0, ya, 0.35)),
            bm_terr.verts.new((xa_w, ya, 0.25)),
            bm_terr.verts.new((xb_w, yb, 0.25)),
            bm_terr.verts.new((xb_w - 560.0, yb, 0.35)),
        ]).material_index = M["grass"]

        # East bank Kalverringdijk + Kalverpolder (skipping De Kat's +-58 m local land zone so local terrain never z-fights!)
        ym = 0.5 * (ya + yb)
        if abs(ym) >= 58.0:
            # Grassy Kalverringdijk dyke levee rising cleanly from water edge (+0.15 m) down to polder (-0.80 m)
            bm_terr.faces.new([
                bm_terr.verts.new((xa_e, ya, 0.15)),
                bm_terr.verts.new((xa_e + 22.0, ya, 0.15)),
                bm_terr.verts.new((xb_e + 22.0, yb, 0.15)),
                bm_terr.verts.new((xb_e, yb, 0.15)),
            ]).material_index = M["dyke"]
            # Gentle embankment slope from dyke (+0.15 m) to Kalverpolder (-0.80 m)
            bm_terr.faces.new([
                bm_terr.verts.new((xa_e + 22.0, ya, 0.15)),
                bm_terr.verts.new((xa_e + 36.0, ya, -0.80)),
                bm_terr.verts.new((xb_e + 36.0, yb, -0.80)),
                bm_terr.verts.new((xb_e + 22.0, yb, 0.15)),
            ]).material_index = M["grass"]
            # East Kalverpolder meadow stretching 800 m east
            bm_terr.faces.new([
                bm_terr.verts.new((xa_e + 36.0, ya, -0.80)),
                bm_terr.verts.new((820.0, ya, -0.80)),
                bm_terr.verts.new((820.0, yb, -0.80)),
                bm_terr.verts.new((xb_e + 36.0, yb, -0.80)),
            ]).material_index = M["grass"]
            # Golden-brown winter reed-belt edge right along the Zaan shoreline
            add_box(bm_terr, (5.5, abs(yb - ya) * 0.99, 0.95), (0.5 * (xa_e + xb_e) - 1.5, ym, 0.12), M["reeds"])
        else:
            # Behind De Kat's local site (x > 58 m east), extend the Kalverpolder cleanly to the horizon
            bm_terr.faces.new([
                bm_terr.verts.new((58.0, ya, -0.80)),
                bm_terr.verts.new((820.0, ya, -0.80)),
                bm_terr.verts.new((820.0, yb, -0.80)),
                bm_terr.verts.new((58.0, yb, -0.80)),
            ]).material_index = M["grass"]

    # Alternating meadow strips & narrow drainage ditches (sloten) across the Kalverpolder
    for idx, y0 in enumerate(range(-740, 760, 52)):
        x_start = 62.0 if abs(y0 + 20) < 75 else (zaan_center_x(y0) + 102.0)
        m_mat = M["meadow2"] if idx % 2 == 0 else M["grass"]
        bm_terr.faces.new([bm_terr.verts.new((x, y, -0.78)) for x, y in ((x_start, y0), (790, y0), (790, y0 + 45), (x_start, y0 + 45))]).material_index = m_mat
        bm_terr.faces.new([bm_terr.verts.new((x, y, -0.76)) for x, y in ((x_start, y0 + 46), (790, y0 + 46), (790, y0 + 51), (x_start, y0 + 51))]).material_index = M["ditch"]

    finish("backdrop_terrain_and_zaan", bm_terr)

    # ------------------------------------------------------------------
    # 2. Five Neighbouring Zaanse Schans Windmills (real OSM positions!)
    # ------------------------------------------------------------------
    bm_mills = bmesh.new()
    # Sails face roughly west-southwest (-100 deg yaw -> ~190 deg bearing) as on 30 Nov!
    sail_yaw_30nov = math.radians(-101.0)
    mill_specs = [
        {"name": "De Zoeker", "kind": "zoeker", "x": -18.5, "y": 113.1, "shed_yaw": math.radians(-68.0), "sail_roll": 0.42, "source": "OSM way 837624418"},
        {"name": "Het Jonge Schaap", "kind": "stage", "x": -46.0, "y": 173.0, "shed_yaw": math.radians(-72.0), "sail_roll": 0.85, "source": "Zaanse Schans geographic coords"},
        {"name": "De Bonte Hen", "kind": "stage", "x": -169.0, "y": 373.0, "shed_yaw": math.radians(-75.0), "sail_roll": 0.25, "source": "Zaanse Schans geographic coords"},
        {"name": "De Gekroonde Poelenburg", "kind": "paltrok", "x": -15.3, "y": -87.1, "shed_yaw": math.radians(-70.0), "sail_roll": 0.65, "source": "OSM way 285317878"},
        {"name": "De Huisman", "kind": "spice_small", "x": -29.0, "y": -189.0, "shed_yaw": math.radians(-82.0), "sail_roll": 0.18, "source": "Zaanse Schans geographic coords"},
    ]
    for ms in mill_specs:
        # Ground promontory pad under each mill
        add_box(bm_mills, (26.0, 26.0, 0.7), (ms["x"], ms["y"], -0.20), M["grass"])
        add_neighbour_mill(bm_mills, ms["x"], ms["y"], 0.15, ms["kind"], ms["shed_yaw"], sail_yaw_30nov, ms["sail_roll"], M)
    finish("backdrop_neighbouring_mills", bm_mills)

    # ------------------------------------------------------------------
    # 3. Far West Bank Silhouette (Zaandijk houses, warehouses, trees) & East Polder Horizon
    # ------------------------------------------------------------------
    bm_hor = bmesh.new()
    rng = random.Random(2715)

    # Zaandijk / Koog aan de Zaan skyline along the west bank (-650 .. +650 m Y)
    for y in range(-640, 660, 26):
        wx = zaan_center_x(y) - 82.0 - rng.uniform(0.0, 24.0)
        if rng.random() < 0.26:
            # Larger historic Zaan industrial warehouse / factory block (seen on left horizon of IMG_2043!)
            add_gable_house(
                bm_hor, wx - 16.0, y, 0.25,
                length=rng.uniform(22.0, 38.0), width=rng.uniform(11.0, 16.0),
                wall_h=rng.uniform(7.0, 13.0), roof_h=rng.uniform(2.5, 4.5),
                yaw=rng.uniform(-0.15, 0.15),
                wall_mat=M["far_wall"], roof_mat=M["far_roof"],
            )
        else:
            # Traditional Dutch gabled timber houses (Zaans green / muted slate)
            w_mat = M["shed_green"] if rng.random() < 0.45 else M["far_wall"]
            r_mat = M["roof_red"] if rng.random() < 0.55 else M["far_roof"]
            add_gable_house(
                bm_hor, wx, y, 0.25,
                length=rng.uniform(9.0, 15.0), width=rng.uniform(6.5, 9.5),
                wall_h=rng.uniform(3.8, 6.2), roof_h=rng.uniform(2.5, 4.2),
                yaw=math.pi * 0.5 + rng.uniform(-0.12, 0.12),
                wall_mat=w_mat, roof_mat=r_mat,
            )
        if rng.random() < 0.55:
            add_winter_tree_cluster(bm_hor, wx - rng.uniform(8, 35), y + rng.uniform(-10, 10), 0.25, rng.uniform(8.0, 15.0), rng.uniform(4.5, 8.5), M["trees"])

    # Distant east Kalverpolder horizon treeline & scattered farms (x = 340..620 m)
    for y in range(-600, 650, 45):
        ex = rng.uniform(340.0, 560.0)
        add_winter_tree_cluster(bm_hor, ex, y + rng.uniform(-14, 14), -0.8, rng.uniform(9.0, 16.0), rng.uniform(7.0, 14.0), M["trees"])
        if rng.random() < 0.22:
            add_gable_house(bm_hor, ex - 25.0, y, -0.8, 16.0, 9.0, 3.6, 3.5, rng.uniform(-0.3, 0.3), M["shed_dark"], M["roof_red"])

    finish("backdrop_far_bank_and_polder_horizon", bm_hor)

    manifest = {
        "project": "De Kat (Zaanse Schans) — WP-15 Modelled Low-Poly Horizon Backdrop",
        "license": "Original procedural geometry (CC0 1.0 Universal); positions from OSM (ODbL derived coords) & geographic records",
        "no_photo_textures": True,
        "coordinate_frame": "Blender Z-up, +Y = true north, +X = east, origin = De Kat octagon centre at ground floor (z=0), water_z=-0.36 m, polder_z=-0.80 m",
        "blender_file": "blender/props/backdrop.blend",
        "glb": "app/public/env/backdrop/zaanse_schans_backdrop.glb",
        "glb_url": "/env/backdrop/zaanse_schans_backdrop.glb",
        "parts_tris": stats,
        "total_tris": sum(stats.values()),
        "neighbouring_mills": mill_specs,
    }
    return objs, manifest


def main() -> None:
    BACKDROP_WEB.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    objs, manifest = build_backdrop_meshes()

    # Save blender/props/backdrop.blend
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))

    # Export phone-friendly GLB (pure modelled geometry, zero textures -> super tiny!)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(GLB_OUT),
        export_format="GLB",
        use_selection=True,
        export_extras=True,
    )
    glb_kb = GLB_OUT.stat().st_size / 1024.0
    manifest["glb_kb"] = round(glb_kb, 1)
    print(f"Built backdrop: {manifest['total_tris']} tris total, GLB={glb_kb:.1f} KB")
    (ENV_ASSETS / "backdrop.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (BACKDROP_WEB / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Render two horizon verification stills under overcast_30nov HDRI
    lighting = json.loads((ENV_ASSETS / "lighting.json").read_text())
    ov = [p for p in lighting["presets"] if p["id"] == "overcast_30nov"][0]

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 40
    scene.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type == "METAL")
        scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = float(ov["blender"]["exposure"])

    world = bpy.data.worlds.new("BackdropOvercast")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(ov["blender"]["strength"])
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str((ROOT / ov["blender"]["hdri_path"]).resolve()), check_existing=True)
    tint = ov["blender"]["tint_rgb"]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[7].default_value = (*tint, 1.0)
    nt.links.new(env.outputs["Color"], mix.inputs[6])
    nt.links.new(mix.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    cam_d = bpy.data.cameras.new("HorizonCam")
    cam_d.clip_start = 0.5
    cam_d.clip_end = 2500.0
    cam = bpy.data.objects.new("HorizonCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 608

    # Link our WP-15 reed clusters from zaan_env.blend along the Zaan bank edge (y = 20..120 m) for the stage comparison!
    zaan_blend = Path(__file__).resolve().parent / "zaan_env.blend"
    if zaan_blend.exists():
        with bpy.data.libraries.load(str(zaan_blend), link=False) as (data_from, data_to):
            data_to.meshes = [m for m in data_from.meshes if m.startswith("reed_cluster_") and m.endswith("_LOD0")]
        reed_meshes = [m for m in data_to.meshes if m is not None]
        if reed_meshes:
            rng_r = random.Random(2043)
            for ry in range(18, 118, 2):
                bx = zaan_center_x(ry) + 62.5
                for j in range(3):
                    ob_r = bpy.data.objects.new(f"_PreviewReed_{ry}_{j}", rng_r.choice(reed_meshes))
                    ob_r.location = (bx + rng_r.uniform(-1.8, 3.2), ry + rng_r.uniform(-1.2, 1.2), -0.32)
                    ob_r.rotation_euler = (0.0, 0.0, rng_r.uniform(0.0, math.tau))
                    sc = rng_r.uniform(0.85, 1.35)
                    ob_r.scale = (sc, sc, sc)
                    scene.collection.objects.link(ob_r)

    # Still 1: From De Kat's stage (z=8.6 m) looking NNW at the exact iPhone 0.5x ultra-wide FOV (~98 deg H => 15.6 mm on 36 mm sensor!)
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.lens = 15.6
    cam.location = (-4.0, 6.0, 8.6)
    cam.rotation_euler = (Vector((-24.0, 130.0, 5.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(REVIEW_DIR / "backdrop_stage_nnw.png")
    bpy.ops.render.render(write_still=True)

    # Still 2: Elevated overview from SSW looking across the Zaanse Schans mill line + Zaan + Kalverpolder
    cam_d.lens = 32.0
    cam.location = (-135.0, -165.0, 68.0)
    cam.rotation_euler = (Vector((-15.0, 90.0, 4.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(REVIEW_DIR / "backdrop_overview.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
