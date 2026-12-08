#!/usr/bin/env python3
"""Build WP-15 Batch 3: all 8 true-scale De Kat props with phone-friendly LOD0 & LOD1 meshes.

Props (from the 30 Nov footage + Wikimedia Commons close-up references):
  1. pigment_barrel   (red-stained & ochre-stained coopered oak barrels with iron hoops)
  2. pigment_sack     (slumped tied burlap/canvas chalk & pigment sacks)
  3. wheelbarrow      (De Kat 'kruiwagen': flared planked box, spoked wooden wheel, iron tire & straps)
  4. shovel           (traditional wooden chalk scoop 'schop' + wrought-iron floor shovel)
  5. rope_barrier     (wooden stanchion posts + catenary hemp rope + DANGER sign, IMG_2036)
  6. lantern          (hanging warm-amber wrought-iron mill lantern, IMG_2036 / IMG_2037)
  7. stage_rope_hook  (forged wrought-iron stage deck U-staple + winding-rope eye-hook, Commons 'kruireep')
  8. chalk_lumps      (drying-shed slatted wooden tray loaded with raw champagne chalk lumps, IMG_2065)

Outputs:
  - blender/props/windmill_props.blend              (tracked lightweight .blend with relative image paths)
  - assets/env/props.json                           (tracked manifest: scale, LOD tri budgets, GLB paths)
  - app/public/env/props/<prop>.glb                 (phone-friendly GLBs with LOD0 + LOD1, out of git)
  - review/env/props_sheet_1.png & props_sheet_2.png (Cycles studio renders with metric scale bars)

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill wp15 props build + sheets" --kind stills -- \
    blender -b -P blender/props/build_props.py
  python3 blender/props/build_props.py --compose-only
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ENV_ASSETS = ROOT / "assets" / "env"
PROPS_WEB = ROOT / "app" / "public" / "env" / "props"
BLEND_OUT = Path(__file__).resolve().parent / "windmill_props.blend"
REVIEW_DIR = ROOT / "review" / "env"


def compose_sheets() -> None:
    from PIL import Image, ImageDraw, ImageFont

    meta = json.loads((ENV_ASSETS / "props.json").read_text())
    props = meta["props"]
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
        f_small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except Exception:
        f_title = f_sub = f_small = ImageFont.load_default()

    for sheet_idx, chunk in enumerate((props[:4], props[4:]), start=1):
        cw, ch = 760, 480
        canvas = Image.new("RGB", (cw * 2 + 24, ch * 2 + 120), (18, 20, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (14, 12),
            f"WP-15 Batch 3 — De Kat True-Scale Props (Sheet {sheet_idx}/2: Phone-Friendly LOD0 + LOD1)",
            fill=(242, 244, 246),
            font=f_title,
        )
        draw.text(
            (14, 42),
            "All props UV-mapped with WP-08 CC0 PBR materials, rendered under overcast_30nov HDRI. Bottom bar = 10 cm ticks.",
            fill=(185, 195, 205),
            font=f_sub,
        )
        for i, p in enumerate(chunk):
            r, c = divmod(i, 2)
            x0 = 8 + c * (cw + 8)
            y0 = 76 + r * (ch + 16)
            im = Image.open(REVIEW_DIR / f"prop_{p['id']}.png").convert("RGB").resize((cw, ch - 38), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            draw.rectangle((x0, y0, x0 + cw - 1, y0 + ch - 39), outline=(72, 76, 82))
            draw.text(
                (x0 + 6, y0 + ch - 34),
                f"{p['name']} [{p['id']}]  |  {p['dims_m']}  |  LOD0: {p['lod0_tris']} tris, LOD1: {p['lod1_tris']} tris",
                fill=(232, 236, 240),
                font=f_small,
            )
            draw.text(
                (x0 + 6, y0 + ch - 17),
                f"Ref: {p['reference']}  |  GLB: {p['glb_kb']:.1f} KB",
                fill=(165, 175, 185),
                font=f_small,
            )
        out_p = REVIEW_DIR / f"props_sheet_{sheet_idx}.png"
        canvas.save(out_p, optimize=True)
        print(f"Wrote {out_p}")


if "--compose-only" in sys.argv:
    compose_sheets()
    sys.exit(0)

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(ROOT / "blender" / "materials"))
from build_materials import build_all_materials


# ---------------------------------------------------------------------------
# Mesh helpers (clean bmesh primitives + world-scale box UV projection)
# ---------------------------------------------------------------------------

def box_project_uv(bm: bmesh.types.BMesh, scale_m: float = 1.0, vertical_grain: bool = False) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    inv = 1.0 / max(scale_m, 0.05)
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                lp[uv_layer].uv = (co.x * inv, co.y * inv)
            elif ax >= ay:
                lp[uv_layer].uv = (co.z * inv, co.y * inv) if vertical_grain else (co.y * inv, co.z * inv)
            else:
                lp[uv_layer].uv = (co.z * inv, co.x * inv) if vertical_grain else (co.x * inv, co.z * inv)


def add_box(bm: bmesh.types.BMesh, size: tuple[float, float, float], center: tuple[float, float, float], mat_idx: int = 0, rot: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    m = Matrix.Translation(center) @ Euler(rot, "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((*size, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def add_prism(bm: bmesh.types.BMesh, pts_xy: list[tuple[float, float]], z0: float, z1: float, mat_idx: int = 0) -> None:
    b_verts = [bm.verts.new((x, y, z0)) for x, y in pts_xy]
    t_verts = [bm.verts.new((x, y, z1)) for x, y in pts_xy]
    n = len(pts_xy)
    f_bot = bm.faces.new(list(reversed(b_verts)))
    f_top = bm.faces.new(t_verts)
    f_bot.material_index = mat_idx
    f_top.material_index = mat_idx
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((b_verts[i], b_verts[j], t_verts[j], t_verts[i]))
        f.material_index = mat_idx


def add_lathe(bm: bmesh.types.BMesh, profile_rz: list[tuple[float, float]], segs: int, mat_idx: int = 0, cap_bottom: bool = True, cap_top: bool = True, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    ox, oy, oz = offset
    rings = []
    for r, z in profile_rz:
        ring = []
        for s in range(segs):
            a = math.tau * s / segs
            ring.append(bm.verts.new((ox + r * math.cos(a), oy + r * math.sin(a), oz + z)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
    if cap_bottom and profile_rz[0][0] > 1e-4:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
    if cap_top and profile_rz[-1][0] > 1e-4:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx


def add_tube_along(bm: bmesh.types.BMesh, pts: list[Vector], radius: float, segs: int, mat_idx: int = 0, cap_ends: bool = True) -> None:
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        up = Vector((0, 0, 1)) if abs(t.z) < 0.92 else Vector((1, 0, 0))
        u = t.cross(up).normalized()
        v = t.cross(u).normalized()
        ring = []
        for s in range(segs):
            a = math.tau * s / segs
            ring.append(bm.verts.new(p + radius * (math.cos(a) * u + math.sin(a) * v)))
        rings.append(ring)
    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
    if cap_ends:
        f0 = bm.faces.new(list(reversed(rings[0])))
        f0.material_index = mat_idx
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx


def finalize_mesh(name: str, bm: bmesh.types.BMesh, mats: list[bpy.types.Material], uv_scale: float = 0.8, vertical_grain: bool = False) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    box_project_uv(bm, scale_m=uv_scale, vertical_grain=vertical_grain)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj["tris"] = len(me.polygons)
    return obj


# ---------------------------------------------------------------------------
# Extra simple prop accent materials (reusing WP-08 PBR aesthetic)
# ---------------------------------------------------------------------------

def make_simple_mat(name: str, color: tuple[float, float, float], roughness: float = 0.85, metallic: float = 0.0, emission: tuple[float, float, float] | None = None, emission_strength: float = 0.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    mat.use_fake_user = True
    return mat


# ---------------------------------------------------------------------------
# 8 Prop Generators (each builds LOD0 and LOD1 cleanly!)
# ---------------------------------------------------------------------------

def build_pigment_barrel(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """1. Wooden pigment barrel (oak staves, wrought-iron hoops, brick-red pigment-stained rim & interior)."""
    bm = bmesh.new()
    segs = 18 if lod == 0 else 10
    # Bulged oak stave profile (H = 0.78 m, belly r = 0.27 m, end r = 0.23 m)
    prof = [(0.228, 0.0), (0.246, 0.14), (0.268, 0.39), (0.246, 0.64), (0.228, 0.78)]
    if lod == 1:
        prof = [(0.228, 0.0), (0.268, 0.39), (0.228, 0.78)]
    add_lathe(bm, prof, segs, mat_idx=0, cap_bottom=True, cap_top=False)
    # Recessed top lip + pigment-filled/stained top rim (mat_idx=2: red pigment stain)
    rim_prof = [(0.228, 0.78), (0.206, 0.78), (0.206, 0.725)]
    add_lathe(bm, rim_prof, segs, mat_idx=2, cap_bottom=False, cap_top=False)
    # Recessed head filled with red pigment powder
    add_lathe(bm, [(0.206, 0.72), (0.206, 0.735)], segs, mat_idx=2, cap_bottom=False, cap_top=True)

    # 4 wrought-iron hoops (mat_idx=1)
    hoop_zs = [0.06, 0.22, 0.56, 0.72] if lod == 0 else [0.10, 0.68]
    for hz in hoop_zs:
        t = abs(hz - 0.39) / 0.39
        r_b = 0.268 - 0.040 * (t * t)
        add_lathe(bm, [(r_b + 0.004, hz - 0.017), (r_b + 0.008, hz - 0.014), (r_b + 0.008, hz + 0.014), (r_b + 0.004, hz + 0.017)], segs, mat_idx=1, cap_bottom=False, cap_top=False)

    return finalize_mesh(f"pigment_barrel_LOD{lod}", bm, [M["oak"], M["iron"], M["red_pigment"]], uv_scale=0.8, vertical_grain=True)


def build_pigment_sack(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """2. Slumped filled burlap/canvas chalk & pigment sack tied at neck with hemp rope."""
    bm = bmesh.new()
    segs = 16 if lod == 0 else 8
    rings_n = 11 if lod == 0 else 5
    # Oval slumped sack profile (H = 0.70 m, base 0.44 x 0.30 m, pinched neck at z=0.56 m, flared collar to 0.70 m)
    rings = []
    for i in range(rings_n):
        u = i / (rings_n - 1)
        z = u * 0.70
        if u < 0.78:
            # Plump lower body tapering to neck
            v = u / 0.78
            rx = 0.14 + 0.095 * math.sin(v * math.pi * 0.85) * (1.0 - 0.35 * v)
            ry = 0.10 + 0.075 * math.sin(v * math.pi * 0.85) * (1.0 - 0.32 * v)
            if i == 0:
                rx, ry = 0.16, 0.11
        else:
            # Pinched neck -> flared ruffle top
            v = (u - 0.78) / 0.22
            rx = 0.068 + 0.055 * v
            ry = 0.055 + 0.042 * v
        ring = []
        for s in range(segs):
            a = math.tau * s / segs
            # Subtle organic fabric wrinkle & slump
            wob = 1.0 + (0.05 * math.sin(3 * a + u * 5.0) + 0.03 * math.cos(5 * a - u * 3.0)) * (0.3 + 0.7 * math.sin(u * math.pi))
            x = rx * math.cos(a) * wob + 0.015 * math.sin(u * math.pi)
            y = ry * math.sin(a) * wob
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(rings_n - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.material_index = 0
            f.smooth = True
    bm.faces.new(list(reversed(rings[0]))).material_index = 0
    bm.faces.new(rings[-1]).material_index = 0

    # Hemp tie rope around neck at z=0.55 m (mat_idx=1)
    n_r = 12 if lod == 0 else 6
    rope_pts = [Vector((0.078 * math.cos(math.tau * s / n_r), 0.064 * math.sin(math.tau * s / n_r), 0.555)) for s in range(n_r + 1)]
    add_tube_along(bm, rope_pts, 0.011, 6 if lod == 0 else 4, mat_idx=1, cap_ends=False)

    return finalize_mesh(f"pigment_sack_LOD{lod}", bm, [M["burlap"], M["rope"]], uv_scale=0.6)


def build_wheelbarrow(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """3. De Kat wooden wheelbarrow ('kruiwagen', faithful to Wikimedia Commons photo).

    True scale: L ~1.55 m, W ~0.64 m, H ~0.68 m. Wheel at +X front, handles at -X rear.
    """
    bm = bmesh.new()
    # Twin side beams / shafts running from front axle (x=+0.58) to rear handles (x=-0.92), slight flare
    for side in (-1.0, 1.0):
        # Main beam from front (+0.60, side*0.18, 0.21) to handle (-0.90, side*0.26, 0.44)
        p0 = Vector((0.60, side * 0.175, 0.21))
        p1 = Vector((-0.25, side * 0.22, 0.30))
        p2 = Vector((-0.90, side * 0.265, 0.43))
        for a, b in ((p0, p1), (p1, p2)):
            mid = 0.5 * (a + b)
            d = b - a
            L = d.length
            yaw = math.atan2(d.y, d.x)
            pitch = -math.asin(d.z / max(L, 1e-5))
            add_box(bm, (L, 0.048, 0.058), tuple(mid), mat_idx=0, rot=(0.0, pitch, yaw))

        # Thick rear vertical support leg (x=-0.32, grounded z=0..0.52)
        add_box(bm, (0.052, 0.048, 0.54), (-0.31, side * 0.235, 0.27), mat_idx=0)
        # Diagonal leg brace
        if lod == 0:
            add_box(bm, (0.30, 0.036, 0.042), (-0.17, side * 0.22, 0.21), mat_idx=0, rot=(0.0, -0.58, 0.0))
        # Front wheel-guard post
        add_box(bm, (0.045, 0.042, 0.22), (0.56, side * 0.185, 0.32), mat_idx=0)

    # Cross tie bars under the box
    add_box(bm, (0.05, 0.40, 0.045), (0.58, 0.0, 0.21), mat_idx=0)
    add_box(bm, (0.05, 0.48, 0.045), (-0.31, 0.0, 0.26), mat_idx=0)

    # Flared planked chute box (floor + sloped front + angled rear + twin stepped side walls)
    # Floor panel
    add_box(bm, (0.56, 0.42, 0.028), (-0.03, 0.0, 0.31), mat_idx=0, rot=(0.0, -0.10, 0.0))
    # Sloped front discharge chute
    add_box(bm, (0.46, 0.45, 0.028), (0.42, 0.0, 0.45), mat_idx=0, rot=(0.0, -0.52, 0.0))
    # Rear angled headboard
    add_box(bm, (0.028, 0.54, 0.38), (-0.36, 0.0, 0.49), mat_idx=0, rot=(0.0, -0.28, 0.0))
    # Twin flared planked side walls (stepped top silhouette as in De Kat kruiwagen photo!)
    for side in (-1.0, 1.0):
        # Side polygon extruded by 2.4 cm wall thickness
        pts_xz = [(-0.34, 0.30), (0.24, 0.28), (0.64, 0.51), (0.64, 0.56), (0.20, 0.50), (0.08, 0.64), (-0.42, 0.67)]
        y_in = side * (0.23 if side > 0 else 0.23)
        y0 = side * 0.225
        y1 = side * 0.252
        # Build flared side panel (wider at top than bottom)
        vi = [bm.verts.new((x, side * (0.205 + 0.14 * (z - 0.28)), z)) for x, z in pts_xz]
        vo = [bm.verts.new((x, side * (0.230 + 0.14 * (z - 0.28)), z)) for x, z in pts_xz]
        if side < 0:
            vi, vo = vo, vi
        bm.faces.new(list(reversed(vi))).material_index = 0
        bm.faces.new(vo).material_index = 0
        for i in range(len(pts_xz)):
            j = (i + 1) % len(pts_xz)
            bm.faces.new((vi[i], vi[j], vo[j], vo[i])).material_index = 0

        # Iron lower reinforcement strap along chute edge (mat_idx=1)
        if lod == 0:
            add_box(bm, (0.44, 0.012, 0.024), (0.42, side * 0.255, 0.41), mat_idx=1, rot=(0.0, -0.50, 0.0))

    # Front wooden spoked wheel + wrought-iron tire (centre x=+0.41, y=0, z=0.21, R=0.21 m)
    wx, wz, wr = 0.41, 0.21, 0.21
    wsegs = 18 if lod == 0 else 10
    # Outer iron tire (mat_idx=1) & wooden felloe rim (mat_idx=0)
    for r_out, r_in, half_w, midx in ((wr, wr - 0.012, 0.028, 1), (wr - 0.012, wr - 0.048, 0.025, 0)):
        ring_l_out = [bm.verts.new((wx + r_out * math.cos(math.tau * s / wsegs), -half_w, wz + r_out * math.sin(math.tau * s / wsegs))) for s in range(wsegs)]
        ring_r_out = [bm.verts.new((wx + r_out * math.cos(math.tau * s / wsegs), +half_w, wz + r_out * math.sin(math.tau * s / wsegs))) for s in range(wsegs)]
        ring_l_in = [bm.verts.new((wx + r_in * math.cos(math.tau * s / wsegs), -half_w, wz + r_in * math.sin(math.tau * s / wsegs))) for s in range(wsegs)]
        ring_r_in = [bm.verts.new((wx + r_in * math.cos(math.tau * s / wsegs), +half_w, wz + r_in * math.sin(math.tau * s / wsegs))) for s in range(wsegs)]
        for s in range(wsegs):
            sn = (s + 1) % wsegs
            for quad in (
                (ring_l_out[s], ring_r_out[s], ring_r_out[sn], ring_l_out[sn]),
                (ring_r_in[s], ring_l_in[s], ring_l_in[sn], ring_r_in[sn]),
                (ring_l_in[s], ring_l_out[s], ring_l_out[sn], ring_l_in[sn]),
                (ring_r_out[s], ring_r_in[s], ring_r_in[sn], ring_r_out[sn]),
            ):
                f = bm.faces.new(quad)
                f.material_index = midx
    # Wheel hub + 6 wooden spokes + iron axle
    add_tube_along(bm, [Vector((wx, -0.07, wz)), Vector((wx, 0.07, wz))], 0.045, 10 if lod == 0 else 6, mat_idx=0)
    add_tube_along(bm, [Vector((wx, -0.22, wz)), Vector((wx, 0.22, wz))], 0.015, 8 if lod == 0 else 5, mat_idx=1)
    if lod == 0:
        for k in range(6):
            a = math.tau * k / 6.0
            p_end = Vector((wx + (wr - 0.04) * math.cos(a), 0.0, wz + (wr - 0.04) * math.sin(a)))
            add_tube_along(bm, [Vector((wx, 0.0, wz)), p_end], 0.016, 6, mat_idx=0)

    return finalize_mesh(f"wheelbarrow_LOD{lod}", bm, [M["pine"], M["iron"]], uv_scale=1.0)


def build_shovel(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """4. Traditional wooden chalk/grain scoop shovel ('schop', IMG_2053) paired with iron-blade floor shovel."""
    bm = bmesh.new()
    segs = 10 if lod == 0 else 6
    # Standing upright slightly leaned (H = 1.32 m)
    # Scoop blade (wooden grain/chalk scoop, 0.28 m W x 0.36 m H, curved cheeks)
    add_box(bm, (0.28, 0.022, 0.34), (0.0, 0.0, 0.17), mat_idx=0)
    # Raised wooden side cheeks on the scoop
    for sx in (-0.135, 0.135):
        add_box(bm, (0.018, 0.052, 0.26), (sx, -0.022, 0.21), mat_idx=0)
    # Back heel block & iron wear lip at bottom edge (mat_idx=1)
    add_box(bm, (0.28, 0.048, 0.036), (0.0, -0.015, 0.33), mat_idx=0)
    add_box(bm, (0.282, 0.026, 0.030), (0.0, 0.0, 0.015), mat_idx=1)
    # Wooden shaft (z = 0.33 .. 1.28 m)
    add_tube_along(bm, [Vector((0.0, 0.0, 0.33)), Vector((0.0, 0.02, 0.80)), Vector((0.0, 0.04, 1.28))], 0.018, segs, mat_idx=0)
    # T-handle grip at top
    add_tube_along(bm, [Vector((-0.075, 0.04, 1.29)), Vector((0.075, 0.04, 1.29))], 0.017, segs, mat_idx=0)
    # Iron ferrule ring at neck
    add_tube_along(bm, [Vector((0.0, 0.0, 0.33)), Vector((0.0, 0.005, 0.42))], 0.022, segs, mat_idx=1)

    return finalize_mesh(f"shovel_LOD{lod}", bm, [M["oak"], M["iron"]], uv_scale=0.8, vertical_grain=True)


def build_rope_barrier(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """5. Visitor rope barrier bay (2 wooden posts + catenary hemp rope + hanging DANGER sign, IMG_2036)."""
    bm = bmesh.new()
    segs = 10 if lod == 0 else 6
    span = 1.90
    post_h = 0.90

    for sx in (-span * 0.5, span * 0.5):
        # Weighted wooden plinth base
        add_box(bm, (0.26, 0.26, 0.045), (sx, 0.0, 0.0225), mat_idx=0)
        add_box(bm, (0.16, 0.16, 0.050), (sx, 0.0, 0.07), mat_idx=0)
        # Octagonal/turned vertical post
        add_lathe(bm, [(0.042, 0.09), (0.038, post_h - 0.05), (0.048, post_h - 0.02), (0.028, post_h + 0.02)], segs, mat_idx=0, offset=(sx, 0.0, 0.0))
        # Wrought-iron eye-ring collar (mat_idx=1)
        add_lathe(bm, [(0.044, post_h - 0.09), (0.044, post_h - 0.06)], segs, mat_idx=1, offset=(sx, 0.0, 0.0))

    # Catenary sagging twisted hemp rope (mat_idx=2)
    n_pts = 17 if lod == 0 else 7
    rope_pts = []
    for i in range(n_pts):
        u = i / (n_pts - 1)
        x = (u - 0.5) * (span - 0.06)
        sag = 0.18 * (1.0 - (2.0 * u - 1.0) ** 2)
        rope_pts.append(Vector((x, 0.0, (post_h - 0.075) - sag)))
    add_tube_along(bm, rope_pts, 0.014, 8 if lod == 0 else 5, mat_idx=2)

    # Hanging black & white "DANGER" placard at left-third of rope (as seen in IMG_2036!)
    sign_x = -0.35
    sign_z = (post_h - 0.075) - 0.18 * (1.0 - (2.0 * 0.31 - 1.0) ** 2) - 0.075
    add_box(bm, (0.22, 0.008, 0.11), (sign_x, 0.0, sign_z), mat_idx=3)
    # White border/label accent bar on front & back
    add_box(bm, (0.18, 0.011, 0.055), (sign_x, 0.0, sign_z + 0.005), mat_idx=4)

    return finalize_mesh(f"rope_barrier_LOD{lod}", bm, [M["oak_dusted"], M["iron"], M["rope"], M["sign_dark"], M["white"]], uv_scale=0.8)


def build_lantern(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """6. Hanging warm-amber interior mill lantern (IMG_2036 & IMG_2037)."""
    bm = bmesh.new()
    # Lantern hangs from z=0.92 down to z=0.0 (origin at bottom of lantern body for easy placement)
    # Bottom forged iron tray & finial (mat_idx=0: wrought iron)
    add_box(bm, (0.18, 0.18, 0.022), (0.0, 0.0, 0.04), mat_idx=0)
    add_box(bm, (0.20, 0.20, 0.016), (0.0, 0.0, 0.056), mat_idx=0)
    add_lathe(bm, [(0.006, 0.0), (0.022, 0.03)], 6, mat_idx=0)

    # 4 slim corner wrought-iron frame bars (z=0.06..0.33)
    for sx in (-0.086, 0.086):
        for sy in (-0.086, 0.086):
            add_box(bm, (0.014, 0.014, 0.27), (sx, sy, 0.195), mat_idx=0)

    # Warm glowing amber glass diffuser box (mat_idx=1: emissive warm amber glass)
    add_box(bm, (0.16, 0.16, 0.255), (0.0, 0.0, 0.195), mat_idx=1)

    # Pyramidal vented iron roof hood (z=0.33..0.44)
    b_ring = [bm.verts.new((sx * 0.115, sy * 0.115, 0.33)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    t_ring = [bm.verts.new((sx * 0.042, sy * 0.042, 0.42)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    bm.faces.new(list(reversed(b_ring))).material_index = 0
    bm.faces.new(t_ring).material_index = 0
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((b_ring[i], b_ring[j], t_ring[j], t_ring[i])).material_index = 0
    # Chimney cap + hanging stem rod (z=0.42..0.90)
    add_box(bm, (0.07, 0.07, 0.028), (0.0, 0.0, 0.435), mat_idx=0)
    add_tube_along(bm, [Vector((0, 0, 0.45)), Vector((0, 0, 0.90))], 0.008, 6 if lod == 0 else 4, mat_idx=0)

    return finalize_mesh(f"lantern_LOD{lod}", bm, [M["iron"], M["lantern_glow"]], uv_scale=0.5)


def build_stage_rope_hook(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """7. Stage iron rope hook ('kruihaak' + recessed forged deck U-staple, Commons 'kruireep')."""
    bm = bmesh.new()
    segs = 10 if lod == 0 else 6
    # Bolted deck flange plate (0.22 m Y x 0.065 m X x 0.014 m Z, sitting at z=0)
    add_box(bm, (0.065, 0.22, 0.014), (0.0, 0.0, 0.007), mat_idx=0)
    # 2 square forged bolt heads
    for sy in (-0.088, 0.088):
        add_box(bm, (0.022, 0.022, 0.014), (0.0, sy, 0.020), mat_idx=0)

    # Arched forged U-staple rising 0.075 m above deck plate
    staple_pts = [
        Vector((0.0, -0.068, 0.012)),
        Vector((0.0, -0.068, 0.065)),
        Vector((0.0, -0.048, 0.082)),
        Vector((0.0, 0.048, 0.082)),
        Vector((0.0, 0.068, 0.065)),
        Vector((0.0, 0.068, 0.012)),
    ]
    add_tube_along(bm, staple_pts, 0.010, segs, mat_idx=0)

    # Forged eye-bar hook engaged under the U-staple and extending toward +X (toward winding wheel!)
    # Flat hook nose catching behind the staple (x=-0.12..-0.01)
    add_box(bm, (0.12, 0.032, 0.016), (-0.06, 0.0, 0.034), mat_idx=0)
    add_box(bm, (0.022, 0.036, 0.042), (-0.11, 0.0, 0.022), mat_idx=0)
    # Tapered forged shank from x=-0.01 to x=+0.20
    add_tube_along(bm, [Vector((-0.01, 0.0, 0.036)), Vector((0.20, 0.0, 0.042))], 0.011, segs, mat_idx=0)
    # Large forged eye ring (centre x=+0.245, R=0.045 m) for the kruireep winding rope
    n_ring = 14 if lod == 0 else 8
    ring_pts = [Vector((0.245 + 0.045 * math.cos(math.tau * s / n_ring), 0.045 * math.sin(math.tau * s / n_ring), 0.042)) for s in range(n_ring + 1)]
    add_tube_along(bm, ring_pts, 0.012, 8 if lod == 0 else 4, mat_idx=0, cap_ends=False)

    return finalize_mesh(f"stage_rope_hook_LOD{lod}", bm, [M["iron"]], uv_scale=0.35)


def build_chalk_lumps(M: dict[str, bpy.types.Material], lod: int) -> bpy.types.Object:
    """8. Slatted wooden drying-shed tray stacked with jagged white champagne-chalk lumps (IMG_2065)."""
    bm = bmesh.new()
    # Slatted wooden tray (1.10 m X x 0.56 m Y x 0.13 m H)
    add_box(bm, (1.10, 0.028, 0.12), (0.0, -0.266, 0.06), mat_idx=0)
    add_box(bm, (1.10, 0.028, 0.12), (0.0, +0.266, 0.06), mat_idx=0)
    add_box(bm, (0.028, 0.504, 0.12), (-0.536, 0.0, 0.06), mat_idx=0)
    add_box(bm, (0.028, 0.504, 0.12), (+0.536, 0.0, 0.06), mat_idx=0)
    # Bottom slats (5 slats in LOD0, 1 slab in LOD1)
    if lod == 0:
        for iy in range(5):
            sy = -0.21 + iy * 0.105
            add_box(bm, (1.06, 0.082, 0.018), (0.0, sy, 0.015), mat_idx=0)
    else:
        add_box(bm, (1.06, 0.50, 0.018), (0.0, 0.0, 0.015), mat_idx=0)

    # Faceted raw champagne chalk lumps piled cleanly inside the tray (mat_idx=1: matte chalk rock)
    rng = random.Random(2065)
    n_lumps = 14 if lod == 0 else 6
    subdiv = 2 if lod == 0 else 1
    for i in range(n_lumps):
        col = i % 5 if lod == 0 else i % 3
        row = i // 5 if lod == 0 else i // 3
        lx = -0.38 + (col * 0.19 if lod == 0 else col * 0.34) + rng.uniform(-0.04, 0.04)
        ly = -0.15 + (row * 0.14 if lod == 0 else row * 0.24) + rng.uniform(-0.03, 0.03)
        lz = 0.09 + (0.08 if i >= 10 else 0.0) + rng.uniform(-0.01, 0.02)
        rx = rng.uniform(0.085, 0.135) if lod == 0 else rng.uniform(0.13, 0.17)
        ry = rng.uniform(0.075, 0.115) if lod == 0 else rng.uniform(0.11, 0.15)
        rz = rng.uniform(0.065, 0.105) if lod == 0 else rng.uniform(0.08, 0.12)
        res = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        verts = res["verts"]
        rot = Euler((rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28))).to_matrix()
        for v in verts:
            # Faceted quarry-broken rock irregularity
            jitter = 1.0 + 0.24 * math.sin(v.co.x * 4.3 + i) * math.cos(v.co.y * 3.7 - i) + rng.uniform(-0.10, 0.10)
            p = Vector((v.co.x * rx * jitter, v.co.y * ry * jitter, v.co.z * rz * jitter))
            v.co = (rot @ p) + Vector((lx, ly, lz))
        vset = set(verts)
        for f in bm.faces:
            if all(v in vset for v in f.verts):
                f.material_index = 1
                f.smooth = False

    return finalize_mesh(f"chalk_lumps_LOD{lod}", bm, [M["oak_dusted"], M["chalk_rock"]], uv_scale=0.6)


# ---------------------------------------------------------------------------
# Studio rendering of each prop (with 10 cm metric scale bar!)
# ---------------------------------------------------------------------------

def render_prop_still(obj: bpy.types.Object, out_path: Path, hdri_cfg: dict) -> None:
    scene = bpy.context.scene
    # Hide all other meshes temporarily
    others = [o for o in scene.objects if o.type == "MESH" and o != obj]
    for o in others:
        o.hide_render = True
    obj.hide_render = False
    orig_loc = obj.location.copy()
    obj.location = (0.0, 0.0, 0.0)

    # Compute bounding box
    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(b) for b in obj.bound_box]
    min_v = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    max_v = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    size = max_v - min_v
    center = 0.5 * (min_v + max_v)
    span = max(size.x, size.y, size.z, 0.35)

    # Studio backdrop + 10 cm ruler bar placed in front of the prop
    temp_objs = []
    floor_m = make_simple_mat("_TmpStudio", (0.19, 0.20, 0.21), roughness=0.85)
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, min_v.z - 0.002))
    fl = bpy.context.active_object
    fl.data.materials.append(floor_m)
    temp_objs.append(fl)

    # Metric ruler bar (10 cm ticks spanning ~max(0.4, round(size.x)))
    r_dark = make_simple_mat("_TmpRD", (0.04, 0.04, 0.045), roughness=0.6)
    r_light = make_simple_mat("_TmpRL", (0.85, 0.85, 0.83), roughness=0.6)
    n_ticks = max(4, min(14, int(math.ceil(max(size.x, 0.40) / 0.10))))
    bar_w = n_ticks * 0.10
    y_bar = min_v.y - max(0.12, span * 0.16)
    for t in range(n_ticks):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(center.x - bar_w * 0.5 + (t + 0.5) * 0.10, y_bar, min_v.z + 0.008))
        tb = bpy.context.active_object
        tb.scale = (0.099, 0.025, 0.016)
        bpy.ops.object.transform_apply(scale=True)
        tb.data.materials.append(r_light if t % 2 == 0 else r_dark)
        temp_objs.append(tb)

    # 3/4 camera framing the entire prop + metric ruler cleanly inside 16:9
    cam_d = bpy.data.cameras.new("_PropCam")
    cam_d.lens = 45.0
    cam = bpy.data.objects.new("_PropCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    dist = max(size.z * 3.10, span * 2.35)
    cam.location = center + Vector((dist * 0.42, -dist * 0.88, dist * 0.46))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    temp_objs.append(cam)

    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)

    # Cleanup temp studio objects & restore
    for to in temp_objs:
        bpy.data.objects.remove(to, do_unlink=True)
    obj.location = orig_loc
    for o in others:
        o.hide_render = False


def main() -> None:
    PROPS_WEB.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Load our WP-08 1K PBR materials (compact for phone GLBs!)
    wp08 = build_all_materials(resolution="1k")
    M = {
        "oak": wp08["mat_weathered_oak"],
        "oak_dusted": wp08["mat_weathered_oak_dusted"],
        "pine": wp08["mat_worn_pine_floor"],
        "iron": wp08["mat_wrought_iron"],
        "rope": wp08["mat_rope"],
        "burlap": make_simple_mat("mat_prop_burlap_canvas", (0.48, 0.41, 0.30), roughness=0.92),
        "white": wp08["mat_mill_white_trim"],
        "red_pigment": make_simple_mat("mat_prop_red_pigment", (0.31, 0.055, 0.032), roughness=0.95),
        "chalk_rock": make_simple_mat("mat_prop_chalk_rock", (0.76, 0.72, 0.64), roughness=0.95),
        "sign_dark": make_simple_mat("mat_prop_sign_dark", (0.04, 0.042, 0.045), roughness=0.55),
        "lantern_glow": make_simple_mat("mat_prop_lantern_glow", (0.95, 0.74, 0.40), roughness=0.25, emission=(1.0, 0.72, 0.32), emission_strength=4.5),
    }

    PROP_SPECS = [
        ("pigment_barrel", "Pigment barrel (stained oak)", build_pigment_barrel, "0.54 x 0.54 x 0.78 m", "IMG_2052 / IMG_2053 barrels & kapperij"),
        ("pigment_sack", "Chalk / pigment sack", build_pigment_sack, "0.46 x 0.32 x 0.70 m", "IMG_2053 / IMG_2054 cloth sacks"),
        ("wheelbarrow", "Wooden wheelbarrow (kruiwagen)", build_wheelbarrow, "1.55 x 0.64 x 0.68 m", "Commons 'Molen De Kat, kruiwagen.jpg'"),
        ("shovel", "Wooden chalk scoop shovel (schop)", build_shovel, "0.28 x 0.14 x 1.32 m", "IMG_2053 leaning wooden scoop shovel"),
        ("rope_barrier", "Visitor rope barrier + DANGER sign", build_rope_barrier, "2.16 x 0.26 x 0.92 m", "IMG_2036 open-runner rope barrier"),
        ("lantern", "Hanging interior mill lantern", build_lantern, "0.23 x 0.23 x 0.90 m", "IMG_2036 / IMG_2037 warm amber lanterns"),
        ("stage_rope_hook", "Stage iron rope hook (kruihaak)", build_stage_rope_hook, "0.42 x 0.22 x 0.09 m", "Commons 'Molen De Kat, kruireep.jpg'"),
        ("chalk_lumps", "Drying-shed chalk tray & lumps", build_chalk_lumps, "1.10 x 0.56 x 0.24 m", "IMG_2065 white chalk racks in drying shed"),
    ]

    built_records = []
    lod0_objs = []
    for idx, (pid, pname, builder, dims_m, ref_str) in enumerate(PROP_SPECS):
        o0 = builder(M, lod=0)
        o1 = builder(M, lod=1)
        # Arrange cleanly in library .blend (LOD0 row at y=0, LOD1 row at y=2.6)
        o0.location = (idx * 2.4, 0.0, 0.0)
        o1.location = (idx * 2.4, 2.6, 0.0)
        o0["prop_id"] = pid
        o0["lod"] = 0
        o1["prop_id"] = pid
        o1["lod"] = 1

        # Export per-prop phone-friendly GLB (at origin!) containing both LOD0 and LOD1
        orig0, orig1 = o0.location.copy(), o1.location.copy()
        o0.location = (0.0, 0.0, 0.0)
        o1.location = (0.0, 0.0, 0.0)
        bpy.ops.object.select_all(action="DESELECT")
        o0.select_set(True)
        o1.select_set(True)
        glb_path = PROPS_WEB / f"{pid}.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            use_selection=True,
            export_extras=True,
            export_image_format="WEBP",
            export_image_quality=78,
        )
        o0.location, o1.location = orig0, orig1

        glb_kb = glb_path.stat().st_size / 1024.0
        print(f"[{idx+1}/8] {pid:18s} LOD0={o0['tris']:4d} tris  LOD1={o1['tris']:4d} tris  GLB={glb_kb:.1f} KB")
        built_records.append({
            "id": pid,
            "name": pname,
            "dims_m": dims_m,
            "reference": ref_str,
            "lod0_node": o0.name,
            "lod1_node": o1.name,
            "lod0_tris": int(o0["tris"]),
            "lod1_tris": int(o1["tris"]),
            "glb": f"app/public/env/props/{pid}.glb",
            "glb_url": f"/env/props/{pid}.glb",
            "glb_kb": round(glb_kb, 1),
        })
        lod0_objs.append((pid, o0))

    # Save Blender props library (.blend with relative image links!)
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    except Exception:
        pass
    print(f"Saved Blender props library: {BLEND_OUT} ({BLEND_OUT.stat().st_size / 1024:.1f} KB)")

    # Write props manifests
    manifest = {
        "project": "De Kat (Zaanse Schans) — WP-15 True-Scale Props (Phone-Friendly LOD0 + LOD1)",
        "blender_library": "blender/props/windmill_props.blend",
        "license": "Original procedural geometry + WP-08 CC0 PBR materials (CC0 1.0 Universal)",
        "props": built_records,
    }
    (ENV_ASSETS / "props.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (PROPS_WEB / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Configure Cycles Metal GPU + overcast_30nov HDRI for prop stills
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
    scene.view_settings.exposure = -0.10
    scene.render.resolution_x = 800
    scene.render.resolution_y = 480

    world = bpy.data.worlds.new("PropStudio")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.95
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str((ROOT / ov["blender"]["hdri_path"]).resolve()), check_existing=True)
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Soft studio key light so prop forms & iron/wood sheen read crisply
    kd = bpy.data.lights.new("PropKey", type="AREA")
    kd.size = 2.5
    kd.energy = 140.0
    ko = bpy.data.objects.new("PropKey", kd)
    scene.collection.objects.link(ko)
    ko.location = (2.2, -2.8, 2.6)
    ko.rotation_euler = (Vector((0, 0, 0.35)) - ko.location).to_track_quat("-Z", "Y").to_euler()

    for pid, o0 in lod0_objs:
        render_prop_still(o0, REVIEW_DIR / f"prop_{pid}.png", ov)
        print(f"Rendered prop still: prop_{pid}.png")


if __name__ == "__main__":
    main()
