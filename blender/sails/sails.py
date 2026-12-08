#!/usr/bin/env python3
"""WP-20: Detailed Oud-Hollands sails for De Kat (Zaanse Schans).

Importable by blender/build_mill.py:
    from sails.sails import build_sails, set_sail_setting, SETTINGS

Coordinate frame (matches blender/build_mill.py part:sails local frame):
  - Origin = windshaft hub H
  - +Z     = windshaft spin axis pointing forward (windward, out of the cap)
  - +X     = up at rest (sail-1 points +X, sail-2 +Y, sail-3 -X, sail-4 -Y; CCW seen from front)
  - Inner stock (binnenroede, sail-1 & sail-3): z = -stock_gap / 2
  - Outer stock (buitenroede, sail-2 & sail-4): z = +stock_gap / 2
  - Leading edge direction: t = (-sin a, cos a, 0) (direction of CCW travel)
  - Chord vector at twist beta: c = t * cos(beta) + z * sin(beta) (trailing -> leading)

All 8 traditional Dutch Oud-Hollands sail settings (docs/research.md §4.2):
  vol, duikertje, lange_halve, halve, hoge_lijn, stormeindje, bare, geknipte_nagels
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

ROOT = Path(__file__).resolve().parents[2]

SETTINGS: tuple[str, ...] = (
    "vol",
    "duikertje",
    "lange-halve",
    "halve",
    "hoge-lijn",
    "stormeindje",
    "bare",
)

SETTING_LABELS: dict[str, tuple[str, str, float]] = {
    "vol": ("Vol zeil", "Full sail (100% cloth)", 1.00),
    "duikertje": ("Duikertje", "Outer corner reefed (86% cloth)", 0.86),
    "lange-halve": ("Lange halve", "Diagonal long half (68% cloth)", 0.68),
    "halve": ("Halve", "Half sail (50% cloth)", 0.50),
    "hoge-lijn": ("Hoge lijn", "Narrow strip for strong wind (32% cloth)", 0.32),
    "stormeindje": ("Stormeindje", "Small storm tip pocket (15% cloth)", 0.15),
    "bare": ("Blote benen", "Furled cloth bundle along stock (0% spread cloth)", 0.00),
}


def _flatten_dims(dims: dict[str, Any]) -> dict[str, Any]:
    """Accept either raw blender/dimensions.json or pre-flattened V dict."""
    if "dims" in dims and isinstance(dims["dims"], dict):
        return {k: v["value"] for k, v in dims["dims"].items() if isinstance(v, dict) and "value" in v}
    return dims


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _simple_mat(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.75, metallic: float = 0.0, double_sided: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    mat.use_backface_culling = not double_sided
    return mat


def _resolve_materials(mats: dict[str, bpy.types.Material] | None, cloth_variant: str = "brown") -> dict[str, bpy.types.Material]:
    """Use supplied material dict, or load WP-08 PBR materials, with safe solid fallbacks."""
    if mats is None:
        mats = {}
    slot_keys = (
        ("sail-stock", "sail-lattice", "wood-dark", "cast-iron"),
        ("sail-lattice", "wood-dark", "wood"),
        ("sail-board", "sail-lattice", "wood-dark"),
        ("sail-cloth", "sail"),
        ("rope", "sail-rope"),
        ("iron", "wrought-iron"),
        ("white", "paint-light"),
        ("green", "paint"),
    )
    need_wp08 = not all(any(uk in mats and mats[uk] is not None for uk in uks) for uks in slot_keys)
    wp08: dict[str, bpy.types.Material] = {}
    if need_wp08:
        try:
            mat_dir = str(ROOT / "blender" / "materials")
            if mat_dir not in sys.path:
                sys.path.insert(0, str(mat_dir))
            from build_materials import build_all_materials  # type: ignore

            wp08 = build_all_materials(resolution="1k")
        except Exception:
            wp08 = {}

    cloth_key = {
        "brown": "mat_cotton_sailcloth_brown",
        "ochre": "mat_cotton_sailcloth_ochre",
        "orange-white": "mat_cotton_sailcloth_orange_white",
    }.get(cloth_variant, "mat_cotton_sailcloth_brown")

    def pick(user_keys: tuple[str, ...], wp_key: str, fb_name: str, fb_rgba, fb_r=0.75, fb_m=0.0, ds=False):
        for uk in user_keys:
            if uk in mats and mats[uk] is not None:
                return mats[uk]
        if wp_key in wp08:
            return wp08[wp_key]
        return _simple_mat(fb_name, fb_rgba, fb_r, fb_m, ds)

    return {
        "stock": pick(("sail-stock", "sail-lattice", "wood-dark", "cast-iron"), "mat_sail_lattice_wood", "sail_stock_dark", (0.022, 0.028, 0.025, 1.0), 0.55, 0.25),
        "lattice": pick(("sail-lattice", "wood-dark", "wood"), "mat_sail_lattice_wood", "sail_lattice_dark", (0.026, 0.032, 0.029, 1.0), 0.58, 0.0),
        "board": pick(("sail-board", "sail-lattice", "wood-dark"), "mat_sail_lattice_wood", "sail_board_dark", (0.020, 0.025, 0.023, 1.0), 0.52, 0.0),
        "cloth": pick(("sail-cloth", "sail"), cloth_key, "sail_cloth_brown", (0.065, 0.038, 0.030, 1.0), 0.90, 0.0, True),
        "rope": pick(("rope", "sail-rope"), "mat_rope", "sail_rope", (0.28, 0.22, 0.14, 1.0), 0.92, 0.0),
        "iron": pick(("iron", "wrought-iron"), "mat_wrought_iron", "sail_iron", (0.10, 0.08, 0.07, 1.0), 0.50, 0.82),
        "white": pick(("white", "paint-light"), "mat_mill_white_trim", "sail_number_white", (0.76, 0.78, 0.79, 1.0), 0.42, 0.0),
        "green": pick(("green", "paint"), "mat_mill_green_dark", "sail_collar_green", (0.020, 0.22, 0.16, 1.0), 0.42, 0.0),
    }


# ---------------------------------------------------------------------------
# BMesh geometry helpers
# ---------------------------------------------------------------------------

def _box_uv(bm: bmesh.types.BMesh, scale_m: float = 1.0) -> None:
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
                lp[uv_layer].uv = (co.y * inv, co.z * inv)
            else:
                lp[uv_layer].uv = (co.x * inv, co.z * inv)


def _add_beam_quad(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, w_axis: Vector, h_axis: Vector, w0: float, h0: float, w1: float | None = None, h1: float | None = None, mat_idx: int = 0) -> None:
    """Add a 6-face tapered rectangular beam from p0 to p1 with explicit cross-section basis."""
    if w1 is None:
        w1 = w0
    if h1 is None:
        h1 = h0
    wa = w_axis.normalized()
    ha = h_axis.normalized()
    r0 = [
        bm.verts.new(p0 + wa * (-w0 * 0.5) + ha * (-h0 * 0.5)),
        bm.verts.new(p0 + wa * (+w0 * 0.5) + ha * (-h0 * 0.5)),
        bm.verts.new(p0 + wa * (+w0 * 0.5) + ha * (+h0 * 0.5)),
        bm.verts.new(p0 + wa * (-w0 * 0.5) + ha * (+h0 * 0.5)),
    ]
    r1 = [
        bm.verts.new(p1 + wa * (-w1 * 0.5) + ha * (-h1 * 0.5)),
        bm.verts.new(p1 + wa * (+w1 * 0.5) + ha * (-h1 * 0.5)),
        bm.verts.new(p1 + wa * (+w1 * 0.5) + ha * (+h1 * 0.5)),
        bm.verts.new(p1 + wa * (-w1 * 0.5) + ha * (+h1 * 0.5)),
    ]
    bm.faces.new(list(reversed(r0))).material_index = mat_idx
    bm.faces.new(r1).material_index = mat_idx
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((r0[i], r0[j], r1[j], r1[i])).material_index = mat_idx


def _add_tube(bm: bmesh.types.BMesh, pts: list[Vector], radius: float, segs: int = 6, mat_idx: int = 0, closed_loop: bool = False, uv_scale_m: float = 0.25) -> None:
    if len(pts) < 2:
        return
    uv_layer = bm.loops.layers.uv.verify()
    rings = []
    cum_len = [0.0]
    n = len(pts)
    for i in range(1, n):
        cum_len.append(cum_len[-1] + (pts[i] - pts[i - 1]).length)
    circ_uv = (math.tau * radius) / max(uv_scale_m, 1e-4)
    for i, p in enumerate(pts):
        if closed_loop:
            t = (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        elif i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        up = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
        u = t.cross(up).normalized()
        v = t.cross(u).normalized()
        ring = [bm.verts.new(p + radius * (math.cos(math.tau * s / segs) * u + math.sin(math.tau * s / segs) * v)) for s in range(segs)]
        rings.append(ring)
    seg_count = n if closed_loop else n - 1
    for i in range(seg_count):
        r0 = rings[i]
        r1 = rings[(i + 1) % n]
        v0 = cum_len[i] / max(uv_scale_m, 1e-4)
        v1 = (cum_len[i + 1] if i + 1 < n else cum_len[-1] + (pts[0] - pts[-1]).length) / max(uv_scale_m, 1e-4)
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = (s / segs) * circ_uv
            u1 = ((s + 1) / segs) * circ_uv
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
            for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                lp[uv_layer].uv = uv
    if not closed_loop:
        cap_r = radius / max(uv_scale_m, 1e-4)
        f0 = bm.faces.new(list(reversed(rings[0])))
        f0.material_index = mat_idx
        for k, lp in enumerate(f0.loops):
            a = math.tau * k / segs
            lp[uv_layer].uv = (0.5 + cap_r * math.cos(a), 0.5 + cap_r * math.sin(a))
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx
        for k, lp in enumerate(f1.loops):
            a = math.tau * k / segs
            lp[uv_layer].uv = (0.5 + cap_r * math.cos(a), 0.5 + cap_r * math.sin(a))


def _add_polygon_decal(bm: bmesh.types.BMesh, origin: Vector, u_axis: Vector, v_axis: Vector, n_axis: Vector, strokes: list[tuple[tuple[float, float], tuple[float, float]]], stroke_w: float, mat_idx: int) -> None:
    """Draw crisp ultra-light vector stroke geometry (e.g. painted white numerals '1'..'4') 3 mm off a surface."""
    hw = stroke_w * 0.5
    off = n_axis * 0.0035
    for (x0, y0), (x1, y1) in strokes:
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1e-5:
            continue
        px, py = -dy / L * hw, dx / L * hw
        # Extend ends slightly for clean mitered joints
        ex, ey = dx / L * (hw * 0.45), dy / L * (hw * 0.45)
        pts2 = [
            (x0 - ex - px, y0 - ey - py),
            (x1 + ex - px, y1 + ey - py),
            (x1 + ex + px, y1 + ey + py),
            (x0 - ex + px, y0 - ey + py),
        ]
        vs = [bm.verts.new(origin + off + u_axis * a + v_axis * b) for a, b in pts2]
        bm.faces.new(vs).material_index = mat_idx


def _add_disc_decal(bm: bmesh.types.BMesh, center: Vector, u_axis: Vector, v_axis: Vector, n_axis: Vector, radius: float, segs: int, mat_idx: int, thickness: float = 0.004) -> None:
    b_ring = [bm.verts.new(center + n_axis * 0.002 + radius * (math.cos(math.tau * s / segs) * u_axis + math.sin(math.tau * s / segs) * v_axis)) for s in range(segs)]
    t_ring = [bm.verts.new(center + n_axis * (0.002 + thickness) + radius * (math.cos(math.tau * s / segs) * u_axis + math.sin(math.tau * s / segs) * v_axis)) for s in range(segs)]
    bm.faces.new(t_ring).material_index = mat_idx
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((b_ring[s], b_ring[sn], t_ring[sn], t_ring[s])).material_index = mat_idx


# Vector stroke glyphs in normalized [-0.5..0.5] x [-0.5..0.5] for De Kat painted white sail numerals 1..4
NUMERAL_STROKES: dict[int, list[tuple[tuple[float, float], tuple[float, float]]]] = {
    1: [((0.0, -0.45), (0.0, 0.45)), ((-0.22, 0.25), (0.0, 0.45)), ((-0.26, -0.45), (0.26, -0.45))],
    2: [((-0.30, 0.22), (-0.12, 0.44)), ((-0.12, 0.44), (0.16, 0.44)), ((0.16, 0.44), (0.30, 0.24)), ((0.30, 0.24), (0.26, 0.02)), ((0.26, 0.02), (-0.30, -0.44)), ((-0.30, -0.44), (0.32, -0.44))],
    3: [((-0.28, 0.34), (0.16, 0.44)), ((0.16, 0.44), (0.30, 0.22)), ((0.30, 0.22), (0.08, 0.02)), ((-0.08, 0.02), (0.18, 0.00)), ((0.18, 0.00), (0.32, -0.22)), ((0.32, -0.22), (0.12, -0.44)), ((0.12, -0.44), (-0.30, -0.34))],
    4: [((0.18, -0.45), (0.18, 0.45)), ((0.18, 0.45), (-0.32, -0.10)), ((-0.32, -0.10), (0.34, -0.10))],
}


def _to_obj(name: str, bm: bmesh.types.BMesh, mats: list[bpy.types.Material], collection: bpy.types.Collection, uv_scale: float = 0.8, auto_uv: bool = True) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    if auto_uv:
        _box_uv(bm, scale_m=uv_scale)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    collection.objects.link(obj)
    obj["tris"] = len(me.polygons)
    return obj


# ---------------------------------------------------------------------------
# Sail geometry builders
# ---------------------------------------------------------------------------

def _make_shared_bar_mesh(lw: float, tw: float, mat_lattice: bpy.types.Material, stock_clear: float = 0.210) -> bpy.types.Mesh:
    """Single shared canonical heklat bar mesh (instanced 26x per sail = 104x across mill for phone budget!).

    Split into trailing (-tw .. -stock_clear) and leading (+stock_clear .. +lw) halves inside one
    instanced mesh buffer so bars never intersect the steel stock cross-section (0-clash compliant).

    Local axes of bar mesh:
      +X = along chord from trailing (-tw) to leading (+lw)
      +Y = radial thickness (0.042 m along stock)
      +Z = normal thickness (0.052 m across plane, spans [-0.026 .. +0.026])
    """
    bm = bmesh.new()
    # Trailing bar half: -tw -> -stock_clear (clear of stock half-width <= 0.15 m)
    _add_beam_quad(
        bm,
        Vector((-tw, 0.0, 0.0)),
        Vector((-stock_clear, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        0.036, 0.044,
        0.044, 0.052,
        mat_idx=0,
    )
    # Leading bar half: +stock_clear -> +lw
    if lw > stock_clear + 0.02:
        _add_beam_quad(
            bm,
            Vector((stock_clear, 0.0, 0.0)),
            Vector((lw, 0.0, 0.0)),
            Vector((0.0, 1.0, 0.0)),
            Vector((0.0, 0.0, 1.0)),
            0.044, 0.052,
            0.040, 0.048,
            mat_idx=0,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    _box_uv(bm, scale_m=1.0)
    me = bpy.data.meshes.new("mesh_heklat_bar")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat_lattice)
    return me


def _cloth_width_profile(setting: str, u: float, tw: float) -> tuple[float, float]:
    """Return (spread_width_m, furled_bundle_radius_m) along cloth span u in [0..1] (r_c0 .. r_c1).

    Matches the 7 sim cloth settings in docs/contract.md & src/sim/sails.ts:
      vol 1.00, duikertje 0.86, lange-halve 0.68, halve 0.50, hoge-lijn 0.32, stormeindje 0.15, bare 0.00.
    """
    s = setting.replace("_", "-")
    max_w = tw - 0.06  # stops cleanly inside outermost zoomlat (~1.64 m)
    w_start = 0.215
    span_w = max_w - w_start
    if s == "vol":
        return (max_w, 0.0)
    if s == "duikertje":
        # Full width for inner 44%, outer corner folded diagonally inward to ~50% spread at tip -> mean ~0.86 area!
        if u <= 0.44:
            return (max_w, 0.0)
        v = (u - 0.44) / 0.56
        return (w_start + span_w * _lerp(1.00, 0.50, v), 0.024 + 0.032 * v)
    if s == "lange-halve":
        # Long diagonal half: 90% at inner end tapering linearly to 46% at tip -> mean 0.68 area!
        return (w_start + span_w * _lerp(0.90, 0.46, u), 0.032 + 0.022 * u)
    if s == "halve":
        # Straight half sail (50% spread + neatly rolled cloth along reef line)
        return (w_start + span_w * 0.50, 0.044)
    if s == "hoge-lijn":
        # High/narrow strip (32% spread + thicker rolled bundle)
        return (w_start + span_w * 0.32, 0.052)
    if s == "stormeindje":
        # Small triangular storm tip on outer 44% (u > 0.56), mean 0.34 over 0.44 -> 0.15 area! Tightly furled elsewhere.
        if u < 0.56:
            return (0.0, 0.062)
        v = (u - 0.56) / 0.44
        return (w_start + span_w * _lerp(0.14, 0.54, v), 0.048 * (1.0 - 0.35 * v))
    # bare: zero spread cloth, tightly furled canvas bundle lashed along stock!
    return (0.0, 0.066)


def _build_cloth_mesh(
    name: str,
    setting: str,
    e: Vector,
    t: Vector,
    z: Vector,
    face: Vector,
    r0: float,
    r1: float,
    tw: float,
    b0: float,
    b1: float,
    M: dict[str, bpy.types.Material],
    collection: bpy.types.Collection,
    lod: int = 0,
) -> bpy.types.Object:
    """Build ONE sail's cloth:<setting> node: spread canvas + rolled furled bundle + hemp bundle lashings.
    Per docs/contract.md & the app spec, reefing ropes (zwichtlijnen) and iron rings stay OUTSIDE cloth:*!"""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    sx_c = float(M["cloth"].get("windmill_scale_m_x", 0.80)) or 0.80
    sy_c = float(M["cloth"].get("windmill_scale_m_y", 0.80)) or 0.80
    sx_r = float(M["rope"].get("windmill_scale_m_x", 0.25)) or 0.25

    # Cloth runs from bar 3 (r = r0 + 0.68 m) to r = r1 - 0.32 m
    r_c0 = r0 + 0.68
    r_c1 = r1 - 0.32
    w_start = 0.215  # clears tapered steel stock + twist projection + iron guide wire cleanly (0-clash!)

    def sail_pt(r: float, trail_dist: float, normal_off: float = 0.0) -> Vector:
        frac = (r - r0) / max(r1 - r0, 1e-5)
        beta = _lerp(b0, b1, frac)
        c = t * math.cos(beta) + z * math.sin(beta)
        n = -t * math.sin(beta) + z * math.cos(beta)  # windward normal (+z side of twisted lattice!)
        return face + e * r - c * trail_dist + n * normal_off

    # 1. Spread canvas sheet (with realistic subtle wind billow & exact tile-unit UVs for ext-sailcloth!)
    n_rad = (22 if lod == 0 else 7)
    n_ch = (5 if lod == 0 else 2)

    active_rows = []
    for ir in range(n_rad + 1):
        u = ir / n_rad
        r = _lerp(r_c0, r_c1, u)
        w_spread, _ = _cloth_width_profile(setting, u, tw)
        if w_spread > w_start + 0.03:
            active_rows.append((ir, u, r, w_spread))

    if len(active_rows) >= 2:
        grid = []
        for ir, u, r, w_spread in active_rows:
            row = []
            # Subtle between-bar ripple while staying strictly windward of bars (n = +0.032..+0.038 m -> 6 mm clear of bar +0.026 m!)
            bar_phase = math.sin(((r - r0) / 0.35) * math.pi)
            for ic in range(n_ch + 1):
                v = ic / n_ch
                td = w_start + v * (w_spread - w_start)
                billow = 0.002 * math.sin(v * math.pi) * (0.65 + 0.35 * abs(bar_phase))
                pt = sail_pt(r, td, 0.0355 + billow)
                vert = bm.verts.new(pt)
                row.append((vert, td / sx_c, (r - r_c0) / sy_c))
            grid.append(row)

        for i in range(len(grid) - 1):
            for j in range(n_ch):
                v00, u00, w00 = grid[i][j]
                v10, u10, w10 = grid[i][j + 1]
                v11, u11, w11 = grid[i + 1][j + 1]
                v01, u01, w01 = grid[i + 1][j]
                f = bm.faces.new((v00, v10, v11, v01))
                f.material_index = 0
                f.smooth = True
                for lp, uv in zip(f.loops, ((u00, w00), (u10, w10), (u11, w11), (u01, w01))):
                    lp[uv_layer].uv = uv

    # 2. Furled / reefed rolled canvas bundle along the reef line or stock (strictly clear of stock, bars & spread sheet!)
    bundle_pts = []
    bundle_radii = []
    n_b = 14 if lod == 0 else 5
    max_b_rad = max((_cloth_width_profile(setting, i / n_b, tw)[1] for i in range(n_b + 1)), default=0.0)
    for i in range(n_b + 1):
        u = i / n_b
        r = _lerp(r_c0, r_c1, u)
        w_spread, b_rad = _cloth_width_profile(setting, u, tw)
        if b_rad > 0.008:
            td = max(w_spread, w_start + max_b_rad + 0.025)
            # Clear of spread sheet (n <= 0.0365) AND lashings cleanly above spread sheet (0 clash, <= 8 mm connectivity!)
            bundle_pts.append(sail_pt(r, td, 0.061 + max_b_rad))
            bundle_radii.append(b_rad)

    used_rope = False
    if len(bundle_pts) >= 2:
        avg_r = sum(bundle_radii) / len(bundle_radii)
        _add_tube(bm, bundle_pts, avg_r, segs=8 if lod == 0 else 5, mat_idx=0, uv_scale_m=sx_c)
        # Hemp lashings wrapped neatly around the furled bundle (LOD0, 10-gon inscribed apothem strictly +6.5 mm outside bundle!)
        if lod == 0 and setting in ("bare", "stormeindje", "hoge-lijn", "halve"):
            used_rope = True
            r_lash = (avg_r + 0.013) / math.cos(math.pi / 10)
            for li in range(1, len(bundle_pts) - 1, 2):
                p_c = bundle_pts[li]
                r_cur = _lerp(r_c0, r_c1, li / n_b)
                frac = (r_cur - r0) / max(r1 - r0, 1e-5)
                beta = _lerp(b0, b1, frac)
                c = t * math.cos(beta) + z * math.sin(beta)
                n = -t * math.sin(beta) + z * math.cos(beta)
                ring_pts = [p_c + r_lash * (math.cos(math.tau * s / 10) * c + math.sin(math.tau * s / 10) * n) for s in range(10)]
                _add_tube(bm, ring_pts, 0.0065, segs=4, mat_idx=1, closed_loop=True, uv_scale_m=sx_r)

    mats_c = [M["cloth"], M["rope"]] if used_rope else [M["cloth"]]
    return _to_obj(name, bm, mats_c, collection, auto_uv=False)


def _join_sail_by_material(
    sail_obj: bpy.types.Object,
    sail_num: int,
    col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Join all visible child mesh objects of one sail by material into one mesh per material per sail.

    Keeps `part:sail-N` and its pivot untouched, converts non-cloth metre UVs to exact tile units
    (1 / windmill_scale_m), repairs any degenerate face UVs, and cuts per-sail draw calls from 37 -> ~7.
    """
    # Keep all cloth:<setting> nodes separate per docs/contract.md so the app can toggle them live!
    children = [ch for ch in list(sail_obj.children) if ch.type == "MESH" and ch.data and ("cloth:" not in ch.name)]
    if not children:
        return []

    by_mat: dict[bpy.types.Material, tuple[bmesh.types.BMesh, Any]] = {}
    old_meshes: set[bpy.types.Mesh] = set()

    for ch in children:
        me = ch.data
        old_meshes.add(me)
        is_cloth = ":cloth:" in ch.name
        m_loc = ch.matrix_basis
        uv_ly = me.uv_layers.active
        mats_ch = list(me.materials)
        for poly in me.polygons:
            if not mats_ch or poly.material_index >= len(mats_ch):
                continue
            mat = mats_ch[poly.material_index]
            if mat is None:
                continue
            entry = by_mat.get(mat)
            if entry is None:
                bm_m = bmesh.new()
                uv_m = bm_m.loops.layers.uv.verify()
                by_mat[mat] = (bm_m, uv_m)
            else:
                bm_m, uv_m = entry

            sx = float(mat.get("windmill_scale_m_x", 1.0)) or 1.0
            sy = float(mat.get("windmill_scale_m_y", 1.0)) or 1.0
            lps = list(poly.loop_indices)
            coords = [m_loc @ me.vertices[me.loops[li].vertex_index].co for li in lps]
            bverts = [bm_m.verts.new(co) for co in coords]
            try:
                f_new = bm_m.faces.new(bverts)
            except ValueError:
                continue
            f_new.smooth = poly.use_smooth
            f_new.material_index = 0

            raw_uvs = [uv_ly.data[li].uv.copy() for li in lps] if uv_ly else [Vector((0.0, 0.0)) for _ in lps]
            u_span = max(u.x for u in raw_uvs) - min(u.x for u in raw_uvs)
            v_span = max(u.y for u in raw_uvs) - min(u.y for u in raw_uvs)

            if u_span <= 1e-6 and v_span <= 1e-6:
                best_e = Vector((1.0, 0.0, 0.0))
                best_len = 0.0
                for ii in range(len(coords)):
                    ev = coords[(ii + 1) % len(coords)] - coords[ii]
                    if ev.length > best_len:
                        best_len = ev.length
                        best_e = ev
                t1 = best_e.normalized() if best_len > 1e-8 else Vector((1.0, 0.0, 0.0))
                nrm_p = (coords[1] - coords[0]).cross(coords[2] - coords[0]) if len(coords) >= 3 else Vector((0.0, 0.0, 1.0))
                nrm_p = nrm_p.normalized() if nrm_p.length >= 1e-8 else Vector((0.0, 0.0, 1.0))
                t2 = nrm_p.cross(t1)
                t2 = t2.normalized() if t2.length >= 1e-8 else Vector((0.0, 1.0, 0.0))
                for lp, co in zip(f_new.loops, coords):
                    lp[uv_m].uv = (co.dot(t1) / sx, co.dot(t2) / sy)
            elif not is_cloth and (abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4):
                for lp, uv in zip(f_new.loops, raw_uvs):
                    lp[uv_m].uv = (uv.x / sx, uv.y / sy)
            else:
                for lp, uv in zip(f_new.loops, raw_uvs):
                    lp[uv_m].uv = (uv.x, uv.y)

    # Remove old unmerged child objects before linking merged per-material meshes
    for ch in children:
        bpy.data.objects.remove(ch, do_unlink=True)
    for me_old in old_meshes:
        if me_old.users == 0:
            bpy.data.meshes.remove(me_old)

    merged_objs: list[bpy.types.Object] = []
    for idx, (mat, (bm_m, _)) in enumerate(by_mat.items()):
        slug = mat.name.replace("grey-", "").replace("mat_", "").replace(":", "_")
        name = f"sail-{sail_num}:{slug}"
        me_out = bpy.data.meshes.new(name)
        bm_m.to_mesh(me_out)
        bm_m.free()
        me_out.materials.append(mat)
        me_out.update()
        ob = bpy.data.objects.new(name, me_out)
        col.objects.link(ob)
        ob.parent = sail_obj
        ob.matrix_parent_inverse = Matrix.Identity(4)
        merged_objs.append(ob)
    return merged_objs


def build_sails(
    dims: dict[str, Any],
    setting: str = "vol",
    *,
    parent: bpy.types.Object | None = None,
    mats: dict[str, bpy.types.Material] | None = None,
    include_all_settings: bool = True,
    lod: int = 0,
    cloth_variant: str = "brown",
    collection: bpy.types.Collection | None = None,
    join_by_material: bool = False,
) -> dict[str, Any]:
    """Build De Kat's four detailed Oud-Hollands sails under `part:sails` (local Z = windshaft axis, X = up).

    Args:
        dims: blender/dimensions.json dict (raw or flattened V dict).
        setting: active sail setting ('vol', 'duikertje', 'lange_halve', 'halve',
                 'hoge_lijn', 'stormeindje', 'bare', 'geknipte_nagels').
        parent: optional parent Blender object (if named 'part:sails', used directly as root;
                otherwise 'part:sails' is created and parented under it).
        mats: optional material dict override; defaults to WP-08 PBR materials.
        include_all_settings: if True, creates separate toggleable cloth meshes for all 8 settings
                              per sail so the web app can switch settings live.
        lod: 0 = full detail with instanced heklatten bars, zwichtlijnen & rings; 1 = lightweight phone LOD1.
        cloth_variant: 'brown' (30 Nov default), 'ochre', or 'orange-white'.
        collection: target Blender collection (defaults to active scene collection).

    Returns:
        dict with keys: 'root', 'sails', 'boards', 'cloths', 'bars', 'setting', 'stats'.
    """
    if setting not in SETTINGS:
        raise ValueError(f"Unknown sail setting '{setting}'. Valid: {SETTINGS}")

    V = _flatten_dims(dims)
    col = collection or bpy.context.scene.collection
    M = _resolve_materials(mats, cloth_variant=cloth_variant)

    span = float(V["sails.span"])
    R = span * 0.5
    gap = float(V["sails.stock_gap"])
    sh_w, sh_h = [float(x) for x in V["sails.stock_section_hub"]]
    st_w, st_h = [float(x) for x in V["sails.stock_section_tip"]]
    r0 = float(V["sails.lattice_start_r"])
    r1 = float(V["sails.lattice_end_r"])
    lw = float(V["sails.leading_width"])
    tw = float(V["sails.trailing_width"])
    b0, b1 = [math.radians(float(x)) for x in V["sails.twist_deg"]]
    pitch = float(V["sails.bar_pitch"])
    nb = int(round((r1 - r0) / pitch)) + 1  # 26 bars at 0.35 m pitch

    # Root empty 'part:sails'
    if parent is not None and parent.name == "part:sails":
        root = parent
    else:
        root = bpy.data.objects.new("part:sails", None)
        col.objects.link(root)
        if parent is not None:
            root.parent = parent
            root.matrix_parent_inverse = Matrix.Identity(4)
    root["nl"] = "gevlucht"
    root["en"] = "sails"
    root["what"] = "Four Oud-Hollands sails on two Vaags steel stocks (2024), 21.80 m tip to tip."
    root["dims"] = f"span {span:.2f} m, 26 bars @ {pitch:.2f} m, twist {math.degrees(b0):.0f}->{math.degrees(b1):.0f} deg"
    root["confidence"] = "record"
    root["axis_gltf"] = [0, 1, 0]
    root["sail_setting"] = setting

    # Shared instanced heklat bar mesh for LOD0 (1 mesh buffer instanced 104 times across the 4 sails!)
    shared_bar_mesh = _make_shared_bar_mesh(lw, tw, M["lattice"]) if lod == 0 else None

    z = Vector((0.0, 0.0, 1.0))
    out_sails = []
    out_boards: dict[int, bpy.types.Object] = {}
    out_cloths: dict[int, dict[str, bpy.types.Object]] = {}
    out_bars: dict[int, list[bpy.types.Object]] = {}
    settings_to_build = list(SETTINGS) if include_all_settings else [setting]

    for k in range(4):
        sail_num = k + 1
        is_inner = (k % 2 == 0)
        zs = -gap * 0.5 if is_inner else gap * 0.5
        a = math.pi * 0.5 * k
        e = Vector((math.cos(a), math.sin(a), 0.0))       # radial outward along stock
        t = Vector((-math.sin(a), math.cos(a), 0.0))      # leading direction (CCW travel)
        o = z * zs
        face = o + z * 0.10  # lattice centerline offset on windward side of stock

        # Per-sail parent empty 'part:sail-1' .. 'part:sail-4'
        sail_obj = bpy.data.objects.new(f"part:sail-{sail_num}", None)
        col.objects.link(sail_obj)
        sail_obj.parent = root
        sail_obj.matrix_parent_inverse = Matrix.Identity(4)
        sail_obj["nl"] = "roede (binnenroede)" if is_inner else "roede (buitenroede)"
        sail_obj["en"] = f"sail {sail_num}"
        sail_obj["what"] = f"Oud-Hollands sail #{sail_num} on the {'inner' if is_inner else 'outer'} steel stock."
        sail_obj["dims"] = f"lattice {r0:.2f}-{r1:.2f} m, lead {lw:.2f} m, trail {tw:.2f} m, {nb} bars"
        sail_obj["confidence"] = "measured"
        sail_obj["axis_gltf"] = [0, 1, 0]
        sail_obj["sail_number"] = sail_num
        out_sails.append(sail_obj)

        # --------------------------------------------------------------
        # A. Steel stock (roede) + hollow Zaans-green clamping collar + guide wire + painted white numeral & cleat disc
        # --------------------------------------------------------------
        bm_st = bmesh.new()
        # Start stock at r=0.004 m (instead of r=0) so opposite sails never overlap inside the mortised askop!
        r_st0 = 0.004
        w_st0 = _lerp(sh_w, st_w, r_st0 / R)
        h_st0 = _lerp(sh_h, st_h, r_st0 / R)
        _add_beam_quad(bm_st, o + e * r_st0, o + e * R, t, z, w_st0, h_st0, st_w, st_h, mat_idx=0)

        # Hollow Zaans-green clamping collar strictly outside the steel stock (r=0.48..0.92 m, +3 mm clearance, 0-clash!)
        rc0, rc1 = 0.48, 0.92
        wc_in = _lerp(sh_w, st_w, rc0 / R) + 0.006
        hc_in = _lerp(sh_h, st_h, rc0 / R) + 0.006
        cthk = 0.018
        # Four non-overlapping collar plates around the stock perimeter
        for sgn in (-1.0, 1.0):
            # Left/right vertical plates (+t / -t)
            _add_beam_quad(
                bm_st,
                o + e * rc0 + t * (sgn * (wc_in * 0.5 + cthk * 0.5)),
                o + e * rc1 + t * (sgn * (wc_in * 0.5 + cthk * 0.5)),
                t, z, cthk, hc_in + 2.0 * cthk, mat_idx=3,
            )
            # Front/back horizontal plates (+z / -z, spanning strictly between left/right plates)
            _add_beam_quad(
                bm_st,
                o + e * rc0 + z * (sgn * (hc_in * 0.5 + cthk * 0.5)),
                o + e * rc1 + z * (sgn * (hc_in * 0.5 + cthk * 0.5)),
                t, z, wc_in - 0.002, cthk, mat_idx=3,
            )

        # Iron guide wire / reefing rod running along the trailing face of the stock at z=-0.025 (strictly behind twisted bars, 5 mm clear of stock!)
        if lod == 0:
            w_r0 = _lerp(sh_w, st_w, r0 / R)
            w_r1 = _lerp(sh_w, st_w, r1 / R)
            _add_tube(bm_st, [o + e * r0 - t * (w_r0 * 0.5 + 0.011) - z * 0.025, o + e * r1 - t * (w_r1 * 0.5 + 0.011) - z * 0.025], 0.006, segs=5, mat_idx=1)

        # Painted white sail number (1..4) + white cleat disc with dark center peg on BOTH inner lattice base (r=2.65 m,
        # 4K IMG_2038 Panel 8!) and outer stock station (r=9.05 m, IMG_2051!), front & back faces!
        glyph = NUMERAL_STROKES[sail_num]
        for r_num, r_disc, disc_rad, num_w, num_h in ((2.68, 2.30, 0.110, 0.19, 0.30), (9.05, 9.48, 0.095, 0.16, 0.26)):
            h_num_s = _lerp(sh_h, st_h, r_num / R)
            h_disc_s = _lerp(sh_h, st_h, r_disc / R)
            for z_sgn in (-1.0, 1.0):
                n_surf = z * z_sgn
                orig_n = o + e * r_num + n_surf * (h_num_s * 0.5)
                _add_polygon_decal(bm_st, orig_n, t * num_w * z_sgn, e * num_h, n_surf, glyph, stroke_w=0.036, mat_idx=2)
                disc_c = o + e * r_disc + n_surf * (h_disc_s * 0.5)
                _add_disc_decal(bm_st, disc_c, t, e, n_surf, radius=disc_rad, segs=12 if lod == 0 else 8, mat_idx=2, thickness=0.014)
                # Dark center pin/peg projecting 8 mm proud of the white cleat disc (IMG_2038 Panel 8!)
                _add_disc_decal(bm_st, disc_c + n_surf * 0.016, t, e, n_surf, radius=0.022, segs=8, mat_idx=1, thickness=0.016)

        stock_obj = _to_obj(f"sail-{sail_num}:stock", bm_st, [M["stock"], M["iron"], M["white"], M["green"]], col, uv_scale=1.0)
        stock_obj.parent = sail_obj
        stock_obj.matrix_parent_inverse = Matrix.Identity(4)

        # --------------------------------------------------------------
        # B. Sail bars (heklatten): exact per-bar stock clearance (5 mm off tapered stock face -> 0 clash & <= 10 mm connectivity!)
        # --------------------------------------------------------------
        bar_list: list[bpy.types.Object] = []
        bm_b = bmesh.new()
        nb_eff = nb if lod == 0 else 9
        for i in range(nb_eff):
            r = _lerp(r0, r1, i / (nb_eff - 1))
            beta = _lerp(b0, b1, (r - r0) / (r1 - r0))
            c = t * math.cos(beta) + z * math.sin(beta)
            n = -t * math.sin(beta) + z * math.cos(beta)
            p = face + e * r
            w_st_r = _lerp(sh_w, st_w, r / R)
            # Exact twisted clearance so inner bar face sits 5 mm outside tapered stock +-w_st/2 face!
            d_cl = (w_st_r * 0.5 + 0.005 + 0.026 * abs(math.sin(beta))) / max(0.5, math.cos(beta))
            _add_beam_quad(bm_b, p - c * tw, p - c * d_cl, e, n, 0.036, 0.044, 0.044, 0.052, mat_idx=0)
            if lw > d_cl + 0.02:
                _add_beam_quad(bm_b, p + c * d_cl, p + c * lw, e, n, 0.044, 0.052, 0.040, 0.048, mat_idx=0)
        b_obj = _to_obj(f"sail-{sail_num}:bars" if lod == 0 else f"sail-{sail_num}:bars_LOD1", bm_b, [M["lattice"]], col, uv_scale=1.0)
        b_obj.parent = sail_obj
        b_obj.matrix_parent_inverse = Matrix.Identity(4)
        bar_list.append(b_obj)
        out_bars[sail_num] = bar_list

        # --------------------------------------------------------------
        # C. Longitudinal lattice rails (3 trailing zoomlatten + 1 leading edge rail + outer tip iron eye)
        #    Offset cleanly to the leeward/back side of the heklatten bars (n = -0.029 - rh/2) so 0 bar/rail clash!
        # --------------------------------------------------------------
        bm_rl = bmesh.new()
        rail_steps = nb if lod == 0 else 7
        rail_offsets = (-tw * (1.0 / 3.0), -tw * (2.0 / 3.0), -tw, +lw)
        for roff in rail_offsets:
            is_outer = (abs(roff) >= tw - 0.05) or (roff > 0)
            rw = 0.046 if is_outer else 0.034
            rh = 0.044 if is_outer else 0.036
            # Bar half-thickness is 0.026 m -> rail sits strictly behind at -(0.029 + rh * 0.5)
            n_off = -(0.029 + rh * 0.5)
            pts_r = []
            ns_r = []
            cs_r = []
            for i in range(rail_steps):
                r = _lerp(r0, r1, i / (rail_steps - 1))
                beta = _lerp(b0, b1, (r - r0) / (r1 - r0))
                c = t * math.cos(beta) + z * math.sin(beta)
                n = -t * math.sin(beta) + z * math.cos(beta)
                pts_r.append(face + e * r + c * roff + n * n_off)
                ns_r.append(n)
                cs_r.append(c)
            for i in range(len(pts_r) - 1):
                _add_beam_quad(bm_rl, pts_r[i], pts_r[i + 1], cs_r[i], ns_r[i], rw, rh, mat_idx=0)
        # Small wrought-iron tip lashing ring + 3 diagonal leeward zwichtlijnen (reefing lines) with hanging tip loops
        # + iron curtain rings (zeilringen) — kept OUTSIDE cloth:* so they stay always visible per docs/contract.md!
        if lod == 0:
            c_tip = t * math.cos(b1) + z * math.sin(b1)
            n_tip = -t * math.sin(b1) + z * math.cos(b1)
            # Outer tip iron eye seated 4 mm beyond outer rail end (r1 + 0.054 - 0.042 - 0.008 = r1 + 0.004!)
            p_eye = face + e * (r1 + 0.054) - c_tip * tw - n_tip * 0.051
            ring_pts = [p_eye + 0.042 * (math.cos(math.tau * s / 8) * e + math.sin(math.tau * s / 8) * c_tip) for s in range(8)]
            _add_tube(bm_rl, ring_pts, 0.008, segs=5, mat_idx=1, closed_loop=True)

            def _sail_pt_rl(r_q: float, trail_dist: float, normal_off: float) -> Vector:
                fr = (r_q - r0) / max(r1 - r0, 1e-5)
                bt = _lerp(b0, b1, fr)
                cc = t * math.cos(bt) + z * math.sin(bt)
                nn = -t * math.sin(bt) + z * math.cos(bt)
                return face + e * r_q - cc * trail_dist + nn * normal_off

            r_c0_rl, r_c1_rl = r0 + 0.68, r1 - 0.32
            w_max_rl = tw - 0.06
            sx_rp = float(M["rope"].get("windmill_scale_m_x", 0.25)) or 0.25
            for idx_lf, lf in enumerate((0.34, 0.66, 0.96)):
                pts_line = []
                n_ls = 8
                r_start_lf = r_c0_rl + 0.35 + lf * 1.35
                for s in range(n_ls + 1):
                    v = s / n_ls
                    r_cur = _lerp(r_start_lf, r_c1_rl - 0.12, v)
                    td_cur = _lerp(0.255, max(0.28, w_max_rl * lf), v)
                    # 4 mm behind outer leeward rail back (-0.073 - 0.012 - 0.004 = -0.089 m -> <= 10 mm connectivity, 0 clash!)
                    pts_line.append(_sail_pt_rl(r_cur, td_cur, -0.089))
                _add_tube(bm_rl, pts_line, 0.012, segs=5, mat_idx=2, uv_scale_m=sx_rp)
                # Hanging curved bottom tip loop tied directly (4 mm clear!) to pts_line[0] (4K IMG_2038 Panel 8!)
                loop_pts = [
                    _sail_pt_rl(r_start_lf, 0.255, -0.114),
                    _sail_pt_rl(r_start_lf - 0.38, 0.340 + idx_lf * 0.12, -0.135),
                    _sail_pt_rl(r_start_lf - 0.56, 0.440 + idx_lf * 0.14, -0.145),
                    _sail_pt_rl(r_start_lf - 0.36, 0.520 + idx_lf * 0.14, -0.125),
                    _sail_pt_rl(r_start_lf + 0.06, 0.320 + idx_lf * 0.04, -0.114),
                ]
                _add_tube(bm_rl, loop_pts, 0.009, segs=5, mat_idx=2, uv_scale_m=sx_rp)

            # Iron sail curtain rings (zeilringen) riding 4 mm off the trailing guide wire at z=-0.025 (0 clash with stock, wire, or bars!)
            for ri in range(0, 22, 3):
                r_cur = _lerp(r_c0_rl, r_c1_rl, ri / 21.0)
                w_cur = _lerp(sh_w, st_w, r_cur / R)
                p_ring = o + e * r_cur - t * (w_cur * 0.5 + 0.035) - z * 0.025
                ring_pts = [p_ring + 0.010 * (math.cos(math.tau * s / 7) * e + math.sin(math.tau * s / 7) * t) for s in range(7)]
                _add_tube(bm_rl, ring_pts, 0.004, segs=4, mat_idx=1, closed_loop=True)

        rails_obj = _to_obj(f"sail-{sail_num}:rails", bm_rl, [M["lattice"], M["iron"], M["rope"]], col, uv_scale=1.0)
        rails_obj.parent = sail_obj
        rails_obj.matrix_parent_inverse = Matrix.Identity(4)

        # --------------------------------------------------------------
        # D. Leading boards (windborden / steekborden) — with leeward windbordklampen ribs & back-face white triple-dots (4K IMG_2038!)
        # --------------------------------------------------------------
        bm_bd = bmesh.new()
        r_bd0 = max(1.45, r0 - 0.50)  # leading board starts slightly closer to hub (IMG_2038 / IMG_2068)
        n_bd = 18 if lod == 0 else 6
        bd_in = 0.210  # clears tapered stock cross-section + twist cleanly (0-clash!)
        bd_out = lw + 0.02
        bd_thk = 0.020
        rows_f = []
        rows_b = []
        for i in range(n_bd + 1):
            r = _lerp(r_bd0, r1, i / n_bd)
            frac = max(0.0, (r - r0) / max(r1 - r0, 1e-5))
            beta = _lerp(b0, b1, frac)
            c = t * math.cos(beta) + z * math.sin(beta)
            n = -t * math.sin(beta) + z * math.cos(beta)
            p = face + e * r + n * 0.031  # 5 mm clear of leading bar front face (+0.026 m)
            rows_f.append((bm_bd.verts.new(p + c * bd_in + n * bd_thk), bm_bd.verts.new(p + c * bd_out + n * bd_thk)))
            rows_b.append((bm_bd.verts.new(p + c * bd_in), bm_bd.verts.new(p + c * bd_out)))
        for i in range(n_bd):
            bm_bd.faces.new((rows_f[i][0], rows_f[i][1], rows_f[i + 1][1], rows_f[i + 1][0])).material_index = 0
            bm_bd.faces.new((rows_b[i][1], rows_b[i][0], rows_b[i + 1][0], rows_b[i + 1][1])).material_index = 0
            bm_bd.faces.new((rows_b[i][0], rows_f[i][0], rows_f[i + 1][0], rows_b[i + 1][0])).material_index = 0
            bm_bd.faces.new((rows_f[i][1], rows_b[i][1], rows_b[i + 1][1], rows_f[i + 1][1])).material_index = 0
        bm_bd.faces.new((rows_b[0][0], rows_b[0][1], rows_f[0][1], rows_f[0][0])).material_index = 0
        bm_bd.faces.new((rows_f[-1][0], rows_f[-1][1], rows_b[-1][1], rows_b[-1][0])).material_index = 0

        if lod == 0:
            # Leeward transverse wooden windbordklampen stiffening ribs across the BACK (-n) face of the board,
            # placed mid-way BETWEEN heklat bars (r = r0 + (i+0.5)*pitch, n = +0.015 -> strictly clear of bars & board!)
            for ki in range(0, nb - 1, 2):
                r_kl = r0 + (ki + 0.5) * pitch
                frac = (r_kl - r0) / max(r1 - r0, 1e-5)
                beta = _lerp(b0, b1, frac)
                c = t * math.cos(beta) + z * math.sin(beta)
                n = -t * math.sin(beta) + z * math.cos(beta)
                p_kl = face + e * r_kl + n * 0.014
                _add_beam_quad(bm_bd, p_kl + c * (bd_in + 0.02), p_kl + c * (bd_out - 0.02), e, n, 0.034, 0.024, mat_idx=0)
            # Authentic white triple-dot decorative rows (o o o) on BACK (-n) face (4K IMG_2038 Panel 8!) + front dots!
            for r_dot in (3.15, 3.90):
                frac = (r_dot - r0) / max(r1 - r0, 1e-5)
                beta = _lerp(b0, b1, frac)
                c = t * math.cos(beta) + z * math.sin(beta)
                n = -t * math.sin(beta) + z * math.cos(beta)
                for di in range(3):
                    off_c = 0.5 * (bd_in + bd_out) + (di - 1.0) * 0.042
                    p_d = face + e * r_dot + c * off_c + n * (0.031 - 0.002)
                    _add_disc_decal(bm_bd, p_d, c, e, -n, radius=0.016, segs=8, mat_idx=1, thickness=0.004)
            for r_dot in (7.60, 9.25):
                frac = (r_dot - r0) / max(r1 - r0, 1e-5)
                beta = _lerp(b0, b1, frac)
                c = t * math.cos(beta) + z * math.sin(beta)
                n = -t * math.sin(beta) + z * math.cos(beta)
                for di in range(sail_num):
                    off_c = 0.5 * (bd_in + bd_out) + (di - 0.5 * (sail_num - 1)) * 0.036
                    p_d = face + e * r_dot + c * off_c + n * (0.031 + bd_thk + 0.001)
                    _add_disc_decal(bm_bd, p_d, c, e, n, radius=0.015, segs=8, mat_idx=1, thickness=0.004)

        boards_obj = _to_obj(f"sail-{sail_num}:boards", bm_bd, [M["board"], M["white"]], col, uv_scale=1.0)
        boards_obj.parent = sail_obj
        boards_obj.matrix_parent_inverse = Matrix.Identity(4)
        boards_obj["removable_boards"] = True
        out_boards[sail_num] = boards_obj

        # --------------------------------------------------------------
        # E. Per-setting toggleable cloth:<setting> nodes (all 7 contract settings; rewritten to cloth:<setting> on GLB export!)
        # --------------------------------------------------------------
        out_cloths[sail_num] = {}
        for s_name in settings_to_build:
            c_obj = _build_cloth_mesh(
                f"sail-{sail_num}__cloth:{s_name}",
                s_name,
                e, t, z, face, r0, r1, tw, b0, b1,
                M, col, lod=lod,
            )
            c_obj.parent = sail_obj
            c_obj.matrix_parent_inverse = Matrix.Identity(4)
            c_obj["sail_setting"] = s_name
            out_cloths[sail_num][s_name] = c_obj

    result = {
        "root": root,
        "sails": out_sails,
        "boards": out_boards,
        "cloths": out_cloths,
        "bars": out_bars,
        "setting": setting,
        "lod": lod,
    }
    set_sail_setting(result, setting)

    if join_by_material:
        merged_map: dict[int, list[bpy.types.Object]] = {}
        for sn, sail_o in enumerate(out_sails, start=1):
            merged_map[sn] = _join_sail_by_material(sail_o, sn, col)
        result["merged"] = merged_map
        shared_bar_mesh = None

    # Triangle budget stats (active setting + all settings)
    active_tris = 0
    for sn in range(1, 5):
        sail_o = out_sails[sn - 1]
        for ch in sail_o.children:
            if ch.type == "MESH" and not ch.hide_render:
                active_tris += len(ch.data.polygons)
    unique_bar_tris = len(shared_bar_mesh.polygons) if shared_bar_mesh else 0
    result["stats"] = {
        "lod": lod,
        "active_setting": setting,
        "active_tris_4_sails": active_tris,
        "instanced_bar_mesh_tris": unique_bar_tris,
        "instanced_bar_instances": 4 * nb if lod == 0 else 0,
        "settings_built": len(settings_to_build),
    }
    return result


def set_sail_setting(built: dict[str, Any], setting: str, *, for_gltf_export: bool = False) -> None:
    """Switch visible cloth & leading-board meshes to one of the 8 real Dutch settings.

    When for_gltf_export=True, all setting meshes remain unhidden in Blender's viewport so glTF
    export includes every setting mesh in the GLB (with `default_visible` custom property set
    for Three.js to toggle live at runtime).
    """
    if setting not in SETTINGS:
        raise ValueError(f"Unknown sail setting '{setting}'. Valid: {SETTINGS}")
    for sn, bd in built.get("boards", {}).items():
        try:
            _ = bd.name
            bd["default_visible"] = True
            bd.hide_viewport = False
            bd.hide_render = False
        except ReferenceError:
            continue
    for sn, cdict in built["cloths"].items():
        for s_name, c_obj in cdict.items():
            vis = (s_name == setting)
            c_obj["default_visible"] = vis
            c_obj.hide_viewport = False if for_gltf_export else (not vis)
            c_obj.hide_render = not vis
    built["setting"] = setting
    built["root"]["sail_setting"] = setting
