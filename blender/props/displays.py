#!/usr/bin/env python3
"""Ground-floor display cases, boards, signs, giant garlanded cogwheel, garlands, benches, barrels,
and converged drive-floor prop upgrades (hanging red fire bucket, grease gun & hand brush, NE pigment
photo, north trash barrel, NO ENTRY & SE wall notices, west camshaft shelf, green-banded barrel,
NW hanging shelf).

Called from `blender/props/props.py:build_props()` using the exact `adf98cb` shed/octagon frames so
every static mesh clears `adf98cb` walls, doors, battens, cabinet carcasses, glass doors, stairs,
and floors with >= 6 mm margin (0/0/0 check_mesh clashes).
"""
from __future__ import annotations

import math
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from mill import walk2_ground as W2

# Exact UV slot rectangles matching tools/materials/build_ground_displays.py
# Format in build_ground_displays.py is (u0, y0_top, u1, y1_bot) in image-top-down coords.
SOUTH_CAB_SLOTS: dict[str, tuple[float, float, float, float]] = {
    "red_cab_header":    (0.00, 0.00, 0.50, 0.18),
    "red_cab_shelves":   (0.00, 0.18, 0.50, 0.68),
    "delft_tiles":       (0.00, 0.68, 0.50, 1.00),
    "3bay_lit_interior": (0.50, 0.00, 1.00, 0.55),
    "flip_photo_page":   (0.50, 0.55, 0.75, 1.00),
    "south_blue_board":  (0.75, 0.55, 1.00, 0.82),
    "east_teal_board":   (0.75, 0.82, 1.00, 1.00),
}

EAST_NE_SLOTS: dict[str, tuple[float, float, float, float]] = {
    "ne_kat_plaque":     (0.00, 0.00, 0.50, 0.32),
    "ne_souvenirs_sign": (0.50, 0.00, 0.78, 0.32),
    "ne_exit_sign":      (0.78, 0.00, 1.00, 0.18),
    "south_exit_light":  (0.78, 0.18, 1.00, 0.32),
    "east_exit_arrow":   (0.00, 0.32, 0.50, 0.52),
    "ne_tv_screen":      (0.50, 0.32, 1.00, 0.68),
    "ne_map_blueprint":  (0.00, 0.52, 0.34, 1.00),
    "ne_small_print":    (0.34, 0.52, 0.58, 0.78),
    "rr_ene_text_frame": (0.34, 0.78, 0.58, 1.00),
    "rr_ene_quarry":     (0.58, 0.68, 1.00, 1.00),
}


def _first_hit(part: str, origin: Vector, direction: Vector) -> tuple[Vector, Vector]:
    """Where a ray from `origin` first meets a built world-space part, and that face's normal (back toward the origin): what a
    flat thing nailed to the structure is fixed to, wherever the structure stands."""
    ob = bpy.data.objects[part]
    if ob.parent is not None:
        raise RuntimeError(f"{part}: expected an unparented world-space part")
    tree = BVHTree.FromPolygons([ob.matrix_basis @ v.co for v in ob.data.vertices], [list(p.vertices) for p in ob.data.polygons])
    d = direction.normalized()
    hit, normal, _, _ = tree.ray_cast(origin, d, 3.0)
    if hit is None:
        raise RuntimeError(f"nothing of {part} within 3 m of {tuple(origin)} along {tuple(d)}")
    return hit, (-normal if normal.dot(d) > 0.0 else normal)


def _slot_to_gl_uv(slot: tuple[float, float, float, float], pad: float = 0.008) -> tuple[float, float, float, float]:
    """Convert top-down image slot `(u0, y0_top, u1, y1_bot)` -> bottom-up Blender/glTF `(u0, v_bot, u1, v_top)`."""
    u0, y0, u1, y1 = slot
    return (u0 + pad, 1.0 - y1 + pad, u1 - pad, 1.0 - y0 - pad)


def add_uv_card(
    bm: bmesh.types.BMesh,
    center: Vector,
    right: Vector,
    up: Vector,
    normal: Vector,
    width: float,
    height: float,
    thickness: float,
    slot_uv: tuple[float, float, float, float],
    mat_front: int,
    mat_back: int,
    frame_w: float = 0.0,
    frame_d: float = 0.0,
    mat_frame: int | None = None,
) -> None:
    """Create a closed watertight rectangular artwork/sign card whose +normal front face carries exact
    atlas UVs (`cyl_uv = 1`, right-side-up), plus optional non-overlapping mitered frame rails.
    """
    r = right.normalized()
    u = up.normalized()
    n = normal.normalized()
    # Ensure right-handed frame so outward face winding is positive
    if r.cross(u).dot(n) < 0.0:
        r = -r

    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    cyl_layer = bm.faces.layers.int.get("cyl_uv") or bm.faces.layers.int.new("cyl_uv")

    hw, hh, ht = width * 0.5, height * 0.5, thickness * 0.5
    # Front 4 corners (BL, BR, TR, TL) & back 4 corners
    f_pts = [
        center - r * hw - u * hh + n * ht,
        center + r * hw - u * hh + n * ht,
        center + r * hw + u * hh + n * ht,
        center - r * hw + u * hh + n * ht,
    ]
    b_pts = [p - n * thickness for p in f_pts]
    vf = [bm.verts.new(p) for p in f_pts]
    vb = [bm.verts.new(p) for p in b_pts]

    u0, v0, u1, v1 = _slot_to_gl_uv(slot_uv)
    # R10 unified gf-displays-atlas: south_cab (top half v=0.504..0.996) + east_ne (bottom half v=0.004..0.496)
    u0 = 0.00415 + u0 * 0.9917
    u1 = 0.00415 + u1 * 0.9917
    if mat_front == 9:
        v0 = 0.00415 + v0 * 0.4917
        v1 = 0.00415 + v1 * 0.4917
        actual_mat = 8
    else:
        v0 = 0.50415 + v0 * 0.4917
        v1 = 0.50415 + v1 * 0.4917
        actual_mat = mat_front
    # Give ALL 6 faces of the thin card slab `actual_mat` (zero shared-vertex multi-material seam!)
    f_front = bm.faces.new((vf[0], vf[1], vf[2], vf[3]))
    f_front.material_index = actual_mat
    f_front[cyl_layer] = 1
    for lp, uv in zip(f_front.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
        lp[uv_layer].uv = uv

    f_back = bm.faces.new((vb[3], vb[2], vb[1], vb[0]))
    f_back.material_index = actual_mat
    f_back[cyl_layer] = 1
    for lp, uv in zip(f_back.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
        lp[uv_layer].uv = uv
    du_e = max(0.004, (u1 - u0) * 0.03)
    dv_e = max(0.004, (v1 - v0) * 0.03)
    for i in range(4):
        j = (i + 1) % 4
        fs = bm.faces.new((vb[i], vb[j], vf[j], vf[i]))
        fs.material_index = actual_mat
        fs[cyl_layer] = 1
        for lp, uv in zip(fs.loops, ((u0, v0), (u0 + du_e, v0), (u0 + du_e, v0 + dv_e), (u0, v0 + dv_e))):
            lp[uv_layer].uv = uv

    # Optional non-overlapping outer picture frame rails (strictly +5 mm outside card edges!)
    if frame_w > 0.0 and mat_frame is not None:
        fd = max(frame_d, thickness + 0.010)
        gap = 0.005
        # Basis matrix for frame boxes: local X=r, Y=n, Z=u
        rot_m = Matrix((
            (r.x, n.x, u.x, 0.0),
            (r.y, n.y, u.y, 0.0),
            (r.z, n.z, u.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))

        def _fbox(off_r: float, off_u: float, sx: float, sz: float) -> None:
            c_b = center + r * off_r + u * off_u + n * (0.5 * (fd - thickness))
            mx = Matrix.Translation(c_b) @ rot_m @ Matrix.Diagonal((sx, fd, sz, 1.0))
            ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mx)
            vs = set(ret["verts"])
            for f in bm.faces:
                if all(v in vs for v in f.verts):
                    f.material_index = mat_frame

        # Top & bottom rails (full width + 2*frame_w + 2*gap)
        rail_l = width + 2.0 * (frame_w + gap)
        _fbox(0.0, +(hh + gap + frame_w * 0.5), rail_l, frame_w)
        _fbox(0.0, -(hh + gap + frame_w * 0.5), rail_l, frame_w)
        # Left & right stiles strictly between top & bottom rails (-2 mm clear!)
        stile_h = height + 2.0 * gap - 0.004
        _fbox(-(hw + gap + frame_w * 0.5), 0.0, frame_w, stile_h)
        _fbox(+(hw + gap + frame_w * 0.5), 0.0, frame_w, stile_h)


def add_garland_arc(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    radius: float,
    mat_garland: int,
    mat_red: int,
    bow_indices: tuple[int, ...] = (),
    bow_normal: Vector | None = None,
    add_tube_fn: Callable = None,
    add_box_fn: Callable = None,
) -> None:
    """Lush evergreen Christmas pine garland swag with scalloped bough volume & optional red ribbon bows."""
    if len(pts) < 2 or add_tube_fn is None:
        return
    # Main dense evergreen bough core
    add_tube_fn(bm, pts, radius=radius, segs=10, mat_idx=mat_garland)
    # Red festive ribbon bows positioned cleanly proud along bow_normal (+9.5 mm clear of garland tube, 0 clash!)
    if add_box_fn is not None:
        bn = bow_normal.normalized() if bow_normal is not None else Vector((0.0, 0.0, 1.0))
        for bi in bow_indices:
            if 0 <= bi < len(pts):
                p = pts[bi]
                add_box_fn(bm, p + bn * (radius + 0.032), (0.045, 0.045, 0.045), mat_idx=mat_red)


def add_fire_bucket(
    bm: bmesh.types.BMesh,
    center: Vector,
    inward: Vector,
    mat_red: int,
    mat_iron: int,
    add_tube_fn: Callable,
    r_bot: float = 0.095,
    r_top: float = 0.135,
    height: float = 0.28,
    wall_t: float = 0.010,
    segs: int = 20,
) -> None:
    """Open-topped hanging red cylindrical metal fire bucket (brandemmer) with hollow mouth, rolled rim,
    and arched wire bail handle (matching converged spec/inventory/drive-floor.json: prop-df-extinguisher-2!).
    """
    z0 = center.z - height * 0.5
    z1 = center.z + height * 0.5
    z_in_bot = z0 + wall_t

    # Build closed watertight hollow frustum shell (outer wall, inner wall, top rim, bottom disc)
    ro0, ro1, ri0, ri1 = [], [], [], []
    for s in range(segs):
        a = 2.0 * math.pi * s / segs
        ca, sa = math.cos(a), math.sin(a)
        ro0.append(bm.verts.new(Vector((center.x + r_bot * ca, center.y + r_bot * sa, z0))))
        ro1.append(bm.verts.new(Vector((center.x + r_top * ca, center.y + r_top * sa, z1))))
        ri0.append(bm.verts.new(Vector((center.x + (r_bot - wall_t) * ca, center.y + (r_bot - wall_t) * sa, z_in_bot))))
        ri1.append(bm.verts.new(Vector((center.x + (r_top - wall_t) * ca, center.y + (r_top - wall_t) * sa, z1))))

    for s in range(segs):
        s1 = (s + 1) % segs
        for quad in (
            (ro0[s], ro0[s1], ro1[s1], ro1[s]),  # outer side
            (ri0[s1], ri0[s], ri1[s], ri1[s1]),  # inner cavity side
            (ro1[s], ro1[s1], ri1[s1], ri1[s]),  # top rolled rim
        ):
            f = bm.faces.new(quad)
            f.material_index = mat_red
            f.smooth = True

    f_ob = bm.faces.new(list(reversed(ro0)))
    f_ob.material_index = mat_red
    f_ib = bm.faces.new(ri0)
    f_ib.material_index = mat_red

    # Arched thin wire bail handle rising cleanly above rim (+8 mm clear of bucket rim!)
    n = inward.normalized()
    up = Vector((0.0, 0.0, 1.0))
    t = up.cross(n).normalized()
    bail_pts = []
    for k in range(11):
        th = math.pi * k / 10.0
        p = center + t * (-(r_top + 0.010) * math.cos(th)) + up * (height * 0.5 + 0.008 + 0.145 * math.sin(th))
        bail_pts.append(p)
    add_tube_fn(bm, bail_pts, radius=0.005, segs=6, mat_idx=mat_iron)


def add_giant_cogwheel(
    bm: bmesh.types.BMesh,
    center: Vector,
    right: Vector,
    normal: Vector,
    radius: float,
    mat_oak: int,
    mat_white: int,
    mat_garland: int,
    mat_red: int,
    mat_yellow: int,
    add_box_fn: Callable,
    add_tube_fn: Callable,
) -> None:
    """Giant 2.10 m diameter weathered wooden spare cogwheel mounted vertically against wall-gf-south-partition,
    with outer mortised rim, 28 projecting cogs, diagonal & cross compass-arms, floor chock block,
    festive pine Christmas garland + 3 red ribbon bows, and small yellow miller doll in the center diamond!
    """
    r = right.normalized()
    n = normal.normalized()
    up = Vector((0.0, 0.0, 1.0))
    if r.cross(up).dot(n) < 0.0:
        r = -r
    rot_m = Matrix((
        (r.x, n.x, up.x, 0.0),
        (r.y, n.y, up.y, 0.0),
        (r.z, n.z, up.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))

    def _wbox(loc_r: float, loc_n: float, loc_u: float, sx: float, sy: float, sz: float, roll_rad: float, mat_idx: int) -> None:
        c_p = center + r * loc_r + n * loc_n + up * loc_u
        mx = Matrix.Translation(c_p) @ rot_m @ Matrix.Rotation(roll_rad, 4, "Y") @ Matrix.Diagonal((sx, sy, sz, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mx)
        vs = set(ret["verts"])
        for f in bm.faces:
            if all(v in vs for v in f.verts):
                f.material_index = mat_idx

    # Outer rim built from 24 slightly separated chamfered timber felloes (non-overlapping boxes!)
    n_seg = 24
    rim_r = radius - 0.11
    seg_len = 2.0 * math.pi * rim_r / n_seg - 0.008
    for k in range(n_seg):
        a = 2.0 * math.pi * k / n_seg
        _wbox(rim_r * math.cos(a), 0.0, rim_r * math.sin(a), 0.135, 0.115, seg_len, -a, mat_white)

    # 24 projecting wooden cogs mounted proud on outer rim (+5 mm clear of felloe corners -> 0 clash & PASS!)
    for k in range(n_seg):
        a = 2.0 * math.pi * (k + 0.5) / n_seg
        cog_r = radius + 0.020
        _wbox(cog_r * math.cos(a), 0.0, cog_r * math.sin(a), 0.105, 0.068, 0.048, -a, mat_oak)

    # 4 mortised lattice compass-arms strictly clear of rim & stacked cleanly in depth (n = -0.024 vs +0.024 -> 6 mm crossing gap <= 10 mm, 0 self-overlap!)
    # Offset perpendicular to each diagonal bar's axis (+45 deg runs along (+r,-up) -> offset along (+r,+up); -45 deg opposite!)
    arm_len = 2.0 * (rim_r - 0.085)
    for off_d in (-0.28, +0.28):
        _wbox(off_d * 0.707, -0.024, +off_d * 0.707, arm_len * 0.94, 0.042, 0.105, math.radians(45.0), mat_white)
        _wbox(off_d * 0.707, +0.024, -off_d * 0.707, arm_len * 0.94, 0.042, 0.105, math.radians(-45.0), mat_white)

    # Dark floor chock block wedged beneath bottom cogs (bottom +4 mm above floor-0, top 6 mm below bottom cogs!)
    _wbox(0.0, 0.0, -(radius + 0.095), 0.28, 0.16, 0.044, 0.0, mat_oak)

    # Small yellow miller doll sitting inside the center diamond (+0.084 proud -> 4 mm off front compass arm, 6 mm clear between body/head/hat!)
    _wbox(0.0, +0.084, -0.055, 0.12, 0.07, 0.17, 0.0, mat_yellow)
    _wbox(0.0, +0.084, +0.076, 0.085, 0.07, 0.080, 0.0, mat_white)
    _wbox(0.0, +0.084, +0.140, 0.105, 0.08, 0.036, 0.0, mat_red)

    # Lush Christmas pine garland draped around the upper 220° arch (+0.112 proud -> +6.5 mm clear of felloes!)
    g_pts = []
    for k in range(17):
        th = math.radians(-20.0 + 220.0 * k / 16.0)
        p = center + r * ((rim_r + 0.01) * math.cos(th)) + n * 0.112 + up * ((rim_r + 0.01) * math.sin(th))
        g_pts.append(p)
    add_garland_arc(bm, g_pts, radius=0.048, mat_garland=mat_garland, mat_red=mat_red,
                    bow_indices=(2, 8, 14), bow_normal=n, add_tube_fn=add_tube_fn, add_box_fn=add_box_fn)


def add_mini_windmill(
    bm: bmesh.types.BMesh,
    base_center: Vector,
    front_dir: Vector,
    mat_oak: int,
    mat_green: int,
    mat_white: int,
    mat_red: int,
    mat_iron: int,
    add_cyl_fn: Callable,
    add_box_fn: Callable,
    add_tube_fn: Callable,
) -> None:
    """Cutaway miniature scale model of De Kat resting inside obj:display-case-gf-south-windmill-model
    (total envelope ~0.34 x 0.30 x 0.56 m, cleanly clear of all acrylic glass panes!).
    """
    n = front_dir.normalized()
    up = Vector((0.0, 0.0, 1.0))
    r = up.cross(n).normalized()
    yaw = math.atan2(n.y, n.x)

    # Wooden plinth & dark shed base
    add_box_fn(bm, base_center + up * 0.015, (0.28, 0.24, 0.024), rot_z=yaw, mat_idx=mat_oak)
    add_box_fn(bm, base_center + up * 0.082, (0.22, 0.18, 0.100), rot_z=yaw, mat_idx=mat_green)
    # Stage deck octagon
    add_cyl_fn(bm, base_center + up * 0.155, r_bot=0.145, r_top=0.145, height=0.018, segs=8, mat_idx=mat_oak)
    # Tapered octagonal smock tower body
    add_cyl_fn(bm, base_center + up * 0.275, r_bot=0.095, r_top=0.068, height=0.205, segs=8, mat_idx=mat_oak)
    # Green/white cap dome
    add_cyl_fn(bm, base_center + up * 0.415, r_bot=0.074, r_top=0.042, height=0.072, segs=8, mat_idx=mat_green)
    # Windshaft nose & 4 crossed sail stocks with terracotta/white sail panels (+5 mm clear of cap & hub, 0 clash!)
    hub = base_center + n * 0.079 + up * 0.415
    add_box_fn(bm, hub, (0.024, 0.024, 0.024), rot_z=yaw, mat_idx=mat_red)
    for k in range(4):
        ang = math.radians(38.0 + 90.0 * k)
        d_arm = r * math.cos(ang) + up * math.sin(ang)
        add_tube_fn(bm, [hub + d_arm * 0.024, hub + d_arm * 0.155], radius=0.005, segs=4, mat_idx=mat_iron)
        # Small rectangular sail lattice wing rotated around front normal n (+8 mm clear of iron stock!)
        d_perp = (-r * math.sin(ang) + up * math.cos(ang)) * 0.024
        p_s = hub + d_arm * 0.098 + d_perp
        add_box_fn(bm, p_s, (0.006, 0.098, 0.022), rot_euler=(ang, 0.0, yaw), mat_idx=mat_red if k % 2 == 0 else mat_white)


def build_ground_and_drive_displays(
    V: dict[str, Any],
    parent: bpy.types.Object | None,
    col: bpy.types.Collection,
    mats: dict[str, tuple[bpy.types.Material, list[float]]],
    g_db: bpy.types.Object,
    db_mats: list[tuple[bpy.types.Material, list[float]]],
    base_flat_fn: Callable,
    helpers: dict[str, Callable],
) -> bpy.types.Object:
    """Build all converged ground-floor displays/boards/garlands/barrels/benches under `part:ground-displays`
    AND add all converged drive-floor upgrades under `part:drive-barrels`.
    """
    from mill import drive_wall as DW
    from mill.shell import Shell
    sh = Shell(V)
    _add_box = helpers["add_box"]
    _add_cyl = helpers["add_cyl"]
    _add_tube = helpers["add_tube"]
    _add_barrel = helpers["add_barrel"]
    _finalize_obj = helpers["finalize_obj"]
    _create_group_parent = helpers["create_group_parent"]
    _yaw_for_front = helpers["yaw_for_front"]

    floors_z = dict(V.get("floors.z", {"floor-0": 0.0, "floor-1": 3.7, "floor-2": 7.1}))
    if "floors.rel_stage" in V and "octagon.stage_z" in V:
        zs_d = float(V["octagon.stage_z"])
        for fk_d, dz_d in V["floors.rel_stage"].items():
            floors_z[fk_d] = round(zs_d + float(dz_d), 4)
    z0_raw = float(floors_z.get("floor-0", 0.0))
    z1_raw = float(floors_z.get("floor-1", 3.7))
    z0 = z0_raw + 0.005
    z1 = z1_raw + 0.005
    f1_plank_bot = z1_raw - float(V.get("floors.thickness", 0.08))
    f1_soff_d = f1_plank_bot - float(V.get("floors.beam_section", [0.28, 0.32])[1]) - 0.08

    # Exact adf98cb shed / partition coordinate frames (matching blender/build_mill.py!)
    rot = math.radians(float(V["octagon.rotation_deg"]))
    e_ene = Vector((math.cos(rot), math.sin(rot), 0.0))
    e_nnw = Vector((-math.sin(rot), math.cos(rot), 0.0))
    up = Vector((0.0, 0.0, 1.0))

    brg = math.radians(float(V["shed.long_axis_bearing_deg"]))
    ax = Vector((math.sin(brg), math.cos(brg), 0.0))
    nn = Vector((-ax.y, ax.x, 0.0))
    if nn.x < 0:
        nn = -nn
    fp = V["shed.footprint"]
    o_w = min(Vector((x, y, 0.0)).dot(nn) for x, y in fp)
    v_south = -5.475

    def _south_pt(u_val: float, d_in: float, z_val: float) -> Vector:
        return e_ene * u_val + e_nnw * (v_south + d_in) + Vector((0.0, 0.0, z_val))

    # Smooth angled SE south wall run (the model build freeze v9: (+1.80, -5.475) -> (+5.92, -6.280), 0 vertical step!)
    p_se0 = e_ene * 1.80 + e_nnw * (-5.475)
    p_se1 = e_ene * 5.92 + e_nnw * (-6.280)
    t_se = (p_se1 - p_se0).normalized()  # +0.9814*e_ene - 0.1918*e_nnw
    n_se = Vector((-t_se.y, t_se.x, 0.0)).normalized()  # +0.1918*e_ene + 0.9814*e_nnw (inward NNW-tilted)

    def _south_se_pt(t_frac: float, d_in: float, z_val: float) -> Vector:
        return p_se0.lerp(p_se1, t_frac) + n_se * d_in + Vector((0.0, 0.0, z_val))

    em_e = Vector((5.571, 1.583, 0.0))
    et_e = Vector((math.cos(math.radians(103.79)), math.sin(math.radians(103.79)), 0.0)).normalized()  # NNW along East wall
    in_e = Vector((-et_e.y, et_e.x, 0.0)).normalized()  # WSW inward into room

    def _east_pt(s_val: float, d_in: float, z_val: float) -> Vector:
        return em_e + et_e * s_val + in_e * d_in + Vector((0.0, 0.0, z_val))

    # What hangs on the south and east partitions is built AS READ on walk 2, in walk 2's own coordinates (the frames above, as
    # build_mill.py builds those walls), then moved into the model with them (mill/walk2_ground.py).
    w2 = W2.matrix(z0_raw)

    def _walk2(bm_w, start: int = 0) -> None:
        """Move the vertices added from index `start` on, built in walk-2 coordinates, into the model."""
        bm_w.verts.ensure_lookup_table()
        for v in bm_w.verts[start:]:
            v.co = w2 @ v.co

    # Material palette for part:ground-displays
    m_list = [
        mats["oak"],          # 0: weathered oak
        mats["iron"],         # 1: wrought iron
        mats["green"],        # 2: zaans green
        mats["red"],          # 3: red enamel
        mats["yellow"],       # 4: yellow/ochre
        mats["rope"],         # 5: rope/cream
        mats["white"],        # 6: rail white
        mats["garland"],      # 7: holiday pine garland
        mats["south_cab"],    # 8: mill-signage/gf-south-cabinets (0..1 chart!)
        mats["east_ne"],      # 9: mill-signage/gf-east-ne-boards (0..1 chart!)
        mats["lamp_glass"],   # 10: warm festoon bulb glass
        mats["red_accent"],   # 11: mill-paint/red-accent (bows)
        mats["green_light"],  # 12: apple green trim
    ]
    yaw_s = _yaw_for_front(e_nnw)
    yaw_se = _yaw_for_front(n_se)
    yaw_e = _yaw_for_front(in_e)
    yaw_w = _yaw_for_front(e_ene)

    g_gd = _create_group_parent("ground-displays", parent, col)

    # 1. obj:display-gf-south-3bay-art (rectified lit interior + 3D bottles inside cabinet-gf-south-3bay-lit)
    bm = bmesh.new()
    bay_centers_u = (-2.30 - 0.755, -2.30, -2.30 + 0.755)
    bay_slot_u = ((0.50, 0.665), (0.665, 0.835), (0.835, 1.00))
    for bu, (su0, su1) in zip(bay_centers_u, bay_slot_u):
        add_uv_card(
            bm, _south_pt(bu, 0.023, z0_raw + 1.335),
            right=-e_ene, up=up, normal=e_nnw,
            width=0.66, height=1.02, thickness=0.003,
            slot_uv=(su0, 0.00, su1, 0.55), mat_front=8, mat_back=8,
        )
        for z_sh_top in (0.798, 1.149, 1.539):
            for kj, du_j in enumerate((-0.22, -0.11, 0.0, +0.11, +0.22)):
                j_mat = (3, 4, 2, 6, 11)[(kj + int(round(z_sh_top * 3))) % 5]
                p_jar = _south_pt(bu + du_j, 0.18 + 0.03 * ((kj % 2) - 0.5), z0_raw + z_sh_top + 0.050)
                _add_cyl(bm, p_jar, r_bot=0.024, r_top=0.022, height=0.095, segs=10, mat_idx=j_mat)
                _add_cyl(bm, p_jar + up * 0.062, r_bot=0.016, r_top=0.016, height=0.016, segs=10, mat_idx=1)
    _walk2(bm)
    _finalize_obj("display-gf-south-3bay-art", bm, m_list, w2 @ _south_pt(-2.30, 0.16, z0_raw + 1.33), yaw_s + W2.TURN, g_gd, col)

    # 2. obj:display-gf-south-windmill-miniature (scale model inside display-case-gf-south-windmill-model, <= 6 mm above shelf!)
    bm = bmesh.new()
    p_wm = _south_pt(-4.22, 0.23, z0_raw + 1.140)
    add_mini_windmill(bm, p_wm, e_nnw, mat_oak=0, mat_green=2, mat_white=6, mat_red=3, mat_iron=1,
                      add_cyl_fn=_add_cyl, add_box_fn=_add_box, add_tube_fn=_add_tube)
    _walk2(bm)
    _finalize_obj("display-gf-south-windmill-miniature", bm, m_list, w2 @ p_wm, yaw_s + W2.TURN, g_gd, col)

    # 3. obj:display-gf-sw-apothecary-art (header crest + lit pigment shelves + 3D jars inside cabinet-gf-sw-red-apothecary)
    bm = bmesh.new()
    p_red_o = e_ene * (o_w + 0.120) + e_nnw * (-4.70) + up * z0_raw
    add_uv_card(
        bm, p_red_o + e_ene * 0.420 + up * 2.128,
        right=-e_nnw, up=up, normal=e_ene,
        width=1.02, height=0.145, thickness=0.004,
        slot_uv=SOUTH_CAB_SLOTS["red_cab_header"], mat_front=8, mat_back=6,
    )
    for bay_s, (su0, su1) in ((-0.26, (0.00, 0.25)), (+0.26, (0.25, 0.50))):
        add_uv_card(
            bm, p_red_o + (-e_nnw) * bay_s + e_ene * 0.054 + up * 1.04,
            right=-e_nnw, up=up, normal=e_ene,
            width=0.45, height=1.82, thickness=0.004,
            slot_uv=(su0, 0.18, su1, 0.68), mat_front=8, mat_back=3,
        )
        for k_sh in range(5):
            z_top = 0.36 + k_sh * 0.33 + 0.009
            for kj, dx_j in enumerate((-0.15, -0.05, +0.05, +0.15)):
                j_mat = (4, 3, 2, 6, 11)[(kj + k_sh) % 5]
                p_j = p_red_o + (-e_nnw) * (bay_s + dx_j) + e_ene * 0.24 + up * (z_top + 0.065)
                _add_cyl(bm, p_j, r_bot=0.028, r_top=0.025, height=0.12, segs=10, mat_idx=j_mat)
                _add_cyl(bm, p_j + up * 0.072, r_bot=0.018, r_top=0.018, height=0.018, segs=10, mat_idx=1)
    _finalize_obj("display-gf-sw-apothecary-art", bm, m_list, p_red_o + e_ene * 0.24 + up * 1.05, yaw_w, g_gd, col)

    # 4. obj:prop-gf-giant-spare-cogwheel
    bm = bmesh.new()
    p_cog = _south_se_pt(0.46, 0.17, z0_raw + 1.06)
    add_giant_cogwheel(bm, p_cog, right=-t_se, normal=n_se, radius=0.94,
                       mat_oak=0, mat_white=6, mat_garland=7, mat_red=11, mat_yellow=4,
                       add_box_fn=_add_box, add_tube_fn=_add_tube)
    _walk2(bm)
    _finalize_obj("prop-gf-giant-spare-cogwheel", bm, m_list, w2 @ _south_se_pt(0.46, 0.17, z0), yaw_se + W2.TURN, g_gd, col)

    # 5. Wall boards & signs along wall-gf-south-partition (<= 6 mm off south partition wall!)
    bm = bmesh.new()
    add_uv_card(bm, _south_pt(+0.97, 0.012, z0_raw + 1.48), right=-e_ene, up=up, normal=e_nnw,
                width=0.74, height=0.68, thickness=0.014,
                slot_uv=SOUTH_CAB_SLOTS["east_teal_board"], mat_front=8, mat_back=8,
                frame_w=0.032, frame_d=0.024, mat_frame=0)
    add_uv_card(bm, _south_pt(-0.78, 0.012, z0_raw + 1.98), right=-e_ene, up=up, normal=e_nnw,
                width=0.52, height=0.40, thickness=0.014,
                slot_uv=SOUTH_CAB_SLOTS["south_blue_board"], mat_front=8, mat_back=8,
                frame_w=0.024, frame_d=0.022, mat_frame=0)
    add_uv_card(bm, _south_pt(-3.69, 0.012, z0_raw + 2.12), right=-e_ene, up=up, normal=e_nnw,
                width=0.42, height=0.32, thickness=0.014,
                slot_uv=SOUTH_CAB_SLOTS["delft_tiles"], mat_front=8, mat_back=8,
                frame_w=0.022, frame_d=0.020, mat_frame=0)
    # Wall-mounted flip-book spine bracket anchoring flip pages cleanly to wall-gf-south-partition (6 mm from wall, 5 mm clear of cards!)
    _add_box(bm, _south_pt(-3.69, 0.101, z0_raw + 1.32), (0.024, 0.190, 0.36), rot_z=rot, mat_idx=1)
    for idx_lf, ang_lf in enumerate((-0.38, 0.0, +0.38)):
        n_lf = (e_nnw * math.cos(ang_lf) + e_ene * math.sin(ang_lf)).normalized()
        r_lf = (-e_ene * math.cos(ang_lf) + e_nnw * math.sin(ang_lf)).normalized()
        c_lf = _south_pt(-3.69, 0.22 + 0.04 * idx_lf, z0_raw + 1.32) + r_lf * (0.04 * (idx_lf - 1))
        add_uv_card(bm, c_lf, right=r_lf, up=up, normal=n_lf,
                    width=0.22, height=0.38, thickness=0.006,
                    slot_uv=SOUTH_CAB_SLOTS["flip_photo_page"], mat_front=8, mat_back=8)
    _walk2(bm)
    _finalize_obj("board-gf-south-gallery", bm, m_list, w2 @ _south_pt(-1.0, 0.04, z0_raw + 1.48), yaw_s + W2.TURN, g_gd, col)

    # 6. obj:prop-gf-south-floor-props
    bm = bmesh.new()
    p_lcog = _south_pt(-4.18, 0.22, z0_raw + 0.348)
    _add_cyl(bm, p_lcog, r_bot=0.34, r_top=0.34, height=0.075, segs=20, mat_idx=6,
             rot_euler=(math.radians(82.0), 0.0, rot))
    # 4-legged wooden 'Please Touch' stump + white chalk rock box (u=-3.62, y=+0.78 -> > 0.65 m clear of red apothecary!)
    p_st = _south_pt(-3.62, 0.78, z0 - 0.010)                      # the cylinder starts 1 cm above p_st: this seats it on the floor
    _add_cyl(bm, p_st + up * 0.31, r_bot=0.17, r_top=0.15, height=0.60, segs=14, mat_idx=0)
    _add_box(bm, p_st + up * 0.665, (0.34, 0.32, 0.10), rot_z=rot, mat_idx=0)
    _add_box(bm, p_st + up * 0.751, (0.24, 0.22, 0.06), rot_z=rot, mat_idx=6)
    # Upright weathered dyewood trunk/log beside east end of 3-bay cabinet (u=-0.82, y=+0.34, h=1.02 m)
    p_log = _south_pt(-0.82, 0.34, z0)
    _add_cyl(bm, p_log + up * 0.51, r_bot=0.14, r_top=0.125, height=1.02, segs=14, mat_idx=0)
    # 2 coopered oak barrels tucked cleanly under 3-bay cabinet (h=0.58 m < 0.75 m cabinet bottom!)
    for u_b, band_m in ((-1.78, 3), (-2.82, 4)):
        _add_barrel(bm, _south_pt(u_b, 0.34, z0), radius=0.20, height=0.58, wood_idx=0, iron_idx=1, band_idx=band_m)
    _add_barrel(bm, _south_se_pt(0.11, 0.44, z0), radius=0.21, height=0.62, wood_idx=0, iron_idx=1, band_idx=3)  # on the SE wall
    _walk2(bm)
    # SE pigment casks east of the PRIVÉ door, measured on the 2053 f972 (56.7 s; checked on f978): the red-painted lidded barrel
    # with its stick and the open tub of yellow pigment (ground_measured.json, already in model coordinates). The floor is bare
    # where our third keg stood (u=+1.08): the walk crosses that spot at f990, so it is gone.
    gm = helpers["ground_measured"]
    rb = gm["cask-gf-se-red-lidded"]
    p_rb = Vector((rb["centre"][0], rb["centre"][1], z0))
    _add_barrel(bm, p_rb, radius=rb["radius"], height=rb["height"], wood_idx=3, iron_idx=1, band_idx=None)
    st_dir = Vector((math.cos(math.radians(rb["stick_deg"])), math.sin(math.radians(rb["stick_deg"])), 0.0))
    _add_box(bm, p_rb + up * (rb["height"] + 0.015), (rb["radius"] * 2.3, 0.032, 0.028),  # 1 mm clear of the lid
             rot_z=math.atan2(st_dir.y, st_dir.x), mat_idx=0)
    tb = gm["tub-gf-se-yellow-pigment"]
    p_tb = Vector((tb["centre"][0], tb["centre"][1], z0))
    t_wall = 0.016
    helpers["add_hollow_ring"](bm, p_tb + up * (tb["height"] * 0.5), tb["radius"] - t_wall, tb["radius"], tb["height"], segs=20, mat_idx=0)
    _add_cyl(bm, p_tb + up * 0.008, r_bot=tb["radius"] - t_wall - 0.002, r_top=tb["radius"] - t_wall - 0.002, height=0.016, segs=20, mat_idx=0)
    _add_cyl(bm, p_tb + up * (0.018 + (tb["height"] - 0.07) * 0.5), r_bot=tb["radius"] - t_wall - 0.002, r_top=tb["radius"] - t_wall - 0.002,
             height=tb["height"] - 0.07, segs=20, mat_idx=4)
    for zf in (0.2, 0.8):
        helpers["add_hollow_ring"](bm, p_tb + up * (tb["height"] * zf), tb["radius"] + 0.004, tb["radius"] + 0.011, 0.022, segs=20, mat_idx=1)
    _finalize_obj("prop-gf-south-floor-props", bm, m_list, w2 @ _south_pt(-1.5, 0.40, z0), yaw_s + W2.TURN, g_gd, col)

    # -------------------------------------------------------------------------
    # 7. obj:prop-gf-west-sw-bench-and-casks (SW bench, 2 horizontal casks + hanging lid, SW window garland)
    # -------------------------------------------------------------------------
    bm = bmesh.new()
    # SW visitor bench strictly clear of WSW wall & window casings (u=o_w+0.48, v=-3.05, width=0.36 -> back o_w+0.30!)
    p_swb = e_ene * (o_w + 0.48) + e_nnw * (-3.05) + up * z0
    _add_box(bm, p_swb + up * 0.44, (0.36, 1.76, 0.042), rot_z=rot, mat_idx=0)
    for dv_l in (-0.74, +0.74):
        _add_box(bm, p_swb + e_nnw * dv_l + up * 0.21, (0.32, 0.055, 0.41), rot_z=rot, mat_idx=0)
    # 2 horizontal stacked casks oriented along the WSW wall (u=o_w+0.52, v=-1.75 & -1.08, seated 5 mm above floor-0!)
    for dv_c, r_c in ((-1.75, 0.22), (-1.08, 0.20)):
        p_hc = e_ene * (o_w + 0.52) + e_nnw * dv_c + up * (z0 + r_c)
        _add_cyl(bm, p_hc, r_bot=r_c, r_top=r_c, height=0.52, segs=16, mat_idx=0,
                 rot_euler=(math.radians(90.0), 0.0, rot))
    # Christmas pine garland draped cleanly 6 mm proud of WSW window casing (u=o_w+0.200, r=0.044 -> back o_w+0.156!)
    sw_g_pts = [
        e_ene * (o_w + 0.200) + e_nnw * (-3.65) + up * (z0_raw + 1.55),
        e_ene * (o_w + 0.200) + e_nnw * (-3.58) + up * (z0_raw + 2.12),
        e_ene * (o_w + 0.200) + e_nnw * (-3.02) + up * (z0_raw + 2.18),
        e_ene * (o_w + 0.200) + e_nnw * (-2.46) + up * (z0_raw + 2.12),
        e_ene * (o_w + 0.200) + e_nnw * (-2.39) + up * (z0_raw + 1.55),
    ]
    add_garland_arc(bm, sw_g_pts, radius=0.044, mat_garland=7, mat_red=11,
                    bow_indices=(1, 2, 3), bow_normal=e_ene, add_tube_fn=_add_tube, add_box_fn=_add_box)
    _finalize_obj("prop-gf-west-sw-bench-and-casks", bm, m_list, p_swb, yaw_w, g_gd, col)

    # 8. obj:prop-gf-ne-tv-garland-and-boards
    bm = bmesh.new()
    add_uv_card(bm, _east_pt(+1.96, 0.103, z0_raw + 1.84), right=-et_e, up=up, normal=in_e,
                width=0.80, height=0.46, thickness=0.004,
                slot_uv=EAST_NE_SLOTS["ne_tv_screen"], mat_front=9, mat_back=9)
    tv_g_pts = [
        _east_pt(+2.46, 0.140, z0_raw + 1.58),
        _east_pt(+2.42, 0.140, z0_raw + 2.20),
        _east_pt(+1.96, 0.140, z0_raw + 2.24),
        _east_pt(+1.50, 0.140, z0_raw + 2.20),
        _east_pt(+1.46, 0.140, z0_raw + 1.58),
    ]
    add_garland_arc(bm, tv_g_pts, radius=0.036, mat_garland=7, mat_red=11,
                    bow_indices=(1, 3), bow_normal=in_e, add_tube_fn=_add_tube, add_box_fn=_add_box)
    add_uv_card(bm, _east_pt(+2.82, 0.015, z0_raw + 1.88), right=-et_e, up=up, normal=in_e,
                width=0.48, height=0.30, thickness=0.012,
                slot_uv=EAST_NE_SLOTS["ne_kat_plaque"], mat_front=9, mat_back=9,
                frame_w=0.020, frame_d=0.018, mat_frame=0)
    add_uv_card(bm, _east_pt(+0.22, 0.014, z0_raw + 1.54), right=-et_e, up=up, normal=in_e,
                width=0.52, height=0.80, thickness=0.012,
                slot_uv=EAST_NE_SLOTS["ne_map_blueprint"], mat_front=9, mat_back=9,
                frame_w=0.022, frame_d=0.020, mat_frame=0)
    add_uv_card(bm, _east_pt(+0.78, 0.014, z0_raw + 1.58), right=-et_e, up=up, normal=in_e,
                width=0.28, height=0.36, thickness=0.012,
                slot_uv=EAST_NE_SLOTS["ne_small_print"], mat_front=9, mat_back=9,
                frame_w=0.018, frame_d=0.016, mat_frame=0)
    p_roede = _east_pt(+3.62, 0.22, z0)
    _add_box(bm, p_roede + up * 0.890, (0.12, 0.16, 1.78), rot_z=math.radians(103.79), mat_idx=0)
    s_bulbs_w = [_south_pt(u_b, 0.18, W2.shed_ceil(z0_raw) - 0.010 - 0.04 * math.sin(math.pi * (i % 4) / 4.0)) for i, u_b in enumerate((-3.5, -2.5, -1.5, -0.5, +0.5, +1.5))]
    _add_tube(bm, s_bulbs_w, radius=0.005, segs=6, mat_idx=1)
    s_bulbs_e = [_south_se_pt(tf, 0.18, W2.shed_ceil(z0_raw) - 0.010 - 0.04 * math.sin(math.pi * (i % 3) / 3.0)) for i, tf in enumerate((0.12, 0.36, 0.60, 0.84))]
    _add_tube(bm, s_bulbs_e, radius=0.005, segs=6, mat_idx=1)
    for bp in s_bulbs_w + s_bulbs_e:
        _add_cyl(bm, bp - up * 0.036, r_bot=0.022, r_top=0.018, height=0.055, segs=8, mat_idx=10)
    _walk2(bm)
    # At the foot of the big east post (ground_measured.json, model coordinates): the bagged trash barrel, and the green EXIT
    # arrow nailed to the post's west face (it goes where the built post is, so it follows when the ground walls move).
    gm = helpers["ground_measured"]
    tbin = gm["barrel-gf-east-exit-post"]
    p_bin = Vector((tbin["centre"][0], tbin["centre"][1], z0))
    _add_barrel(bm, p_bin, radius=tbin["radius"], height=tbin["height"], wood_idx=0, iron_idx=1, band_idx=None)
    r_rim = tbin["radius"] * 0.88
    helpers["add_hollow_ring"](bm, p_bin + up * (tbin["height"] + 0.001 + 0.028), r_rim - 0.030, r_rim + 0.008, 0.056,
                               segs=16, mat_idx=1)                                   # the black liner folded over the rim
    sg = gm["sign-gf-east-exit-arrow"]
    az_s = math.radians(sg["face_az"])
    face = Vector((math.sin(az_s), math.cos(az_s), 0.0))
    hit, n_hit = _first_hit("part:base", Vector((sg["centre"][0], sg["centre"][1], z0_raw + sg["centre_h"])) + face * 1.0, -face)
    add_uv_card(bm, hit + n_hit * (0.004 + 0.006), right=up.cross(n_hit), up=up, normal=n_hit,
                width=sg["length"], height=sg["height"], thickness=0.012,
                slot_uv=EAST_NE_SLOTS["east_exit_arrow"], mat_front=9, mat_back=9)
    _finalize_obj("prop-gf-ne-tv-garland-and-boards", bm, m_list, w2 @ _east_pt(+1.5, 0.12, z0_raw + 1.60), yaw_e + W2.TURN, g_gd, col)

    # -------------------------------------------------------------------------
    # 9. obj:prop-gf-redroom-east-displays (gf-board-redroom-east-poster-and-photo: mounted FLAT on the REAL angled
    #    Red Room ENE wall beside the 4x2 viewing window [s=0.065, strictly south of window s=0.13..0.49!], protruding
    #    only 2.4 cm so the visitor walkway & rr-t11.0/11.5 camera corridor stay 100% open at eye height!)
    # -------------------------------------------------------------------------
    a_rre = e_ene * 1.745 + e_nnw * (-0.160)
    b_rre = e_ene * 1.920 + e_nnw * (+3.550)
    d_rre = (b_rre - a_rre).normalized()
    n_rre = Vector((d_rre.y, -d_rre.x, 0.0)).normalized()  # outward ENE into walkway
    a_rre_in, b_rre_in = a_rre + d_rre * 0.055, b_rre - d_rre * 0.055
    L_rre = (b_rre_in - a_rre_in).length
    yaw_rre = _yaw_for_front(n_rre)
    ang_rre = math.atan2(n_rre.y, n_rre.x)

    def _rre_pt(s_frac: float, d_out: float, z_val: float) -> Vector:
        # Outer wall face sits at +0.045 m along n_rre
        return a_rre_in + d_rre * (L_rre * s_frac) + n_rre * (0.045 + d_out) + Vector((0.0, 0.0, z_val))

    bm = bmesh.new()
    add_uv_card(bm, _rre_pt(0.065, 0.018, z0_raw + 1.66), right=d_rre, up=up, normal=n_rre,
                width=0.34, height=0.44, thickness=0.010,
                slot_uv=EAST_NE_SLOTS["rr_ene_text_frame"], mat_front=9, mat_back=9,
                frame_w=0.018, frame_d=0.016, mat_frame=0)
    add_uv_card(bm, _rre_pt(0.065, 0.014, z0_raw + 1.18), right=d_rre, up=up, normal=n_rre,
                width=0.38, height=0.28, thickness=0.008,
                slot_uv=EAST_NE_SLOTS["rr_ene_quarry"], mat_front=9, mat_back=9)
    _finalize_obj("prop-gf-redroom-east-displays", bm, m_list, _rre_pt(0.065, 0.018, z0_raw + 1.44), yaw_rre, g_gd, col)

    # -------------------------------------------------------------------------
    # 10. obj:prop-gf-barrels-redroom-sw-pair (stereo-triangulated from IMG_2053 f596, f598 & f1554 on world-release-b5f8b7a!
    #     Two chalk-dusted barrels standing IN the narrow gap between bed-s and Red Room south wall:
    #     - Tall west barrel (-0.878, -0.566), r=0.240 m, h=0.69 m + folded white cloth draped on top (z=0.70..0.82 m)
    #     - Smaller east barrel (-0.479, -0.368), r=0.172 m, h=0.54 m + inner chalk cylinder in open mouth
    #     Both strictly >= 2.5 cm clear of part:red-room south wall AND >= 2.8 cm clear of runner-frame-s sweep r=1.574 m!)
    # -------------------------------------------------------------------------
    bm = bmesh.new()
    p_rr_tall = Vector((-0.878, -0.566, z0))
    p_rr_small = Vector((-0.479, -0.368, z0))
    _add_barrel(bm, p_rr_tall, radius=0.240, height=0.690, wood_idx=0, iron_idx=1, band_idx=None)
    # Sculpted folded white canvas cloth resting cleanly on top of tall barrel (+5 mm clear of barrel top!)
    _add_box(bm, p_rr_tall + up * 0.740, (0.31, 0.25, 0.088), rot_z=rot + 0.18, mat_idx=6)
    _add_box(bm, p_rr_tall + Vector((0.04, -0.02, 0.816)), (0.21, 0.18, 0.056), rot_z=rot - 0.25, mat_idx=6)
    _add_barrel(bm, p_rr_small, radius=0.172, height=0.540, wood_idx=0, iron_idx=1, band_idx=None)
    # Small wooden/chalk block resting cleanly atop smaller barrel (+6 mm clear of barrel top!)
    _add_cyl(bm, p_rr_small + up * 0.585, r_bot=0.078, r_top=0.074, height=0.078, segs=12, mat_idx=6)
    _finalize_obj("prop-gf-barrels-redroom-sw-pair", bm, m_list, 0.5 * (p_rr_tall + p_rr_small), yaw_s, g_gd, col)

    # (Removed phantom obj:prop-gf-ceiling-white-toothed-gear per audit-d on 0cd709c9: the white toothed wheel
    #  seen in gf-2053-verfwaren IS part:cam-wheel above floor 1, not a second gear under the ground-floor ceiling.)

    # 12. obj:prop-gf-redroom-roof-wheel (R13: resting angled atop Red Room EAST wall top ledge u=1.847, v=2.00, z0+2.80
    #     -> bottom rim centered on 9 cm east wall at z=3.3046 (+4.6 mm clear -> 0 clash, <= 5 mm connectivity, clear of gf-2053-verfwaren!))
    bm = bmesh.new()
    rw_tilt = math.radians(10.0)
    rw_yaw = rot + math.pi * 0.5
    p_rw = e_ene * 1.889 + e_nnw * 2.00 + up * (z0_raw + 2.80 + 0.265)
    r_rw = 0.24
    rw_m = Matrix.Rotation(rw_yaw, 4, 'Z') @ Matrix.Rotation(rw_tilt, 4, 'X')
    rim_pts = [p_rw + (rw_m @ Vector((r_rw * math.cos(2.0 * math.pi * k / 20.0), 0.0, r_rw * math.sin(2.0 * math.pi * k / 20.0)))) for k in range(20)]
    _add_tube(bm, rim_pts, radius=0.024, segs=8, mat_idx=2, closed_loop=True)
    for k in range(3):
        ak = math.radians(60.0 * k)
        d_sp = (rw_m @ Vector((math.cos(ak), 0.0, math.sin(ak)))).normalized()
        _add_tube(bm, [p_rw - d_sp * (r_rw - 0.020), p_rw + d_sp * (r_rw - 0.020)], radius=0.014, segs=6, mat_idx=2)
    _add_cyl(bm, p_rw, r_bot=0.042, r_top=0.042, height=0.068, segs=12, mat_idx=2, rot_euler=(math.radians(90.0) + rw_tilt, 0.0, rw_yaw))
    _finalize_obj("prop-gf-redroom-roof-wheel", bm, m_list, p_rw, rw_yaw, g_gd, col)

    # 13. obj:prop-gf-redroom-east-accents
    bm = bmesh.new()
    p_3c = _rre_pt(0.44, -0.140, z0_raw + 1.34)
    _add_box(bm, p_3c, (0.044, 0.22, 0.30), rot_z=ang_rre, mat_idx=0)
    for ds_c, c_m in ((-0.066, 3), (0.0, 4), (+0.066, 12)):
        _add_box(bm, p_3c + n_rre * 0.032 + d_rre * ds_c, (0.010, 0.048, 0.22), rot_z=ang_rre, mat_idx=c_m)
    # 4 wreaths mounted cleanly on solid Red Room ENE wall above east-displays (s=0.065, z=2.18, d_out=0.022 -> 0 clash & <= 8 mm!)
    p_wr = _rre_pt(0.065, 0.022, z0_raw + 2.18)
    for sy_w in (-0.12, +0.12):
        for sz_w in (-0.12, +0.12):
            wc = p_wr + d_rre * sy_w + up * sz_w
            w_pts = [wc + d_rre * (0.092 * math.cos(2 * math.pi * k / 12)) + up * (0.092 * math.sin(2 * math.pi * k / 12)) for k in range(12)]
            _add_tube(bm, w_pts, radius=0.014, segs=6, mat_idx=7, closed_loop=True)
    p_sc = _rre_pt(0.30, 0.24, z0_raw + 2.30)
    _add_cyl(bm, p_sc, r_bot=0.100, r_top=0.090, height=0.24, segs=14, mat_idx=1)
    _add_tube(bm, [p_sc + d_rre * 0.095, p_sc + d_rre * 0.22 + up * 0.12], radius=0.013, segs=6, mat_idx=1)
    _add_tube(bm, [p_sc + up * 0.124, Vector((p_sc.x, p_sc.y, f1_plank_bot - 0.006))], radius=0.005, segs=5, mat_idx=5)  # 4 mm over the shade (top at +0.12)
    p_sk = _rre_pt(0.010, 0.24, z0)
    _add_cyl(bm, p_sk + up * 0.26, r_bot=0.155, r_top=0.130, height=0.52, segs=16, mat_idx=6)
    _add_cyl(bm, p_sk + up * 0.56, r_bot=0.085, r_top=0.110, height=0.072, segs=12, mat_idx=5)
    _add_box(bm, _rre_pt(0.105, 0.26, z0 + 0.11), (0.18, 0.22, 0.22), rot_z=ang_rre, mat_idx=0)
    _finalize_obj("prop-gf-redroom-east-accents", bm, m_list, p_wr, yaw_rre, g_gd, col)

    # 14. obj:prop-gf-south-accent-props
    bm = bmesh.new()
    p_cat = _south_pt(-1.34, 0.18, z0_raw + 1.930)
    _add_box(bm, p_cat + up * 0.015, (0.11, 0.09, 0.022), rot_z=rot, mat_idx=0)
    _add_cyl(bm, p_cat + up * 0.119, r_bot=0.048, r_top=0.040, height=0.175, segs=12, mat_idx=1)
    _add_box(bm, p_cat + e_nnw * 0.0545 + up * 0.119, (0.054, 0.012, 0.14), rot_z=rot, mat_idx=6)
    _add_cyl(bm, p_cat + up * 0.248, r_bot=0.036, r_top=0.036, height=0.070, segs=12, mat_idx=1)
    for du_e in (-0.022, +0.022):
        _add_box(bm, p_cat + e_ene * du_e + up * 0.294, (0.016, 0.014, 0.026), rot_z=rot, mat_idx=1)
    p_pd = Vector((7.44, -3.18, z0_raw + 0.89))
    _add_cyl(bm, p_pd + up * 0.100, r_bot=0.062, r_top=0.048, height=0.180, segs=12, mat_idx=3)
    _add_cyl(bm, p_pd + up * 0.230, r_bot=0.038, r_top=0.038, height=0.068, segs=12, mat_idx=6)
    _add_cyl(bm, p_pd + up * 0.285, r_bot=0.050, r_top=0.028, height=0.032, segs=12, mat_idx=1)
    for z_n, wn, hn in ((z0_raw + 1.76, 0.20, 0.18), (z0_raw + 1.44, 0.20, 0.18)):
        _add_box(bm, _south_pt(+1.58, 0.013, z_n), (wn, 0.014, hn), rot_z=rot, mat_idx=0)
        _add_box(bm, _south_pt(+1.58, 0.026, z_n), (wn - 0.036, 0.006, hn - 0.036), rot_z=rot, mat_idx=6)
    for z_pl in (z0_raw + 1.73, z0_raw + 1.56):
        _add_box(bm, e_ene * (5.92 - 0.012) + e_nnw * (-4.92) + up * z_pl, (0.012, 0.16, 0.11), rot_z=rot, mat_idx=6)
    # Mounted flush 7 mm off wall-gf-east-alcove (u=5.92 -> fixes 653 mm mid-air floater!)
    p_rk = e_ene * (5.92 - 0.082) + e_nnw * (-3.28) + up * (z0_raw + 1.37)
    _add_box(bm, p_rk, (0.15, 0.075, 0.52), rot_z=rot, mat_idx=0)
    _walk2(bm)
    _finalize_obj("prop-gf-south-accent-props", bm, m_list, w2 @ p_cat, yaw_s + W2.TURN, g_gd, col)

    # 15. obj:prop-gf-north-ne-cabinets-and-signs
    bm = bmesh.new()
    _add_box(bm, _east_pt(+1.35, 0.056, z0_raw + 2.48), (0.018, 2.00, 0.28), rot_z=math.radians(103.79) - math.pi / 2, mat_idx=6)
    for ks in range(7):
        _add_box(bm, _east_pt(+0.50 + ks * 0.28, 0.074, z0_raw + 2.46), (0.006, 0.12, 0.16), rot_z=math.radians(103.79) - math.pi / 2, mat_idx=1)
    for s_f, z_f, wf, hf, mf in (
        (+2.82, z0_raw + 2.28, 0.68, 0.26, 2),
        (+0.26, z0_raw + 2.16, 0.44, 0.30, 0),
        (-0.845, z0_raw + 1.64, 0.24, 0.20, 0),
        (-1.275, z0_raw + 1.63, 0.36, 0.28, 0),
    ):
        _add_box(bm, _east_pt(s_f, 0.052, z_f), (0.016, wf, hf), rot_z=math.radians(103.79) - math.pi / 2, mat_idx=mf)
        _add_box(bm, _east_pt(s_f, 0.072, z_f), (0.006, wf - 0.04, hf - 0.04), rot_z=math.radians(103.79) - math.pi / 2, mat_idx=6)
    _walk2(bm)  # the signs above ride the east partition; the cabinets below stand on the north wall's cleats (part:shed)

    # Exact north shed inner wall line from fp[8] to fp[0] (used for sw/kap wall rope in #16)
    p_nw_n = Vector((fp[8][0], fp[8][1], 0.0))
    p_ne_n = Vector((fp[0][0], fp[0][1], 0.0))
    n_tan_n = (p_ne_n - p_nw_n).normalized()
    n_out_n = Vector((-n_tan_n.y, n_tan_n.x, 0.0)).normalized()
    if n_out_n.dot(-ax) < 0:
        n_out_n = -n_out_n
    u_nw_n, u_ne_n = p_nw_n.dot(e_ene), p_ne_n.dot(e_ene)

    def _north_pt_wall(u_val: float, d_in_from_inner: float, z_val: float) -> Vector:
        fr_n = max(0.0, min(1.0, (u_val - u_nw_n) / max(1e-4, u_ne_n - u_nw_n)))
        return p_nw_n.lerp(p_ne_n, fr_n) - n_out_n * (0.100 + d_in_from_inner) + Vector((0.0, 0.0, z_val))

    # Exact R11 _north_pt so prop-gf-north-ne-cabinets-and-signs keeps 0.0 cm world placement (wall cleats live on part:shed!)
    def _north_pt(u_val: float, d_in: float, z_val: float) -> Vector:
        return e_ene * u_val + e_nnw * (3.80 - d_in) + Vector((0.0, 0.0, z_val))

    add_uv_card(bm, _north_pt(+4.65, 0.14, z0_raw + 1.66), right=e_ene, up=up, normal=-e_nnw,
                width=0.48, height=0.36, thickness=0.014,
                slot_uv=EAST_NE_SLOTS["ne_souvenirs_sign"], mat_front=9, mat_back=9)
    add_uv_card(bm, _north_pt(+4.65, 0.14, z0_raw + 1.24), right=e_ene, up=up, normal=-e_nnw,
                width=0.32, height=0.18, thickness=0.014,
                slot_uv=EAST_NE_SLOTS["ne_exit_sign"], mat_front=9, mat_back=9)
    _add_box(bm, _north_pt(+4.65, 0.12, z0_raw + 2.48), (0.32, 0.040, 0.16), rot_z=rot, mat_idx=12)
    _add_box(bm, _north_pt(+4.16, 0.22, z0_raw + 1.48), (0.34, 0.16, 0.46), rot_z=rot, mat_idx=2)
    _add_cyl(bm, _north_pt(+4.16, 0.308, z0_raw + 1.48), r_bot=0.055, r_top=0.055, height=0.012, segs=12, mat_idx=3,
             rot_euler=(math.radians(90.0), 0.0, rot))
    _add_box(bm, _north_pt(+3.66, 0.14, z0_raw + 1.72), (0.64, 0.10, 1.08), rot_z=rot, mat_idx=1)
    p_nt = _north_pt(+3.66, 0.46, z0)
    _add_box(bm, p_nt + up * 0.54, (0.58, 0.34, 0.030), rot_z=rot, mat_idx=0)
    for du_l in (-0.24, +0.24):
        _add_box(bm, p_nt + e_ene * du_l + up * 0.254, (0.045, 0.30, 0.508), rot_z=rot, mat_idx=0)
    _add_cyl(bm, p_nt + up * 0.616, r_bot=0.065, r_top=0.075, height=0.11, segs=10, mat_idx=3)
    _add_cyl(bm, p_nt + up * 0.866, r_bot=0.16, r_top=0.025, height=0.38, segs=10, mat_idx=7)
    _add_box(bm, _north_pt(+5.72, 0.22, z0 + 0.41), (0.86, 0.22, 0.81), rot_z=rot, mat_idx=2)
    _add_box(bm, _north_pt(+5.72, 0.344, z0 + 0.48), (0.58, 0.020, 0.032), rot_z=rot, mat_idx=1)
    _finalize_obj("prop-gf-north-ne-cabinets-and-signs", bm, m_list, _north_pt(+4.65, 0.20, z0_raw + 1.50), _yaw_for_front(-e_nnw), g_gd, col)

    # 16. obj:prop-gf-sw-and-kap-details (all grounded to floor-0 or flush 6 mm off shed wall; R13 removed phantom p_pk signpost EXTRA in 2036-f57!)
    bm = bmesh.new()
    # The pickpocket warning and the red-lettered board over it, on the north-east face of the corner post beside the
    # up-ladder, where IMG_2053 shows them (sizes and heights: stage-door.json 'notice', measured on f921 / f955).
    # Release 13: they had stood on an invented post in the open floor, where the ladder climbs.
    from mill.entry import load_geom
    from mill.geom import corner_r, octagon
    nt = load_geom()['notice']
    c6 = octagon(corner_r(float(V["octagon.base_flat_r"])), rot)[6]
    c6 = Vector((c6[0], c6[1], 0.0))
    n_pk = Vector((-c6.y, c6.x, 0.0)).normalized()                     # the post face toward the ladder
    r_pk = Vector((-n_pk.y, n_pk.x, 0.0))                              # to the right, looking at it

    def _flat(pts, x0, z_c, d0, d1, mat):
        """A flat shape on that face: outline (right, up) about (x0, z_c), standing d0..d1 proud of the post."""
        ring = lambda d: [bm.verts.new(c6 + n_pk * (0.17 + d) + r_pk * (x0 + x) + up * (z_c + y)) for x, y in pts]
        back, front = ring(d0), ring(d1)
        k = len(pts)
        faces = [bm.faces.new(front), bm.faces.new(back[::-1])]
        faces += [bm.faces.new((back[i], back[(i + 1) % k], front[(i + 1) % k], front[i])) for i in range(k)]
        for f in faces:
            f.material_index = mat

    def _rect(w, h, y=0.0):
        return [(-w / 2, y - h / 2), (w / 2, y - h / 2), (w / 2, y + h / 2), (-w / 2, y + h / 2)]

    def _disc(x, y, rr):
        return [(x + rr * math.cos(math.radians(45 * i + 22.5)), y + rr * math.sin(math.radians(45 * i + 22.5)))
                for i in range(8)]

    zc_board, zc_plate = z0_raw + nt['board']['z'], z0_raw + nt['plate']['z']
    bw, bh, pw, ph = nt['board']['w'], nt['board']['h'], nt['plate']['w'], nt['plate']['h']
    x_board, x_plate = -nt['plate_dx'] / 2, nt['plate_dx'] / 2
    _flat(_rect(bw, bh), x_board, zc_board, 0.0007, 0.0067, 6)
    for dz, w in ((0.30, 0.85), (0.10, 0.76), (-0.10, 0.85), (-0.30, 0.79)):         # the four red lines
        _flat(_rect(w * bw, 0.09 * bh, dz * bh), x_board, zc_board, 0.0074, 0.0084, 3)
    _flat(_rect(pw, ph), x_plate, zc_plate, 0.0007, 0.0057, 6)
    marks = [(_rect(0.19, 0.012, 0.086), 1), (_rect(0.16, 0.011, -0.086), 1),       # ZAKKENROLLERS, WAARSCHUWING
             (_disc(-0.063, 0.045, 0.013), 1), (_disc(0.042, 0.048, 0.014), 3),
             ([(-0.076, -0.065), (-0.065, -0.065), (-0.065, -0.022), (-0.060, -0.022), (-0.060, -0.065),
               (-0.049, -0.065), (-0.049, 0.008), (-0.032, -0.002), (-0.027, 0.008), (-0.047, 0.030),
               (-0.076, 0.030), (-0.079, -0.010)], 1),                               # the visitor
             ([(0.028, -0.065), (0.040, -0.065), (0.040, -0.022), (0.046, -0.022), (0.046, -0.065), (0.058, -0.065),
               (0.060, 0.032), (0.027, 0.032), (-0.022, -0.002), (-0.019, -0.010), (0.028, 0.016)], 3)]   # the thief
    for pts, mat in marks:                                          # drawn for a 0.24 x 0.21 plate
        _flat([(x * pw / 0.24, y * ph / 0.21) for x, y in pts], x_plate, zc_plate, 0.0064, 0.0074, mat)
    # Dark wrought-iron wall backing panel mounted flush 4 mm off tapered WSW inner wall cleanly south of post s=+1.05 & clear of window-shed-wsw-2!
    _add_box(bm, e_ene * (o_w + 0.095) + e_nnw * (-1.62) + up * (z0_raw + 1.36), (0.020, 0.88, 1.06), rot_z=rot, mat_idx=1)
    p_wb = e_ene * (o_w + 0.92) + e_nnw * (-2.25) + up * z0
    for dx_b, dy_b, dz_b, rb_z in ((-0.08, -0.06, 0.055, 0.1), (+0.07, -0.04, 0.055, -0.2), (0.0, +0.05, 0.155, 0.35)):
        _add_box(bm, p_wb + e_ene * dx_b + e_nnw * dy_b + up * dz_b, (0.14, 0.10, 0.095), rot_z=rot + rb_z, mat_idx=0)
    _add_cyl(bm, p_wb + e_nnw * 0.28 + up * 0.115, r_bot=0.078, r_top=0.082, height=0.22, segs=14, mat_idx=1)
    _add_box(bm, p_red_o + e_ene * 0.22 + up * 2.135, (0.16, 0.22, 0.17), rot_z=rot, mat_idx=6)
    for dv_lb in (-0.07, +0.07):
        _add_box(bm, e_ene * (o_w + 0.68) + e_nnw * (-4.15 + dv_lb) + up * (z0_raw + 0.67),
                 (0.032, 0.12, 1.32), rot_z=rot, mat_idx=0)
    p_tr = Vector((-1.97, -0.68, z0_raw + 0.96))
    _add_box(bm, p_tr, (0.68, 0.16, 0.20), rot_z=0.0, mat_idx=0)
    for dx_tl in (-0.28, +0.28):
        _add_box(bm, Vector((p_tr.x + dx_tl, p_tr.y, 0.5 * (z0 + p_tr.z - 0.105))), (0.042, 0.042, (p_tr.z - 0.105) - z0), rot_z=0.0, mat_idx=0)
    _add_tube(bm, [p_tr + Vector((-0.34, 0.096, 0.02)), p_tr + Vector((0.0, 0.100, -0.02)), p_tr + Vector((0.34, 0.096, 0.02))],
              radius=0.011, segs=6, mat_idx=5)
    _add_box(bm, p_tr + Vector((0.12, 0.0, 0.121)), (0.24, 0.09, 0.032), rot_z=0.25, mat_idx=1)
    p_ks = Vector((-3.18, 1.56, z0_raw + 0.86))
    _add_box(bm, p_ks, (0.54, 0.24, 0.028), rot_z=rot, mat_idx=0)
    for dx_kl in (-0.22, +0.22):
        _add_box(bm, p_ks + e_ene * dx_kl - up * (0.5 * (p_ks.z - 0.019 - z0) + 0.019), (0.038, 0.18, (p_ks.z - 0.019) - z0), rot_z=rot, mat_idx=0)
    _add_cyl(bm, p_ks + Vector((-0.12, 0.0, 0.084)), r_bot=0.040, r_top=0.036, height=0.13, segs=10, mat_idx=6)
    _add_cyl(bm, p_ks + Vector((+0.11, 0.0, 0.074)), r_bot=0.034, r_top=0.030, height=0.11, segs=10, mat_idx=1)
    # Wall shelf + 3 jars mounted flush 6 mm off WSW shed inner wall (o_w + 0.295 -> back at o_w + 0.245!)
    p_lj = e_ene * (o_w + 0.295) + e_nnw * (-0.30) + up * (z0_raw + 1.88)
    _add_box(bm, p_lj, (0.10, 0.42, 0.024), rot_z=rot, mat_idx=0)
    for dy_j in (-0.13, 0.0, +0.13):
        _add_cyl(bm, p_lj + e_nnw * dy_j + up * 0.067, r_bot=0.028, r_top=0.026, height=0.10, segs=10, mat_idx=6)
    # Coiled rope hung flush 6 mm off north shed inner wall (u=+7.35, clear of window/door/elec!)
    p_drp = _north_pt_wall(+7.35, 0.024, z0_raw + 1.92)
    r_coil = [p_drp + n_tan_n * (0.12 * math.cos(2 * math.pi * k / 14)) + up * (0.12 * math.sin(2 * math.pi * k / 14)) for k in range(14)]
    _add_tube(bm, r_coil, radius=0.018, segs=6, mat_idx=5, closed_loop=True)
    _add_tube(bm, [p_drp + n_tan_n * 0.08 - up * 0.115, p_drp + n_tan_n * 0.10 - up * 0.82], radius=0.016, segs=6, mat_idx=5)
    _finalize_obj("prop-gf-sw-and-kap-details", bm, m_list, p_tr, yaw_w, g_gd, col)

    # 17. obj:prop-gf-ceiling-lamps (pendant stems stop 6 mm below floor-1 / the flat shed ceiling -> 0 clash & PASS!)
    bm = bmesh.new()
    # on the walk-2 side (south room and east alcove: stems reach 6 mm under the shed ceiling as read, and move with it)
    p_pnd = _south_pt(-1.86, 0.55, z0_raw + 2.08)
    _add_tube(bm, [p_pnd + up * 0.070, Vector((p_pnd.x, p_pnd.y, W2.shed_ceil(z0_raw) - 0.006))], radius=0.005, segs=5, mat_idx=1)
    _add_cyl(bm, p_pnd + up * 0.045, r_bot=0.022, r_top=0.018, height=0.042, segs=10, mat_idx=1)
    _add_cyl(bm, p_pnd - up * 0.010, r_bot=0.030, r_top=0.024, height=0.058, segs=10, mat_idx=10)
    for dv_sp in (-0.28, +0.28):
        psp = e_ene * 5.25 + e_nnw * (-4.06 + dv_sp) + up * (z0_raw + 2.40)
        _add_tube(bm, [psp + up * 0.074, Vector((psp.x, psp.y, W2.shed_ceil(z0_raw) - 0.006))], radius=0.007, segs=6, mat_idx=1)
        _add_cyl(bm, psp, r_bot=0.048, r_top=0.048, height=0.14, segs=12, mat_idx=1)
        _add_cyl(bm, psp - up * 0.085, r_bot=0.038, r_top=0.038, height=0.012, segs=12, mat_idx=10)
    _walk2(bm)
    # under floor 1 and in the SW corner (model coordinates)
    for lx, ly in ((-0.90, -2.35), (+1.60, -1.95), (-2.40, +0.90)):
        pl = Vector((lx, ly, f1_soff_d))
        _add_tube(bm, [pl + up * 0.035, Vector((lx, ly, f1_plank_bot - 0.006))], radius=0.006, segs=6, mat_idx=1)
        _add_cyl(bm, pl, r_bot=0.092, r_top=0.032, height=0.062, segs=14, mat_idx=1)
        _add_cyl(bm, pl - up * 0.067, r_bot=0.030, r_top=0.024, height=0.052, segs=10, mat_idx=10)
    z_shed = W2.height(W2.shed_ceil(z0_raw), z0_raw)
    for dv_sp in (-0.18, +0.18):
        psp = e_ene * (o_w + 0.85) + e_nnw * (-4.70 + dv_sp) + up * (z0_raw + 2.40)
        _add_tube(bm, [psp + up * 0.076, Vector((psp.x, psp.y, z_shed - 0.006))], radius=0.007, segs=6, mat_idx=1)
        _add_cyl(bm, psp, r_bot=0.046, r_top=0.046, height=0.14, segs=12, mat_idx=1, rot_euler=(0.0, math.radians(24.0), rot))
        _add_cyl(bm, psp - e_ene * 0.042 - up * 0.086, r_bot=0.036, r_top=0.036, height=0.012, segs=12, mat_idx=10)
    _finalize_obj("prop-gf-ceiling-lamps", bm, m_list, w2 @ p_pnd, yaw_s + W2.TURN, g_gd, col)

    # =========================================================================
    # CONVERGED DRIVE-FLOOR PROP UPGRADES (attached cleanly under part:drive-barrels!)
    # =========================================================================
    c0, in0, t0 = base_flat_fn(0)  # ENE flat (+22.5 deg)
    c2, in2, t2 = base_flat_fn(2)  # NNW flat (+112.5 deg)
    c4, in4, t4 = base_flat_fn(4)  # WSW flat (+202.5 deg)
    c5, in5, t5 = base_flat_fn(5)  # SSW flat (+247.5 deg)
    c7, in7, t7 = base_flat_fn(7)  # ESE flat (-22.5 deg)
    out0, out2, out4, out5, out7 = -in0, -in2, -in4, -in5, -in7
    yaw0 = _yaw_for_front(in0)
    yaw2 = _yaw_for_front(in2)
    yaw4 = _yaw_for_front(in4)
    yaw5 = _yaw_for_front(in5)
    yaw7 = _yaw_for_front(in7)
    ang2 = math.atan2(t2.y, t2.x)
    ang4 = math.atan2(t4.y, t4.x)
    ang7 = math.atan2(t7.y, t7.x)

    # Extended material list for drive-floor additions (adds south_cab & east_ne charts)
    df_mats = list(db_mats) + [mats["south_cab"], mats["east_ne"]]
    idx_scab = len(db_mats)
    idx_ene = len(db_mats) + 1

    # (a) obj:drive-extinguisher-photo-1: the framed card on the NE corner post, at its measured place (drive-wall.json)
    bm = bmesh.new()
    k_ep, v_ep, w_ep, z_ep, h_ep, u_back, u_front = DW.post_card(sh, "drive-extinguisher-photo-1")
    a_ep = sh.corner_angle(k_ep)
    in_ep = Vector((-math.cos(a_ep), -math.sin(a_ep), 0.0))
    p_ep = Vector(sh.radial(k_ep, u_back - 0.004, v_ep, z_ep))
    add_uv_card(bm, p_ep, right=Vector((-math.sin(a_ep), math.cos(a_ep), 0.0)), up=up, normal=in_ep,
                width=w_ep - 0.046, height=h_ep - 0.046, thickness=0.008,       # the frame is 23 mm wide round it
                slot_uv=SOUTH_CAB_SLOTS["red_cab_shelves"], mat_front=idx_scab, mat_back=idx_scab,
                frame_w=0.018, frame_d=u_back - u_front, mat_frame=0)
    _finalize_obj("drive-extinguisher-photo-1", bm, df_mats, p_ep, _yaw_for_front(in_ep), g_db, col)

    # (c) obj:drive-se-wall-notice-1 (exact R11 pose verified on IMG_2037; slim mounting pegs live on part:base!)
    bm = bmesh.new()
    ang7_r11_rad = math.radians(22.5 + 7 * 45.0)
    out7_r11 = Vector((math.cos(ang7_r11_rad), math.sin(ang7_r11_rad), 0.0))
    in7_r11 = -out7_r11
    t7_r11 = Vector((-out7_r11.y, out7_r11.x, 0.0))
    ang7_r11 = math.atan2(t7_r11.y, t7_r11.x)
    yaw7_r11 = _yaw_for_front(in7_r11)
    sen_move = Vector(DW.shift(sh, "drive-se-wall-notice-1", z1_raw))
    p_sen = out7_r11 * 3.66 + t7_r11 * (-0.42) + up * (z1_raw + 1.16) + sen_move
    # (release 13: the printed A4 listed at p_sen is the one sheet obj:sign-drive-notice, IMG_2052 f1290/f1331)
    _add_box(bm, p_sen + t7_r11 * (+0.34) + up * 0.14, (0.10, 0.008, 0.10), rot_z=ang7_r11, mat_idx=3)
    # (release 13: the NO board that stood here is the rope-rimmed NO EXIT board behind the roped ladder, mill/entry.py)
    _finalize_obj("drive-se-wall-notice-1", bm, df_mats, p_sen, yaw7_r11, g_db, col)

    # (d) obj:drive-camshaft-shelf-1 (moved out with the wall, still 6 mm off it at its top)
    bm = bmesh.new()
    p_cs = out4 * 3.784 + t4 * (-0.06) + up * (z1_raw + 0.95) + Vector(DW.shift(sh, "drive-camshaft-shelf-1", z1_raw))
    _add_box(bm, p_cs, (0.46, 0.16, 0.024), rot_z=ang4, mat_idx=0)
    _add_box(bm, p_cs - in4 * 0.075 + up * 0.20, (0.34, 0.010, 0.26), rot_z=ang4, mat_idx=6)
    _add_cyl(bm, p_cs + t4 * (-0.14) + up * 0.102, r_bot=0.028, r_top=0.028, height=0.17, segs=12, mat_idx=6)
    _add_cyl(bm, p_cs + up * 0.072, r_bot=0.022, r_top=0.016, height=0.11, segs=12, mat_idx=4)
    _add_cyl(bm, p_cs + t4 * (+0.13) + up * 0.057, r_bot=0.042, r_top=0.042, height=0.08, segs=12, mat_idx=1)
    _finalize_obj("drive-camshaft-shelf-1", bm, df_mats, p_cs, yaw4, g_db, col)

    # (g) R13: the compound drive-coverage-props-1 is gone.  Built as what they are: obj:drive-hose-pipe-1,
    # obj:drive-sw-ropes-1, obj:drive-nw-barrel-1 (mill/drive_floor.py).  Not built, being copies of other things: the
    # red square (entry's fire call point), the white box (the card of obj:drive-clog-1), the 'poles and frame'
    # (obj:stair-1-2-flat-4), the 'floor-2 chest, sacks and lamp' (obj:sign-drive-panorama and lantern-drive-1 seen from
    # the stage door).  The 'window box' is a small device on the beam over the stage door.

    return g_gd
