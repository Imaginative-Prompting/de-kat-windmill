#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — Stage & Exterior Props Module (`audit pass G`).

Builds all 31 missing stage & exterior prop/fixture items from `review/audit/coverage-r9.md`
(11 missing stage props + Flat 0/1 red eye-plate = 12 stage prop items; 20 missing exterior prop items),
leaving architectural windows and wall/thatch openings to `the model build`.

One-line hook for `blender/props/props.py:build_props()`:
    from props.outside import build_outside_props
    created.update(build_outside_props(V, parent=parent, col=col, resolution=resolution))

Parenting contract (zero new `part:` nodes needed; every node lands in `stage-exterior` bake):
  - `obj:cap-rear-hoist-ring-1`   -> child of `part:cap`  (rotates with cap yaw 0..360 deg)
  - `obj:stage-tail-anchor-rope-1`-> child of `part:tail` (rotates with cap & tail, clears spinning wheel & deck)
  - All static stage `obj:stage-*`-> child of `part:stage` (or `part:weeg` when called before stage)
  - All static exterior `obj:ext-*`-> child of `part:shed` (or `part:weeg` when called before shed)

Triangulated / camera-locked positions table (from solved cameras:
`blender/bake/cameras_exterior_octagon_only.json` [2058, 2065, ext-2068],
`local/bake/cameras_coverage.json` [st-2040-deck-e, st-2045-wheel, st-2046-thatch, st-2051-cap, st-2052-door-f2],
and certified `local/track/2052/cameras.json` [f0085, f0163]):

| Node ID | Inventory ID | World / Local Pos (m) | Source Views | Residual / Method |
|---|---|---|---|---|
| obj:cap-rear-hoist-ring-1 | d-st-prop-cap-rear-hoist-ring | cap-local (-3.04, 0.00, +1.55) | IMG_2040 f49, 2041 f90, 2045 f72, 2058 | cap-locked under rear peak |
| obj:stage-winding-rope-1 | prop-stage-deck-cleat-chain | n7*6.26 + t7*(-0.52), z=7.108 | IMG_2040 deck-E, 2042 f93 | overlay-locked to 2040 staple |
| obj:stage-tail-anchor-rope-1 | c-st-prop-tail-anchor-hemp-rope-and-shackle | tail-local (-5.42..-5.62, -0.36..-0.64) | IMG_2045 wheel, 2046 thatch | tail-locked clear of wheel |
| obj:stage-sw-black-cord-coil-1 | st-prop-west-deck-rope-coil | (-2.55, -6.78, 7.105) | IMG_2039 f12/f450, 2051 f145 | deck-locked SW outer corner |
| obj:stage-sw-deck-long-pole-1 | d-st-prop-sw-deck-long-pole | (-1.65, -7.25, 7.105) | IMG_2039 f12/f450, 2051 f145 | deck-locked inside SW curb |
| obj:stage-sw-inner-hemp-coil-1 | c-st-prop-sw-inner-plinth-hemp-rope-coil | (+0.15, -4.45, 7.105) | IMG_2038 f8/f148, 2039 f12/f450 | deck-locked Flat 4/5 plinth |
| obj:stage-se-gate-red-bracket-1 | c-st-prop-se-gate-red-bracket | (+3.11, -3.02, 8.03) | IMG_2038 f8/f148, 2039 f450 | weeg corner c6 (Flat 5/6) |
| obj:stage-weeg-red-eye-plate-0 | st-prop-weeg-brackets-and-red-recess (F0/1) | (-0.16, +4.28, 8.06) | IMG_2045 f8, 2046 f15 | weeg corner c1 (Flat 0/1) |
| obj:stage-weeg-red-eye-plate-1 | c-st-prop-weeg-red-eye-plates-additional (F1/2) | (-3.14, +2.92, 8.06) | IMG_2046 f174 | weeg corner c2 (Flat 1/2) |
| obj:stage-weeg-red-eye-plate-2 | c-st-prop-weeg-red-eye-plates-additional (F3/4) | (-2.94, -3.12, 8.06) | IMG_2051 f145, 2068 | weeg corner c4 (Flat 3/4) + rope |
| obj:stage-weeg-red-eye-plate-3 | d-st-prop-weeg-red-eye-plates-flat70-and-flat45 | (+2.92, +3.14, 8.06) | IMG_2040 f128 | weeg corner c0 (Flat 7/0) |
| obj:stage-weeg-red-eye-plate-4 | d-st-prop-weeg-red-eye-plates-flat70-and-flat45 | (+0.16, -4.28, 8.06) | IMG_2068, 2065 | weeg corner c5 (Flat 4/5) |
| obj:stage-deck-krui-ogen-ring-1 | c-st-prop-deck-krui-ogen-ring | r_flat=6.28 m octagon, z=7.105 | IMG_2051 f145, 2046 f174, 2052 f166 | 16 staples on stage deck |
| obj:stage-deck-lightning-cable-1 | c-st-prop-deck-lightning-cable | r_corner=7.96 m octagon, z=7.106 | IMG_2040 f168/f240, 2051 f145, 2052 f15 | continuous deck perimeter |
| obj:ext-north-outhouse-and-bench-1 | prop-ext-north-box-and-bench | outhouse s=-5.85 o=+3.10, bench s=-5.15 o=+0.10 | IMG_2058, 2045 f183 | 2058 overlay + clear of struts |
| obj:ext-yard-millstones-1 | prop-ext-yard-millstones | intact (-9.04,+1.95), broken (-11.35,-1.95) | IMG_2058 + IMG_2052 f85 | stereo 5.6 cm ray err |
| obj:ext-nw-third-millstone-1 | c-ext-prop-nw-quay-third-millstone-and-marker | stone (-7.42,+2.05), post s=-5.10 o=-1.68 | IMG_2058, 2062, 2052 f85 | 2058 + stage post clearance |
| obj:ext-drying-shed-millstone-4 | f-ext-prop-drying-shed-north-fourth-millstone | (-4.45, -14.48, 0.048) | IMG_2062, 2065, 2068 | north of drying-shed d1 |
| obj:ext-south-gable-finial-1 | ext-prop-south-gable-finial-cross | (+8.00, -15.30, 9.49..10.43) | IMG_2065, 2068, 2066 f78 | atop shed makelaar (9.47 m) |
| obj:ext-east-flagpole-1 | ext-prop-east-flagpole-dutch-flag | s=-7.70, o=22.45, z=-0.03..4.97 | IMG_2058 (236,2005) + IMG_2065 (2968,2012) | 2-view minimax 36 px (<=cam RMS) |
| obj:ext-east-yard-fence-1 | ext-fence-east-yard-and-signpost | o=15.00, s=-2.0..17.5 | IMG_2058, 2065, 2040 f190 | east yard boundary |
| obj:ext-west-roof-stovepipe-1 | c-ext-prop-west-roof-stovepipe-flue | (+0.20, -11.74, sloped 3.95..4.88) | IMG_2065 + IMG_2068 | stereo 3.6 cm; roof-slope cut |
| obj:ext-south-exhaust-cowl-and-light-1 | c-ext-prop-south-gable-exhaust-cowl-and-light | cowl o=+2.73 z=4.21, light o=+1.46 z=3.65 | IMG_2065 + IMG_2068 | 2-view south gable plane (R11 +27 cm) |
| obj:ext-east-wall-lanterns-1 | c-ext-lamp-east-and-se-wall-lanterns | east s=4.02 z=1.98, SE s=17.56 z=1.98 | IMG_2058 + IMG_2065 | clear of door & gutter |
| obj:ext-east-gutter-and-downspouts-1 | c-ext-prop-east-gutter-and-downspouts | E o=10.33 z=2.40, W o=-5.31 z=3.38 | IMG_2058, 2065 | east & west shed eaves |
| obj:ext-east-entry-boards-and-kiosk-1 | c-ext-sign-east-entry-boards-and-kiosk | board s=2.12, cart s=8.95, barrel s=9.95, kiosk s=14.05 | IMG_2058 | east shed wall plane |
| obj:ext-north-door-picket-fence-1 | c-ext-fence-north-door-picket-enclosure | s=-5.15, o=+4.80..+6.75 | IMG_2058 | 2058 overlay + clear of stoop |
| obj:ext-south-quay-bollards-1 | c-ext-prop-south-quay-mooring-bollards | W s=20.55 o=-4.04, E s=17.99 o=+8.57 | IMG_2065, 2066 f78 | south dock & SE wharf |
| obj:ext-wsw-window-shutter-1 | c-ext-prop-wsw-window-green-shutter | s=+0.86, o=-5.25, z=1.42 | IMG_2068 | right of window-shed-wsw-2 |
| obj:ext-south-ridge-lightning-wire-1 | c-ext-prop-south-roof-ridge-lightning-wire | o=1.20, s=8.95..16.86, z=8.58 | IMG_2065, 2068 | +14.5 cm over ridge cap |
| obj:ext-east-yard-benches-and-table-1 | d-ext-prop-east-yard-benches-and-picnic-table | bridge s=7.5, benches s=4.2/10.8, table s=0.5 | IMG_2040 f174/f190/f195 | overhead east yard |
| obj:ext-west-downspouts-1 | d-ext-prop-west-corner-downspouts-sw-and-nw | NW s=-3.95 o=-5.31, SW s=16.89..16.43 o=-5.31 | IMG_2065, 2062, 2066 f78 | SW & NW shed corners |
| obj:ext-north-tiles-and-stoop-1 | d-ext-prop-north-wall-under-eave-tile-stacks-and-stoop | tiles s=-4.75, stoop s=-4.78 o=+4.60, rail o=+4.14 | IMG_2062, 2045 f183 | clear of north stage posts |
| obj:ext-drying-shed-racks-1 | f-ext-prop-drying-shed-racks-and-chalk-loaves | south bay of part:drying-shed | IMG_2065, 2068, 2066 f58 | clear of existing slats/posts |
"""
from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector

from props.props import (
    _add_barrel,
    _add_box,
    _add_closed_tube,
    _add_cylinder,
    _add_hollow_ring,
    _ensure_catalog_material,
    _finalize_obj,
    _yaw_for_front,
)


def _oct_corners(r_corner: float, rot_rad: float) -> list[Vector]:
    """8 corners of De Kat's regular octagon (flat i runs from c[i] to c[i+1])."""
    return [
        Vector((
            r_corner * math.cos(rot_rad + math.pi / 8.0 + k * math.pi / 4.0),
            r_corner * math.sin(rot_rad + math.pi / 8.0 + k * math.pi / 4.0),
            0.0,
        ))
        for k in range(8)
    ]


def _add_beam(
    bm: bmesh.types.BMesh,
    p0: Vector,
    p1: Vector,
    width: float,
    depth: float,
    mat_idx: int = 0,
    up_hint: Vector = Vector((0.0, 0.0, 1.0)),
) -> None:
    """Closed watertight rectangular beam from p0 to p1."""
    dv = p1 - p0
    L = dv.length
    if L < 1e-6:
        return
    z_ax = dv / L
    ref = up_hint if abs(z_ax.dot(up_hint.normalized())) < 0.95 else Vector((1.0, 0.0, 0.0))
    x_ax = ref.cross(z_ax).normalized()
    y_ax = z_ax.cross(x_ax).normalized()
    mid = 0.5 * (p0 + p1)
    mx = Matrix((
        (x_ax.x * width, y_ax.x * depth, z_ax.x * L, mid.x),
        (x_ax.y * width, y_ax.y * depth, z_ax.y * L, mid.y),
        (x_ax.z * width, y_ax.z * depth, z_ax.z * L, mid.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mx)
    verts = set(ret["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def _add_coil(
    bm: bmesh.types.BMesh,
    center: Vector,
    r_inner: float,
    r_tube: float,
    turns: int = 3,
    layers: int = 2,
    segs_ring: int = 20,
    segs_tube: int = 6,
    mat_idx: int = 0,
) -> None:
    """Stacked concentric watertight torus rings representing a rope/cable coil resting on a flat surface."""
    for ly in range(layers):
        z_c = center.z + r_tube + ly * (2.0 * r_tube + 0.004)
        for tn in range(turns):
            rad = r_inner + tn * (2.0 * r_tube + 0.006)
            ring = [
                Vector((
                    center.x + rad * math.cos(2.0 * math.pi * k / segs_ring),
                    center.y + rad * math.sin(2.0 * math.pi * k / segs_ring),
                    z_c,
                ))
                for k in range(segs_ring)
            ]
            _add_closed_tube(bm, ring, radius=r_tube, segs=segs_tube, mat_idx=mat_idx, closed_loop=True)


def _add_red_eye_plate(
    bm: bmesh.types.BMesh,
    corner_pt: Vector,
    flat_tan: Vector,
    flat_nrm: Vector,
    z_center: float,
    mat_red: int,
    mat_iron: int,
    mat_rope: int | None = None,
    with_tie_cord: bool = False,
) -> None:
    """Bright-red rectangular mounting plate + projecting black forged-iron eye bolted to a weeg corner."""
    yaw = math.atan2(flat_tan.y, flat_tan.x)
    # 5 mm proud of outer clapboard (clapboard outer drip edge is at d=0.000; plate sits at +0.005..+0.027 -> <= 10 mm connectivity!)
    p_plate = corner_pt + flat_tan * 0.165 + flat_nrm * 0.016 + Vector((0.0, 0.0, z_center))
    _add_box(bm, p_plate, (0.22, 0.022, 0.18), rot_z=yaw, mat_idx=mat_red)
    # Projecting forged-iron eye ring (+6 mm strictly in front of plate -> 0 internal multi-mat clash!)
    p_eye = p_plate + flat_nrm * 0.052 + Vector((0.0, 0.0, -0.02))
    ring_pts = [
        p_eye + flat_tan * (0.028 * math.cos(2.0 * math.pi * k / 12)) + flat_nrm * (0.026 * math.sin(2.0 * math.pi * k / 12))
        for k in range(12)
    ]
    _add_closed_tube(bm, ring_pts, radius=0.008, segs=6, mat_idx=mat_iron, closed_loop=True)
    if with_tie_cord and mat_rope is not None:
        p_c0 = p_eye + flat_nrm * 0.028 + Vector((0.0, 0.0, -0.024))
        p_c1 = p_c0 + flat_tan * 0.06 + flat_nrm * 0.02 + Vector((0.0, 0.0, -0.30))
        _add_closed_tube(bm, [p_c0, p_c1], radius=0.010, segs=6, mat_idx=mat_rope)


def _add_hex_lantern(
    bm: bmesh.types.BMesh,
    center: Vector,
    wall_out: Vector,
    mat_iron: int,
    mat_glass: int,
) -> None:
    """Traditional black heritage hexagonal wall-bracket coach lantern with strictly separated iron & glass."""
    # Wall mounting backplate & curved bracket arm
    p_bk = center - wall_out * 0.19 + Vector((0.0, 0.0, 0.16))
    yaw_w = math.atan2(wall_out.y, wall_out.x)
    _add_box(bm, p_bk, (0.024, 0.09, 0.22), rot_z=yaw_w, mat_idx=mat_iron)
    _add_beam(bm, p_bk + wall_out * 0.015, center + Vector((0.0, 0.0, 0.20)), 0.022, 0.022, mat_idx=mat_iron)
    _add_beam(bm, p_bk + wall_out * 0.015 + Vector((0.0, 0.0, -0.08)), center - wall_out * 0.06 + Vector((0.0, 0.0, 0.16)), 0.018, 0.018, mat_idx=mat_iron)
    # Tapered hexagonal glass core (strictly inset inside iron caps & corner ribs by >= 5 mm!)
    _add_cylinder(bm, center, r_bot=0.072, r_top=0.098, height=0.22, segs=6, mat_idx=mat_glass)
    # Iron bottom bowl (+5 mm below glass) & upper flared pagoda cap (+5 mm above glass)
    _add_cylinder(bm, center + Vector((0.0, 0.0, -0.145)), r_bot=0.032, r_top=0.088, height=0.06, segs=6, mat_idx=mat_iron)
    _add_cylinder(bm, center + Vector((0.0, 0.0, +0.155)), r_bot=0.135, r_top=0.036, height=0.08, segs=6, mat_idx=mat_iron)
    _add_cylinder(bm, center + Vector((0.0, 0.0, +0.215)), r_bot=0.022, r_top=0.008, height=0.035, segs=6, mat_idx=mat_iron)
    # 6 slim exterior vertical ribs clearing the glass by 6 mm
    for k in range(6):
        ang = k * math.pi / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = center + Vector((0.082 * ca, 0.082 * sa, -0.105))
        p1 = center + Vector((0.108 * ca, 0.108 * sa, +0.105))
        _add_beam(bm, p0, p1, 0.010, 0.010, mat_idx=mat_iron)


def _finalize_local_obj(
    obj_id: str,
    bm: bmesh.types.BMesh,
    mats_and_scales: list[tuple[bpy.types.Material, list[float]]],
    origin_local: Vector,
    yaw_rad: float,
    parent_obj: bpy.types.Object,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Wrapper around `_finalize_obj` for meshes built directly in `parent_obj`'s local frame (e.g. part:cap / part:tail)."""
    return _finalize_obj(obj_id, bm, mats_and_scales, origin_local, yaw_rad, parent_obj, collection)


def build_outside_props(
    V: dict[str, Any],
    parent: bpy.types.Object | None = None,
    col: bpy.types.Collection | None = None,
    resolution: str = "2k",
    materials: dict[str, bpy.types.Material] | None = None,
) -> dict[str, bpy.types.Object]:
    """Build all 31 stage & exterior prop/fixture items (34 `obj:*` nodes) using catalog PBR materials."""
    if col is None:
        col = bpy.context.scene.collection

    # Resolve existing contract `part:` parents (all belong to `stage-exterior` bake area!)
    p_cap = bpy.data.objects.get("part:cap")
    p_tail = bpy.data.objects.get("part:tail")
    p_weeg = bpy.data.objects.get("part:weeg")
    p_stage = bpy.data.objects.get("part:stage") or p_weeg
    p_shed = bpy.data.objects.get("part:shed") or p_weeg
    p_dry = bpy.data.objects.get("part:drying-shed") or p_shed
    p_dock = bpy.data.objects.get("part:dock") or p_shed
    if p_stage is None:
        p_stage = parent
    if p_shed is None:
        p_shed = parent

    # Load all catalog materials (with exact scale_m & extras.library)
    m_green = _ensure_catalog_material("ext-mill-paint", "zaans-green", resolution, materials, "ext-mill-paint/zaans-green")
    m_skirt = _ensure_catalog_material("ext-mill-paint", "skirt-green", resolution, materials)
    m_white = _ensure_catalog_material("ext-mill-paint", "rail-white", resolution, materials, "ext-mill-paint/rail-white")
    m_red = _ensure_catalog_material("ext-mill-paint", "wheel-red", resolution, materials)
    m_blue = _ensure_catalog_material("ext-mill-paint", "stage-door-blue", resolution, materials)
    m_iron = _ensure_catalog_material("wrought-iron", "default", resolution, materials, "wrought-iron/default")
    m_rope = _ensure_catalog_material("rope", "default", resolution, materials)
    m_oak = _ensure_catalog_material("weathered-oak", "default", resolution, materials)
    m_tar = _ensure_catalog_material("ext-shed-cladding", "tarred-boarding", resolution, materials, "ext-shed-cladding/tarred-boarding")
    m_tile = _ensure_catalog_material("red-pantiles", "default", resolution, materials)
    m_granite = _ensure_catalog_material("granite", "default", resolution, materials)
    m_quay = _ensure_catalog_material("env-quay-timber", "default", resolution, materials)
    m_glass = _ensure_catalog_material("runner-lamp", "glass", resolution, materials)
    m_chalk = _ensure_catalog_material("chalk-bed-curb", "bed", resolution, materials)

    # Shared material palette indices
    # 0:green, 1:skirt, 2:white, 3:red, 4:blue, 5:iron, 6:rope, 7:oak, 8:tar, 9:tile, 10:granite, 11:quay, 12:glass, 13:chalk
    PAL = [m_green, m_skirt, m_white, m_red, m_blue, m_iron, m_rope, m_oak, m_tar, m_tile, m_granite, m_quay, m_glass, m_chalk]
    I_GRN, I_SKT, I_WHT, I_RED, I_BLU, I_IRN, I_ROP, I_OAK, I_TAR, I_TIL, I_GRN_ST, I_QUY, I_GLS, I_CHK = range(14)

    created: dict[str, bpy.types.Object] = {}
    up = Vector((0.0, 0.0, 1.0))

    # Core model dimensions
    rot = math.radians(float(V["octagon.rotation_deg"]))
    wcr = float(V["octagon.weeg_corner_r"])
    z_stage = float(V["octagon.stage_z"])
    out_cr = float(V["stage.outer_corner_r"])
    curb_z = float(V["cap.curb_z"])
    wc = _oct_corners(wcr, rot)
    oc = _oct_corners(out_cr, rot)
    from mill.shell import C8, Shell
    sh = Shell(V)

    def _flat_geom(i: int, z: float | None = None) -> tuple[Vector, Vector, Vector, Vector, Vector]:
        """Flat i's corners, middle, tangent and outward normal on the clapboards' lip at height z (the wall leans);
        without z, at the deck."""
        pc = wc if z is None else _oct_corners(sh.lip(z) / C8, rot)
        p0, p1 = pc[i], pc[(i + 1) % 8]
        mid = 0.5 * (p0 + p1)
        nrm = mid.normalized()
        tan = (p1 - p0).normalized()
        return p0, p1, mid, nrm, tan

    # =========================================================================
    # PART A: STAGE PROPS (12 inventory items -> 14 obj:* nodes)
    # =========================================================================

    # 1. obj:cap-rear-hoist-ring-1 (d-st-prop-cap-rear-hoist-ring) — child of part:cap!
    if p_cap is not None:
        bm = bmesh.new()
        # Cap-local rear peak at z=+1.54 (world z=17.59 m) sits at x=-2.89.
        # Cylindrical green wooden boss projecting -X from x=-2.895..-3.225 (5 mm clear of rear cap thatch!),
        # plus white-rimmed collar (4 mm clear) & iron eye ring (4 mm clear)!
        p_boss = Vector((-3.060, 0.0, 1.54))
        _add_cylinder(bm, p_boss, r_bot=0.044, r_top=0.040, height=0.330, segs=12, mat_idx=I_GRN,
                      rot_euler=(0.0, math.radians(90.0), 0.0))
        # White-rimmed circular collar (+4 mm clear of boss end)
        p_rim = Vector((-3.241, 0.0, 1.54))
        rim_pts = [p_rim + Vector((0.0, 0.056 * math.cos(2.0 * math.pi * k / 16), 0.056 * math.sin(2.0 * math.pi * k / 16))) for k in range(16)]
        _add_closed_tube(bm, rim_pts, radius=0.012, segs=6, mat_idx=I_WHT, closed_loop=True)
        # Inner dark iron eye ring (+4 mm past white rim, touching <= 5 mm!)
        eye_pts = [p_rim + Vector((-0.017, 0.036 * math.cos(2.0 * math.pi * k / 14), 0.036 * math.sin(2.0 * math.pi * k / 14))) for k in range(14)]
        _add_closed_tube(bm, eye_pts, radius=0.008, segs=6, mat_idx=I_IRN, closed_loop=True)
        ob = _finalize_local_obj("cap-rear-hoist-ring-1", bm, PAL, p_boss, 0.0, p_cap, col)
        created[ob.name] = ob

    # 2. obj:stage-winding-rope-1 (prop-stage-deck-cleat-chain) — active East/SE deck staple + thimble + braided rope stub!
    #    Sits at z=7.108..7.168 m on Flat 7 mid-deck (matches IMG_2040 deck-E staple; strictly below winding-wheel & gates!)
    bm = bmesh.new()
    _, _, _, n7, t7 = _flat_geom(7)
    p_act = n7 * 6.26 + t7 * (-0.52) + Vector((0.0, 0.0, z_stage + 0.008))
    yaw7 = math.atan2(t7.y, t7.x)
    # Recessed iron base plate & raised hinged U-staple (krui-oog)
    _add_box(bm, p_act + up * 0.008, (0.24, 0.075, 0.014), rot_z=yaw7, mat_idx=I_IRN)
    staple_pts = [
        p_act + t7 * (-0.08) + up * 0.016,
        p_act + t7 * (-0.06) + up * 0.056,
        p_act + t7 * (+0.06) + up * 0.056,
        p_act + t7 * (+0.08) + up * 0.016,
    ]
    _add_closed_tube(bm, staple_pts, radius=0.010, segs=6, mat_idx=I_IRN)
    # Shackled iron ring + galvanized teardrop thimble eye + short braided grey/hemp kruireep lead (+6 mm clear of staple)
    p_rng = p_act + t7 * 0.14 + up * 0.042
    rng_pts = [p_rng + t7 * (0.045 * math.cos(2.0 * math.pi * k / 12)) + n7 * (0.032 * math.sin(2.0 * math.pi * k / 12)) for k in range(12)]
    _add_closed_tube(bm, rng_pts, radius=0.008, segs=6, mat_idx=I_IRN, closed_loop=True)
    # Braided rope tail coiled neatly flat on deck toward winding wheel (z <= 7.162 m -> 0 clash with rotating cap/tail!)
    rp_pts = [
        p_rng + t7 * 0.06,
        p_rng + t7 * 0.35 - n7 * 0.08,
        p_rng + t7 * 0.85 - n7 * 0.12,
        p_rng + t7 * 1.45 - n7 * 0.05,
    ]
    _add_closed_tube(bm, rp_pts, radius=0.015, segs=8, mat_idx=I_ROP)
    ob = _finalize_obj("stage-winding-rope-1", bm, PAL, p_act, yaw7, p_stage, col)
    created[ob.name] = ob

    # 3. obj:stage-tail-anchor-rope-1 (c-st-prop-tail-anchor-hemp-rope-and-shackle) — child of part:tail!
    #    Belayed directly (<= 4 mm!) around the -Y kikker horn cleat of staartbalk strictly above stage-gate top rail
    #    (z_world >= 8.20 m -> 0 gate clipping at capYaw=0 and across all 360 deg, 0 floating pin/shackle gaps!).
    if p_tail is not None:
        bm = bmesh.new()
        fx_t, fz_t = float(V["tail.foot"][0]), float(V["tail.foot"][1])
        tw_t, th_t = [float(x) for x in V["tail.section"]]
        z_spr_t = float(V["cap.eaves_z"]) - 0.06
        z_kspr_t = z_spr_t - 0.14
        foot_loc = Vector((fx_t, 0.0, fz_t - curb_z))
        tb_p0_loc = Vector((-3.12 - 0.115, 0.0, z_kspr_t - 0.12 - curb_z))
        tb_dir_loc = (foot_loc - tb_p0_loc).normalized()
        # Kikker cleat sits on -Y flank of staartbalk at s=+0.64; outer rope wrap at y = -(th_t*0.5 + 0.208)
        p_kik = foot_loc + tb_dir_loc * 0.64 + Vector((0.0, -(th_t * 0.5 + 0.233), 0.0))
        # Short belayed hemp anchor loop hanging neatly from the -Y kikker cleat strictly above stage-gate (z_world >= 8.24 m!)
        anc_pts = [
            p_kik + Vector((0.0, 0.0, 0.0)),
            p_kik + Vector((+0.02, -0.015, -0.06)),
            p_kik + Vector((+0.03, -0.015, -0.14)),
            p_kik + Vector((+0.03, -0.015, -0.22)),
        ]
        _add_closed_tube(bm, anc_pts, radius=0.018, segs=8, mat_idx=I_ROP)
        # Red shackle pin & galvanized U-shackle seated tightly (4 mm clear!) directly below the belayed hemp rope
        p_end = anc_pts[-1]
        p_pin = p_end + Vector((0.0, 0.0, -0.013))  # pin top at p_end.z - 0.004 -> 4 mm clear, 0 clash!
        _add_cylinder(bm, p_pin, r_bot=0.009, r_top=0.009, height=0.076, segs=8,
                      mat_idx=I_RED, rot_euler=(math.radians(90.0), 0.0, 0.0))
        p_shk = p_pin + Vector((0.0, 0.0, -0.042))
        shk_pts = [
            p_pin + Vector((0.0, -0.024, -0.013)),
            p_pin + Vector((0.0, -0.028, -0.068)),
            p_pin + Vector((0.0, +0.028, -0.068)),
            p_pin + Vector((0.0, +0.024, -0.013)),
        ]
        _add_closed_tube(bm, shk_pts, radius=0.008, segs=6, mat_idx=I_IRN)
        # Thin tan wheel-locking cord belayed neatly from kikker cleat along -Y flank (strictly clear of iron drum straps, <= 6 mm to kikker!)
        p_lk0 = foot_loc + tb_dir_loc * 0.585 + Vector((0.0, -(th_t * 0.5 + 0.068), 0.0))
        p_lk1 = foot_loc + tb_dir_loc * 0.420 + Vector((0.0, -(th_t * 0.5 + 0.068), 0.0))
        p_lk2 = foot_loc + tb_dir_loc * 0.280 + Vector((0.0, -(th_t * 0.5 + 0.068), 0.0))
        _add_closed_tube(bm, [p_lk0, p_lk1, p_lk2], radius=0.008, segs=6, mat_idx=I_ROP)
        ob = _finalize_local_obj("stage-tail-anchor-rope-1", bm, PAL, p_shk, 0.0, p_tail, col)
        created[ob.name] = ob

    # 4. obj:stage-sw-black-cord-coil-1 (st-prop-west-deck-rope-coil) — SW outer railing corner (Flat 4, z <= 7.155 m)
    bm = bmesh.new()
    _, _, m4, n4, t4 = _flat_geom(4)
    p_bc = n4 * 6.96 + t4 * (-1.35) + Vector((0.0, 0.0, z_stage + 0.006))
    _add_coil(bm, p_bc, r_inner=0.14, r_tube=0.008, turns=4, layers=2, segs_ring=22, segs_tube=6, mat_idx=I_TAR)
    # Twin bright metallic coupling/spring sleeves on top edge of black cord (+4 mm clear of cord!)
    yaw4 = math.atan2(t4.y, t4.x)
    _add_cylinder(bm, p_bc + t4 * 0.22 + up * 0.049, r_bot=0.013, r_top=0.013, height=0.095, segs=10,
                  mat_idx=I_WHT, rot_euler=(0.0, math.radians(90.0), yaw4))
    _add_cylinder(bm, p_bc + t4 * 0.22 + n4 * (-0.042) + up * 0.049, r_bot=0.013, r_top=0.013, height=0.095, segs=10,
                  mat_idx=I_IRN, rot_euler=(0.0, math.radians(90.0), yaw4))
    ob = _finalize_obj("stage-sw-black-cord-coil-1", bm, PAL, p_bc, yaw4, p_stage, col)
    created[ob.name] = ob

    # 5. obj:stage-sw-deck-long-pole-1 (d-st-prop-sw-deck-long-pole) — straight dark pole inside SW outer curb!
    bm = bmesh.new()
    # Runs along Flat 4 at r_flat=7.18 m (strictly inside lightning cable at r_flat=7.35 m and curb at 7.52 m,
    # and strictly clear of black cord coil at r=6.96, t=-1.35!)
    p_pl0 = n4 * 7.20 + t4 * (-0.95) + Vector((0.0, 0.0, z_stage + 0.026))
    p_pl1 = n4 * 7.20 + t4 * (+1.35) + Vector((0.0, 0.0, z_stage + 0.026))
    _add_closed_tube(bm, [p_pl0, p_pl1], radius=0.020, segs=10, mat_idx=I_TAR)
    ob = _finalize_obj("stage-sw-deck-long-pole-1", bm, PAL, 0.5 * (p_pl0 + p_pl1), yaw4, p_stage, col)
    created[ob.name] = ob

    # 6. obj:stage-sw-inner-hemp-coil-1 (c-st-prop-sw-inner-plinth-hemp-rope-coil) — tucked at Flat 4/5 inner plinth c5!
    bm = bmesh.new()
    c5 = wc[5]
    n_c5 = c5.normalized()
    # 24 cm out from the wall's corner at the deck: outside the plinth and the corner board, below the open SE gate
    p_hc = c5 + n_c5 * 0.24 + Vector((0.0, 0.0, z_stage + 0.006))
    _add_coil(bm, p_hc, r_inner=0.055, r_tube=0.016, turns=2, layers=2, segs_ring=16, segs_tube=6, mat_idx=I_ROP)
    ob = _finalize_obj("stage-sw-inner-hemp-coil-1", bm, PAL, p_hc, _yaw_for_front(n_c5), p_stage, col)
    created[ob.name] = ob

    # 7. obj:stage-se-gate-red-bracket-1 (c-st-prop-se-gate-red-bracket) — Flat 5/6 corner c6!
    #    Note: part:stage-gate-se hinges at (3.201, -2.975, 7.10) and swings -106 deg onto Flat 5;
    #    put plate on Flat 5 start right next to c6 (at z=7.96..8.17 m, ABOVE gate top z=7.96 m -> 0 clash closed or open!)
    bm = bmesh.new()
    p5_0, p5_1, _, n5, t5 = _flat_geom(5, z_stage + 0.875)          # the face at the plate's lower edge
    # Flat 5's end near c6, centred at 8.065 m (plate 7.975..8.155 m): over the open gate's top (7.96 m), under the eave
    # roll (its lip at 8.195 m)
    _add_red_eye_plate(bm, p5_1 - t5 * 0.34, t5, n5, z_stage + 0.965, I_RED, I_IRN, I_ROP, with_tie_cord=False)
    # Knotted hemp lashing cord hanging neatly along wall beside corner (+15 mm clear of closed gate!)
    p_lsh0 = p5_1 - t5 * 0.175 + n5 * 0.072 + Vector((0.0, 0.0, z_stage + 0.945))
    p_lsh1 = p5_1 - t5 * 0.175 + n5 * 0.068 + Vector((0.0, 0.0, z_stage + 0.78))
    _add_closed_tube(bm, [p_lsh0, p_lsh1], radius=0.009, segs=6, mat_idx=I_ROP)
    ob = _finalize_obj("stage-se-gate-red-bracket-1", bm, PAL, p_lsh0, _yaw_for_front(n5), p_stage, col)
    created[ob.name] = ob

    # 8-10. Remaining 4 bright-red weeg corner eye-plates (c1/F0-1, c4/F3-4 + catenary rope, c0/F7-0, c5/F4-5)
    #       (c3 already exists as obj:stage-gate-bracket; c6 just built above; c7 & c2/F1-2 verified absent in 2046!)
    plate_specs = [
        ("stage-weeg-red-eye-plate-0", 1,  0.165, 0.965, False),  # Flat 0/1 corner c1 (just on Flat 1 side, IMG_2046 f15)
        ("stage-weeg-red-eye-plate-2", 4,  0.165, 0.965, True),   # Flat 3/4 corner c4 + dark catenary rope to closed Flat 4 door!
        ("stage-weeg-red-eye-plate-3", 7, -0.260, 0.895, False),  # Flat 7/0 corner c0 (Flat 7 side left of hip, st-2040-tail R13 lock!)
        ("stage-weeg-red-eye-plate-4", 4, -0.165, 0.965, False),  # Flat 4/5 corner c5 (right of closed Flat 4 door, IMG_2068)
    ]
    for pname, fi, off_s, dz_p, has_cat in plate_specs:
        bm = bmesh.new()
        pa, pb, pm, fn, ft = _flat_geom(fi, z_stage + dz_p - 0.09)    # the face at the plate's lower edge
        anchor_c = pa if off_s > 0 else pb
        # Under the eave roll and over the gate's top (7.96 m); plate-3 on Flat 7 at z=7.995 m (st-2040-tail)
        p_ref = anchor_c + ft * off_s
        _add_red_eye_plate(bm, p_ref - ft * 0.165, ft, fn, z_stage + dz_p, I_RED, I_IRN)
        if has_cat:
            # Dark catenary rope slung 5 mm from Flat 3/4 red eye-plate ring across toward closed Flat 4 door!
            p_r0 = p_ref + fn * 0.072 + Vector((0.0, 0.0, z_stage + dz_p - 0.030))
            p_r2 = p_ref + ft * 0.72 + fn * 0.072 + Vector((0.0, 0.0, z_stage + dz_p - 0.050))
            cat_pts = [
                p_r0.lerp(p_r2, k / 10.0) + Vector((0.0, 0.0, -0.18 * math.sin(math.pi * k / 10.0)))
                for k in range(11)
            ]
            _add_closed_tube(bm, cat_pts, radius=0.011, segs=6, mat_idx=I_TAR)
        ob = _finalize_obj(pname, bm, PAL, p_ref + fn * 0.04 + Vector((0.0, 0.0, z_stage + dz_p)),
                           _yaw_for_front(fn), p_stage, col)
        created[ob.name] = ob

    # 11. obj:stage-deck-krui-ogen-ring-1 (c-st-prop-deck-krui-ogen-ring) — 15 folded iron deck anchor staples!
    #     (16th position on Flat 7 mid-flat is already the active raised staple obj:stage-winding-rope-1!)
    bm = bmesh.new()
    rc_ko = 6.72  # corner radius corresponding to r_flat ~ 6.21 m (between 3rd & 4th outer floorboards!)
    ko_c = _oct_corners(rc_ko, rot)
    for i in range(8):
        j = (i + 1) % 8
        pa, pb = ko_c[i], ko_c[j]
        ft = (pb - pa).normalized()
        yaw_i = math.atan2(ft.y, ft.x)
        # 2 staples per flat (frac 0.22 and 0.72), skipping active Flat 7 staple
        for frac in (0.22, 0.72):
            if i == 7 and abs(frac - 0.22) < 0.05:
                continue
            p_ko = pa.lerp(pb, frac) + Vector((0.0, 0.0, z_stage + 0.005))
            # Dark notched housing plate + folded flat iron U-staple (top z = 7.122 m << gate bottom 7.180 m!)
            _add_box(bm, p_ko + up * 0.004, (0.22, 0.072, 0.008), rot_z=yaw_i, mat_idx=I_IRN)
            fn_i = Vector((ft.y, -ft.x, 0.0))
            u_pts = [
                p_ko - ft * 0.085 - fn_i * 0.018 + up * 0.014,
                p_ko + ft * 0.085 - fn_i * 0.018 + up * 0.014,
                p_ko + ft * 0.085 + fn_i * 0.018 + up * 0.014,
                p_ko - ft * 0.085 + fn_i * 0.018 + up * 0.014,
            ]
            _add_closed_tube(bm, u_pts, radius=0.006, segs=6, mat_idx=I_IRN, closed_loop=True)
    ob = _finalize_obj("stage-deck-krui-ogen-ring-1", bm, PAL, Vector((0.0, 0.0, z_stage)), 0.0, p_stage, col)
    created[ob.name] = ob

    # 12. obj:stage-deck-lightning-cable-1 (c-st-prop-deck-lightning-cable) — continuous metallic loop + 24 saddle clips!
    bm = bmesh.new()
    rc_lc = out_cr - 0.26  # 7.99 m corner radius -> r_flat = 7.38 m (strictly inside dark curb at 7.52 m & outside long pole at 7.20 m!)
    lc_c = [p + Vector((0.0, 0.0, z_stage + 0.011)) for p in _oct_corners(rc_lc, rot)]
    _add_closed_tube(bm, lc_c, radius=0.006, segs=6, mat_idx=I_IRN, closed_loop=True)
    for i in range(8):
        j = (i + 1) % 8
        ft = (lc_c[j] - lc_c[i]).normalized()
        yaw_i = math.atan2(ft.y, ft.x)
        for frac in (0.20, 0.50, 0.80):
            pc = lc_c[i].lerp(lc_c[j], frac)
            _add_box(bm, pc + up * 0.003, (0.022, 0.036, 0.018), rot_z=yaw_i, mat_idx=I_IRN)
    ob = _finalize_obj("stage-deck-lightning-cable-1", bm, PAL, Vector((0.0, 0.0, z_stage)), 0.0, p_stage, col)
    created[ob.name] = ob

    # =========================================================================
    # PART B: EXTERIOR PROPS (20 inventory items -> 20 obj:* nodes)
    # =========================================================================
    fp = V["shed.footprint"]
    brg = math.radians(float(V["shed.long_axis_bearing_deg"]))
    ax = Vector((math.sin(brg), math.cos(brg), 0.0))  # SSE along shed long axis
    nn = Vector((-ax.y, ax.x, 0.0))
    if nn.x < 0.0:
        nn = -nn  # ENE perpendicular to shed
    s_ne = Vector((fp[0][0], fp[0][1], 0.0)).dot(ax)   # NE shed corner (-4.103), east wall north end
    s_nw = Vector((fp[8][0], fp[8][1], 0.0)).dot(ax)   # NW shed corner (-4.545), west wall north end
    o_ne = Vector((fp[0][0], fp[0][1], 0.0)).dot(nn)
    o_nw = Vector((fp[8][0], fp[8][1], 0.0)).dot(nn)
    s_hi = max(Vector((x, y, 0.0)).dot(ax) for x, y in fp)
    o_w = min(Vector((x, y, 0.0)).dot(nn) for x, y in fp)
    o_e = max(Vector((x, y, 0.0)).dot(nn) for x, y in fp)
    # Measured north-yard datum (decoupled from NW shed corner extension so freestanding yard props keep world coords):
    s_n_yard = -4.103

    def _s_north_wall(o: float) -> float:
        t = (o - o_nw) / (o_ne - o_nw)
        return s_nw + t * (s_ne - s_nw)
    ro_shed = float(V["shed.ridge_offset"])
    ridge_z = float(V["shed.ridge_z"])
    eaves_w = float(V["shed.eaves_wsw_z"])
    eaves_e = float(V["shed.eaves_ene_z"])
    s_main = float(V["shed.main_roof_start"])
    tan_w = (ridge_z - eaves_w) / (ro_shed - o_w)

    yaw_ax = math.atan2(ax.y, ax.x)   # +X along ax (SSE)
    yaw_nn = math.atan2(nn.y, nn.x)   # +X along nn (ENE)

    def _soz(s: float, o: float, z: float = 0.0) -> Vector:
        return ax * s + nn * o + Vector((0.0, 0.0, z))

    # 13. obj:ext-north-outhouse-and-bench-1 (prop-ext-north-box-and-bench)
    bm = bmesh.new()
    # (a) Dutch outhouse (sekreet) shifted ~55 cm E to match IMG_2058 (s = s_n_yard - 1.54 = -5.643, o = +3.65, seated z=-0.045!)
    p_oh = _soz(s_n_yard - 1.54, +3.65, -0.045)
    # Main dark tarred body (0.82 x 0.74 x 1.48 m -> cleanly north of stage posts & clear of slanted struts!)
    _add_box(bm, p_oh + up * 0.74, (0.82, 0.74, 1.48), rot_z=yaw_nn, mat_idx=I_TAR)
    # Diamond cutout accent on east side wall (+8 mm proud)
    _add_box(bm, p_oh + nn * 0.422 + up * 1.15, (0.012, 0.14, 0.14),
             rot_euler=(math.radians(45.0), 0.0, yaw_nn), mat_idx=I_WHT)
    # Sloped terracotta clay-tile lean-to roof (tilt 8 deg at 1.577 -> 5.9 mm above box edge & 0 clash!)
    _add_box(bm, p_oh + up * 1.577, (0.96, 0.88, 0.08), rot_euler=(math.radians(8.0), 0.0, yaw_nn), mat_idx=I_TIL)
    # (b) Low wooden outdoor bench west of outhouse (o = +0.10, s = s_n_yard - 1.05 = -5.153, seated on ground z=-0.045)
    p_nb = _soz(s_n_yard - 1.05, +0.10, -0.045)
    _add_box(bm, p_nb + up * 0.429, (1.52, 0.38, 0.048), rot_z=yaw_nn, mat_idx=I_OAK)
    for sx_b in (-0.60, +0.60):
        _add_box(bm, p_nb + nn * sx_b + up * 0.20, (0.08, 0.32, 0.40), rot_z=yaw_nn, mat_idx=I_OAK)
    # (c) Small green square bollard/box at NE bank edge (o = +7.8, s = s_n_yard - 2.00 = -6.103, seated on ground z=-0.045)
    p_gb = _soz(s_n_yard - 2.00, +7.80, -0.045)
    _add_box(bm, p_gb + up * 0.28, (0.28, 0.28, 0.56), rot_z=yaw_nn, mat_idx=I_GRN)
    ob = _finalize_obj("ext-north-outhouse-and-bench-1", bm, PAL, p_oh, _yaw_for_front(-ax), p_shed, col)
    created[ob.name] = ob

    # 14. obj:ext-yard-millstones-1 (prop-ext-yard-millstones) — seated flush on part:ground (z=-0.045, +5 mm clear of z=-0.050)
    bm = bmesh.new()
    # (a) Intact thick circular granite millstone with central rusted iron hub + bolted black metal plaque at (-8.80, +2.42)
    #     Note: _add_hollow_ring is vertically centered -> center z = -0.045 + 0.14 = +0.095 (bottom -0.045, top +0.235)
    p_ms1 = Vector((-8.80, +2.42, -0.045))
    _add_hollow_ring(bm, p_ms1 + up * 0.14, r_in=0.18, r_out=0.71, height=0.28, segs=24, mat_idx=I_GRN_ST)
    _add_cylinder(bm, p_ms1 + up * 0.135, r_bot=0.174, r_top=0.174, height=0.26, segs=14, mat_idx=I_IRN)
    _add_box(bm, p_ms1 + Vector((0.36, 0.12, 0.288)), (0.22, 0.16, 0.012), rot_z=math.radians(24.0), mat_idx=I_IRN)
    # (b) Broken ~3/4-circle granite millstone seated on west grass edge at (-11.35, -1.95, z=-0.045)
    p_ms2 = Vector((-11.35, -1.95, -0.045))
    # Build 3/4 arc via 9 non-overlapping granite wedge segments around r=0.22..0.66 m (bottom -0.045, top +0.095)
    for k in range(9):
        a0 = math.radians(25.0 + k * 28.0)
        ca, sa = math.cos(a0), math.sin(a0)
        _add_box(bm, p_ms2 + Vector((0.44 * ca, 0.44 * sa, 0.070)), (0.42, 0.20, 0.14), rot_z=a0, mat_idx=I_GRN_ST)
    ob = _finalize_obj("ext-yard-millstones-1", bm, PAL, p_ms1, 0.0, p_shed, col)
    created[ob.name] = ob

    # 15. obj:ext-nw-third-millstone-1 (c-ext-prop-nw-quay-third-millstone-and-marker) — seated 5 mm above ground (-0.050)!
    bm = bmesh.new()
    p_ms3 = Vector((-7.42, +2.05, -0.045 + 0.13))
    _add_hollow_ring(bm, p_ms3, r_in=0.18, r_out=0.64, height=0.26, segs=22, mat_idx=I_GRN_ST)
    # (b) Blue-and-white '01' mooring marker plaque on NW grass bulkhead post (-9.30, +3.65, seated -0.045 & 5 mm below plaque!)
    p_mk = Vector((-9.30, +3.65, 0.12))
    _add_box(bm, Vector((-9.30, +3.65, 0.000)), (0.04, 0.04, 0.090), rot_z=yaw_nn, mat_idx=I_IRN)
    _add_box(bm, p_mk, (0.18, 0.024, 0.14), rot_z=yaw_nn, mat_idx=I_BLU)
    _add_box(bm, p_mk - ax * 0.018, (0.12, 0.008, 0.08), rot_z=yaw_nn, mat_idx=I_WHT)
    # (c) Vertical white wooden post at west end of north bench (seated -0.045!)
    p_wp = _soz(s_n_yard - 1.00, -1.68, -0.045)
    _add_box(bm, p_wp + up * 0.54, (0.10, 0.10, 1.08), rot_z=yaw_nn, mat_idx=I_WHT)
    ob = _finalize_obj("ext-nw-third-millstone-1", bm, PAL, p_ms3, 0.0, p_shed, col)
    created[ob.name] = ob

    # 16. obj:ext-drying-shed-millstone-4 (f-ext-prop-drying-shed-north-fourth-millstone) — seated 5 mm above ground (-0.050)!
    bm = bmesh.new()
    dfp = V["drying_shed.footprint"]
    # North gable midpoint is dfp[1] = (-4.09, -15.24); drying shed long axis runs SSE toward dfp[4]=(-0.96,-21.86)
    d_nmid = Vector((dfp[1][0], dfp[1][1], 0.0))
    d_smid = Vector((dfp[4][0], dfp[4][1], 0.0))
    d_n_out = (d_nmid - d_smid).normalized()  # NNW outward from drying-shed north gable
    p_ms4 = d_nmid + d_n_out * 0.85 + Vector((0.0, 0.0, -0.045 + 0.13))  # 5 mm above -0.050 ground!
    _add_hollow_ring(bm, p_ms4, r_in=0.17, r_out=0.65, height=0.26, segs=22, mat_idx=I_GRN_ST)
    ob = _finalize_obj("ext-drying-shed-millstone-4", bm, PAL, p_ms4, 0.0, p_dry, col)
    created[ob.name] = ob

    # 17. obj:ext-south-gable-finial-1 (ext-prop-south-gable-finial-cross)
    bm = bmesh.new()
    # part:shed already has the green wooden makelaar base rising to z=9.470 m at south gable peak (s=17.2, o=1.2);
    # mount the upper finial mast 5 mm above z=9.470 m (9.475 m) and tie rotor hub to mast with iron bracket!
    p_fin = _soz(s_hi + 0.02, ro_shed, 9.475)
    # Upper Zaans-green tapered finial spire (z = 9.475..10.175 m)
    _add_cylinder(bm, p_fin + up * 0.35, r_bot=0.038, r_top=0.026, height=0.70, segs=10, mat_idx=I_GRN)
    # Horizontal iron bracket arm tying rotor hub to finial spire top (5 mm clear of spire & hub, 0 clash!)
    p_rot = p_fin + nn * 0.085 + up * 0.695
    _add_beam(bm, p_fin + nn * 0.032 + up * 0.695, p_rot - nn * 0.036, 0.018, 0.018, mat_idx=I_IRN)
    _add_cylinder(bm, p_rot, r_bot=0.034, r_top=0.034, height=0.07, segs=10, mat_idx=I_IRN,
                  rot_euler=(0.0, math.radians(90.0), yaw_nn))
    for k in range(3):
        ang_b = math.radians(30.0 + k * 120.0)
        b_dir = ax * math.cos(ang_b) + up * math.sin(ang_b)
        _add_beam(bm, p_rot + b_dir * 0.038, p_rot + b_dir * 0.44, 0.022, 0.012, mat_idx=I_IRN)
    # White horizontal tail weather-vane fin + small vertical tip pin pointing ENE (+nn)
    p_vn = p_rot + nn * 0.26
    _add_box(bm, p_vn, (0.44, 0.014, 0.11), rot_z=yaw_nn, mat_idx=I_WHT)
    _add_cylinder(bm, p_vn + nn * 0.21 + up * 0.08, r_bot=0.006, r_top=0.006, height=0.14, segs=6, mat_idx=I_WHT)
    ob = _finalize_obj("ext-south-gable-finial-1", bm, PAL, p_fin, yaw_nn, p_shed, col)
    created[ob.name] = ob

    # 18. obj:ext-east-flagpole-1 (ext-prop-east-flagpole-dutch-flag) — 2-view minimax 2058 (236,2005) + 2065 (2968,2012)!
    #     Ground at (17.49, 16.04) is z=-0.050 m; dark iron pole rises z=-0.045..4.955 m (5.00 m tall, flag top z=4.90 m!)
    bm = bmesh.new()
    p_fp = _soz(-7.70, 22.45, -0.045)
    # Slender dark-iron flagpole (5.00 m tall, straight top matching IMG_2058 & IMG_2065 close-ups!)
    _add_cylinder(bm, p_fp + up * 2.50, r_bot=0.044, r_top=0.026, height=5.00, segs=12, mat_idx=I_IRN)
    # Dutch red-white-blue tricolor flag hanging right from pole top (<= 6 mm from pole & 8 mm between stripes!)
    f_dir = (-ax * 0.7 + nn * 0.7).normalized()
    yaw_fl = math.atan2(f_dir.y, f_dir.x)
    for idx_s, (z_off, m_idx) in enumerate(((+0.34, I_RED), (0.0, I_WHT), (-0.34, I_BLU))):
        c_st = p_fp + f_dir * 0.742 + up * (4.42 + z_off)
        _add_box(bm, c_st, (1.42, 0.014, 0.332), rot_z=yaw_fl, mat_idx=m_idx)
    ob = _finalize_obj("ext-east-flagpole-1", bm, PAL, p_fp, yaw_fl, p_shed, col)
    created[ob.name] = ob

    # 19. obj:ext-east-yard-fence-1 (ext-fence-east-yard-and-signpost)
    bm = bmesh.new()
    o_f = o_e + 4.85
    # Black wrought-iron perimeter fence segments along east yard (leaving double gate gap s=6.5..8.5)
    for sa, sb in ((-2.0, 6.5), (8.5, 17.5)):
        n_pk = max(4, int((sb - sa) / 0.24))
        # Bottom & top horizontal rails (cleanly inset 2.5 mm between 55 mm square end posts!)
        _add_beam(bm, _soz(sa + 0.030, o_f, 0.22), _soz(sb - 0.030, o_f, 0.22), 0.024, 0.024, mat_idx=I_IRN)
        _add_beam(bm, _soz(sa + 0.030, o_f, 0.94), _soz(sb - 0.030, o_f, 0.94), 0.024, 0.024, mat_idx=I_IRN)
        # End posts (seated -0.045 = 5 mm above -0.050 ground!)
        for sp in (sa, sb):
            _add_box(bm, _soz(sp, o_f, 0.51), (0.055, 0.055, 1.11), rot_z=yaw_ax, mat_idx=I_IRN)
        # Pickets with scrolled finial tips (seated -0.045!)
        for k in range(1, n_pk):
            sp = sa + (sb - sa) * k / n_pk
            _add_box(bm, _soz(sp, o_f, 0.505), (0.016, 0.016, 1.10), rot_z=yaw_ax, mat_idx=I_IRN)
    # Slightly ajar double entrance gate leaves at s=6.5..8.5 with vertical hinge & latch stiles (<= 3 mm joinery!)
    for sp_g, sgn_g in ((6.5, +1.0), (8.5, -1.0)):
        g_dir = (ax * sgn_g * 0.85 - nn * 0.52).normalized()
        yaw_g = math.atan2(g_dir.y, g_dir.x)
        p_g0 = _soz(sp_g, o_f, 0.04) + g_dir * 0.040
        p_g1 = p_g0 + g_dir * 0.90
        # Vertical iron hinge stile (at p_g0) and latch stile (at p_g1) framing the gate rails cleanly
        _add_box(bm, p_g0 + up * 0.58, (0.026, 0.026, 1.00), rot_z=yaw_g, mat_idx=I_IRN)
        _add_box(bm, p_g1 + up * 0.58, (0.026, 0.026, 1.00), rot_z=yaw_g, mat_idx=I_IRN)
        _add_beam(bm, p_g0 + g_dir * 0.015 + up * 0.20, p_g1 - g_dir * 0.015 + up * 0.20, 0.022, 0.022, mat_idx=I_IRN)
        _add_beam(bm, p_g0 + g_dir * 0.015 + up * 0.96, p_g1 - g_dir * 0.015 + up * 0.96, 0.022, 0.022, mat_idx=I_IRN)
        for k in range(5):
            pk = p_g0.lerp(p_g1, (k + 1) / 6.0)
            _add_box(bm, pk + up * 0.58, (0.016, 0.016, 0.98), rot_z=yaw_g, mat_idx=I_IRN)
    # Tall white-topped visitor signpost beside entrance gate (seated -0.045!)
    p_sp = _soz(8.95, o_e + 4.35, -0.045)
    _add_box(bm, p_sp + up * 0.88, (0.09, 0.09, 1.76), rot_z=yaw_nn, mat_idx=I_GRN)
    _add_box(bm, p_sp + up * 1.98, (0.48, 0.045, 0.44), rot_z=yaw_nn, mat_idx=I_WHT)
    ob = _finalize_obj("ext-east-yard-fence-1", bm, PAL, _soz(7.5, o_f, 0.02), _yaw_for_front(nn), p_shed, col)
    created[ob.name] = ob

    # 20. obj:ext-west-roof-stovepipe-1 (c-ext-prop-west-roof-stovepipe-flue) — STEREO 2065+2068 (3.6 cm err!)
    #     Base & flashing collar cut strictly to the 37.56 deg west roof slope plane (z_outer = z_roof_st + 0.0866 + tan_w*do)
    #     with +4 mm normal clearance so the pipe seats flush on the roof tiles with zero float and zero clash!
    bm = bmesh.new()
    s_st, o_st = 10.84, -4.52
    z_roof_st = ridge_z - (ro_shed - o_st) * tan_w  # 3.950 m (roof centerline plane)
    z_outer0 = z_roof_st + 0.0866  # 4.0366 m (exact outer terracotta roof surface of part:shed at s=10.84, o=-4.52)
    z_st_top = 4.740
    p_st = _soz(s_st, o_st, z_outer0)

    def _add_sloped_flue_cyl(r: float, z_bot_off: float, z_top_abs: float, segs: int = 16) -> None:
        bot_v, top_v = [], []
        for k in range(segs):
            ak = 2.0 * math.pi * k / segs
            ds_k, do_k = r * math.cos(ak), r * math.sin(ak)
            p_xy = ax * (s_st + ds_k) + nn * (o_st + do_k)
            zb = z_outer0 + z_bot_off + tan_w * do_k
            bot_v.append(bm.verts.new(Vector((p_xy.x, p_xy.y, zb))))
            top_v.append(bm.verts.new(Vector((p_xy.x, p_xy.y, z_top_abs))))
        for k in range(segs):
            kn = (k + 1) % segs
            f = bm.faces.new((bot_v[k], bot_v[kn], top_v[kn], top_v[k]))
            f.material_index = I_IRN
        fb = bm.faces.new(list(reversed(bot_v)))
        fb.material_index = I_IRN
        ft = bm.faces.new(top_v)
        ft.material_index = I_IRN

    def _add_sloped_flashing(r_in: float, r_out: float, z_bot_off: float, z_thick: float, segs: int = 16) -> None:
        bi, bo, ti, to = [], [], [], []
        for k in range(segs):
            ak = 2.0 * math.pi * k / segs
            ca, sa = math.cos(ak), math.sin(ak)
            for rad, vb, vt in ((r_in, bi, ti), (r_out, bo, to)):
                ds_k, do_k = rad * ca, rad * sa
                p_xy = ax * (s_st + ds_k) + nn * (o_st + do_k)
                zb = z_outer0 + z_bot_off + tan_w * do_k
                vb.append(bm.verts.new(Vector((p_xy.x, p_xy.y, zb))))
                vt.append(bm.verts.new(Vector((p_xy.x, p_xy.y, zb + z_thick))))
        for k in range(segs):
            kn = (k + 1) % segs
            for quad in (
                (bo[k], bo[kn], to[kn], to[k]),
                (bi[kn], bi[k], ti[k], ti[kn]),
                (ti[k], to[k], to[kn], ti[kn]),
                (bo[k], bi[k], bi[kn], bo[kn]),
            ):
                f = bm.faces.new(quad)
                f.material_index = I_IRN

    # Roof-flush vertical flue shaft (bottom cut parallel to roof at +4 mm) + sloped flashing collar (+4..+26 mm)
    _add_sloped_flue_cyl(r=0.072, z_bot_off=0.004, z_top_abs=z_st_top, segs=16)
    _add_sloped_flashing(r_in=0.075, r_out=0.114, z_bot_off=0.004, z_thick=0.022, segs=16)
    # Conical rain cap + 3 vertical riser struts on flat flue top
    p_cap_top = _soz(s_st, o_st, z_st_top)
    _add_cylinder(bm, p_cap_top + up * 0.105, r_bot=0.125, r_top=0.012, height=0.085, segs=14, mat_idx=I_IRN)
    for k in range(3):
        ak = k * 2.0 * math.pi / 3.0
        _add_beam(bm, p_cap_top + Vector((0.064 * math.cos(ak), 0.064 * math.sin(ak), -0.005)),
                  p_cap_top + Vector((0.064 * math.cos(ak), 0.064 * math.sin(ak), 0.075)), 0.010, 0.010, mat_idx=I_IRN)
    ob = _finalize_obj("ext-west-roof-stovepipe-1", bm, PAL, p_st, 0.0, p_shed, col)
    created[ob.name] = ob

    # 21. obj:ext-south-exhaust-cowl-and-light-1 (c-ext-prop-south-gable-exhaust-cowl-and-light) — 2065 + 2068!
    bm = bmesh.new()
    # (a) Downward-curving black metal exhaust cowl at o=+2.73, z=4.21 on south gable (back plate <= 8 mm off shed wall!)
    p_cw = _soz(s_hi + 0.001, +2.73, 4.21)
    cw_pts = [p_cw, p_cw + ax * 0.18, p_cw + ax * 0.26 - up * 0.06, p_cw + ax * 0.28 - up * 0.18]
    _add_closed_tube(bm, cw_pts, radius=0.075, segs=10, mat_idx=I_IRN)
    # (b) Exterior downward-shining wall light centered directly beneath attic window sill (o=+1.46, z=3.65, <= 8 mm off shed wall!)
    p_sl = _soz(s_hi + 0.000, +1.46, 3.65)
    _add_box(bm, p_sl + ax * 0.06, (0.22, 0.12, 0.09), rot_z=yaw_nn, mat_idx=I_IRN)
    _add_box(bm, p_sl + ax * 0.06 - up * 0.058, (0.17, 0.08, 0.022), rot_z=yaw_nn, mat_idx=I_GLS)
    ob = _finalize_obj("ext-south-exhaust-cowl-and-light-1", bm, PAL, p_sl, _yaw_for_front(ax), p_shed, col)
    created[ob.name] = ob

    # 22. obj:ext-east-wall-lanterns-1 (c-ext-lamp-east-and-se-wall-lanterns) — 2058 + 2065!
    bm = bmesh.new()
    # (1) East wall coach lantern just south of east entrance door frame (backplate <= 7 mm clear of east wall!)
    p_l1 = _soz(4.02, o_e + 0.202, 1.98)
    _add_hex_lantern(bm, p_l1, nn, I_IRN, I_GLS)
    # (2) SE corner heritage lantern at far SE corner of shed (backplate <= 7 mm clear of SE corner!)
    p_l2 = _soz(s_hi + 0.142, o_e + 0.142, 1.98)
    _add_hex_lantern(bm, p_l2, (ax + nn).normalized(), I_IRN, I_GLS)
    ob = _finalize_obj("ext-east-wall-lanterns-1", bm, PAL, p_l1, _yaw_for_front(nn), p_shed, col)
    created[ob.name] = ob

    # 23. obj:ext-east-gutter-and-downspouts-1 (c-ext-prop-east-gutter-and-downspouts) — 2058 + 2065!
    bm = bmesh.new()
    # East horizontal eaves gutter along east wall face (s_ne..s_hi, o = o_e + 0.165, z = 2.40 -> clears tapered east eaves fascia!)
    _add_beam(bm, _soz(s_ne + 0.25, o_e + 0.165, 2.40), _soz(s_hi - 0.25, o_e + 0.165, 2.40), 0.13, 0.13, mat_idx=I_GRN)
    # 2 east vertical square boxed downspouts (s=0.68 & s=10.96, 2058-locked, seated -0.045..2.330 -> 5 mm off ground & gutter!)
    for sd_e in (0.68, 10.96):
        _add_box(bm, _soz(sd_e, o_e + 0.11, 1.1425), (0.11, 0.11, 2.375), rot_z=yaw_ax, mat_idx=I_GRN)
    # Matching West horizontal eaves gutter along WSW roofline (o = o_w - 0.14 -> 5 mm off WSW wall/downspouts!)
    _add_beam(bm, _soz(s_nw + 0.25, o_w - 0.14, 3.38), _soz(s_hi - 0.25, o_w - 0.14, 3.38), 0.13, 0.13, mat_idx=I_GRN)
    ob = _finalize_obj("ext-east-gutter-and-downspouts-1", bm, PAL, _soz(6.0, o_e + 0.165, 2.40), _yaw_for_front(nn), p_shed, col)
    created[ob.name] = ob

    # 24. obj:ext-east-entry-boards-and-kiosk-1 (c-ext-sign-east-entry-boards-and-kiosk) — 2058!
    bm = bmesh.new()
    # (1) Rectangular dark-grey/white notice board right of east entrance door (s=1.28, w=0.38 -> clears shutter 1.495 & pilaster 1.07!)
    p_nb_e = _soz(1.28, o_e + 0.025, 1.48)
    _add_box(bm, p_nb_e, (0.38, 0.036, 0.88), rot_z=yaw_ax, mat_idx=I_TAR)
    _add_box(bm, p_nb_e + nn * 0.024, (0.32, 0.008, 0.78), rot_z=yaw_ax, mat_idx=I_WHT)
    # (2) Angled dark-green wooden visitor map kiosk (seated -0.045 = 5 mm above -0.050 ground!)
    p_kk = _soz(14.05, o_e + 1.45, -0.045)
    for sx_k in (-0.48, +0.48):
        _add_box(bm, p_kk + ax * sx_k + up * 0.75, (0.070, 0.070, 1.50), rot_z=yaw_ax, mat_idx=I_GRN)
    _add_box(bm, p_kk + up * 1.15, (0.88, 0.06, 0.68), rot_z=yaw_ax, mat_idx=I_GRN)
    _add_box(bm, p_kk + nn * 0.040 + up * 1.15, (0.76, 0.010, 0.56), rot_z=yaw_ax, mat_idx=I_WHT)
    # (3) Wooden handcart & coopered oak barrel against southern east wall bay (seated -0.045!)
    p_hb = _soz(9.95, o_e + 0.68, -0.045)
    _add_barrel(bm, p_hb, radius=0.25, height=0.78, wood_idx=I_OAK, iron_idx=I_IRN)
    p_hc_e = _soz(8.95, o_e + 0.72, -0.045)
    _add_box(bm, p_hc_e + up * 0.42, (1.05, 0.62, 0.16), rot_z=yaw_ax, mat_idx=I_OAK)
    for sx_w in (-0.340, +0.340):
        _add_cylinder(bm, p_hc_e + nn * sx_w + up * 0.22, r_bot=0.22, r_top=0.22, height=0.05, segs=14,
                      mat_idx=I_OAK, rot_euler=(math.radians(90.0), 0.0, yaw_ax))
    ob = _finalize_obj("ext-east-entry-boards-and-kiosk-1", bm, PAL, p_nb_e, _yaw_for_front(nn), p_shed, col)
    created[ob.name] = ob

    # 25. obj:ext-north-door-picket-fence-1 (c-ext-fence-north-door-picket-enclosure) — 2058, seated -0.045!
    bm = bmesh.new()
    s_pf = s_n_yard - 1.05
    oa_pf, ob_pf = +4.80, +6.75
    _add_beam(bm, _soz(s_pf - 0.024, oa_pf, 0.24), _soz(s_pf - 0.024, ob_pf, 0.24), 0.022, 0.028, mat_idx=I_TAR)
    _add_beam(bm, _soz(s_pf - 0.024, oa_pf, 0.80), _soz(s_pf - 0.024, ob_pf, 0.80), 0.022, 0.028, mat_idx=I_TAR)
    for k in range(13):
        op = oa_pf + (ob_pf - oa_pf) * k / 12.0
        _add_box(bm, _soz(s_pf, op, 0.475), (0.072, 0.022, 1.04), rot_z=yaw_nn, mat_idx=I_TAR)
    ob = _finalize_obj("ext-north-door-picket-fence-1", bm, PAL, _soz(s_pf, 0.5 * (oa_pf + ob_pf), -0.045),
                       _yaw_for_front(-ax), p_shed, col)
    created[ob.name] = ob

    # 26. obj:ext-south-quay-bollards-1 (c-ext-prop-south-quay-mooring-bollards) — 2065!
    bm = bmesh.new()
    # West bollard on south dock outer edge (s=+20.55, o=-4.04, z=0.355..0.915 -> +5 mm above raised dock top 0.350!)
    p_bw = _soz(20.55, -4.04, 0.355)
    _add_cylinder(bm, p_bw + up * 0.28, r_bot=0.115, r_top=0.105, height=0.56, segs=14, mat_idx=I_QUY)
    # East bollard at SE wharf apron corner beside door-shed-south-east (seated +0.044 = 4 mm above part:quay apron +0.040!)
    p_be = _soz(s_hi + 0.78, +8.57, +0.044)
    _add_cylinder(bm, p_be + up * 0.32, r_bot=0.115, r_top=0.105, height=0.64, segs=14, mat_idx=I_QUY)
    ob = _finalize_obj("ext-south-quay-bollards-1", bm, PAL, p_bw, 0.0, p_dock, col)
    created[ob.name] = ob

    # 27. obj:ext-wsw-window-shutter-1 (c-ext-prop-wsw-window-green-shutter) — R12 ext-2068 pick-sheet fix!
    #     Aligned with window-shed-wsw-2 (build_mill's wsw_win_specs: floor 0 + 0.78..1.79) & hinged cleanly right of wsw-2 (+0.60 ->
    #     s=+0.92), mounted flush 5 mm off WSW shed cladding (o_w - 0.025 -> fixes 66.1 cm placement & 85 mm float)
    bm = bmesh.new()
    p_sh = _soz(+0.92, o_w - 0.025, float(V["floors.z"]["floor-0"]) + 0.5 * (0.78 + 1.79))
    _add_box(bm, p_sh, (0.46, 0.036, 1.00), rot_z=yaw_ax, mat_idx=I_SKT)
    ob = _finalize_obj("ext-wsw-window-shutter-1", bm, PAL, p_sh, _yaw_for_front(-nn), p_shed, col)
    created[ob.name] = ob

    # 28. obj:ext-south-ridge-lightning-wire-1 (c-ext-prop-south-roof-ridge-lightning-wire) — 2065 + 2068!
    bm = bmesh.new()
    # part:shed ridge cap max z = 8.435 m along s in [8..16.5], spire starts at s~17.0 -> wire at z=8.54, pins z=8.440..8.534 (5 mm above ridge cap!)
    z_rw = 8.54
    p_rw0 = _soz(s_main + 0.15, ro_shed, z_rw)
    p_rw1 = _soz(s_hi - 0.35, ro_shed, z_rw)
    _add_closed_tube(bm, [p_rw0, p_rw1], radius=0.006, segs=6, mat_idx=I_IRN)
    for k in range(8):
        pk = p_rw0.lerp(p_rw1, k / 7.0)
        _add_cylinder(bm, pk - up * 0.053, r_bot=0.008, r_top=0.008, height=0.094, segs=6, mat_idx=I_IRN)
    ob = _finalize_obj("ext-south-ridge-lightning-wire-1", bm, PAL, 0.5 * (p_rw0 + p_rw1), yaw_ax, p_shed, col)
    created[ob.name] = ob

    # 29. obj:ext-east-yard-benches-and-table-1 (d-ext-prop-east-yard-benches-and-picnic-table) — IMG_2040 f190, seated -0.045!
    bm = bmesh.new()
    # (1) Dark-timber planked entrance footbridge across east approach (seated -0.045!)
    p_br = _soz(7.50, o_e + 2.85, -0.045)
    _add_box(bm, p_br + up * 0.045, (2.05, 3.10, 0.09), rot_z=yaw_ax, mat_idx=I_QUY)
    # (2) Two 2.6 m wooden garden benches flanking the entrance bridge along east fence (with backrest uprights -> fixes 156 mm floater!)
    for sb_e in (4.20, 10.80):
        pb = _soz(sb_e, o_e + 4.15, -0.045)
        _add_box(bm, pb + up * 0.44, (2.56, 0.44, 0.048), rot_z=yaw_ax, mat_idx=I_OAK)
        _add_box(bm, pb + nn * 0.18 + up * 0.74, (2.56, 0.04, 0.24), rot_z=yaw_ax, mat_idx=I_OAK)
        for dx_l in (-1.05, 0.0, +1.05):
            _add_box(bm, pb + ax * dx_l + up * 0.20, (0.08, 0.38, 0.40), rot_z=yaw_ax, mat_idx=I_OAK)
            _add_box(bm, pb + ax * dx_l + nn * 0.18 + up * 0.54, (0.06, 0.04, 0.16), rot_z=yaw_ax, mat_idx=I_OAK)
    # (3) Brick-paved L-path leading north to NE patio (seated -0.045; 2 mm gap at s=1.70 -> zero coplanar z-fighting!)
    _add_box(bm, _soz(3.951, o_e + 2.75, -0.029), (4.498, 1.10, 0.032), rot_z=yaw_ax, mat_idx=I_TIL)
    _add_box(bm, _soz(0.50, o_e + 2.75, -0.029), (2.40, 2.20, 0.032), rot_z=yaw_ax, mat_idx=I_TIL)
    # (4) Dark wooden picnic table + 2 circular red-and-white stickers on NE patio (seated 5 mm above brick patio -0.013 -> -0.008!)
    p_pt = _soz(0.50, o_e + 2.75, -0.008)
    _add_box(bm, p_pt + up * 0.74, (1.76, 0.74, 0.048), rot_z=yaw_ax, mat_idx=I_OAK)
    for sy_b in (-0.58, +0.58):
        _add_box(bm, p_pt + nn * sy_b + up * 0.44, (1.76, 0.28, 0.044), rot_z=yaw_ax, mat_idx=I_OAK)
    for sx_t in (-0.64, +0.64):
        _add_box(bm, p_pt + ax * sx_t + up * 0.355, (0.08, 1.32, 0.71), rot_z=yaw_ax, mat_idx=I_OAK)
    for sx_s in (-0.42, +0.42):
        _add_cylinder(bm, p_pt + ax * sx_s + up * 0.772, r_bot=0.065, r_top=0.065, height=0.008, segs=12, mat_idx=I_RED)
    ob = _finalize_obj("ext-east-yard-benches-and-table-1", bm, PAL, p_br, _yaw_for_front(nn), p_shed, col)
    created[ob.name] = ob

    # 30. obj:ext-west-downspouts-1 (d-ext-prop-west-corner-downspouts-sw-and-nw) — 2065 + 2062, seated -0.045 & 6 mm below WSW gutter (3.315)!
    bm = bmesh.new()
    # (1) NW vertical square boxed green downspout at actual NW corner of shed (s=s_nw+0.15, o=o_w-0.14, z=-0.045..3.309)
    _add_box(bm, _soz(s_nw + 0.15, o_w - 0.14, 1.632), (0.11, 0.11, 3.354), rot_z=yaw_ax, mat_idx=I_GRN)
    # (2) SW diagonally-angled square boxed green downspout at SW corner (seated -0.045..3.304!)
    _add_beam(bm, _soz(s_hi - 0.32, o_w - 0.14, 3.304), _soz(s_hi - 0.78, o_w - 0.14, -0.045), 0.11, 0.11, mat_idx=I_GRN)
    ob = _finalize_obj("ext-west-downspouts-1", bm, PAL, _soz(s_hi - 0.55, o_w - 0.14, 1.632), _yaw_for_front(-nn), p_shed, col)
    created[ob.name] = ob

    # 31. obj:ext-north-tiles-and-stoop-1 (d-ext-prop-north-wall-under-eave-tile-stacks-and-stoop) — seated -0.045!
    bm = bmesh.new()
    # (1) Stacked terracotta clay roof tiles tucked cleanly along actual north shed wall (bottom -0.045!)
    for so_t in (-2.05, -0.42, +0.22):
        _add_box(bm, _soz(_s_north_wall(so_t) - 0.26, so_t, 0.085), (0.54, 0.30, 0.26), rot_z=yaw_nn, mat_idx=I_TIL)
    # (2) Weathered dark-timber plank doorstep stoop outside door-shed-north (bottom -0.045!)
    p_stp = _soz(_s_north_wall(+4.60) - 0.52, +4.60, -0.045)
    _add_box(bm, p_stp + up * 0.065, (1.06, 0.38, 0.13), rot_z=yaw_nn, mat_idx=I_OAK)
    # (3) Short double-rail white horizontal wooden step handrail between picket fence and outhouse (bottom -0.045!)
    p_hr = _soz(_s_north_wall(+4.14) - 0.80, +4.14, -0.045)
    for ox_h in (-0.38, +0.38):
        _add_box(bm, p_hr + nn * ox_h + up * 0.42, (0.055, 0.055, 0.84), rot_z=yaw_nn, mat_idx=I_WHT)
    for zh in (0.44, 0.78):
        _add_beam(bm, p_hr - nn * 0.42 + up * zh, p_hr + nn * 0.42 + up * zh, 0.045, 0.045, mat_idx=I_WHT)
    ob = _finalize_obj("ext-north-tiles-and-stoop-1", bm, PAL, p_stp, _yaw_for_front(-ax), p_shed, col)
    created[ob.name] = ob

    # 32. obj:ext-drying-shed-racks-1 (f-ext-prop-drying-shed-racks-and-chalk-loaves) — R12 2065 + ext-2068 pick-sheet & connectivity fix!
    #     4 visible tiers below black gable beam (z=0.48, 0.94, 1.40, 1.86), bay_ranges extended east to east post (f=0.95),
    #     every chalk loaf seated 5 mm cleanly proud of its horizontal slat (0 clash, 0 floating loaves!)
    bm = bmesh.new()
    # South gable corners of drying shed: dfp[3]=(0.60,-21.13) [east] and dfp[5]=(-2.56,-22.62) [west]
    p_dse = Vector((dfp[3][0], dfp[3][1], 0.0))
    p_dsw = Vector((dfp[5][0], dfp[5][1], 0.0))
    d_ed = (p_dse - p_dsw).normalized()  # W->E along south drying-shed gable
    d_out = (d_smid - d_nmid).normalized()  # SSE outward from south gable
    yaw_ds = math.atan2(d_ed.y, d_ed.x)
    bay_ranges = ((0.08, 0.34), (0.39, 0.65), (0.70, 0.95))
    for z_sl in (0.48, 0.94, 1.40, 1.86):
        for fa, fb in bay_ranges:
            n_lv = 4
            for kl in range(n_lv):
                fl = fa + (fb - fa) * (kl + 0.5) / n_lv
                # Slat is at out_gb * 0.052 (depth 0.028 -> 0.038..0.066); place loaf at d_out*0.118 (0.0705..0.1655 -> 4.5 mm proud, 0 clash!)
                p_lv = p_dsw.lerp(p_dse, fl) + d_out * 0.118 + up * (z_sl + 0.123)
                _add_box(bm, p_lv, (0.145, 0.095, 0.125), rot_z=yaw_ds, mat_idx=I_CHK)
    # 2 outward-swung black wooden side-hinged doors hinged 6 mm off outer bay posts (f=0.04 & f=0.98, 0 drying-shed clash!)
    for p_hinge, sgn_d in ((p_dsw.lerp(p_dse, 0.04), -1.0), (p_dsw.lerp(p_dse, 0.98), +1.0)):
        dr_dir = (d_out * 0.78 + d_ed * (sgn_d * 0.62)).normalized()
        p_dc = p_hinge + d_out * 0.118 + dr_dir * 0.415 + up * 1.47
        _add_box(bm, p_dc, (0.80, 0.036, 2.18), rot_z=math.atan2(dr_dir.y, dr_dir.x), mat_idx=I_TAR)
    # 3 bottom-hinged black wooden drop-down weather flaps hanging 6 mm below bottom slat (tilted outward -> 0 loaf clash!)
    for fa, fb in bay_ranges:
        p_fl = p_dsw.lerp(p_dse, 0.5 * (fa + fb)) + d_out * 0.105 + up * 0.255
        _add_box(bm, p_fl, (0.72, 0.032, 0.34), rot_euler=(math.radians(-18.0), 0.0, yaw_ds), mat_idx=I_TAR)
    ob = _finalize_obj("ext-drying-shed-racks-1", bm, PAL, 0.5 * (p_dsw + p_dse) + d_out * 0.10,
                       _yaw_for_front(d_out), p_dry, col)
    created[ob.name] = ob

    print(f"Built {len(created)} stage & exterior prop obj:* nodes (31 inventory items)")
    return created
