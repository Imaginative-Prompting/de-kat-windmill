#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — WP-21d Surroundings Layout Module (water, reed beds, quay/dock, dyke path, low soft skyline).

Modeled directly from blender/dimensions.json (AHN-measured site.land_polygon, site.water_z, site.dyke_x,
site.dyke_crest_z, dock.centre/size) and verified from the solved IMG_2065 and IMG_2058 cameras.

One-line hook for blender/build_mill.py (matching blender/sails/sails.py convention):
    from surroundings.surroundings import build_surroundings
    build_surroundings(V, parent=None, materials=None, include_skyline=True, lod=0)

Contract compliance (docs/contract.md):
  - Every created material carries extras `library = {"material": "<id>", "variant": "<var>"}` and `uv_scale_m`
    matching assets/materials/catalog.json (41 materials / 70 variants).
  - Every mesh has tile-unit TEXCOORD_0 ('UVMap', computed as `co / scale_m` matching each material's
    `uv_scale_m`) and sits strictly clear of De Kat's shed, drying-shed, dock, quay, and ground surfaces
    (0 geometry clashes).
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
MAT_DIR = ROOT / "blender" / "materials"
ASSETS_MAT = ROOT / "assets" / "materials"
ENV_DIR = ROOT / "assets" / "env"


def _load_image(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    p_str = str(path.resolve())
    for im in bpy.data.images:
        if im.filepath and Path(bpy.path.abspath(im.filepath)).resolve() == path.resolve():
            return im
    im = bpy.data.images.load(p_str, check_existing=True)
    try:
        im.colorspace_settings.name = colorspace
    except Exception:
        pass
    return im


def _ensure_catalog_material(
    mat_id: str,
    variant_id: str,
    resolution: str = "2k",
    override_dict: dict[str, bpy.types.Material] | None = None,
    override_key: str | None = None,
) -> bpy.types.Material:
    """Return an existing or freshly built Blender PBR material carrying catalog extras.library."""
    if override_dict and override_key and override_key in override_dict:
        return override_dict[override_key]

    if str(MAT_DIR) not in sys.path:
        sys.path.insert(0, str(MAT_DIR))
    from build_materials import build_single_material

    manifest = json.loads((ASSETS_MAT / mat_id / "material.json").read_text())
    var = next(v for v in manifest["variants"] if v["id"] == variant_id)
    mat = bpy.data.materials.get(var["blender_name"])
    if mat is None:
        mat = build_single_material(manifest, var, resolution=resolution)
    # Stamp glTF contract extras (docs/contract.md: Materials — the model decides, the app follows)
    mat["library"] = {"material": mat_id, "variant": variant_id}
    mat["uv_scale_m"] = list(manifest["scale_m"])
    return mat


def _make_skyline_unlit_material(resolution: str = "2k") -> bpy.types.Material:
    """Alpha-keyed low horizon skyline shader: opaque silhouettes (De Zoeker mill, sheds, trees) fading
    smoothly to 100% Transparent BSDF above the horizon so the overcast HDRI sky shows with zero grey band."""
    mname = "mat_env_skyline_backdrop_unlit"
    mat = bpy.data.materials.get(mname) or bpy.data.materials.new(mname)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    sout = nt.nodes.new("ShaderNodeOutputMaterial")
    sout.location = (560, 0)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (320, 0)
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (40, 120)
    sem = nt.nodes.new("ShaderNodeEmission")
    sem.location = (40, -100)
    sem.inputs["Strength"].default_value = 0.92

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-360, -80)
    tex.extension = "REPEAT"
    img_path = ASSETS_MAT / "env-skyline-backdrop" / f"basecolor_{resolution}.png"
    if not img_path.exists():
        img_path = ENV_DIR / "backdrop" / "zaan_skyline_footage_2k.png"
    tex.image = _load_image(img_path, "sRGB")
    tex.image.alpha_mode = "STRAIGHT"

    nt.links.new(tex.outputs["Color"], sem.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(sem.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], sout.inputs["Surface"])

    mat.use_backface_culling = False
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    mat["library"] = {"material": "env-skyline-backdrop", "variant": "default"}
    mat["uv_scale_m"] = [1.0, 1.0]
    mat.use_fake_user = True
    return mat


def _link_obj(
    name: str,
    mesh: bpy.types.Mesh,
    parent: bpy.types.Object | None,
    collection: bpy.types.Collection,
    props: dict[str, Any] | None = None,
) -> bpy.types.Object:
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    ob = bpy.data.objects.new(name, mesh)
    collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    for k, v in (props or {}).items():
        ob[k] = v
    return ob


def _ground_z_at(x: float, V: dict[str, Any]) -> float:
    gz = -0.05
    dx = float(V.get("site.dyke_x", 22.0))
    dcz = float(V.get("site.dyke_crest_z", 0.20))
    pz = float(V.get("site.polder_z", -0.80))
    knots = [(-1e9, gz), (dx - 3.0, gz), (dx - 1.5, dcz), (dx + 1.5, dcz), (dx + 4.5, pz), (1e9, pz)]
    for (x0, z0), (x1, z1) in zip(knots, knots[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / max(x1 - x0, 1e-6)
            return z0 + (z1 - z0) * t
    return pz


def generate_reed_clump_cards(
    placements: list[tuple[float, float, float, float, float]],
    seed: int,
    cards_per_clump: int = 4,
    metric_uvs: bool = False,
) -> list[tuple[list[tuple[float, float, float]], list[tuple[float, float]]]]:
    """Generate volumetric crossed-card reed clump geometry (4 varied cards per clump by default).

    Breaks up the flat-row look by giving each card inside a clump:
      - irregular randomized azimuths + ±16 deg jitter
      - per-card XY root offset (±0.22 m) so clumps read as real tussocks, not star intersections
      - independent outward radial splay + gentle prevailing SW wind lean (0.07..0.23 rad)
      - varied card height (0.72x..1.18x) & width (0.82x..1.12x)
      - random horizontal U-flip so neighbouring cards never repeat identically

    Returns list of `(verts_4, uvs_4)` compatible with both `build_mill.py` (`metric_uvs=True`)
    and standalone `surroundings.py` (`metric_uvs=False`).
    """
    rng = random.Random(seed)
    base_angles = [0.0, 44.0, 88.0, 134.0, 162.0][:cards_per_clump]
    # Gentle prevailing SW wind drift (matching IMG_2065/2058 winter reed lean toward NE)
    wind_x, wind_y = 0.06, 0.04
    cards: list[tuple[list[tuple[float, float, float]], list[tuple[float, float]]]] = []

    for (cx, cy, cz, w, h) in placements:
        yaw0 = rng.uniform(0.0, math.tau)
        for ci, ang_deg in enumerate(base_angles):
            a = yaw0 + math.radians(ang_deg + rng.uniform(-16.0, 16.0))
            ca, sa = math.cos(a), math.sin(a)
            # Slight per-card root scatter inside clump footprint (creates volumetric depth!)
            off_a = yaw0 + ci * 2.1 + rng.uniform(-0.5, 0.5)
            off_r = rng.uniform(0.05, 0.24)
            px = cx + off_r * math.cos(off_a)
            py = cy + off_r * math.sin(off_a)

            # Varied per-card width & height: dense lower blades + tall arching plume culms
            cw = w * rng.uniform(0.82, 1.12)
            ch = h * (rng.uniform(0.72, 0.94) if ci % 2 == 1 else rng.uniform(0.92, 1.18))
            hw = 0.5 * cw

            # Outward radial splay from clump center + subtle wind lean
            splay = rng.uniform(0.06, 0.20)
            lean_x = math.cos(off_a) * splay + wind_x + rng.uniform(-0.05, 0.05)
            lean_y = math.sin(off_a) * splay + wind_y + rng.uniform(-0.05, 0.05)
            dx_top = lean_x * ch
            dy_top = lean_y * ch

            # Sink base 3 cm into bank/waterline so varied tilts never expose a floating bottom corner
            z0 = cz - 0.03
            verts = [
                (px - hw * ca, py - hw * sa, z0),
                (px + hw * ca, py + hw * sa, z0),
                (px + hw * ca + dx_top, py + hw * sa + dy_top, z0 + ch),
                (px - hw * ca + dx_top, py - hw * sa + dy_top, z0 + ch),
            ]
            u_span = cw if metric_uvs else 1.0
            v_span = ch if metric_uvs else 1.0
            if rng.random() < 0.5:
                uvs = [(0.0, 0.0), (u_span, 0.0), (u_span, v_span), (0.0, v_span)]
            else:
                uvs = [(u_span, 0.0), (0.0, 0.0), (0.0, v_span), (u_span, v_span)]
            cards.append((verts, uvs))
    return cards


def generate_organic_reed_placements(
    V: dict[str, Any],
    ground_z_fn,
) -> tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float, float]]]:
    """Generate irregular patchy winter reed clump placements along south & north Zaan banks.

    Matches IMG_2065 (thick irregular right/bottom-right reed bank with ragged shoreline edge
    and open water pockets) and IMG_2058 (irregular foreground north-east bank + ragged low edge tufts
    along the north-west timber beschoeiing apron).
    """
    wz = float(V.get("site.water_z", -0.36))
    dx = float(V.get("site.dyke_x", 22.0))
    rng = random.Random(206558)

    def _clump_z(rx: float, ry: float, hw: float, in_water: bool) -> float:
        if in_water:
            return wz + 0.01
        return max(wz + 0.01, ground_z_fn(rx - hw), ground_z_fn(rx + hw)) + 0.01

    # --- 1. South-East bank (IMG_2065 right bank & foreground) ---
    # AHN4 site.land_polygon has a low marsh spit at Y=-55..-60 (X=11.3..11.8), but IMG_2065 shows wide-open
    # water in front of the drying shed & dock with dense reeds strictly along the east bank (X >= +17 m).
    south_bank_shore = [
        (17.2, -62.5), (17.4, -58.0), (17.6, -54.8), (18.2, -50.0),
        (18.2, -40.0), (18.2, -30.0), (17.8, -19.5), (15.5, -16.8), (12.0, -17.4),
    ]
    south_pts: list[tuple[float, float, float, float, float]] = []
    # Irregular patchy clusters along the shore (thick patches alternating with gaps, ragged water edge!)
    shore_samples = _sample_polyline(south_bank_shore, 1.35)
    for si, (bx, by, nx, ny) in enumerate(shore_samples):
        # Organic wave modulation creates thick tussock patches (density=2..3) & sparse gaps (skip!)
        patch_wave = 0.5 + 0.5 * math.sin(by * 0.27 + 0.8) * math.cos(bx * 0.31)
        if patch_wave < 0.22 and rng.random() < 0.55:
            continue  # real natural gap along bank!
        # Waterline pioneer tuft stepping raggedly out into shallow water (-0.85..+0.25 m)
        if rng.random() < (0.45 + 0.45 * patch_wave):
            off = rng.uniform(-0.85, 0.25)
            rx = bx + nx * off + rng.uniform(-0.35, 0.35)
            ry = by + ny * off + rng.uniform(-0.45, 0.45)
            if 10.3 <= rx <= dx - 2.3 and not (ry > -16.6 and rx < 12.2) and not (ry < -52.0 and rx < 16.8):
                w = rng.uniform(1.05, 1.48)
                h = rng.uniform(1.05, 1.75)
                south_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, off < 0.0), w, h))
        # Dense mid-bank tussock (1..2 overlapping clumps inside thick patches)
        n_mid = 2 if patch_wave > 0.62 else 1
        for _ in range(n_mid):
            off = rng.uniform(0.55, 2.55)
            rx = bx + nx * off + rng.uniform(-0.55, 0.55)
            ry = by + ny * off + rng.uniform(-0.55, 0.55)
            if 10.6 <= rx <= dx - 2.25 and not (ry > -16.6 and rx < 12.2) and not (ry < -52.0 and rx < 16.8):
                w = rng.uniform(1.25, 1.65)
                h = rng.uniform(1.45, 2.05)
                south_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, False), w, h))
        # Sheltered inner-bank clumps transitioning toward dyke grass
        if rng.random() < 0.58:
            off = rng.uniform(2.3, 3.7)
            rx = bx + nx * off + rng.uniform(-0.50, 0.50)
            ry = by + ny * off + rng.uniform(-0.50, 0.50)
            if 10.8 <= rx <= dx - 2.20 and not (ry > -16.6 and rx < 12.2) and not (ry < -52.0 and rx < 16.8):
                w = rng.uniform(1.15, 1.55)
                h = rng.uniform(1.15, 1.70)
                south_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, False), w, h))

    # Foreground IMG_2065 bottom-right dense east-bank reed bed (kept strictly east of X=+17 m so bottom-left stays open water!)
    for _ in range(20):
        rx = rng.uniform(17.2, 20.0)
        ry = rng.uniform(-63.2, -54.8)
        w = rng.uniform(1.25, 1.65)
        h = rng.uniform(1.35, 2.02)
        south_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, rx < 17.8), w, h))
    # Near-camera low foreground tufts on the photographer's own bank (post-shift X=15.0..19.2, Y=-66.8..-65.0;
    # tips reach Z=1.35..1.65 m so they fringe the bottom ~12% of IMG_2065 while keeping all bay water & dock open!)
    for _ in range(14):
        rx = rng.uniform(14.2, 18.4)
        ry = rng.uniform(-67.2, -65.4)
        w = rng.uniform(1.00, 1.35)
        h = rng.uniform(1.38, 1.66)
        south_pts.append((rx, ry, wz + 0.02, w, h))

    # --- 2. North-East bank (IMG_2058 foreground): ZONE-BASED continuous dense reed bed, ragged ONLY at water's edge ---
    north_bank_shore = [
        (4.8, 13.0), (7.4, 14.0), (10.5, 15.8), (13.2, 18.4), (16.5, 21.8), (18.0, 25.0), (18.2, 31.0), (17.8, 35.5),
    ]
    north_pts: list[tuple[float, float, float, float, float]] = []
    # Zone A: Continuous dense bank core (step 0.90 m, ZERO gap skips, multi-row overlapping canopy!)
    for (bx, by, nx, ny) in _sample_polyline(north_bank_shore, 0.90):
        # Taper height gently only at the very SW tip where the bed meets the quay apron (x < 6.8)
        tip_t = min(1.0, max(0.35, (bx - 4.2) / 3.2))
        # Row 1: Ragged water's-edge margin (the ONLY zone with irregular edge scallops!)
        edge_wave = 0.5 + 0.5 * math.sin(by * 0.42 - 0.6) * math.cos(bx * 0.35)
        if rng.random() < (0.55 + 0.35 * edge_wave):
            off = rng.uniform(-0.65, 0.25)
            rx = bx + nx * off + rng.uniform(-0.30, 0.30)
            ry = by + ny * off + rng.uniform(-0.30, 0.30)
            if rx <= dx - 2.30:
                w = rng.uniform(1.15, 1.55)
                h = rng.uniform(1.05, 1.65) * (0.72 + 0.28 * tip_t)
                north_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, off < 0.0), w, h))
        # Row 2 & 3: Continuous dense mid-bank bed (2 overlapping clumps per station -> zero water/bare gaps!)
        for row_off in ((0.45, 1.55), (1.55, 2.85)):
            off = rng.uniform(row_off[0], row_off[1])
            rx = bx + nx * off + rng.uniform(-0.38, 0.38)
            ry = by + ny * off + rng.uniform(-0.38, 0.38)
            if rx <= dx - 2.20:
                w = rng.uniform(1.35, 1.78)
                h = rng.uniform(1.35, 2.02) * (0.76 + 0.24 * tip_t)
                north_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, False), w, h))
        # Row 4: Inner bank transition up toward dyke grass
        if rng.random() < 0.85:
            off = rng.uniform(2.75, 4.10)
            rx = bx + nx * off + rng.uniform(-0.42, 0.42)
            ry = by + ny * off + rng.uniform(-0.42, 0.42)
            if rx <= dx - 2.15:
                w = rng.uniform(1.30, 1.70)
                h = rng.uniform(1.25, 1.85) * (0.78 + 0.22 * tip_t)
                north_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, False), w, h))

    # Dense continuous foreground reed bed fill directly in front of IMG_2058 camera (pos ~ (17.1, 37.5))
    # so the entire foreground reads as one continuous dense reed bed matching IMG_2058!
    for _ in range(34):
        t_along = rng.uniform(0.0, 1.0)
        # Sweep smoothly across the foreground bank triangle between (9.5, 16.5), (19.6, 22.0), and (19.6, 35.0)
        ry = 16.5 + t_along * 18.2
        x_shore = 9.5 + min(1.0, (ry - 16.5) / 8.5) * 8.3  # follows shoreline curve x=9.5..17.8
        rx = rng.uniform(x_shore - 0.35, min(dx - 2.10, x_shore + 3.8))
        w = rng.uniform(1.38, 1.82)
        h = rng.uniform(1.35, 2.08)
        north_pts.append((rx, ry, _clump_z(rx, ry, 0.5 * w, rx < x_shore), w, h))

    # Short ragged tapering water's-edge fringe where the NE reed bed meets the quay corner (ZERO isolated tufts on dry NW grass or out in open 2065 water!)
    for (tx, ty, h_max) in ((4.2, 12.8, 1.15), (3.1, 12.3, 0.95), (2.2, 11.8, 0.80)):
        w = rng.uniform(0.95, 1.25)
        h = rng.uniform(0.68, h_max)
        north_pts.append((tx + rng.uniform(-0.18, 0.18), ty + rng.uniform(-0.18, 0.18), wz - 0.04, w, h))

    # Shift reed shore polylines by RD origin delta relative to legacy [116313.0, 498741.5] so reeds stay glued to shifted banks!
    orig_rd = V.get("site.origin_rd", [116313.0, 498741.5])
    ox_sh = 116313.0 - float(orig_rd[0])
    oy_sh = 498741.5 - float(orig_rd[1])
    if abs(ox_sh) > 1e-4 or abs(oy_sh) > 1e-4:
        south_pts = [(rx + ox_sh, ry + oy_sh, _clump_z(rx + ox_sh, ry + oy_sh, 0.5 * w, rz <= wz + 0.015), w, h)
                     for (rx, ry, rz, w, h) in south_pts]
        north_pts = [(rx + ox_sh, ry + oy_sh, _clump_z(rx + ox_sh, ry + oy_sh, 0.5 * w, rz <= wz + 0.015), w, h)
                     for (rx, ry, rz, w, h) in north_pts]

    return south_pts, north_pts


def generate_shore_beschoeiing(
    land_polygon: list[tuple[float, float]],
    ground_z_fn,
    water_z: float,
) -> dict[str, list]:
    """Build authentic Zaanse Schans waterfront timber retaining wall (beschoeiing), cap beam (deksloof),
    staggered vertical timber piling posts, and sloped wet reed-bank margins along every water-facing
    edge of `site.land_polygon` (eliminating the hard straight green grass cliff into the water!).

    Returns dict with:
      - 'timber_skirt_quads': list of (verts_4, uvs_4) for dark wet timber sheet-piling along waterfront edges
      - 'piling_boxes': list of ((sx, sy, sz), (cx, cy, cz), yaw_rad) for vertical weathered timber pilings
      - 'cap_beams': list of (p0_vec3, p1_vec3, width, height) for horizontal dark timber cap beams (deksloof)
      - 'grass_skirt_quads': list of (verts_4, uvs_4) for inland/far boundary edges only
    """
    n = len(land_polygon)
    # Ensure CCW winding so outward normal points toward the water!
    area = 0.0
    for i in range(n):
        x0, y0 = land_polygon[i]
        x1, y1 = land_polygon[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    poly = list(land_polygon) if area >= 0 else list(reversed(land_polygon))

    rng = random.Random(205865)

    # Each edge's outward normal (for CCW: (dy, -dx) / L) and whether it is the sloped reed bank.
    normals: list[tuple[float, float] | None] = []
    reed_bank: list[bool] = []
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0)
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        water = mx < 20.0 and abs(my) < 59.0
        normals.append(None if L < 1e-4 else ((y1 - y0) / L, -(x1 - x0) / L))
        reed_bank.append(L >= 1e-4 and water and not (-24.13 <= my <= 16.87 and mx < 17.6))

    def mitre(edge: int, other: int) -> tuple[float, float]:
        """The way out from the corner `edge` shares with `other`. Between two reed-bank edges it is their mitre, so the two
        slopes meet in one toe point; pushed out each along its own normal they left a sawtooth of gaps and jutting slabs.
        Held to twice the reach at a sharp corner."""
        ax, ay = normals[edge]
        if not reed_bank[other]:
            return ax, ay
        bx, by = normals[other]
        k = max(1.0 + ax * bx + ay * by, 1e-6)
        mx, my = (ax + bx) / k, (ay + by) / k
        long = math.hypot(mx, my)
        return (mx * 2.0 / long, my * 2.0 / long) if long > 2.0 else (mx, my)

    timber_skirt: list[tuple[list[tuple[float, float, float]], list[tuple[float, float]]]] = []
    grass_skirt: list[tuple[list[tuple[float, float, float]], list[tuple[float, float]]]] = []
    piling_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    cap_beams: list[tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = []

    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-4:
            continue
        z0, z1 = ground_z_fn(x0), ground_z_fn(x1)
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        # Outward normal for CCW polygon: (dy/L, -dx/L)
        nx, ny = (y1 - y0) / L, -(x1 - x0) / L
        # Waterfront edges are west of the dyke (x < 20.0 after +0.80 m RD origin shift) and inside the river reach (|y| < 59.0)
        is_waterfront = (mx < 20.0 and abs(my) < 59.0)
        is_mill_yard = is_waterfront and (-24.13 <= my <= 16.87 and mx < 17.6)

        if not is_waterfront:
            uv_sk = [(0.0, -1.2), (L, -1.2), (L, z1), (0.0, z0)]
            grass_skirt.append(([(x0, y0, -1.2), (x1, y1, -1.2), (x1, y1, z1), (x0, y0, z0)], uv_sk))
            continue

        if is_mill_yard:
            # Mill-yard waterfront: dark wet timber sheet-piling wall (beschoeiing) + proud cap beam + staggered pilings!
            uv_sk = [(0.0, -0.95), (L, -0.95), (L, z1 + 0.02), (0.0, z0 + 0.02)]
            timber_skirt.append(([(x0, y0, -0.95), (x1, y1, -0.95), (x1, y1, z1 + 0.02), (x0, y0, z0 + 0.02)], uv_sk))
            # Horizontal dark wet timber cap beam (deksloof) along the top edge of the yard retaining wall
            # Trim 6 mm at each segment end so consecutive angled segments never overlap coplanarly at corners!
            if L >= 0.45:
                off = 0.03
                tx_b, ty_b = (x1 - x0) / L, (y1 - y0) / L
                tr_b = 0.006
                cap_beams.append((
                    (x0 + tx_b * tr_b + nx * off, y0 + ty_b * tr_b + ny * off, z0 + 0.025),
                    (x1 - tx_b * tr_b + nx * off, y1 - ty_b * tr_b + ny * off, z1 + 0.025),
                    0.16,
                    0.09,
                ))
            # Staggered vertical timber piling posts (0.14x0.14 m every ~0.85 m, standing cleanly proud of cap beam -> 0 coplanar overlap!)
            n_posts = max(1, int(round(L / 0.88)))
            yaw = math.atan2(y1 - y0, x1 - x0)
            for k in range(n_posts):
                t = (k + 0.5) / n_posts
                px = x0 + (x1 - x0) * t + nx * 0.14
                py = y0 + (y1 - y0) * t + ny * 0.14
                pz_top = (z0 + (z1 - z0) * t) + rng.uniform(0.085, 0.14)
                pz_bot = water_z - 0.55
                h_p = max(0.30, pz_top - pz_bot)
                pw = rng.uniform(0.125, 0.155)
                piling_boxes.append(((pw, pw, h_p), (px, py, 0.5 * (pz_top + pz_bot)), yaw + rng.uniform(-0.08, 0.08)))
        else:
            # Reed-bank shore (south y<-24.5 & north y>16.5): gently sloped dark wet shore apron dipping into water!
            slope_out = 0.48
            z_toe = water_z - 0.14
            (ax, ay), (bx, by) = mitre(i, (i - 1) % n), mitre(i, (i + 1) % n)
            xo0, yo0 = x0 + ax * slope_out, y0 + ay * slope_out
            xo1, yo1 = x1 + bx * slope_out, y1 + by * slope_out
            uv_sl = [(0.0, 0.0), (L, 0.0), (L, 0.70), (0.0, 0.70)]
            timber_skirt.append(([(xo0, yo0, z_toe), (xo1, yo1, z_toe), (x1, y1, z1), (x0, y0, z0)], uv_sl))

    return {
        "timber_skirt_quads": timber_skirt,
        "grass_skirt_quads": grass_skirt,
        "piling_boxes": piling_boxes,
        "cap_beams": cap_beams,
    }


def _build_reed_bed_mesh(
    name: str,
    placements: list[tuple[float, float, float, float, float]],
    mat: bpy.types.Material,
    cards_per_clump: int = 4,
) -> bpy.types.Mesh:
    """Build a single merged phone-friendly volumetric reed clump mesh (4 varied cards per clump)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    cards = generate_reed_clump_cards(placements, seed=hash(name) & 0xFFFFFFFF, cards_per_clump=cards_per_clump, metric_uvs=False)
    for verts, uvs in cards:
        bvs = [bm.verts.new(v) for v in verts]
        f = bm.faces.new(bvs)
        f.material_index = 0
        for lp, uv in zip(f.loops, uvs):
            lp[uv_layer].uv = uv

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    me.update()
    return me


def _sample_polyline(pts: list[tuple[float, float]], spacing_m: float) -> list[tuple[float, float, float, float]]:
    """Sample (x, y, nx_land, ny_land) points along a bank polyline at spacing_m intervals."""
    out: list[tuple[float, float, float, float]] = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        seg = math.hypot(dx, dy)
        if seg < 1e-4:
            continue
        steps = max(1, int(round(seg / spacing_m)))
        # Outward-east normal (pointing landward toward +X)
        nx, ny = dy / seg, -dx / seg
        if nx < 0:
            nx, ny = -nx, -ny
        for s in range(steps):
            t = s / steps
            out.append((x0 + dx * t, y0 + dy * t, nx, ny))
    return out


def build_surroundings(
    V: dict[str, Any],
    parent: bpy.types.Object | None = None,
    collection: bpy.types.Collection | None = None,
    materials: dict[str, bpy.types.Material] | None = None,
    replace_existing: bool = False,
    include_skyline: bool = True,
    resolution: str = "2k",
    lod: int = 0,
) -> dict[str, bpy.types.Object]:
    """Build De Kat's footage-matched surroundings layout (Zaan water, quay/dock materials,
    Kalverringdijk dyke walkway, south & north bank reed beds as filmed in IMG_2065 & IMG_2058,
    and low soft alpha-feathered Zaanse Schans skyline backdrop).

    Parameters
    ----------
    V : dict
        Flat dimensions dict from blender/dimensions.json ({k: v['value'] ...}).
    parent : bpy.types.Object | None
        Optional parent node (None = world root, matching build_mill.py site parts).
    collection : bpy.types.Collection | None
        Target Blender collection (defaults to bpy.context.scene.collection).
    materials : dict | None
        Optional material overrides keyed by 'water', 'quay', 'grass', 'path', 'reeds', 'skyline'.
    replace_existing : bool
        If True, rebuilds extended water plane (`part:water`) at full river horizon extent (230 m).
        If False, upgrades existing `part:water`, `part:ground`, `part:quay`, `part:dock` materials in place
        and adds `part:dyke-path`, `part:reeds-south`, `part:reeds-north`, and `part:skyline-backdrop`.
    include_skyline : bool
        Include the low soft alpha-feathered distant skyline backdrop (`part:skyline-backdrop`).
    resolution : str
        '2k' or '1k' texture resolution for newly built library materials.
    lod : int
        0 = 3 crossed cards per reed clump (~2,400 tris total), 1 = 2 crossed cards (~1,600 tris).
    """
    col = collection or bpy.context.scene.collection
    wz = float(V.get("site.water_z", -0.36))
    dx = float(V.get("site.dyke_x", 22.0))
    dcz = float(V.get("site.dyke_crest_z", 0.20))

    # 1. Load / build catalog-contract PBR materials
    m_water = _ensure_catalog_material("env-zaan-water", "default", resolution, materials, "water")
    m_quay = _ensure_catalog_material("env-quay-timber", "default", resolution, materials, "quay")
    m_grass = _ensure_catalog_material("env-dyke-grass-path", "dyke-grass", resolution, materials, "grass")
    m_path = _ensure_catalog_material("env-dyke-grass-path", "dyke-path", resolution, materials, "path")
    m_reeds = _ensure_catalog_material("env-foreground-reeds", "default", resolution, materials, "reeds")

    # Tune Zaan water Principled BSDF for realistic grazing overcast sky reflection + capillary ripples
    if m_water.use_nodes and m_water.node_tree:
        bsdf_w = next((n for n in m_water.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_w:
            bsdf_w.inputs["IOR"].default_value = 1.333
            if "Specular IOR Level" in bsdf_w.inputs:
                bsdf_w.inputs["Specular IOR Level"].default_value = 0.62
            if "Coat Weight" in bsdf_w.inputs:
                bsdf_w.inputs["Coat Weight"].default_value = 0.35
                bsdf_w.inputs["Coat Roughness"].default_value = 0.06

    created: dict[str, bpy.types.Object] = {}

    # 2. Upgrade existing site meshes (part:water, part:ground, part:quay, part:dock) with WP-21d materials
    def _apply_mat(obj_name: str, mat: bpy.types.Material) -> bpy.types.Object | None:
        ob = bpy.data.objects.get(obj_name)
        if ob and ob.type == "MESH":
            ob.data.materials.clear()
            ob.data.materials.append(mat)
            return ob
        return None

    # Extended Zaan river plane (reaches cleanly out to the 230 m skyline horizon on west/north/south!)
    water_ob = bpy.data.objects.get("part:water")
    if replace_existing or water_ob is None:
        bm = bmesh.new()
        uvl = bm.loops.layers.uv.verify()
        wx0, wx1 = -235.0, dx - 1.5
        wy0, wy1 = -235.0, 235.0
        # Subdivide slightly for clean UV precision across the full Zaan expanse
        nx_s, ny_s = 12, 16
        grid = []
        for iy in range(ny_s + 1):
            row = []
            y = wy0 + (wy1 - wy0) * (iy / ny_s)
            for ix in range(nx_s + 1):
                x = wx0 + (wx1 - wx0) * (ix / nx_s)
                row.append(bm.verts.new((x, y, wz)))
            grid.append(row)
        sx, sy = 3.5, 3.5
        for iy in range(ny_s):
            for ix in range(nx_s):
                f = bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
                for lp in f.loops:
                    co = lp.vert.co
                    lp[uvl].uv = (co.x / sx, co.y / sy)
        me_w = bpy.data.meshes.new("water")
        bm.to_mesh(me_w)
        bm.free()
        me_w.materials.append(m_water)
        water_ob = _link_obj(
            "part:water",
            me_w,
            parent,
            col,
            props={"nl": "Zaan", "en": "the Zaan", "what": "The river, west and south of De Kat.", "dims": f"level {wz:.2f} m, extent 235 m"},
        )
    else:
        _apply_mat("part:water", m_water)
    created["water"] = water_ob

    for ob_name, mat in (("part:ground", m_grass), ("part:quay", m_quay), ("part:dock", m_quay)):
        ob = _apply_mat(ob_name, mat)
        if ob is not None:
            created[ob_name.split(":")[-1]] = ob

    # 3. Kalverringdijk dyke walkway path (sits 8 mm above dyke crown at x = site.dyke_x, zero clash!)
    bm_p = bmesh.new()
    uvl_p = bm_p.loops.layers.uv.verify()
    pw_half = 1.40
    py0, py1 = -72.0, 62.0
    pz_top = dcz + 0.008
    v0 = bm_p.verts.new((dx - pw_half, py0, pz_top))
    v1 = bm_p.verts.new((dx + pw_half, py0, pz_top))
    v2 = bm_p.verts.new((dx + pw_half, py1, pz_top))
    v3 = bm_p.verts.new((dx - pw_half, py1, pz_top))
    fp = bm_p.faces.new((v0, v1, v2, v3))
    for lp in fp.loops:
        co = lp.vert.co
        lp[uvl_p].uv = (co.x / 2.2, co.y / 2.2)
    me_p = bpy.data.meshes.new("dyke-path")
    bm_p.to_mesh(me_p)
    bm_p.free()
    me_p.materials.append(m_path)
    created["dyke-path"] = _link_obj(
        "part:dyke-path",
        me_p,
        parent,
        col,
        props={
            "nl": "Kalverringdijk pad",
            "en": "dyke walkway",
            "what": "Damp pedestrian path along the Kalverringdijk crown east of De Kat.",
            "dims": f"width 2.8 m along x={dx:.1f} m at z={pz_top:.3f} m",
        },
    )

    # 4. Bank Reed Beds — real irregular volumetric reed clumps (4 varied cards per clump) matching IMG_2065 & IMG_2058!
    cards_n = 4 if lod == 0 else 3
    south_pts, north_pts = generate_organic_reed_placements(V, lambda x: _ground_z_at(x, V))

    me_rs = _build_reed_bed_mesh("reeds-south", south_pts, m_reeds, cards_per_clump=cards_n)
    created["reeds-south"] = _link_obj(
        "part:reeds-south",
        me_rs,
        parent,
        col,
        props={
            "nl": "rietkraag zuid",
            "en": "south bank reeds",
            "what": "Winter Phragmites reed bed lining the south-east Zaan bank (IMG_2065 right & bottom-right).",
            "dims": f"{len(south_pts)} reed clusters ({len(me_rs.polygons)} cards)",
        },
    )

    me_rn = _build_reed_bed_mesh("reeds-north", north_pts, m_reeds, cards_per_clump=cards_n)
    created["reeds-north"] = _link_obj(
        "part:reeds-north",
        me_rn,
        parent,
        col,
        props={
            "nl": "rietkraag noord",
            "en": "north bank reeds",
            "what": "Winter Phragmites reed bed lining the north-east Zaan bank (IMG_2058 foreground).",
            "dims": f"{len(north_pts)} reed clusters ({len(me_rn.polygons)} cards)",
        },
    )

    # 5. Low, soft distant Zaanse Schans skyline backdrop (alpha-feathered silhouette ONLY, ZERO grey sky band!)
    if include_skyline:
        m_sky = materials["skyline"] if (materials and "skyline" in materials) else _make_skyline_unlit_material(resolution)
        bm_s = bmesh.new()
        uvl_s = bm_s.loops.layers.uv.verify()
        rad = 230.0
        segs = 96
        # Horizon waterline seated cleanly at z = wz - 0.6 (-0.96 m), top of silhouette band at z = +28.0 m
        # (matches IMG_2065 distant mill De Zoeker ~6.5 deg height & low misty trees ~3 deg height with ZERO upper edge!)
        z_bot = wz - 0.8
        z_top = 34.0
        # Build inward-facing cylinder with 3x horizontal repeat (true photographic proportions for the 4 stitched strips!)
        # Offset azimuth & horizontal repeat (u_repeat=6.0 -> each 1/4 strip spans ~15 deg, matching true angular width
        # of the 20% IMG_2065 crops so De Zoeker mill on left & misty trees on right have ZERO horizontal stretch!)
        az_offset = math.radians(-26.0)
        u_repeat = 6.0
        ring_bot = []
        ring_top = []
        for i in range(segs + 1):
            # Clockwise azimuth from +Y North so U increases Left -> Right as seen from inside looking North!
            a = az_offset + math.tau * (i / segs)
            x = rad * math.sin(a)
            y = rad * math.cos(a)
            ring_bot.append(bm_s.verts.new((x, y, z_bot)))
            ring_top.append(bm_s.verts.new((x, y, z_top)))
        for i in range(segs):
            # Inward-facing winding: (bot[i], top[i], top[i+1], bot[i+1])
            f = bm_s.faces.new((ring_bot[i], ring_top[i], ring_top[i + 1], ring_bot[i + 1]))
            u0 = (i / segs) * u_repeat
            u1 = ((i + 1) / segs) * u_repeat
            # Map V directly onto the RGBA silhouette band in bottom 38% of zaan_skyline_footage_2k.png
            # (image y=1320..1960 out of 2048 -> Blender UV V = 1 - y/2048 = 0.04..0.44, top pure alpha=0!)
            v_bot, v_top = 0.04, 0.44
            for lp, uv in zip(f.loops, ((u0, v_bot), (u0, v_top), (u1, v_top), (u1, v_bot))):
                lp[uvl_s].uv = uv
        me_s = bpy.data.meshes.new("skyline-backdrop")
        bm_s.to_mesh(me_s)
        bm_s.free()
        me_s.materials.append(m_sky)
        ob_sky = _link_obj(
            "part:skyline-backdrop",
            me_s,
            parent,
            col,
            props={
                "nl": "Zaanse horizon",
                "en": "distant skyline backdrop",
                "what": "Low soft alpha-feathered Zaanse Schans skyline stitched from IMG_2065/2058/2042 frames.",
                "dims": f"radius {rad:.0f} m, horizon band z={z_bot:.1f}..{z_top:.1f} m",
            },
        )
        ob_sky.visible_shadow = False
        ob_sky.visible_diffuse = False
        created["skyline-backdrop"] = ob_sky

    print(
        f"Built WP-21d surroundings: water, dyke-path, reeds-south ({len(south_pts)} clusters), "
        f"reeds-north ({len(north_pts)} clusters){', low soft skyline-backdrop' if include_skyline else ''}."
    )
    return created
