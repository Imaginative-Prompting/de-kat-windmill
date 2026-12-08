"""Headless Cycles Baked-Lighting & Light-Probe Pipeline (generalized for any captured space).

Generalized from the bake's blender/bake/bake_area.py (WP-22, De Kat).

Usage:
    blender -b --factory-startup -P tool/bake/bake_area.py -- \
        --area <area_id> \
        --config <areas.json> \
        --glb <scene.glb> \
        --project-root <root_dir> \
        --out <output_dir> \
        [--skip-probes] [--skip-ktx2] [--only-probes] [--review-dir <dir>]

What this script preserves from the proven De Kat baker:
  1. Imports the model GLB without editing source scene scripts.
  2. Builds a second UV set (UVMap_Lightmap -> glTF TEXCOORD_1) on all static area objects,
     with hero texel-density weighting and non-overlapping multi-object atlas packing.
  3. Sets up Cycles (Metal GPU + OpenImageDenoise) with real footage-verified light sources only
     (matched HDRI sky, window portals auto-detecting mesh cutouts vs solid walls, real fixtures),
     plus transparent window-glass pass-through (zero darkening on clear glass).
  4. Bakes 32-bit float linear DIFFUSE (direct + multi-bounce indirect, color=False) and AO
     into a 2K atlas with masked bilateral denoising and gutter dilation; encodes UASTC+Zstd KTX2
     lightmaps (1K phone, 2K desktop) or saves PNGs (`--skip-ktx2`) for off-GPU CPU encoding.
  5. Bakes a 3D irradiance light-probe grid (Three.js L2 SphericalHarmonics3 in glTF Y-up space)
     for moving parts (can run in its own short GPU ticket via `--only-probes`).
  6. Restores untouched original materials and exports a GLB carrying TEXCOORD_1 + all original
     part:/anchor: names, hierarchy, pivots, and glTF extras.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ktx2_util import (
    choose_hdr_scale,
    encode_ktx2_lightmap,
    linear_to_srgb,
    save_lightmap_pngs,
    write_png_rgb,
)
from sh_probes import (
    blender_to_gltf_bounds,
    blender_to_gltf_vec,
    dering_sh,
    project_equirect_to_sh,
    sh_irradiance_threejs,
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="WP-22 headless Cycles lightmap & probe baker")
    p.add_argument("--area", required=True, help="Area id from blender/bake/areas.json (e.g. runners-n)")
    p.add_argument("--glb", default=str(REPO_ROOT / "blender/out/mill.glb"), help="Input GLB path")
    p.add_argument("--out", required=True, help="Output directory (e.g. app/public/bake/runners-n)")
    p.add_argument("--config", default=str(SCRIPT_DIR / "areas.json"), help="Area config JSON")
    p.add_argument("--project-root", default=None, help="Root directory for resolving relative paths in areas.json")
    p.add_argument("--glb-name", default=None, help="Output lightmapped GLB filename (default: <input_stem>-<area>.glb)")
    p.add_argument("--preset", default=None, help="Lighting preset id from lighting.json (default from config)")
    p.add_argument("--samples", type=int, default=None, help="Override diffuse bake samples")
    p.add_argument("--ao-samples", type=int, default=None, help="Override AO bake samples")
    p.add_argument("--res-desktop", type=int, default=2048, help="Desktop lightmap resolution (default 2048)")
    p.add_argument("--res-phone", type=int, default=1024, help="Phone lightmap resolution (default 1024)")
    p.add_argument("--exposure-scale", type=float, default=None, help="Override linear exposure calibration multiplier")
    p.add_argument("--review-dir", default=None, help="Optional directory for camera-matched review stills (review/bake)")
    p.add_argument("--skip-probes", action="store_true", help="Skip irradiance probe grid bake")
    p.add_argument("--skip-ktx2", action="store_true", help="Save lightmap PNGs and defer KTX2 encoding to off-GPU CPU step")
    p.add_argument("--only-probes", action="store_true", help="Skip 2K lightmap bake; run SH probes + optional review stills only")
    p.add_argument("--skip-glb", action="store_true", help="Skip exporting GLB with TEXCOORD_1")
    p.add_argument("--verify-sh-axes", action="store_true", help="Run Cycles panoramic axis orientation self-test and exit")
    return p.parse_args(argv)


def configure_cycles_metal(scene: bpy.types.Scene, samples: int, max_bounces: int = 8) -> str:
    """Configure Cycles on Apple Metal GPU with OpenImageDenoise."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = max_bounces
    scene.cycles.diffuse_bounces = min(6, max_bounces)
    scene.cycles.glossy_bounces = min(2, max_bounces)
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_direct = 20.0
    scene.cycles.sample_clamp_indirect = 8.0

    used_gpu = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type == "METAL"
            if dev.use:
                used_gpu = True
        if used_gpu:
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"
    except Exception as exc:
        print(f"[bake] Metal GPU setup fallback to CPU: {exc}")
        scene.cycles.device = "CPU"
    mode = "METAL GPU" if used_gpu else "CPU"
    print(f"[bake] Cycles device: {mode}, samples={samples}, bounces={max_bounces}")
    return mode


def verify_cycles_sh_axes() -> None:
    """Render a 64x32 panoramic Cycles frame of a directional RGB world and verify sh_probes axis mapping."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    configure_cycles_metal(sc, samples=8, max_bounces=1)
    sc.cycles.use_denoising = False

    # World shader: +X_b -> Red, +Y_b -> Green, +Z_b -> Blue
    world = bpy.data.worlds.new("axis_test_world")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"; mx.inputs[1].default_value = 0.0
    my = nt.nodes.new("ShaderNodeMath"); my.operation = "MAXIMUM"; my.inputs[1].default_value = 0.0
    mz = nt.nodes.new("ShaderNodeMath"); mz.operation = "MAXIMUM"; mz.inputs[1].default_value = 0.0
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], mx.inputs[0])
    nt.links.new(sep.outputs["Y"], my.inputs[0])
    nt.links.new(sep.outputs["Z"], mz.inputs[0])
    nt.links.new(mx.outputs["Value"], comb.inputs["Red"])
    nt.links.new(my.outputs["Value"], comb.inputs["Green"])
    nt.links.new(mz.outputs["Value"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    sc.world = world

    cam_data = bpy.data.cameras.new("probe_cam")
    cam_data.type = "PANO"
    cam_data.panorama_type = "EQUIRECTANGULAR"
    cam_obj = bpy.data.objects.new("probe_cam", cam_data)
    sc.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0)
    cam_obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    sc.camera = cam_obj

    sc.render.resolution_x = 64
    sc.render.resolution_y = 32
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "32"

    with tempfile.TemporaryDirectory() as td:
        exr_path = Path(td) / "axis_test.exr"
        sc.render.filepath = str(exr_path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(exr_path))
        buf = np.empty(64 * 32 * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        bpy.data.images.remove(img)
    rgb = buf.reshape(32, 64, 4)[..., :3]
    coeffs = project_equirect_to_sh(rgb)

    # Check glTF axes:
    #   +X_b (+X_gl) should have strong Red
    #   +Y_b (-Z_gl) should have strong Green
    #   +Z_b (+Y_gl) should have strong Blue
    irr_px = sh_irradiance_threejs(np.array([1.0, 0.0, 0.0]), coeffs)
    irr_nz = sh_irradiance_threejs(np.array([0.0, 0.0, -1.0]), coeffs)
    irr_py = sh_irradiance_threejs(np.array([0.0, 1.0, 0.0]), coeffs)
    irr_nx = sh_irradiance_threejs(np.array([-1.0, 0.0, 0.0]), coeffs)
    irr_pz = sh_irradiance_threejs(np.array([0.0, 0.0, 1.0]), coeffs)
    irr_ny = sh_irradiance_threejs(np.array([0.0, -1.0, 0.0]), coeffs)
    print(f"[axis-test] +X_gl (expect R): {irr_px.round(3)}")
    print(f"[axis-test] -Z_gl (expect G): {irr_nz.round(3)}")
    print(f"[axis-test] +Y_gl (expect B): {irr_py.round(3)}")
    print(f"[axis-test] -X_gl (low R)   : {irr_nx.round(3)}")
    print(f"[axis-test] +Z_gl (low G)   : {irr_pz.round(3)}")
    print(f"[axis-test] -Y_gl (low B)   : {irr_ny.round(3)}")
    assert irr_px[0] > 1.8 and irr_nx[0] < 0.2, "X axis orientation mismatch!"
    assert irr_nz[1] > 1.8 and irr_pz[1] < 0.2, "Y_b / -Z_gl axis orientation mismatch!"
    assert irr_py[2] > 1.8 and irr_ny[2] < 0.2, "Z_b / +Y_gl axis orientation mismatch!"
    print("[axis-test] Cycles EQUIRECTANGULAR -> Three.js SH axes VERIFIED EXACT!")


def setup_world_hdri(scene: bpy.types.Scene, lighting_json_path: Path, preset_id: str) -> dict:
    """Configure World shader from the material library's matched lighting.json HDRI preset."""
    doc = json.loads(lighting_json_path.read_text())
    pid = preset_id or doc["default_preset"]
    preset = next((p for p in doc["presets"] if p["id"] == pid), doc["presets"][0])
    b = preset["blender"]
    hdri_path = (REPO_ROOT / b["hdri_path"]).resolve()
    if not hdri_path.exists():
        raise FileNotFoundError(f"HDRI not found: {hdri_path}")

    world = bpy.data.worlds.new(f"bake_world_{pid}")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    n_out = nt.nodes.new("ShaderNodeOutputWorld")
    n_bg = nt.nodes.new("ShaderNodeBackground")
    n_mul = nt.nodes.new("ShaderNodeMix")
    n_mul.data_type = "RGBA"
    n_mul.blend_type = "MULTIPLY"
    n_mul.inputs["Factor"].default_value = 1.0
    tint = b.get("tint_rgb", [1.0, 1.0, 1.0])
    n_mul.inputs[7].default_value = (tint[0], tint[1], tint[2], 1.0)

    n_env = nt.nodes.new("ShaderNodeTexEnvironment")
    n_env.image = bpy.data.images.load(str(hdri_path), check_existing=True)

    n_map = nt.nodes.new("ShaderNodeMapping")
    n_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(b.get("rotation_z_deg", 0.0))))
    n_tc = nt.nodes.new("ShaderNodeTexCoord")

    n_bg.inputs["Strength"].default_value = float(b.get("strength", 1.0))

    nt.links.new(n_tc.outputs["Generated"], n_map.inputs["Vector"])
    nt.links.new(n_map.outputs["Vector"], n_env.inputs["Vector"])
    nt.links.new(n_env.outputs["Color"], n_mul.inputs[6])
    nt.links.new(n_mul.outputs[2], n_bg.inputs["Color"])
    nt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])

    scene.world = world
    print(f"[bake] World HDRI: {hdri_path.name} (preset={pid}, strength={b['strength']}, rotZ={b['rotation_z_deg']}deg)")
    return preset


def setup_area_lights(
    scene: bpy.types.Scene, area_cfg: dict, all_areas: dict | None = None
) -> list[dict]:
    """Create window portals (auto-detecting cutouts vs solid pre-hero walls) and interior mill lamps.

    When `area_cfg` lists `neighbor_light_areas` and `all_areas` is provided, neighboring areas'
    lamps and window fills are also added, scaled by (neighbor.exposure_scale / area.exposure_scale)
    so overlapping shared surfaces receive consistent irradiance across area transitions.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    created_info: list[dict] = []
    light_col = bpy.data.collections.new("WP22_BakeLights")
    scene.collection.children.link(light_col)

    def aim_matrix(pos: Vector, target: Vector) -> Euler:
        direction = (target - pos).normalized()
        return direction.to_track_quat("-Z", "Y").to_euler()

    def add_area_lights(cfg: dict, prefix: str = "", power_scale: float = 1.0) -> None:
        # 1. Window portals / daylight openings
        for wcfg in cfg.get("window_portals", []):
            lid = f"{prefix}{wcfg['id']}"
            pos = Vector(wcfg["position_b"])
            tgt = Vector(wcfg["target_b"])
            inward = (tgt - pos).normalized()
            outward = -inward

            # Raycast a 3x3 grid outward (25 m) across the window opening so 22 mm muntin bars
            # at the dead center never falsely mask a real through-wall cutout to open sky.
            w_right = inward.cross(Vector((0.0, 0.0, 1.0)))
            if w_right.length < 1e-4:
                w_right = Vector((1.0, 0.0, 0.0))
            else:
                w_right.normalize()
            w_up = w_right.cross(inward).normalized()
            sx_half = float(wcfg["size_x"]) * 0.28
            sy_half = float(wcfg["size_y"]) * 0.28
            open_rays = 0
            last_hit_obj = None
            last_hit_dist = 0.0
            for du in (-1.0, 0.0, 1.0):
                for dv in (-1.0, 0.0, 1.0):
                    p_ray = pos + inward * 0.35 + w_right * (du * sx_half) + w_up * (dv * sy_half)
                    h_ok, h_loc, _, _, h_obj, _ = scene.ray_cast(depsgraph, p_ray, outward, distance=25.0)
                    if not h_ok:
                        open_rays += 1
                    else:
                        last_hit_obj = h_obj
                        last_hit_dist = (h_loc - pos).length
            has_cutout = open_rays >= 3
            hit_obj = last_hit_obj
            hit_loc = pos + outward * last_hit_dist
            ld = bpy.data.lights.new(f"light_{lid}", type="AREA")
            ld.shape = "RECTANGLE"
            ld.size = float(wcfg["size_x"])
            ld.size_y = float(wcfg["size_y"])

            if has_cutout:
                ld.cycles.is_portal = True
                mode = "cycles_portal"
            else:
                ld.cycles.is_portal = False
                ld.energy = float(wcfg["fallback_power_w"]) * power_scale
                ld.color = tuple(wcfg.get("sky_color", [0.70, 0.84, 1.0]))
                if hasattr(ld, "spread"):
                    ld.spread = math.radians(float(wcfg.get("spread_deg", 115.0)))
                mode = f"sky_fill_area (wall '{hit_obj.name if hit_obj else '?'}' solid at {(hit_loc - pos).length:.2f}m, scale={power_scale:.2f})"

            lo = bpy.data.objects.new(f"light_{lid}", ld)
            light_col.objects.link(lo)
            if not has_cutout:
                lo.location = pos + inward * 0.12
            else:
                lo.location = pos
            lo.rotation_euler = aim_matrix(lo.location, tgt)
            lo.visible_camera = False
            created_info.append({"id": lid, "kind": "window", "mode": mode})
            print(f"[bake] Window {lid}: {mode}")

        # 2. Warm interior mill lamps
        for lcfg in cfg.get("interior_lamps", []):
            lid = f"{prefix}{lcfg['id']}"
            ltype = lcfg.get("type", "POINT").upper()
            energy = float(lcfg["power_w"]) * power_scale
            ld = bpy.data.lights.new(f"light_{lid}", type=ltype)
            ld.energy = energy
            ld.color = tuple(lcfg.get("color", [1.0, 0.80, 0.50]))
            pos = Vector(lcfg["position_b"])
            lo = bpy.data.objects.new(f"light_{lid}", ld)
            light_col.objects.link(lo)
            lo.location = pos
            if ltype == "AREA":
                ld.shape = "RECTANGLE"
                ld.size = float(lcfg.get("size_x", 1.5))
                ld.size_y = float(lcfg.get("size_y", 0.6))
                if hasattr(ld, "spread"):
                    ld.spread = math.radians(float(lcfg.get("spread_deg", 140.0)))
                lo.rotation_euler = aim_matrix(pos, Vector(lcfg["target_b"]))
            elif ltype == "POINT":
                ld.shadow_soft_size = float(lcfg.get("radius", 0.10))
            lo.visible_camera = False
            created_info.append({"id": lid, "kind": "interior_lamp", "type": ltype, "power_w": round(energy, 2)})

    add_area_lights(area_cfg, prefix="", power_scale=1.0)
    if all_areas:
        own_exp = max(float(area_cfg.get("bake", {}).get("exposure_scale", 1.0)), 1e-4)
        for nb_id in area_cfg.get("neighbor_light_areas", []):
            nb_cfg = all_areas.get(nb_id)
            if not nb_cfg:
                continue
            nb_exp = float(nb_cfg.get("bake", {}).get("exposure_scale", 1.0))
            pscale = nb_exp / own_exp
            print(f"[bake] Adding neighbor lights from '{nb_id}' (power_scale={pscale:.3f})")
            add_area_lights(nb_cfg, prefix=f"nb_{nb_id}_", power_scale=pscale)

    return created_info


def find_mesh_objects(names: list[str]) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    seen: set[str] = set()
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            print(f"[bake] WARN: object '{name}' not found in GLB")
            continue
        if obj.type == "MESH":
            if obj.name not in seen:
                found.append(obj)
                seen.add(obj.name)
        else:
            kids = [c for c in obj.children_recursive if c.type == "MESH"]
            if kids:
                for c in kids:
                    if c.name not in seen:
                        found.append(c)
                        seen.add(c.name)
            else:
                print(f"[bake] WARN: object '{name}' ({obj.type}) has no MESH descendants in GLB")
    return found


def orient_exterior_normals(obj: bpy.types.Object) -> int:
    """Fix inward-wound exterior faces on single-sided architectural shells (shed, drying-shed, thatch)
    so Cycles bake rays sample the real exterior sky rather than dark interior cavities."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    mw = obj.matrix_world
    mwn = mw.to_3x3().inverted_safe().transposed()
    mat_names = [m.name.lower() if m else "" for m in obj.data.materials]
    # Compute XY centroid of mesh in world space
    verts_w = [mw @ v.co for v in bm.verts]
    ctr_w = sum(verts_w, Vector((0.0, 0.0, 0.0))) / max(len(verts_w), 1)
    flipped = 0

    for f in bm.faces:
        wn = (mwn @ f.normal).normalized()
        wc = mw @ f.calc_center_median()
        mname = mat_names[f.material_index] if f.material_index < len(mat_names) else ""
        should_flip = False

        if obj.name == "part:thatch":
            rad_xy = Vector((wc.x, wc.y, 0.0))
            if abs(wn.z) < 0.75 and rad_xy.length > 0.2:
                dot = rad_xy.normalized().dot(Vector((wn.x, wn.y, 0.0)).normalized())
                if "thatch" in mname and dot < 0.0:
                    should_flip = True
                elif "oak" in mname and dot > 0.0:
                    should_flip = True
        else:
            # Single-sided shed / drying-shed shell: roof points +Z, walls point away from XY centroid
            if abs(wn.z) >= 0.45:
                if wn.z < 0.0:
                    should_flip = True
            else:
                out_xy = Vector((wc.x - ctr_w.x, wc.y - ctr_w.y, 0.0))
                if out_xy.length > 0.1 and out_xy.normalized().dot(Vector((wn.x, wn.y, 0.0)).normalized()) < 0.0:
                    should_flip = True

        if should_flip:
            f.normal_flip()
            flipped += 1

    if flipped:
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
        print(f"[bake] Oriented {flipped}/{len(bm.faces)} mis-wound exterior faces on {obj.name}")
    bm.free()
    return flipped


def _extract_cylindrical_bands(obj: bpy.types.Object, spec: dict) -> tuple[set[int], list[dict]]:
    """Partition radial cylindrical wall faces of a hero drum/curb/tub into non-overlapping
    360-degree continuous strip bands so flat-shaded unwelded quads never fragment into skinny
    stave-like UV islands under smart_project + pack_islands."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    mw = obj.matrix_world
    mwn = mw.to_3x3().inverted_safe().transposed()

    # Exact world XY axis of cylinder
    if "cylindrical_center_b" in spec:
        cx, cy = float(spec["cylindrical_center_b"][0]), float(spec["cylindrical_center_b"][1])
    else:
        xs = [(mw @ v.co).x for v in bm.verts]
        ys = [(mw @ v.co).y for v in bm.verts]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))

    min_r = float(spec.get("cylindrical_min_radius_m", 0.35))
    grouped: dict[tuple[int, int], list[dict]] = {}
    for f in bm.faces:
        wn = (mwn @ f.normal).normalized()
        if abs(wn.z) >= 0.55:
            continue
        wc = mw @ f.calc_center_median()
        rx, ry = wc.x - cx, wc.y - cy
        r = math.hypot(rx, ry)
        if r < min_r:
            continue
        rdot = (rx * wn.x + ry * wn.y) / max(r, 1e-6)
        if abs(rdot) <= 0.70:
            continue
        zs = [(mw @ v.co).z for v in f.verts]
        theta_c = math.atan2(ry, rx) % (2.0 * math.pi)
        grouped.setdefault((f.material_index, 1 if rdot >= 0.0 else -1), []).append(
            {
                "idx": f.index,
                "r": r,
                "theta_c": theta_c,
                "z_min": min(zs),
                "z_max": max(zs),
            }
        )
    bm.free()

    # Greedily separate concentric shells into UV-overlap-free (theta, z) layers, outer radii first
    bands: list[dict] = []
    cyl_indices: set[int] = set()
    n_angle_bins = 72
    for (mat_idx, out_sign), items in sorted(grouped.items()):
        items.sort(key=lambda d: -d["r"])
        layers: list[tuple[list[dict], dict[int, list[tuple[float, float]]]]] = []
        for it in items:
            abin = int(it["theta_c"] / (2.0 * math.pi) * n_angle_bins) % n_angle_bins
            z0, z1 = it["z_min"], it["z_max"]
            placed = False
            for lay_items, occ in layers:
                # Check if this (angle_bin, z_range) collides with any face already in this layer
                conflict = False
                for oz0, oz1 in occ.get(abin, ()):
                    if min(z1, oz1) - max(z0, oz0) > 0.008:
                        conflict = True
                        break
                if not conflict:
                    lay_items.append(it)
                    occ.setdefault(abin, []).append((z0, z1))
                    placed = True
                    break
            if not placed:
                layers.append(([it], {abin: [(z0, z1)]}))

        for lay_i, (lay_items, _) in enumerate(layers):
            if len(lay_items) < 16:
                continue  # leave tiny struts/brackets in regular smart_project pool
            f_idxs = {it["idx"] for it in lay_items}
            z_lo = min(it["z_min"] for it in lay_items)
            z_hi = max(it["z_max"] for it in lay_items)
            avg_r = sum(it["r"] for it in lay_items) / len(lay_items)
            cyl_indices.update(f_idxs)
            bands.append(
                {
                    "obj_name": obj.name,
                    "mat_idx": mat_idx,
                    "out_sign": out_sign,
                    "layer": lay_i,
                    "face_indices": f_idxs,
                    "cx": cx,
                    "cy": cy,
                    "z_min": z_lo,
                    "z_max": z_hi,
                    "avg_r": avg_r,
                    "height_m": max(z_hi - z_lo, 0.05),
                }
            )
    return cyl_indices, bands


def resolve_static_meshes(root_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """Collect root_obj (if MESH) plus all non-part:* MESH descendants (e.g. obj:* children).

    Matches app/tools/bake-static.ts's partOf() walk: stops at any nested 'part:*' child so
    moving sub-parts (e.g. part:tail / part:windshaft under part:cap) are never pulled in.
    """
    out: list[bpy.types.Object] = []
    if root_obj.type == "MESH":
        out.append(root_obj)
    stack = list(root_obj.children)
    while stack:
        c = stack.pop()
        if c.name.startswith("part:"):
            continue
        if c.type == "MESH":
            out.append(c)
        stack.extend(c.children)
    return out


def build_lightmap_uvs(static_specs: list[dict], pack_margin: float) -> tuple[list[bpy.types.Object], list[str], dict]:
    """Add second UV set UVMap_Lightmap (TEXCOORD_1) on all static area objects (and obj:* children) and pack into one shared atlas."""
    objs: list[bpy.types.Object] = []
    resolved_part_names: list[str] = []
    spec_by_name: dict[str, dict] = {}
    cyl_face_sets: dict[str, set[int]] = {}
    cyl_bands: list[dict] = []

    bpy.ops.object.select_all(action="DESELECT")

    # Step 1: Ensure TEXCOORD_0 exists, create UVMap_Lightmap at index 1, smart-project per object at true world scale
    seen_meshes: set[str] = set()
    for spec in static_specs:
        root_obj = bpy.data.objects.get(spec["name"])
        if root_obj is None:
            print(f"[bake] WARN: static object '{spec['name']}' missing, skipping")
            continue
        part_meshes = resolve_static_meshes(root_obj)
        if not part_meshes:
            print(f"[bake] WARN: static object '{spec['name']}' has no MESH or obj:* MESH children, skipping")
            continue
        resolved_part_names.append(spec["name"])
        for obj in part_meshes:
            if obj.name in seen_meshes:
                continue
            seen_meshes.add(obj.name)
            spec_by_name[obj.name] = spec
            if spec.get("orient_exterior"):
                orient_exterior_normals(obj)
            mesh = obj.data
            if len(mesh.uv_layers) == 0:
                mesh.uv_layers.new(name="UVMap")
            if len(mesh.uv_layers) == 1:
                lm_uv = mesh.uv_layers.new(name="UVMap_Lightmap")
            else:
                # Preserve exact glTF UV slot ordering (docs/contract.md):
                #   index 0 = TEXCOORD_0 (material UV)
                #   index 1 = TEXCOORD_1 (lightmap UV, overwritten in-place)
                #   index 2 = TEXCOORD_2 (tileable grain UV on *-projected parts, untouched)
                lm_uv = mesh.uv_layers[1]
                lm_uv.name = "UVMap_Lightmap"
            mesh.uv_layers.active = lm_uv
            # Keep TEXCOORD_0 (index 0) as active_render so material albedo textures sample real UVs,
            # while active=UVMap_Lightmap directs Cycles baking into TEXCOORD_1.
            mesh.uv_layers[0].active_render = True

            cyl_set: set[int] = set()
            if spec.get("cylindrical_unwrap") and obj == root_obj:
                cyl_set, obj_bands = _extract_cylindrical_bands(obj, spec)
                if cyl_set:
                    cyl_face_sets[obj.name] = cyl_set
                    cyl_bands.extend(obj_bands)
                    print(
                        f"[bake] Cylindrical continuous strip unwrap on {obj.name}: "
                        f"{len(cyl_set)}/{len(mesh.polygons)} faces across {len(obj_bands)} seamless bands"
                    )

            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.context.tool_settings.mesh_select_mode = (False, False, True)
            if cyl_set:
                bm_e = bmesh.from_edit_mesh(mesh)
                bm_e.faces.ensure_lookup_table()
                n_non_cyl = 0
                for f in bm_e.faces:
                    sel = f.index not in cyl_set
                    f.select = sel
                    if sel:
                        n_non_cyl += 1
                bm_e.select_flush_mode()
                bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
            else:
                bpy.ops.mesh.select_all(action="SELECT")
                n_non_cyl = len(mesh.polygons)

            if n_non_cyl > 0:
                angle_deg = float(spec.get("smart_angle_limit_deg", 66.0))
                bpy.ops.uv.smart_project(
                    angle_limit=math.radians(angle_deg),
                    island_margin=0.005,
                    area_weight=0.0,
                    correct_aspect=True,
                    scale_to_bounds=False,
                )
            bpy.ops.object.mode_set(mode="OBJECT")

            # Normalize UV scale to TRUE world-space area first, then apply hero uv_weight & underground shrink
            weight = float(spec.get("uv_weight", 1.0))
            shrink_ug = bool(spec.get("shrink_underground", False))
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv["UVMap_Lightmap"]
            mw = obj.matrix_world
            mwn = mw.to_3x3().inverted_safe().transposed()

            # Measure true world area vs current UV area (excluding underground & cylindrical faces)
            vis_world_area = 0.0
            vis_uv_area = 0.0
            for face in bm.faces:
                if face.index in cyl_set:
                    continue
                w_n = (mwn @ face.normal).normalized()
                w_c = mw @ face.calc_center_median()
                if shrink_ug and w_n.z < -0.90 and w_c.z < -0.02:
                    continue
                verts = [mw @ v.co for v in face.verts]
                for i in range(1, len(verts) - 1):
                    vis_world_area += 0.5 * (verts[i] - verts[0]).cross(verts[i + 1] - verts[0]).length
                uvs = [loop[uv_layer].uv for loop in face.loops]
                for i in range(1, len(uvs) - 1):
                    a, b, c = uvs[0], uvs[i], uvs[i + 1]
                    vis_uv_area += 0.5 * abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x))

            world_norm = math.sqrt(max(vis_world_area, 1e-6) / max(vis_uv_area, 1e-8)) * weight

            for face in bm.faces:
                if face.index in cyl_set:
                    continue
                w_n = (mwn @ face.normal).normalized()
                w_c = mw @ face.calc_center_median()
                if shrink_ug and w_n.z < -0.90 and w_c.z < -0.02:
                    ctr = sum((loop[uv_layer].uv for loop in face.loops), Vector((0.0, 0.0))) / len(face.loops)
                    for loop in face.loops:
                        loop[uv_layer].uv = ctr + (loop[uv_layer].uv - ctr) * 0.03
                else:
                    for loop in face.loops:
                        loop[uv_layer].uv *= world_norm

            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
            objs.append(obj)

    if not objs:
        raise RuntimeError("No static objects found to unwrap!")

    # Step 1b: Enforce minimum 1K texel width per UV1 island on thin parts (ropes, rails, barriers)
    # so no island collapses to sub-pixel slivers that miss rasterization or sample dark gutters.
    total_non_cyl_uv_area = 0.0
    for obj in objs:
        cset = cyl_face_sets.get(obj.name, set())
        bm_a = bmesh.new()
        bm_a.from_mesh(obj.data)
        uv_l = bm_a.loops.layers.uv["UVMap_Lightmap"]
        for face in bm_a.faces:
            if face.index in cset:
                continue
            uvs = [loop[uv_l].uv for loop in face.loops]
            for i in range(1, len(uvs) - 1):
                a, b, c = uvs[0], uvs[i], uvs[i + 1]
                total_non_cyl_uv_area += 0.5 * abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x))
        bm_a.free()
    # Account for packing efficiency (~0.80) and cylindrical band reserve (~0.75 if present)
    avail_frac = 0.72 if cyl_bands else 0.88
    est_px_per_unit_1k = 1024.0 * math.sqrt(avail_frac / max(total_non_cyl_uv_area, 1e-6))

    for obj in objs:
        spec = spec_by_name.get(obj.name, {})
        min_px_1k = float(spec.get("min_island_px_1k", 0.0))
        if min_px_1k <= 0.0:
            continue
        cset = cyl_face_sets.get(obj.name, set())
        bm_i = bmesh.new()
        bm_i.from_mesh(obj.data)
        bm_i.faces.ensure_lookup_table()
        uv_l = bm_i.loops.layers.uv["UVMap_Lightmap"]

        # Connected UV1 islands via shared (vert_index, quantized_uv)
        key_to_faces: dict[tuple[int, int, int], list[int]] = {}
        face_keys: dict[int, list[tuple[int, int, int]]] = {}
        for f in bm_i.faces:
            if f.index in cset:
                continue
            ks = []
            for loop in f.loops:
                uv = loop[uv_l].uv
                k = (loop.vert.index, int(round(uv.x * 1e4)), int(round(uv.y * 1e4)))
                ks.append(k)
                key_to_faces.setdefault(k, []).append(f.index)
            face_keys[f.index] = ks

        visited: set[int] = set()
        widened = 0
        for fidx in face_keys:
            if fidx in visited:
                continue
            stack = [fidx]
            isl: list[int] = []
            visited.add(fidx)
            while stack:
                cur = stack.pop()
                isl.append(cur)
                for k in face_keys[cur]:
                    for nb in key_to_faces[k]:
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            us = [loop[uv_l].uv.x for fi in isl for loop in bm_i.faces[fi].loops]
            vs = [loop[uv_l].uv.y for fi in isl for loop in bm_i.faces[fi].loops]
            u0, u1 = min(us), max(us)
            v0, v1 = min(vs), max(vs)
            du, dv = u1 - u0, v1 - v0
            px_u, px_v = du * est_px_per_unit_1k, dv * est_px_per_unit_1k
            if du < 1e-7 or dv < 1e-7:
                continue
            su = min(8.0, min_px_1k / px_u) if px_u < min_px_1k else 1.0
            sv = min(8.0, min_px_1k / px_v) if px_v < min_px_1k else 1.0
            if su > 1.01 or sv > 1.01:
                cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                for fi in isl:
                    for loop in bm_i.faces[fi].loops:
                        uv = loop[uv_l].uv
                        uv.x = cu + (uv.x - cu) * su
                        uv.y = cv + (uv.y - cv) * sv
                widened += 1
        if widened > 0:
            bm_i.to_mesh(obj.data)
            obj.data.update()
            print(f"[bake] Min-texel UV1 guard on {obj.name}: widened {widened} thin islands to >= {min_px_1k:.1f} px @1K")
        bm_i.free()

    # Step 2: Multi-object pack non-cylindrical islands into [0, 1]^2 preserving relative hero weights
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap_Lightmap"]
    bpy.context.view_layer.objects.active = objs[0]

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    if cyl_face_sets:
        for obj in objs:
            cset = cyl_face_sets.get(obj.name)
            bm_e = bmesh.from_edit_mesh(obj.data)
            bm_e.faces.ensure_lookup_table()
            for f in bm_e.faces:
                f.select = (not cset) or (f.index not in cset)
            bm_e.select_flush_mode()
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    else:
        bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    try:
        bpy.ops.uv.pack_islands(
            rotate=True,
            scale=True,
            margin_method="FRACTION",
            margin=pack_margin,
        )
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=pack_margin)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Step 2b: If continuous cylindrical strips exist, dedicate a seamless horizontal strip zone at v in [0.006, band_h]
    # and remap packed non-cylindrical islands cleanly into [0.005, 0.995] x [band_h + 0.010, 0.995].
    if cyl_bands:
        n_bands = len(cyl_bands)
        pad_v = 0.006  # ~6 px at 1K, ~12 px at 2K between every cylindrical band (>= 1.5 ETC1S blocks)
        band_h = min(0.32, max(0.20, 0.035 * n_bands + 0.06))
        avail_h = band_h - 0.006 - pad_v * max(n_bands - 1, 0)
        # Allocate vertical strip height proportional to sqrt/linear physical height with a minimum floor
        weights_h = [max(b["height_m"], 0.08) ** 0.75 for b in cyl_bands]
        w_sum = sum(weights_h)
        min_strip = min(0.016, avail_h / max(n_bands * 1.5, 1.0))
        rem_h = max(avail_h - min_strip * n_bands, 0.0)
        strip_heights = [min_strip + rem_h * (w / w_sum) for w in weights_h]

        # Remap all non-cylindrical faces into [0.005, 0.995] x [band_h + 0.010, 0.995]
        v_pack_lo = band_h + 0.010
        v_pack_span = 0.995 - v_pack_lo
        for obj in objs:
            cset = cyl_face_sets.get(obj.name, set())
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv["UVMap_Lightmap"]
            for face in bm.faces:
                if face.index in cset:
                    continue
                for loop in face.loops:
                    u0, v0 = loop[uv_layer].uv.x, loop[uv_layer].uv.y
                    loop[uv_layer].uv = (0.005 + u0 * 0.990, v_pack_lo + v0 * v_pack_span)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()

        # Assign continuous seamless cylindrical UVs to each band
        obj_by_name = {o.name: o for o in objs}
        bands_by_obj: dict[str, list[tuple[dict, float, float]]] = {}
        cur_v = 0.006
        for band, sh in zip(cyl_bands, strip_heights):
            bands_by_obj.setdefault(band["obj_name"], []).append((band, cur_v, cur_v + sh))
            cur_v += sh + pad_v

        pad_theta = 0.12  # rad padding so seam quads never wrap or clip outside [0.006, 0.994]
        u_lo, u_hi = 0.006, 0.994
        for oname, obands in bands_by_obj.items():
            obj = obj_by_name[oname]
            mw = obj.matrix_world
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            uv_layer = bm.loops.layers.uv["UVMap_Lightmap"]
            for band, v_lo, v_hi in obands:
                cx, cy = band["cx"], band["cy"]
                z_min, z_max = band["z_min"], band["z_max"]
                z_span = max(z_max - z_min, 1e-4)
                for fidx in band["face_indices"]:
                    f = bm.faces[fidx]
                    wc = mw @ f.calc_center_median()
                    theta_c = math.atan2(wc.y - cy, wc.x - cx) % (2.0 * math.pi)
                    for loop in f.loops:
                        vw = mw @ loop.vert.co
                        theta_v = math.atan2(vw.y - cy, vw.x - cx)
                        dtheta = ((theta_v - theta_c + math.pi) % (2.0 * math.pi)) - math.pi
                        theta_u = theta_c + dtheta
                        u_norm = (theta_u + pad_theta) / (2.0 * math.pi + 2.0 * pad_theta)
                        v_norm = (vw.z - z_min) / z_span
                        u = u_lo + max(0.0, min(1.0, u_norm)) * (u_hi - u_lo)
                        v = v_lo + max(0.0, min(1.0, v_norm)) * (v_hi - v_lo)
                        loop[uv_layer].uv = (u, v)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        print(f"[bake] Laid {n_bands} continuous cylindrical strips in v=[0.006..{band_h:.3f}] (pad={pad_v:.3f})")

    # Verify all UVMap_Lightmap coordinates lie strictly inside [0, 1] and measure per-object coverage & texel density
    uv_min = [1e9, 1e9]
    uv_max = [-1e9, -1e9]
    per_obj_stats: dict[str, dict] = {}
    total_uv_area = 0.0

    for obj in objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv["UVMap_Lightmap"]
        mw = obj.matrix_world
        obj_world_area = 0.0
        obj_uv_area = 0.0
        for face in bm.faces:
            # World surface area (tri fan)
            verts = [mw @ v.co for v in face.verts]
            for i in range(1, len(verts) - 1):
                obj_world_area += 0.5 * (verts[i] - verts[0]).cross(verts[i + 1] - verts[0]).length
            uvs = [loop[uv_layer].uv for loop in face.loops]
            for uv in uvs:
                uv_min[0] = min(uv_min[0], uv.x)
                uv_min[1] = min(uv_min[1], uv.y)
                uv_max[0] = max(uv_max[0], uv.x)
                uv_max[1] = max(uv_max[1], uv.y)
            for i in range(1, len(uvs) - 1):
                a, b, c = uvs[0], uvs[i], uvs[i + 1]
                obj_uv_area += 0.5 * abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x))
        bm.free()
        total_uv_area += obj_uv_area
        px_per_m_2k = math.sqrt((obj_uv_area * 2048.0 * 2048.0) / max(obj_world_area, 1e-6))
        px_per_m_1k = px_per_m_2k * 0.5
        per_obj_stats[obj.name] = {
            "uv_weight": spec_by_name[obj.name].get("uv_weight", 1.0),
            "world_area_m2": round(obj_world_area, 2),
            "uv_area_frac": round(obj_uv_area, 4),
            "texels_per_m_2k": round(px_per_m_2k, 1),
            "texels_per_m_1k": round(px_per_m_1k, 1),
        }

    # If pack_islands with scale=False overflowed [0, 1], uniformly normalize back into [0.004, 0.996]
    span_x = uv_max[0] - uv_min[0]
    span_y = uv_max[1] - uv_min[1]
    if uv_min[0] < -1e-4 or uv_min[1] < -1e-4 or uv_max[0] > 1.0001 or uv_max[1] > 1.0001:
        pad = 0.004
        scale_f = (1.0 - 2.0 * pad) / max(span_x, span_y, 1e-6)
        print(f"[bake] Normalizing packed UVs into [0,1] (scale={scale_f:.4f})")
        total_uv_area = 0.0
        for obj in objs:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            uv_layer = bm.loops.layers.uv["UVMap_Lightmap"]
            for face in bm.faces:
                for loop in face.loops:
                    u = (loop[uv_layer].uv.x - uv_min[0]) * scale_f + pad
                    v = (loop[uv_layer].uv.y - uv_min[1]) * scale_f + pad
                    loop[uv_layer].uv = (u, v)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
            per_obj_stats[obj.name]["uv_area_frac"] = round(per_obj_stats[obj.name]["uv_area_frac"] * scale_f * scale_f, 4)
            per_obj_stats[obj.name]["texels_per_m_2k"] = round(per_obj_stats[obj.name]["texels_per_m_2k"] * scale_f, 1)
            per_obj_stats[obj.name]["texels_per_m_1k"] = round(per_obj_stats[obj.name]["texels_per_m_1k"] * scale_f, 1)
            total_uv_area += per_obj_stats[obj.name]["uv_area_frac"]

    print(f"[bake] Packed {len(objs)} static objects into lightmap atlas (utilization={total_uv_area*100:.1f}%)")
    for nm, st in per_obj_stats.items():
        print(f"       {nm:20s}: uv={st['uv_area_frac']*100:5.1f}%  2K={st['texels_per_m_2k']:5.1f} px/m  1K={st['texels_per_m_1k']:5.1f} px/m")
    return objs, resolved_part_names, {"utilization": round(total_uv_area, 4), "objects": per_obj_stats}


def apply_chalk_dust_bounce_shader(
    mat: bpy.types.Material,
    chalk_center: list[float],
    chalk_radius: float,
    chalk_albedo: list[float],
    all_over_strength: float = 0.0,
) -> None:
    """Inject procedural chalk-dust albedo into a temporary bake-time copy of a material so Cycles
    bounces realistic bright warm chalk light (matching library.ts and IMG_2036)."""
    if not mat.use_nodes or not mat.node_tree:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return

    bc_inp = bsdf.inputs["Base Color"]
    orig_link = bc_inp.links[0] if bc_inp.is_linked else None
    orig_color = tuple(bc_inp.default_value)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    # Distance from chalk center in XY
    vdist = nt.nodes.new("ShaderNodeVectorMath")
    vdist.operation = "DISTANCE"
    vdist.inputs[1].default_value = (chalk_center[0], chalk_center[1], 0.0)

    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
    nt.links.new(sep_p.outputs["X"], comb_xy.inputs["X"])
    nt.links.new(sep_p.outputs["Y"], comb_xy.inputs["Y"])
    nt.links.new(comb_xy.outputs["Vector"], vdist.inputs[0])

    # near = 1 - smoothstep(1.2, chalk_radius, dist_xy)
    mr_near = nt.nodes.new("ShaderNodeMapRange")
    mr_near.clamp = True
    mr_near.inputs["From Min"].default_value = 1.2
    mr_near.inputs["From Max"].default_value = chalk_radius
    mr_near.inputs["To Min"].default_value = 1.0
    mr_near.inputs["To Max"].default_value = 0.0
    nt.links.new(vdist.outputs["Value"], mr_near.inputs["Value"])

    # below_ceiling = 1 - smoothstep(2.8, 3.6, pos.z)
    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.clamp = True
    mr_z.inputs["From Min"].default_value = 2.8
    mr_z.inputs["From Max"].default_value = 3.6
    mr_z.inputs["To Min"].default_value = 1.0
    mr_z.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_p.outputs["Z"], mr_z.inputs["Value"])

    # up = clamp((normal.z - 0.35) / 0.5, 0, 1)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    mr_up = nt.nodes.new("ShaderNodeMapRange")
    mr_up.clamp = True
    mr_up.inputs["From Min"].default_value = 0.35
    mr_up.inputs["From Max"].default_value = 0.85
    mr_up.inputs["To Min"].default_value = 0.0
    mr_up.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_n.outputs["Z"], mr_up.inputs["Value"])

    # dust_raw = max(all_over_strength, up * 0.88) * near * below_ceiling
    m_up_scale = nt.nodes.new("ShaderNodeMath"); m_up_scale.operation = "MULTIPLY"
    m_up_scale.inputs[1].default_value = 0.85
    nt.links.new(mr_up.outputs["Result"], m_up_scale.inputs[0])

    m_max = nt.nodes.new("ShaderNodeMath"); m_max.operation = "MAXIMUM"
    m_max.inputs[1].default_value = all_over_strength
    nt.links.new(m_up_scale.outputs["Value"], m_max.inputs[0])

    m_nz = nt.nodes.new("ShaderNodeMath"); m_nz.operation = "MULTIPLY"
    nt.links.new(mr_near.outputs["Result"], m_nz.inputs[0])
    nt.links.new(mr_z.outputs["Result"], m_nz.inputs[1])

    m_dust = nt.nodes.new("ShaderNodeMath"); m_dust.operation = "MULTIPLY"
    nt.links.new(m_max.outputs["Value"], m_dust.inputs[0])
    nt.links.new(m_nz.outputs["Value"], m_dust.inputs[1])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    mix_col.inputs[7].default_value = (chalk_albedo[0], chalk_albedo[1], chalk_albedo[2], 1.0)
    nt.links.new(m_dust.outputs["Value"], mix_col.inputs["Factor"])

    if orig_link is not None:
        from_sock = orig_link.from_socket
        nt.links.remove(orig_link)
        nt.links.new(from_sock, mix_col.inputs[6])
    else:
        mix_col.inputs[6].default_value = orig_color

    nt.links.new(mix_col.outputs[2], bc_inp)


def is_transparent_window_glass(mat: bpy.types.Material | None) -> bool:
    """True for clear architectural window glass (e.g. window-glass/clear on Red Room viewing panes).
    Must pass 100% of direct/indirect/AO/probe rays without casting shadow and get neutral 1.0 lightmap texels."""
    if mat is None:
        return False
    lib = mat.get("library")
    if isinstance(lib, dict) or hasattr(lib, "get"):
        if str(lib.get("material", "")).lower() == "window-glass":
            return True
    nm = mat.name.lower()
    return "window-glass" in nm or "window_glass" in nm


def make_pure_transparent_bake_shader(mat: bpy.types.Material) -> None:
    """Replace material node tree with pure white Transparent BSDF so Cycles passes 100% of light with zero shadow."""
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tr.outputs["BSDF"], out.inputs["Surface"])


def rasterize_glass_uv_mask(
    static_objs: list[bpy.types.Object],
    glass_slots: dict[str, set[int]],
    res: int,
) -> np.ndarray:
    """Return top-down boolean mask (res, res) of all UVMap_Lightmap texels belonging to window-glass polygons."""
    mask = np.zeros((res, res), dtype=bool)
    if not glass_slots:
        return mask
    from PIL import Image, ImageDraw
    im = Image.new("L", (res, res), 0)
    dr = ImageDraw.Draw(im)
    n_polys = 0
    for obj in static_objs:
        sids = glass_slots.get(obj.name)
        if not sids or obj.type != "MESH" or "UVMap_Lightmap" not in obj.data.uv_layers:
            continue
        uv_layer = obj.data.uv_layers["UVMap_Lightmap"].data
        for poly in obj.data.polygons:
            if poly.material_index not in sids:
                continue
            pts = []
            for li in poly.loop_indices:
                u, v = uv_layer[li].uv
                pts.append((float(u) * (res - 1), (1.0 - float(v)) * (res - 1)))
            if len(pts) >= 3:
                dr.polygon(pts, fill=255)
                n_polys += 1
    if n_polys:
        mask = np.asarray(im) > 127
        print(f"[bake] Neutralized {n_polys} window-glass polygons ({int(mask.sum())} texels -> 1.0 neutral, zero darkening)")
    return mask


def prepare_temp_bake_materials(
    static_objs: list[bpy.types.Object],
    all_scene_meshes: list[bpy.types.Object],
    bake_cfg: dict,
    bake_img: bpy.types.Image,
) -> tuple[dict[str, list[bpy.types.Material | None]], list[bpy.types.Material], list[bpy.types.Node], dict[str, set[int]]]:
    """Duplicate materials onto temporary bake copies so we never mutate exported GLB materials."""
    orig_mats: dict[str, list[bpy.types.Material | None]] = {}
    temp_mats: list[bpy.types.Material] = []
    tex_nodes: list[bpy.types.Node] = []
    glass_slots: dict[str, set[int]] = {}

    chalk_albedo = bake_cfg.get("chalk_bounce_floor_albedo")
    chalk_radius = float(bake_cfg.get("chalk_bounce_radius_m", 4.0))
    chalk_center = bake_cfg.get("chalk_bounce_center_b", [0.73, -1.66, 0.0])
    cp = str(bake_cfg.get("chalk_pair", "s"))
    chalk_runners = (f"part:runner-{cp}-1", f"part:runner-{cp}-2")
    chalk_bed = f"part:bed-{cp}"
    chalk_frame = (f"part:runner-frame-{cp}", f"part:sweeps-{cp}")
    chalk_hero_set = (chalk_bed, *chalk_runners, *chalk_frame)

    static_set = {o.name for o in static_objs}

    for obj in all_scene_meshes:
        orig_mats[obj.name] = [slot.material for slot in obj.material_slots]
        is_static = obj.name in static_set
        is_chalk_hero = obj.name in chalk_hero_set
        has_glass = any(is_transparent_window_glass(slot.material) for slot in obj.material_slots)

        if not is_static and not is_chalk_hero and not has_glass:
            continue

        if len(obj.data.materials) == 0:
            m = bpy.data.materials.new(f"__bake_default_{obj.name}")
            m.use_nodes = True
            obj.data.materials.append(m)
            temp_mats.append(m)

        for idx, slot in enumerate(obj.material_slots):
            src = slot.material
            is_glass = is_transparent_window_glass(src)
            if src is None:
                dup = bpy.data.materials.new(f"__bake_empty_{obj.name}_{idx}")
                dup.use_nodes = True
            else:
                dup = src.copy()
                dup.name = f"__bake_{obj.name}_{idx}"
                dup.use_nodes = True
            temp_mats.append(dup)

            if is_glass:
                # Pass 100% of direct/indirect/shadow/probe light through viewing panes without darkening!
                make_pure_transparent_bake_shader(dup)
                if is_static:
                    glass_slots.setdefault(obj.name, set()).add(idx)
            elif chalk_albedo is not None:
                all_over = 0.0
                if obj.name in chalk_runners:
                    all_over = 0.78  # heavily chalk-coated granite stones in IMG_2036
                elif obj.name == chalk_bed:
                    all_over = 0.55  # chalk-buried bed & dusted curb/pedestal
                elif obj.name in chalk_frame:
                    all_over = 0.45
                elif obj.name == "part:floor-0":
                    all_over = 0.0   # up-facing floor gets strong chalk dust around open chalk bed
                if obj.name in ("part:floor-0", *chalk_hero_set):
                    apply_chalk_dust_bounce_shader(dup, chalk_center, chalk_radius, chalk_albedo, all_over_strength=all_over)

            if is_static:
                nt = dup.node_tree
                t_node = nt.nodes.new("ShaderNodeTexImage")
                t_node.image = bake_img
                t_node.select = True
                nt.nodes.active = t_node
                tex_nodes.append(t_node)

            obj.material_slots[idx].material = dup

    return orig_mats, temp_mats, tex_nodes, glass_slots


def restore_materials(orig_mats: dict[str, list[bpy.types.Material | None]], temp_mats: list[bpy.types.Material]) -> None:
    """Restore original materials IN PLACE (never .clear(), which would reset polygon material_index!)."""
    for name, mats in orig_mats.items():
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            continue
        # Restore each existing slot in place to preserve per-polygon material_index assignments
        for idx, m in enumerate(mats):
            if idx < len(obj.material_slots):
                obj.material_slots[idx].material = m
            else:
                obj.data.materials.append(m)
        while len(obj.data.materials) > len(mats):
            obj.data.materials.pop()
    for tm in temp_mats:
        if tm.users == 0:
            bpy.data.materials.remove(tm)


def denoise_atlas_bilateral(
    rgb_lin: np.ndarray,
    valid_mask: np.ndarray,
    radius: int = 5,
    sigma_s: float = 3.0,
    sigma_r: float = 0.35,
    passes: int = 2,
) -> np.ndarray:
    """Edge-preserving masked bilateral filter in linear HDR space.
    Strictly averages inside valid_mask using log-luminance range weights so Cycles Monte-Carlo
    diffuse noise on smooth plaster/walls is crushed without bleeding across UV island boundaries
    or softening crisp shadow edges."""
    cur = rgb_lin.astype(np.float32, copy=True)
    H, W, _ = cur.shape
    inv_2sr2 = np.float32(0.5 / (sigma_r * sigma_r))
    inv_2ss2 = np.float32(0.5 / (sigma_s * sigma_s))
    m_f = valid_mask.astype(np.float32)

    for _ in range(passes):
        lum = 0.2126 * cur[..., 0] + 0.7152 * cur[..., 1] + 0.0722 * cur[..., 2]
        log_l = np.log(np.maximum(lum, 0.0) + 0.015).astype(np.float32)
        acc = np.zeros_like(cur, dtype=np.float32)
        wsum = np.zeros((H, W), dtype=np.float32)
        for dy in range(-radius, radius + 1):
            sy_src = slice(max(0, -dy), H - max(0, dy))
            sy_dst = slice(max(0, dy), H - max(0, -dy))
            for dx in range(-radius, radius + 1):
                if dy * dy + dx * dx > radius * radius + 1:
                    continue
                sx_src = slice(max(0, -dx), W - max(0, dx))
                sx_dst = slice(max(0, dx), W - max(0, -dx))
                ws = np.float32(math.exp(-(dy * dy + dx * dx) * float(inv_2ss2)))
                dl = log_l[sy_src, sx_src] - log_l[sy_dst, sx_dst]
                wr = np.exp(-(dl * dl) * inv_2sr2)
                w = (ws * wr) * m_f[sy_src, sx_src]
                acc[sy_dst, sx_dst] += cur[sy_src, sx_src] * w[..., None]
                wsum[sy_dst, sx_dst] += w
        ok = valid_mask & (wsum > 1e-6)
        cur[ok] = acc[ok] / wsum[ok, None]
    return cur


def dilate_atlas_rgb(rgb: np.ndarray, valid_mask: np.ndarray, iterations: int = 14) -> np.ndarray:
    """Extend baked island edge colors outward into empty gutter pixels ONLY (never overwriting baked texels).
    Runs smooth weighted neighbor dilation for `iterations` pixels around every island edge, then fills
    any remaining empty gutter pixels across the entire atlas via nearest-valid Voronoi lookup so zero
    [0,0,0] black gutter texels remain to bleed into KTX2 blocks or lower mip levels."""
    out = rgb.copy()
    mask = valid_mask.copy()
    for _ in range(iterations):
        empty = ~mask
        if not np.any(empty):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            w = 1.0 if (dy == 0 or dx == 0) else 0.707
            sy_src = slice(max(0, -dy), out.shape[0] - max(0, dy))
            sx_src = slice(max(0, -dx), out.shape[1] - max(0, dx))
            sy_dst = slice(max(0, dy), out.shape[0] - max(0, -dy))
            sx_dst = slice(max(0, dx), out.shape[1] - max(0, -dx))
            m_n = mask[sy_src, sx_src]
            acc[sy_dst, sx_dst] += out[sy_src, sx_src] * (m_n[..., None] * w)
            cnt[sy_dst, sx_dst] += m_n * w
        fill = empty & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True

    if np.any(~mask) and np.any(mask):
        try:
            from scipy.ndimage import distance_transform_edt

            _, inds = distance_transform_edt(~mask, return_indices=True)
            empty = ~mask
            out[empty] = out[inds[0][empty], inds[1][empty]]
        except Exception:
            # Fallback: extra iterative passes if scipy is unavailable in Blender's Python
            for _ in range(64):
                empty = ~mask
                if not np.any(empty):
                    break
                acc = np.zeros_like(out)
                cnt = np.zeros(mask.shape, dtype=np.float32)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    sy_src = slice(max(0, -dy), out.shape[0] - max(0, dy))
                    sx_src = slice(max(0, -dx), out.shape[1] - max(0, dx))
                    sy_dst = slice(max(0, dy), out.shape[0] - max(0, -dy))
                    sx_dst = slice(max(0, dx), out.shape[1] - max(0, -dx))
                    m_n = mask[sy_src, sx_src]
                    acc[sy_dst, sx_dst] += out[sy_src, sx_src] * m_n[..., None]
                    cnt[sy_dst, sx_dst] += m_n
                fill = empty & (cnt > 0.0)
                if not np.any(fill):
                    break
                out[fill] = acc[fill] / cnt[fill, None]
                mask[fill] = True
    return out


def bake_pass_to_array(
    scene: bpy.types.Scene,
    static_objs: list[bpy.types.Object],
    bake_img: bpy.types.Image,
    tex_nodes: list[bpy.types.Node],
    bake_type: str,
    samples: int,
    margin_px: int = 0,
) -> np.ndarray:
    """Run a Cycles bake pass for all static_objs into bake_img and return top-down float32 (H, W, 3).
    Uses margin=0 during multi-object Cycles bake so no object's dilation can clobber adjacent islands;
    unified edge dilation is applied once afterward via dilate_atlas_rgb()."""
    res_w, res_h = bake_img.size[0], bake_img.size[1]
    # Clear float image to sentinel -1.0 in alpha? Use alpha=True so alpha=1 marks exact baked texels!
    init = np.zeros((res_h * res_w, 4), dtype=np.float32)
    bake_img.pixels.foreach_set(init.ravel())
    for tn in tex_nodes:
        tn.image = bake_img

    scene.cycles.samples = samples
    scene.render.bake.margin = margin_px
    try:
        scene.render.bake.margin_type = "EXTEND"
    except Exception:
        pass
    scene.render.bake.use_clear = False
    scene.render.bake.use_selected_to_active = False

    if bake_type == "DIFFUSE":
        scene.render.bake.use_pass_direct = True
        scene.render.bake.use_pass_indirect = True
        scene.render.bake.use_pass_color = False
    elif bake_type == "AO":
        pass

    bpy.ops.object.select_all(action="DESELECT")
    for obj in static_objs:
        obj.select_set(True)
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap_Lightmap"]
        obj.data.uv_layers[0].active_render = True
    bpy.context.view_layer.objects.active = static_objs[0]

    t0 = time.time()
    bpy.ops.object.bake(type=bake_type)
    dt = time.time() - t0
    print(f"[bake] Cycles {bake_type} bake ({res_w}x{res_h}, {samples} spp) done in {dt:.1f}s")

    buf = np.empty(res_w * res_h * 4, dtype=np.float32)
    bake_img.pixels.foreach_get(buf)
    # Flip vertically (Blender bottom-up -> image top-down) and return RGBA
    arr = buf.reshape(res_h, res_w, 4)[::-1, :, :].copy()
    arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=0.0)
    return arr


def bake_irradiance_probes(
    scene: bpy.types.Scene,
    probe_cfg: dict,
    exposure_scale: float,
) -> dict:
    """Bake a 3D grid of Cycles panoramic irradiance probes -> Three.js L2 SH coefficients in glTF Y-up."""
    bmin_b = probe_cfg["bounds_min_b"]
    bmax_b = probe_cfg["bounds_max_b"]
    res_b = probe_cfg["resolution_b"]  # [nx_b, ny_b, nz_b]
    samples = int(probe_cfg.get("samples_per_probe", 32))
    pw = int(probe_cfg.get("pano_width", 64))
    ph = int(probe_cfg.get("pano_height", 32))

    # Convert bounds & resolution to glTF Y-up:
    #   x_gl = x_b  (nx_gl = nx_b)
    #   y_gl = z_b  (ny_gl = nz_b)
    #   z_gl = -y_b (nz_gl = ny_b)
    bmin_gl, bmax_gl = blender_to_gltf_bounds(bmin_b, bmax_b)
    nx, ny, nz = int(res_b[0]), int(res_b[2]), int(res_b[1])
    total = nx * ny * nz

    # Configure probe panoramic camera
    cam_data = bpy.data.cameras.new("WP22_ProbeCam")
    cam_data.type = "PANO"
    cam_data.panorama_type = "EQUIRECTANGULAR"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 250.0
    cam_obj = bpy.data.objects.new("WP22_ProbeCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.rotation_euler = (math.pi / 2.0, 0.0, 0.0)

    # CRITICAL: Enable visible_camera on bake lights while rendering panoramic irradiance probes so
    # probes capture BOTH direct light (warm festoon lamps + cool window daylight) AND indirect bounce!
    light_col = bpy.data.collections.get("WP22_BakeLights")
    prev_vis: dict[str, bool] = {}
    if light_col:
        for lo in light_col.objects:
            prev_vis[lo.name] = lo.visible_camera
            lo.visible_camera = True

    prev_cam = scene.camera
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y
    prev_fmt = scene.render.image_settings.file_format
    prev_depth = scene.render.image_settings.color_depth
    prev_denoise = scene.cycles.use_denoising
    prev_samples = scene.cycles.samples

    scene.camera = cam_obj
    scene.render.resolution_x = pw
    scene.render.resolution_y = ph
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False  # SH projection averages thousands of pixels natively

    t0 = time.time()
    # Store probes in LightProbeGridWebGL flat order: index = ix + nx * (iy + ny * iz)
    grid_coeffs = np.zeros((nz, ny, nx, 9, 3), dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        exr_path = Path(td) / "probe.exr"
        scene.render.filepath = str(exr_path)
        count = 0
        for iz in range(nz):
            fz = (iz + 0.5) / nz
            z_gl = bmin_gl[2] + (bmax_gl[2] - bmin_gl[2]) * fz
            y_b = -z_gl
            for iy in range(ny):
                fy = (iy + 0.5) / ny
                y_gl = bmin_gl[1] + (bmax_gl[1] - bmin_gl[1]) * fy
                z_b = y_gl
                for ix in range(nx):
                    fx = (ix + 0.5) / nx
                    x_gl = bmin_gl[0] + (bmax_gl[0] - bmin_gl[0]) * fx
                    x_b = x_gl

                    cam_obj.location = (x_b, y_b, z_b)
                    bpy.ops.render.render(write_still=True)

                    img = bpy.data.images.load(str(exr_path))
                    buf = np.empty(pw * ph * 4, dtype=np.float32)
                    img.pixels.foreach_get(buf)
                    bpy.data.images.remove(img)

                    rgb = buf.reshape(ph, pw, 4)[..., :3] * exposure_scale
                    coeffs = dering_sh(project_equirect_to_sh(rgb, clamp_max=250.0))
                    grid_coeffs[iz, iy, ix] = coeffs
                    count += 1

    # Restore light camera visibility
    if light_col:
        for lo in light_col.objects:
            if lo.name in prev_vis:
                lo.visible_camera = prev_vis[lo.name]

    # Auto-infill any occluded probes that landed inside solid geometry (DC energy < 2% of median)
    dc_energy = grid_coeffs[..., 0, :].mean(axis=-1)  # (nz, ny, nx)
    pos_dc = dc_energy[dc_energy > 1e-4]
    thresh = 0.02 * float(np.median(pos_dc)) if pos_dc.size else 1e-4
    valid = dc_energy >= thresh
    infilled = 0
    for _ in range(max(nx, ny, nz)):
        if np.all(valid):
            break
        nxt_grid = grid_coeffs.copy()
        nxt_valid = valid.copy()
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    if valid[iz, iy, ix]:
                        continue
                    nbrs = []
                    for dz, dy, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                        jz, jy, jx = iz + dz, iy + dy, ix + dx
                        if 0 <= jz < nz and 0 <= jy < ny and 0 <= jx < nx and valid[jz, jy, jx]:
                            nbrs.append(grid_coeffs[jz, jy, jx])
                    if nbrs:
                        nxt_grid[iz, iy, ix] = np.mean(nbrs, axis=0)
                        nxt_valid[iz, iy, ix] = True
                        infilled += 1
        grid_coeffs = nxt_grid
        valid = nxt_valid

    dt = time.time() - t0
    print(f"[bake] Baked {count} irradiance probes ({nx}x{ny}x{nz}, {pw}x{ph}, {samples} spp, infilled={infilled}) in {dt:.1f}s")

    probes_sh: list[list[list[float]]] = []
    all_coeffs = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                c = grid_coeffs[iz, iy, ix]
                all_coeffs.append(c)
                probes_sh.append([[round(float(v), 5) for v in row] for row in c])

    # Restore scene render settings & remove probe camera
    scene.camera = prev_cam
    scene.render.resolution_x = prev_rx
    scene.render.resolution_y = prev_ry
    scene.render.image_settings.file_format = prev_fmt
    scene.render.image_settings.color_depth = prev_depth
    scene.cycles.use_denoising = prev_denoise
    scene.cycles.samples = prev_samples
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)

    avg = np.mean(np.stack(all_coeffs, axis=0), axis=0)
    # Sample representative directions at average SH for quick diagnostic readout
    diag_up = sh_irradiance_threejs(np.array([0.0, 1.0, 0.0]), avg) / math.pi
    diag_dn = sh_irradiance_threejs(np.array([0.0, -1.0, 0.0]), avg) / math.pi
    diag_nw = sh_irradiance_threejs(np.array([-0.707, 0.0, -0.707]), avg) / math.pi
    diag_se = sh_irradiance_threejs(np.array([0.707, 0.0, 0.707]), avg) / math.pi
    print(
        f"[bake] Avg probe irradiance/pi: +Y(up)={diag_up.round(3)} -Y(floor bounce)={diag_dn.round(3)} "
        f"NW(windows)={diag_nw.round(3)} SE(warm lamps)={diag_se.round(3)}"
    )

    return {
        "version": 1,
        "coord_space": "gltf_y_up",
        "sh_convention": "threejs_sh3_l2_radiance",
        "sh_bands": 9,
        "index_order": "ix + nx * (iy + ny * iz)",
        "cell_centered": True,
        "bounds_min": [round(v, 4) for v in bmin_gl],
        "bounds_max": [round(v, 4) for v in bmax_gl],
        "resolution": [nx, ny, nz],
        "probe_count": total,
        "average_sh": [[round(float(v), 5) for v in row] for row in avg],
        "probes": probes_sh,
        "diagnostics_irradiance_div_pi": {
            "up_pos_y": [round(float(v), 4) for v in diag_up],
            "down_neg_y": [round(float(v), 4) for v in diag_dn],
            "nw_windows": [round(float(v), 4) for v in diag_nw],
            "se_lamps": [round(float(v), 4) for v in diag_se],
        },
    }


def trilinear_probe_sh(probes_doc: dict, pos_gl: np.ndarray) -> np.ndarray:
    """Trilinearly sample SH coefficients (9, 3) from probes_doc at glTF Y-up world position."""
    bmin = np.array(probes_doc["bounds_min"], dtype=np.float64)
    bmax = np.array(probes_doc["bounds_max"], dtype=np.float64)
    nx, ny, nz = probes_doc["resolution"]
    u = (pos_gl - bmin) / np.maximum(bmax - bmin, 1e-6)
    gx = np.clip(u[0] * nx - 0.5, 0.0, nx - 1.0001)
    gy = np.clip(u[1] * ny - 0.5, 0.0, ny - 1.0001)
    gz = np.clip(u[2] * nz - 0.5, 0.0, nz - 1.0001)
    x0, y0, z0 = int(math.floor(gx)), int(math.floor(gy)), int(math.floor(gz))
    x1, y1, z1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1), min(z0 + 1, nz - 1)
    fx, fy, fz = gx - x0, gy - y0, gz - z0

    def get(ix: int, iy: int, iz: int) -> np.ndarray:
        return np.array(probes_doc["probes"][ix + nx * (iy + ny * iz)], dtype=np.float64)

    c000, c100 = get(x0, y0, z0), get(x1, y0, z0)
    c010, c110 = get(x0, y1, z0), get(x1, y1, z0)
    c001, c101 = get(x0, y0, z1), get(x1, y0, z1)
    c011, c111 = get(x0, y1, z1), get(x1, y1, z1)
    c00 = c000 * (1 - fx) + c100 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


def build_sh_eval_nodegroup(coeffs: np.ndarray) -> bpy.types.NodeTree:
    """Create a Blender shader node group evaluating exact Three.js shGetIrradianceAt(N_gl, coeffs) / pi
    from world-space shading normal so we can render the EXACT zero-live-lights phone preview!"""
    ng = bpy.data.node_groups.new("WP22_SH_Irradiance", "ShaderNodeTree")
    ng.interface.new_socket(name="IrradianceDivPi", in_out="OUTPUT", socket_type="NodeSocketColor")
    n_out = ng.nodes.new("NodeGroupOutput")

    geom = ng.nodes.new("ShaderNodeNewGeometry")
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    ng.links.new(geom.outputs["Normal"], sep.inputs["Vector"])

    # Convert Blender normal (xb, yb, zb) -> glTF normal (x=xb, y=zb, z=-yb)
    inv_y = ng.nodes.new("ShaderNodeMath"); inv_y.operation = "MULTIPLY"; inv_y.inputs[1].default_value = -1.0
    ng.links.new(sep.outputs["Y"], inv_y.inputs[0])

    sx = sep.outputs["X"]
    sy = sep.outputs["Z"]
    sz = inv_y.outputs["Value"]

    def math_op(op, a, b=None):
        n = ng.nodes.new("ShaderNodeMath"); n.operation = op
        if isinstance(a, (int, float)):
            n.inputs[0].default_value = float(a)
        else:
            ng.links.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, (int, float)):
                n.inputs[1].default_value = float(b)
            else:
                ng.links.new(b, n.inputs[1])
        return n.outputs["Value"]

    def vec_scale(rgb_vec, scalar_sock):
        n = ng.nodes.new("ShaderNodeVectorMath"); n.operation = "SCALE"
        n.inputs[0].default_value = tuple(float(v) for v in rgb_vec)
        if isinstance(scalar_sock, (int, float)):
            n.inputs["Scale"].default_value = float(scalar_sock)
        else:
            ng.links.new(scalar_sock, n.inputs["Scale"])
        return n.outputs["Vector"]

    def vec_add(a, b):
        n = ng.nodes.new("ShaderNodeVectorMath"); n.operation = "ADD"
        ng.links.new(a, n.inputs[0])
        ng.links.new(b, n.inputs[1])
        return n.outputs["Vector"]

    inv_pi = 1.0 / math.pi
    c = coeffs * inv_pi  # divide irradiance by pi for Lambertian BRDF

    xy = math_op("MULTIPLY", sx, sy)
    yz = math_op("MULTIPLY", sy, sz)
    xz = math_op("MULTIPLY", sx, sz)
    xx = math_op("MULTIPLY", sx, sx)
    yy = math_op("MULTIPLY", sy, sy)
    zz = math_op("MULTIPLY", sz, sz)

    t0 = vec_scale(c[0], 0.886227)
    t1 = vec_scale(c[1], math_op("MULTIPLY", sy, 2.0 * 0.511664))
    t2 = vec_scale(c[2], math_op("MULTIPLY", sz, 2.0 * 0.511664))
    t3 = vec_scale(c[3], math_op("MULTIPLY", sx, 2.0 * 0.511664))
    t4 = vec_scale(c[4], math_op("MULTIPLY", xy, 2.0 * 0.429043))
    t5 = vec_scale(c[5], math_op("MULTIPLY", yz, 2.0 * 0.429043))
    t6 = vec_scale(c[6], math_op("SUBTRACT", math_op("MULTIPLY", zz, 0.743125), 0.247708))
    t7 = vec_scale(c[7], math_op("MULTIPLY", xz, 2.0 * 0.429043))
    t8 = vec_scale(c[8], math_op("MULTIPLY", math_op("SUBTRACT", xx, yy), 0.429043))

    acc = t0
    for term in (t1, t2, t3, t4, t5, t6, t7, t8):
        acc = vec_add(acc, term)

    vmax = ng.nodes.new("ShaderNodeVectorMath"); vmax.operation = "MAXIMUM"
    vmax.inputs[1].default_value = (0.0, 0.0, 0.0)
    ng.links.new(acc, vmax.inputs[0])
    ng.links.new(vmax.outputs["Vector"], n_out.inputs["IrradianceDivPi"])
    return ng


def rodrigues_matrix(rvec: np.ndarray) -> np.ndarray:
    """Convert OpenCV Rodrigues rotation vector (3,) to 3x3 rotation matrix without cv2."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rvec / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def cam_R_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """World-to-camera rotation matrix matching blender/camera_match.py (-Z forward, +Y up, +X right)."""
    yb = math.radians(yaw_deg)
    pt = math.radians(pitch_deg)
    rl = math.radians(roll_deg)
    fwd = np.array([math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt)], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right0 = np.cross(fwd, world_up)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    c, s = math.cos(rl), math.sin(rl)
    right = c * right0 + s * up0
    up = -s * right0 + c * up0
    return np.vstack([right, up, -fwd])


def configure_reference_camera(
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    rcfg: dict,
) -> tuple[int, int, str | None, str | None, dict]:
    """Configure Blender camera from solved OpenCV cameras.json, match_cameras.json, or manual pose.
    Returns: (render_w, render_h, resolved_ref_image_path, ref_label, pose_meta_for_rig).
    """
    source = rcfg.get("source", "manual")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = float(rcfg.get("sensor_width_mm", 36.0))
    cam_data.clip_start = float(rcfg.get("clip_start", 0.05))
    cam_data.clip_end = float(rcfg.get("clip_end", 500.0))
    pose_meta: dict = {}

    if source == "opencv_cameras":
        cam_file = (REPO_ROOT / rcfg["opencv_cameras_file"]).resolve()
        doc = json.loads(cam_file.read_text())
        req_frame = rcfg.get("frame", doc.get("referenceFrame"))
        entry = next((f for f in doc["frames"] if f["frame"] == req_frame), doc["frames"][0])
        K = np.array(doc["K"], dtype=np.float64)
        src_w, src_h = int(doc["width"]), int(doc["height"])
        rvec = np.array(entry["rvec"], dtype=np.float64)
        tvec = np.array(entry["tvec"], dtype=np.float64)
        R_cv = rodrigues_matrix(rvec)
        # OpenCV (+X right, +Y down, +Z forward) -> Blender (+X right, +Y up, -Z forward)
        C_world = -R_cv.T @ tvec
        R_cw_bl = R_cv.T @ np.diag([1.0, -1.0, -1.0])
        cam_obj.matrix_world = Matrix(
            (
                (R_cw_bl[0, 0], R_cw_bl[0, 1], R_cw_bl[0, 2], C_world[0]),
                (R_cw_bl[1, 0], R_cw_bl[1, 1], R_cw_bl[1, 2], C_world[1]),
                (R_cw_bl[2, 0], R_cw_bl[2, 1], R_cw_bl[2, 2], C_world[2]),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        cam_data.lens = float(K[0, 0] * (cam_data.sensor_width / src_w))
        cam_data.shift_x = float((src_w * 0.5 - K[0, 2]) / src_w)
        cam_data.shift_y = float((K[1, 2] - src_h * 0.5) / src_w)
        rw = int(rcfg.get("width", 1280))
        rh = int(round(rw * (src_h / src_w)))
        ref_img = str((REPO_ROOT / entry["file_rel"]).resolve()) if "file_rel" in entry else str((cam_file.parent / entry["file"]).resolve())
        ref_label = f"Footage {doc.get('clip', 'footage')} f{entry['frame']} (solved pose, RMS {entry.get('rms_px_4k', entry.get('rmsPx', 0)):.1f}px)"
        pose_meta["camera_source"] = f"opencv:{cam_file.name}:f{entry['frame']}"
        pose_meta["camera_pos_b"] = [round(float(v), 3) for v in C_world]
        pose_meta["lens_mm"] = round(cam_data.lens, 3)
        if "runner_spindle_deg" in entry:
            pose_meta["runner_spindle_deg"] = float(entry["runner_spindle_deg"])
        elif "runner_spindle_deg" in rcfg:
            pose_meta["runner_spindle_deg"] = float(rcfg["runner_spindle_deg"])
        if "runner_spindle_part" in rcfg:
            pose_meta["runner_spindle_part"] = str(rcfg["runner_spindle_part"])
        elif "front_runner" in entry:
            pose_meta["runner_spindle_part"] = "part:spindle-s" if "-s-" in str(entry["front_runner"]) else "part:spindle-n"
        print(f"[bake] Solved OpenCV camera ({doc.get('clip')} f{entry['frame']}): pos={pose_meta['camera_pos_b']}, lens={pose_meta['lens_mm']}mm")
        return rw, rh, ref_img, ref_label, pose_meta

    if source == "match_cameras":
        cam_file = (REPO_ROOT / rcfg["match_cameras_file"]).resolve()
        doc = json.loads(cam_file.read_text())
        key = str(rcfg["key"])
        c = doc[key]
        R_wc = cam_R_from_ypr(*c["ypr"])
        R_cw = R_wc.T
        pos = c["pos"]
        cam_obj.matrix_world = Matrix(
            (
                (R_cw[0, 0], R_cw[0, 1], R_cw[0, 2], pos[0]),
                (R_cw[1, 0], R_cw[1, 1], R_cw[1, 2], pos[1]),
                (R_cw[2, 0], R_cw[2, 1], R_cw[2, 2], pos[2]),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        cam_data.lens = float(c["f_mm"])
        cam_data.clip_start = float(rcfg.get("clip_start", 0.05 if "file_rel" in c else 0.5))
        cam_data.clip_end = 1000.0
        rw = int(rcfg.get("width", 1200))
        if "height" in rcfg:
            rh = int(rcfg["height"])
        elif "width" in c and "height" in c:
            rh = int(round(rw * (float(c["height"]) / float(c["width"]))))
        else:
            rh = 900
        if "file_rel" in c:
            ref_img = str((REPO_ROOT / c["file_rel"]).resolve())
            fname = Path(c["file_rel"]).name
        else:
            ref_img = str((REPO_ROOT / "data/capture-2026-11-30" / c["file"]).resolve())
            fname = c["file"]
        ref_label = f"Footage {fname} (solved pose, RMS {c.get('rms_px', 0):.1f}px)"
        pose_meta["camera_source"] = f"match_cameras:{key}"
        if "cap_yaw_deg" in c:
            pose_meta["cap_yaw_deg"] = float(c["cap_yaw_deg"])
        if "sail_roll_deg" in c:
            pose_meta["sail_roll_deg"] = float(c["sail_roll_deg"])
        if "runner_spindle_deg" in rcfg:
            pose_meta["runner_spindle_deg"] = float(rcfg["runner_spindle_deg"])
        if "runner_spindle_part" in rcfg:
            pose_meta["runner_spindle_part"] = str(rcfg["runner_spindle_part"])
        elif "front_runner" in c:
            pose_meta["runner_spindle_part"] = "part:spindle-s" if "-s-" in str(c["front_runner"]) else "part:spindle-n"
        pose_meta["camera_pos_b"] = [round(float(v), 3) for v in pos]
        pose_meta["lens_mm"] = round(cam_data.lens, 3)
        print(f"[bake] Solved match_cameras ({fname}, key={key}): pos={pose_meta['camera_pos_b']}, lens={pose_meta['lens_mm']}mm")
        return rw, rh, ref_img, ref_label, pose_meta

    # Manual camera fallback
    pos = Vector(rcfg["position_b"])
    tgt = Vector(rcfg["target_b"])
    cam_obj.location = pos
    cam_obj.rotation_euler = (tgt - pos).normalized().to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = float(rcfg["focal_length_mm"])
    rw = int(rcfg.get("width", 1280))
    rh = int(rcfg.get("height", 720))
    ref_label = rcfg.get("ref_label")
    pose_meta["camera_source"] = "manual"
    pose_meta["camera_pos_b"] = [round(float(v), 3) for v in pos]
    pose_meta["lens_mm"] = round(cam_data.lens, 3)
    return rw, rh, None, ref_label, pose_meta


def apply_tone_mapping(
    scene: bpy.types.Scene,
    preset: dict,
    exposure_scale: float = 1.0,
) -> tuple[str, float, float]:
    """Configure Blender color management to match Three.js toneMapping & toneMappingExposure from lighting.json.

    Supports both Khronos PBR Neutral ("Neutral" / "NeutralToneMapping") and AgX ("AgX").
    Returns (view_transform_name, base_ev, calibrated_ev).
    """
    tjs = preset.get("threejs", {})
    tm = str(tjs.get("toneMapping", "Neutral"))
    tm_exp = float(tjs.get("toneMappingExposure", 1.0))
    if "neutral" in tm.lower():
        vt = "Khronos PBR Neutral"
        scene.view_settings.view_transform = vt
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
    else:
        vt = "AgX"
        scene.view_settings.view_transform = vt
        try:
            scene.view_settings.look = "AgX - Base Contrast"
        except Exception:
            pass
    base_ev = math.log2(max(tm_exp, 1e-4))
    cal_ev = base_ev + math.log2(max(float(exposure_scale), 1e-4))
    scene.view_settings.exposure = cal_ev
    return vt, base_ev, cal_ev


def render_reference_and_baked_preview(
    scene: bpy.types.Scene,
    area_id: str,
    area_cfg: dict,
    preset: dict,
    static_objs: list[bpy.types.Object],
    moving_objs: list[bpy.types.Object],
    lightmap_png_1k: Path,
    hdr_scale: float,
    exposure_scale: float,
    probes_doc: dict | None,
    review_dir: Path,
) -> dict:
    """Render camera-matched reference views:
      1) Cycles path-traced reference (live HDRI + portals + lamps, AgX)
      2) Zero-live-lights baked preview (static = albedo * 1K lightmap, moving = albedo * SH probe, AgX)
    """
    rcfg = area_cfg.get("reference_camera")
    if not rcfg:
        return {}
    review_dir.mkdir(parents=True, exist_ok=True)

    # Create & configure camera (solved OpenCV, solved match_cameras, or manual)
    cam_data = bpy.data.cameras.new("WP22_RefCam")
    cam_obj = bpy.data.objects.new("WP22_RefCam", cam_data)
    scene.collection.objects.link(cam_obj)
    rw, rh, solved_ref_img, ref_label, pose_meta = configure_reference_camera(cam_obj, cam_data, rcfg)
    scene.camera = cam_obj

    # Apply temporary rig poses for photo-matched reference renders, restoring afterwards
    # (glTF imports nodes in QUATERNION mode, so always rotate via matrix_basis @ Matrix.Rotation!)
    saved_transforms: list[tuple[bpy.types.Object, Matrix]] = []
    sp_part = pose_meta.get("runner_spindle_part", rcfg.get("runner_spindle_part", "part:spindle-s"))
    spindle = bpy.data.objects.get(sp_part)
    sp_deg = pose_meta.get("runner_spindle_deg", rcfg.get("runner_spindle_deg"))
    if spindle and sp_deg is not None:
        saved_transforms.append((spindle, spindle.matrix_basis.copy()))
        spindle.matrix_basis = spindle.matrix_basis @ Matrix.Rotation(math.radians(float(sp_deg)), 4, "Z")
    cap_obj = bpy.data.objects.get("part:cap")
    ws_obj = bpy.data.objects.get("part:windshaft")
    if cap_obj and "cap_yaw_deg" in pose_meta:
        saved_transforms.append((cap_obj, cap_obj.matrix_basis.copy()))
        cap_obj.matrix_basis = cap_obj.matrix_basis @ Matrix.Rotation(math.radians(pose_meta["cap_yaw_deg"]), 4, "Z")
    if ws_obj and "sail_roll_deg" in pose_meta:
        saved_transforms.append((ws_obj, ws_obj.matrix_basis.copy()))
        ws_obj.matrix_basis = ws_obj.matrix_basis @ Matrix.Rotation(math.radians(pose_meta["sail_roll_deg"]), 4, "Z")
    bpy.context.view_layer.update()

    scene.render.resolution_x = rw
    scene.render.resolution_y = rh
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    view_transform, threejs_base_ev, cal_ev = apply_tone_mapping(scene, preset, exposure_scale=exposure_scale)
    print(
        f"[bake] Color management: {view_transform} (Three.js toneMapping={preset['threejs'].get('toneMapping')}, "
        f"exp={preset['threejs'].get('toneMappingExposure')}, base_ev={threejs_base_ev:+.3f}, cal_ev={cal_ev:+.3f})"
    )

    # 1) Full Cycles path-traced ground truth (with moving parts visible and TEXCOORD_0 active_render!)
    for obj in static_objs:
        if len(obj.data.uv_layers) > 0:
            obj.data.uv_layers[0].active_render = True
            obj.data.uv_layers.active_index = 0
    for m in moving_objs:
        m.hide_render = False
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    ref_out = review_dir / f"{area_id}_cycles_ref.png"
    scene.render.filepath = str(ref_out)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[bake] Rendered Cycles reference -> {ref_out} ({time.time()-t0:.1f}s)")

    # 2) Zero-live-lights baked preview (Phone 1K lightmap + SH light probe reconstruction!)
    lm_img = bpy.data.images.load(str(lightmap_png_1k), check_existing=True)
    lm_img.colorspace_settings.name = "sRGB"
    static_set = {o.name for o in static_objs}
    moving_set = {o.name for o in moving_objs}
    avg_sh = np.array(probes_doc["average_sh"], dtype=np.float64) if probes_doc else None

    saved_preview_mats: dict[str, list[bpy.types.Material | None]] = {}
    preview_mats: list[bpy.types.Material] = []
    preview_groups: list[bpy.types.NodeTree] = []

    all_visible_meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
    for obj in all_visible_meshes:
        saved_preview_mats[obj.name] = [s.material for s in obj.material_slots]
        is_static = obj.name in static_set
        is_moving = obj.name in moving_set
        obj_center_b = obj.matrix_world @ (sum((Vector(c) for c in obj.bound_box), Vector()) / 8.0)
        obj_center_gl = blender_to_gltf_vec(np.array([obj_center_b.x, obj_center_b.y, obj_center_b.z]))
        if is_moving and probes_doc:
            sh_coeffs = trilinear_probe_sh(probes_doc, obj_center_gl)
        elif (not is_static) and avg_sh is not None:
            # Non-lightmapped backdrop meshes (e.g. ground/water in exterior preview) use average area SH
            sh_coeffs = avg_sh
        else:
            sh_coeffs = None

        for idx, slot in enumerate(obj.material_slots):
            if slot.material is None:
                continue
            pm = slot.material.copy()
            pm.name = f"__preview_{obj.name}_{idx}"
            pm.use_nodes = True
            preview_mats.append(pm)
            nt = pm.node_tree
            out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if out_node and bsdf:
                bc_inp = bsdf.inputs["Base Color"]
                em = nt.nodes.new("ShaderNodeEmission")
                mul = nt.nodes.new("ShaderNodeMix")
                mul.data_type = "RGBA"
                mul.blend_type = "MULTIPLY"
                mul.inputs["Factor"].default_value = 1.0
                if bc_inp.is_linked:
                    nt.links.new(bc_inp.links[0].from_socket, mul.inputs[6])
                else:
                    mul.inputs[6].default_value = tuple(bc_inp.default_value)

                if is_static:
                    uv_n = nt.nodes.new("ShaderNodeUVMap")
                    uv_n.uv_map = "UVMap_Lightmap"
                    tex_n = nt.nodes.new("ShaderNodeTexImage")
                    tex_n.image = lm_img
                    nt.links.new(uv_n.outputs["UV"], tex_n.inputs["Vector"])
                    nt.links.new(tex_n.outputs["Color"], mul.inputs[7])
                    em.inputs["Strength"].default_value = float(hdr_scale)
                elif sh_coeffs is not None:
                    ng = build_sh_eval_nodegroup(sh_coeffs)
                    preview_groups.append(ng)
                    gn = nt.nodes.new("ShaderNodeGroup")
                    gn.node_tree = ng
                    nt.links.new(gn.outputs["IrradianceDivPi"], mul.inputs[7])
                    em.inputs["Strength"].default_value = 1.0
                else:
                    mul.inputs[7].default_value = (0.3, 0.3, 0.3, 1.0)
                    em.inputs["Strength"].default_value = 1.0

                nt.links.new(mul.outputs[2], em.inputs["Color"])
                nt.links.new(em.outputs["Emission"], out_node.inputs["Surface"])
            obj.material_slots[idx].material = pm

    # Baked lightmap & SH already incorporate exposure_scale; keep view_transform at base Three.js exposure
    scene.view_settings.exposure = threejs_base_ev
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    baked_out = review_dir / f"{area_id}_baked_preview.png"
    scene.render.filepath = str(baked_out)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[bake] Rendered zero-live-lights baked preview -> {baked_out} ({time.time()-t0:.1f}s)")

    # Restore preview materials, rig transforms, and remove temp camera
    restore_materials(saved_preview_mats, preview_mats)
    for ng in preview_groups:
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
    for obj, mat_b in saved_transforms:
        obj.matrix_basis = mat_b
    bpy.context.view_layer.update()
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)

    return {
        "cycles_ref_png": str(ref_out),
        "baked_preview_png": str(baked_out),
        "solved_ref_image": solved_ref_img,
        "ref_label": ref_label,
        "view_transform": view_transform,
        "base_exposure_ev": round(threejs_base_ev, 4),
        "calibrated_exposure_ev": round(cal_ev, 4),
        **pose_meta,
    }


def main() -> None:
    global REPO_ROOT
    args = parse_args()
    if args.verify_sh_axes:
        verify_cycles_sh_axes()
        return

    if args.project_root:
        REPO_ROOT = Path(args.project_root).resolve()

    t_start = time.time()
    cfg_all = json.loads(Path(args.config).read_text())
    if args.area not in cfg_all["areas"]:
        raise SystemExit(f"Unknown area '{args.area}'. Available: {list(cfg_all['areas'].keys())}")
    area_cfg = cfg_all["areas"][args.area]
    bake_cfg = area_cfg["bake"]

    glb_in = Path(args.glb).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_diff = args.samples if args.samples is not None else int(bake_cfg.get("samples_diffuse", 128))
    samples_ao = args.ao_samples if args.ao_samples is not None else int(bake_cfg.get("samples_ao", 64))
    ao_dist = float(bake_cfg.get("ao_distance_m", 1.25))
    ao_blend = float(bake_cfg.get("ao_blend", 0.22))
    margin_2k = int(bake_cfg.get("margin_px_2k", 16))
    pack_margin = float(bake_cfg.get("uv_pack_margin", 0.005))
    exposure_scale = float(args.exposure_scale if args.exposure_scale is not None else bake_cfg.get("exposure_scale", 1.0))

    # 1. Clean scene & import GLB
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[bake] Importing {glb_in} ...")
    bpy.ops.import_scene.gltf(filepath=str(glb_in))
    sc = bpy.context.scene

    # 2. Configure Cycles Metal GPU & real 30 Nov overcast HDRI world
    device_mode = configure_cycles_metal(sc, samples=samples_diff, max_bounces=8)
    lighting_json = REPO_ROOT / cfg_all["lighting_preset_file"]
    preset_id = args.preset or cfg_all["default_preset"]
    preset = setup_world_hdri(sc, lighting_json, preset_id)

    # 3. Build lightmap UVs (TEXCOORD_1) on static objects (and their obj:* children)
    static_objs, static_part_names, uv_stats = build_lightmap_uvs(area_cfg["static_objects"], pack_margin=pack_margin)
    moving_objs = find_mesh_objects(area_cfg.get("moving_objects", []))

    # 4. Add window portals & warm interior mill lamps (plus scaled neighboring area lights for seamless transitions)
    lights_info = setup_area_lights(sc, area_cfg, all_areas=cfg_all["areas"])

    # 5. Hide moving objects so static lightmaps & irradiance probes have ZERO frozen ghost shadows
    for m in moving_objs:
        m.hide_render = True

    res_2k = int(args.res_desktop)
    res_1k = int(args.res_phone)

    if args.only_probes:
        manifest_path = out_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        probes_doc = None
        probes_bytes = 0
        if "probe_volume" in area_cfg:
            probes_doc = bake_irradiance_probes(sc, area_cfg["probe_volume"], exposure_scale=exposure_scale)
            probes_path = out_dir / "probes.json"
            probes_path.write_text(json.dumps(probes_doc, separators=(",", ":")) + "\n")
            probes_bytes = probes_path.stat().st_size
            print(f"[bake] Wrote {probes_path.name} ({probes_bytes/1024:.1f} KB)")
        review_info = {}
        png_1k_existing = out_dir / "lightmap_1k.png"
        if args.review_dir and png_1k_existing.exists():
            hdr_scale = float(manifest.get("lightmap", {}).get("hdr_scale", 1.0))
            review_info = render_reference_and_baked_preview(
                sc, args.area, area_cfg, preset, static_objs, moving_objs,
                png_1k_existing, hdr_scale, exposure_scale, probes_doc,
                Path(args.review_dir).resolve(),
            )
        if probes_doc:
            rel_base = f"bake/{args.area}"
            manifest["probes"] = {
                "url": f"{rel_base}/probes.json",
                "bytes": probes_bytes,
                "coord_space": "gltf_y_up",
                "sh_convention": "threejs_sh3_l2_radiance",
                "bounds_min": probes_doc["bounds_min"],
                "bounds_max": probes_doc["bounds_max"],
                "resolution": probes_doc["resolution"],
                "probe_count": probes_doc["probe_count"],
            }
        if review_info:
            manifest["review"] = review_info
        if manifest:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[bake] DONE --only-probes area='{args.area}' in {time.time()-t_start:.1f}s")
        return

    # 6. Prepare temporary bake materials (preserving original materials for GLB export!)
    bake_img = bpy.data.images.new(f"WP22_Bake_{args.area}", width=res_2k, height=res_2k, alpha=True, float_buffer=True)
    bake_img.colorspace_settings.name = "Linear Rec.709"

    all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    orig_mats, temp_mats, tex_nodes, glass_slots = prepare_temp_bake_materials(static_objs, all_meshes, bake_cfg, bake_img)

    # 7. Bake DIFFUSE (direct + indirect irradiance/pi) and AO with margin=0, then run unified gutter dilation
    diff_rgba = bake_pass_to_array(sc, static_objs, bake_img, tex_nodes, "DIFFUSE", samples_diff, margin_px=0)
    if hasattr(sc.world, "light_settings") and hasattr(sc.world.light_settings, "distance"):
        sc.world.light_settings.distance = ao_dist
    elif hasattr(sc.cycles, "fast_gi_distance"):
        sc.cycles.fast_gi_distance = ao_dist
    ao_rgba = bake_pass_to_array(sc, static_objs, bake_img, tex_nodes, "AO", samples_ao, margin_px=0)

    diff_lin = np.maximum(diff_rgba[..., :3], 0.0)
    ao_lin = np.maximum(ao_rgba[..., :3], 0.0)
    # Exact baked-texel mask from Cycles alpha channel (alpha == 1.0 wherever any static triangle rasterized!)
    valid_mask = (diff_rgba[..., 3] > 0.5) | (ao_rgba[..., 3] > 0.5)

    # Blend subtle crevice AO into irradiance and apply exposure calibration
    ao_scalar = np.clip(ao_lin.mean(axis=-1, keepdims=True), 0.0, 1.0)
    combined_raw = diff_lin * ((1.0 - ao_blend) + ao_blend * ao_scalar) * exposure_scale

    # Clear architectural window-glass panes (e.g. window-glass/clear on Red Room viewing windows):
    # exclude from bilateral filter against opaque walls and set to exact neutral 1.0 (zero lightmap darkening).
    glass_mask = rasterize_glass_uv_mask(static_objs, glass_slots, res_2k)
    opaque_valid_mask = valid_mask & (~glass_mask)

    # Edge-preserving masked bilateral denoise in linear HDR space (crushes Cycles Monte-Carlo speckle
    # on smooth plaster/walls without crossing UV island seams or softening shadow boundaries)
    if bake_cfg.get("denoise_bilateral", True):
        t_dn = time.time()
        combined_raw = denoise_atlas_bilateral(
            combined_raw,
            opaque_valid_mask,
            radius=int(bake_cfg.get("denoise_radius", 5)),
            sigma_s=float(bake_cfg.get("denoise_sigma_s", 3.0)),
            sigma_r=float(bake_cfg.get("denoise_sigma_r", 0.35)),
            passes=int(bake_cfg.get("denoise_passes", 2)),
        )
        print(f"[bake] Masked bilateral lightmap denoise done in {time.time()-t_dn:.2f}s")

    if np.any(glass_mask):
        combined_raw[glass_mask] = 1.0
        valid_mask = valid_mask | glass_mask

    # Choose HDR peak scale strictly from opaque baked texels, then dilate outward into ALL empty gutters for clean mipmaps
    max_hdr_scale = area_cfg["bake"].get("max_hdr_scale", 3.5)
    hdr_scale = choose_hdr_scale(combined_raw, valid_mask=opaque_valid_mask, percentile=99.85, max_scale=max_hdr_scale)
    combined_lin = dilate_atlas_rgb(combined_raw, valid_mask, iterations=margin_2k)
    print(
        f"[bake] Combined lightmap stats (baked_mask={valid_mask.mean()*100:.1f}%): "
        f"median={np.median(combined_raw[valid_mask]):.3f}, p95={np.percentile(combined_raw[valid_mask], 95):.3f}, "
        f"p99.85={np.percentile(combined_raw[valid_mask], 99.85):.3f} -> hdr_scale={hdr_scale}"
    )

    # 8. Save 2K & 1K PNGs (and encode KTX2 unless --skip-ktx2 defers encoding to off-GPU CPU step)
    with tempfile.TemporaryDirectory() as td:
        png_2k = (out_dir / "lightmap_2k.png") if args.skip_ktx2 else (Path(td) / "lightmap_2k.png")
        png_1k = (out_dir / "lightmap_1k.png") if args.skip_ktx2 else (Path(td) / "lightmap_1k.png")
        enc_info = save_lightmap_pngs(combined_lin, hdr_scale, png_2k, png_1k, res_phone=res_1k)

        ktx_2k = out_dir / "lightmap_2k.ktx2"
        ktx_1k = out_dir / "lightmap_1k.ktx2"
        if args.skip_ktx2:
            bytes_2k, bytes_1k = 0, 0
            print(f"[bake] Saved lightmap PNGs (KTX2 deferred to CPU): {png_1k.name}, {png_2k.name}")
        else:
            bytes_2k = encode_ktx2_lightmap(png_2k, ktx_2k, "2k")
            bytes_1k = encode_ktx2_lightmap(png_1k, ktx_1k, "1k")
            print(f"[bake] KTX2 encoded & validated: 1K={bytes_1k/1024:.1f} KB ({ktx_1k.name}), 2K={bytes_2k/1024:.1f} KB ({ktx_2k.name})")

        # Save a visual inspection copy of the lightmap atlas in review_dir if requested
        if args.review_dir:
            rdir = Path(args.review_dir).resolve()
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / f"{args.area}_lightmap_1k.png").write_bytes(png_1k.read_bytes())

        # 9. Bake 3D irradiance light probes (with moving objects still hidden!)
        probes_doc = None
        probes_bytes = 0
        if not args.skip_probes and "probe_volume" in area_cfg:
            probes_doc = bake_irradiance_probes(sc, area_cfg["probe_volume"], exposure_scale=exposure_scale)
            probes_path = out_dir / "probes.json"
            probes_path.write_text(json.dumps(probes_doc, separators=(",", ":")) + "\n")
            probes_bytes = probes_path.stat().st_size
            print(f"[bake] Wrote {probes_path.name} ({probes_bytes/1024:.1f} KB)")

        # 10. Render camera-matched reference & zero-live-lights baked preview BEFORE restoring materials
        review_info = {}
        if args.review_dir:
            review_info = render_reference_and_baked_preview(
                sc,
                args.area,
                area_cfg,
                preset,
                static_objs,
                moving_objs,
                png_1k,
                hdr_scale,
                exposure_scale,
                probes_doc,
                Path(args.review_dir).resolve(),
            )

    # 11. Restore original materials & visibility, remove temporary lights, and export GLB with TEXCOORD_1
    restore_materials(orig_mats, temp_mats)
    bpy.data.images.remove(bake_img)
    for m in moving_objs:
        m.hide_render = False
    light_col = bpy.data.collections.get("WP22_BakeLights")
    if light_col:
        for obj in list(light_col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(light_col)

    glb_out_name = args.glb_name or f"{glb_in.stem}-{args.area}.glb"
    glb_out_path = out_dir / glb_out_name
    glb_bytes = 0
    if not args.skip_glb:
        # Ensure UVMap (index 0) is active display while both UVMap & UVMap_Lightmap export
        for obj in static_objs:
            obj.data.uv_layers.active_index = 0
        bpy.ops.export_scene.gltf(
            filepath=str(glb_out_path),
            export_format="GLB",
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
            export_extras=True,
            export_cameras=False,
            export_lights=False,
        )
        glb_bytes = glb_out_path.stat().st_size
        print(f"[bake] Exported lightmapped GLB -> {glb_out_path.name} ({glb_bytes/1024/1024:.2f} MB)")

    # 12. Write manifest.json & update top-level index.json
    rel_base = f"bake/{args.area}"
    manifest = {
        "schema": "windmill-bake-v1",
        "area": args.area,
        "label": area_cfg.get("label", args.area),
        "anchor": area_cfg.get("anchor"),
        "source_glb": str(glb_in.relative_to(REPO_ROOT)) if glb_in.is_relative_to(REPO_ROOT) else str(glb_in),
        "preset": preset["id"],
        "cycles_device": device_mode,
        "bake_settings": {
            "samples_diffuse": samples_diff,
            "samples_ao": samples_ao,
            "ao_distance_m": ao_dist,
            "ao_blend": ao_blend,
            "margin_px_2k": margin_2k,
            "exposure_scale": exposure_scale,
        },
        "glb": {
            "url": f"{rel_base}/{glb_out_path.name}" if not args.skip_glb else None,
            "bytes": glb_bytes,
            "lightmap_uv_attribute": "TEXCOORD_1",
            "lightmap_uv_channel": 1,
        },
        "lightmap": {
            "uv_channel": 1,
            "color_space": "srgb",
            "hdr_scale": enc_info["hdr_scale"],
            "threejs_lightMapIntensity": enc_info["threejs_lightMapIntensity"],
            "clipped_fraction": round(enc_info["clipped_fraction"], 5),
            "phone_1k": {
                "url": f"{rel_base}/lightmap_1k.ktx2",
                "resolution": [res_1k, res_1k],
                "encoding": "KTX2 UASTC+Zstd rdo_l=2.0 mipmaps sRGB",
                "bytes": bytes_1k,
            },
            "desktop_2k": {
                "url": f"{rel_base}/lightmap_2k.ktx2",
                "resolution": [res_2k, res_2k],
                "encoding": "KTX2 UASTC LDR 4x4 + Zstd mipmaps sRGB",
                "bytes": bytes_2k,
            },
        },
        "probes": {
            "url": f"{rel_base}/probes.json",
            "bytes": probes_bytes,
            "coord_space": "gltf_y_up",
            "sh_convention": "threejs_sh3_l2_radiance",
            "bounds_min": probes_doc["bounds_min"],
            "bounds_max": probes_doc["bounds_max"],
            "resolution": probes_doc["resolution"],
            "probe_count": probes_doc["probe_count"],
        }
        if probes_doc
        else None,
        "exposure": {
            "toneMapping": preset["threejs"]["toneMapping"],
            "toneMappingExposure": preset["threejs"]["toneMappingExposure"],
            "calibration_scale": exposure_scale,
            "calibration_rgb": area_cfg["bake"].get("calibration_rgb", [1.0, 1.0, 1.0]),
            "calibration": area_cfg.get("calibration", "footage-matched"),
            "note": area_cfg.get(
                "calibration_note",
                f"Baked irradiance scaled to match the footage exposure under {preset['threejs']['toneMapping']} tone mapping.",
            ),
        },
        "static_objects": static_part_names,
        "static_meshes": [o.name for o in static_objs],
        "moving_objects": [o.name for o in moving_objs],
        "uv_atlas": uv_stats,
        "lights": lights_info,
        "review": review_info,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # Update parent bake/index.json
    index_path = out_dir.parent / "index.json"
    index_doc = json.loads(index_path.read_text()) if index_path.exists() else {"schema": "windmill-bake-index-v1", "areas": {}}
    index_doc["areas"][args.area] = {
        "anchor": manifest["anchor"],
        "manifest": f"{rel_base}/manifest.json",
        "calibration": manifest["exposure"]["calibration"],
        "phone_1k_bytes": bytes_1k,
        "desktop_2k_bytes": bytes_2k,
        "probes_bytes": probes_bytes,
    }
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n")
    # 13. Auto-composite side-by-side comparison if review_dir + reference image exist
    if args.review_dir and review_info:
        ref_frame_str = review_info.get("solved_ref_image") or (
            str((REPO_ROOT / area_cfg["reference_frame"]).resolve()) if area_cfg.get("reference_frame") else None
        )
        ref_frame = Path(ref_frame_str) if ref_frame_str else None
        sbs_script = SCRIPT_DIR / "make_side_by_side.py"
        if ref_frame and ref_frame.exists() and sbs_script.exists():
            sbs_tag = area_cfg.get("review_tag", "ref")
            sbs_out = Path(args.review_dir).resolve() / f"{args.area.replace('-', '_')}_vs_{sbs_tag}.png"
            py_bin = "/opt/homebrew/bin/python3" if Path("/opt/homebrew/bin/python3").exists() else "python3"
            cmd = [
                py_bin,
                str(sbs_script),
                "--area",
                args.area,
                "--ref",
                str(ref_frame),
                "--cycles",
                review_info["cycles_ref_png"],
                "--baked",
                review_info["baked_preview_png"],
                "--out",
                str(sbs_out),
            ]
            if review_info.get("ref_label"):
                cmd += ["--ref-label", review_info["ref_label"]]
            try:
                subprocess.run(cmd, check=True)
                manifest["review"]["side_by_side_png"] = str(sbs_out)
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            except Exception as exc:
                print(f"[bake] WARN: side-by-side helper failed: {exc}")

    print(f"[bake] DONE area='{args.area}' in {manifest['elapsed_s']:.1f}s -> {manifest_path}")


if __name__ == "__main__":
    main()
