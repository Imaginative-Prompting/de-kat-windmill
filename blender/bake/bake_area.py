"""WP-22 Headless Cycles Baked-Lighting & Light-Probe Pipeline for De Kat (Zaanse Schans).

Usage:
    blender -b --factory-startup -P blender/bake/bake_area.py -- \
        --area runners-n \
        --glb blender/out/mill.glb \
        --out app/public/bake/runners-n \
        --review-dir review/bake

What this script does in one re-runnable command:
  1. Imports the model GLB without editing build_mill.py or any other lane's files.
  2. Builds a second UV set (UVMap_Lightmap -> glTF TEXCOORD_1) on all static area objects,
     with hero texel-density weighting and non-overlapping multi-object atlas packing.
  3. Sets up Cycles (Metal GPU + OpenImageDenoise) with the matched 30 Nov overcast HDRI
     (app/public/env/lighting.json), window portals (auto-detecting mesh cutouts vs solid
     walls via raycast), warm interior mill lamps, and temporary chalk-bounce shaders.
  4. Bakes 32-bit float linear DIFFUSE (direct + multi-bounce indirect, color=False) and AO
     into a 2K atlas with edge dilation; combines gentle contact AO, calibrates exposure,
     and exports spec-valid KTX2 lightmaps (1K ETC1S phone, 2K UASTC+Zstd desktop).
  5. Bakes a 3D irradiance light-probe grid (Cycles panoramic equirectangular -> Three.js L2
     SphericalHarmonics3 in glTF Y-up space) for moving parts (runners, frame, sweeps, spindle).
  6. Restores original untouched materials and exports a GLB carrying TEXCOORD_1 + all original
     part:/anchor: names, hierarchy, pivots, and glTF extras.
  7. Writes app/public/bake/<area>/manifest.json and updates app/public/bake/index.json.
  8. Optionally renders camera-matched IMG_2036 verification stills (both Cycles path-traced
     reference AND zero-live-lights baked-lightmap + SH-probe reconstruction) into --review-dir.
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
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from areas_io import bake_folder, bake_lights, flat_fills, load_areas, outdoors, uv_layout_sha256
from ktx2_util import (
    choose_hdr_scale,
    encode_ktx2_lightmap,
    linear_to_srgb,
    save_lightmap_pngs,
    write_png_rgb,
)
from outdoor_sight import charts, chart_uv, fit, free_cells, lay_over, sees, under_sky
from reed_calibration import tower_gains
from shed_calibration import DARK_FROM, DARK_ONLY, DARK_TO, LIBRARY as SHED_LIBRARY, shed_gains
from sh_probes import (
    blender_to_gltf_bounds,
    blender_to_gltf_vec,
    dering_sh,
    project_equirect_to_sh,
    sh_irradiance_threejs,
)
from sky_light import luma, sky_chroma, world_sky


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="WP-22 headless Cycles lightmap & probe baker")
    p.add_argument("--area", required=True, help="Area id from blender/bake/areas.json (e.g. runners-n)")
    p.add_argument("--glb", default=str(REPO_ROOT / "blender/out/mill.glb"), help="Input GLB path")
    p.add_argument("--out", required=True, help="Output directory (e.g. app/public/bake/runners-n)")
    p.add_argument("--config", default=str(SCRIPT_DIR / "areas.json"), help="Area config JSON")
    p.add_argument("--material-repo", default=str(REPO_ROOT), help="Repo root for hydrating library.json + materials during Cycles bounce (e.g. lanes/mat-r12)")
    p.add_argument("--bake-albedo-json", default=None, help="Optional surface-linear-rgb.json from mat-r12 for exact signed-off thatch/board/deck linear diffuse bounce")
    p.add_argument("--wet-deck-json", default=None, help="Optional mat-r12 wet-deck bake-material.json (wet-timber-srgb.png + clearcoat params) for physical wet-deck bounce")
    p.add_argument("--visibility-eyes-json", default=None, help="Optional JSON of extra walk/look eye positions [[x,y,z], ...] (glTF Y-up) for visibility-weighted UV packing")
    p.add_argument("--uv-dry-run", action="store_true", help="Build visibility-weighted lightmap UVs, print top-20 visibility table, write uv_stats.json to --out, and exit")
    p.add_argument("--outdoor-los", action="store_true", help="Also light the faces an eye under the open sky can see but the visibility raycast missed (thin outdoor parts; outdoor_sight.py). They go into unused atlas space: every other island is packed as without it")
    p.add_argument("--preset", default=None, help="Lighting preset id from lighting.json (default from config)")
    p.add_argument("--lamps-only", action="store_true", help="Bake the interior lamps alone, for night: a black world and no daylight at the windows. --out must be its own folder (e.g. .../bake/whole-mill-lamps); bake/index.json is left as it is")
    p.add_argument("--samples", type=int, default=None, help="Override diffuse bake samples")
    p.add_argument("--ao-samples", type=int, default=None, help="Override AO bake samples")
    p.add_argument("--res-desktop", type=int, default=2048, help="Desktop lightmap resolution (default 2048)")
    p.add_argument("--res-phone", type=int, default=1024, help="Phone lightmap resolution (default 1024)")
    p.add_argument("--exposure-scale", type=float, default=None, help="Override linear exposure calibration multiplier")
    p.add_argument("--review-dir", default=None, help="Optional directory for camera-matched review stills (review/bake)")
    p.add_argument("--save-pngs-dir", default=None, help="Optional directory to save lossless desktop/phone lightmap PNGs alongside KTX2")
    p.add_argument("--skip-probes", action="store_true", help="Skip irradiance probe grid bake")
    p.add_argument("--reuse-probes", action="store_true", help="Skip probe render and reuse existing probes*.json in --out for manifest/index metadata")
    p.add_argument("--reuse-probes-except", default="", help="Comma-separated extra_probe_volumes ids to re-bake even when --reuse-probes is set (e.g. 'red-room')")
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


def setup_world_hdri(
    scene: bpy.types.Scene,
    lighting_json_path: Path,
    preset_id: str,
    rot_z_override_deg: float | None = None,
) -> dict:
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

    rot_z_deg = float(rot_z_override_deg) if rot_z_override_deg is not None else float(b.get("rotation_z_deg", 0.0))
    n_map = nt.nodes.new("ShaderNodeMapping")
    n_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_z_deg))
    n_tc = nt.nodes.new("ShaderNodeTexCoord")

    n_bg.inputs["Strength"].default_value = float(b.get("strength", 1.0))

    nt.links.new(n_tc.outputs["Generated"], n_map.inputs["Vector"])
    nt.links.new(n_map.outputs["Vector"], n_env.inputs["Vector"])
    nt.links.new(n_env.outputs["Color"], n_mul.inputs[6])
    nt.links.new(n_mul.outputs[2], n_bg.inputs["Color"])
    nt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])

    scene.world = world
    print(f"[bake] World HDRI: {hdri_path.name} (preset={pid}, strength={b['strength']}, rotZ={rot_z_deg}deg)")
    return preset


def darken_world(scene: bpy.types.Scene) -> None:
    """No sky at all: the world gives no light (--lamps-only)."""
    for node in scene.world.node_tree.nodes:
        if node.type == "BACKGROUND":
            node.inputs["Strength"].default_value = 0.0


def cast_past_window_glass(scene, depsgraph, origin: Vector, direction: Vector, distance: float):
    """scene.ray_cast that goes on through clear window glass and returns (hit, location, object) of the first other
    surface. The bake makes that glass fully transparent (make_pure_transparent_bake_shader), so an opening glazed
    with it is an opening: the sky comes through, and a fill light behind it would count the daylight twice."""
    start, left = origin.copy(), distance
    for _ in range(32):
        ok, loc, _, index, obj, _ = scene.ray_cast(depsgraph, start, direction, distance=left)
        if not ok:
            return False, None, None
        polygons = obj.evaluated_get(depsgraph).data.polygons
        slot = polygons[index].material_index if 0 <= index < len(polygons) else -1
        mat = obj.material_slots[slot].material if 0 <= slot < len(obj.material_slots) else None
        if not is_transparent_window_glass(mat):
            return True, loc, obj
        left -= (loc - start).length + 1e-4
        if left <= 0:
            return False, None, None
        start = loc + direction * 1e-4
    return True, loc, obj


def setup_area_lights(
    scene: bpy.types.Scene, area_cfg: dict, all_areas: dict | None = None, lamps_only: bool = False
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
    sky = world_sky(scene.world)  # the fills' colour comes from the world this bake is lit by (sky_light.py)

    def aim_matrix(pos: Vector, target: Vector) -> Euler:
        direction = (target - pos).normalized()
        return direction.to_track_quat("-Z", "Y").to_euler()

    def add_area_lights(
        cfg: dict,
        prefix: str = "",
        power_scale: float = 1.0,
        id_scales: dict[str, float] | None = None,
    ) -> None:
        windows, lamps = bake_lights(cfg, lamps_only)
        # 1. Window portals / daylight openings
        for wcfg in windows:
            lid = f"{prefix}{wcfg['id']}"
            w_scale = id_scales.get(wcfg["id"], power_scale) if id_scales else power_scale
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
                    h_ok, h_loc, h_obj = cast_past_window_glass(scene, depsgraph, p_ray, outward, 25.0)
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

            if (has_cutout or wcfg.get("force_portal", False)) and not wcfg.get("force_sky_fill", False):
                ld.cycles.is_portal = True
                mode = f"cycles_portal ({open_rays}/9 open)"
            else:
                ld.cycles.is_portal = False
                ld.energy = float(wcfg["fallback_power_w"]) * w_scale
                # The hue is the sky's through this opening; the configured colour only sets the fill's luminance.
                colour = sky_chroma(sky, outward) * luma(wcfg.get("sky_color", [0.70, 0.84, 1.0]))
                ld.color = (float(colour[0]), float(colour[1]), float(colour[2]))
                if hasattr(ld, "spread"):
                    ld.spread = math.radians(float(wcfg.get("spread_deg", 115.0)))
                why = "forced" if wcfg.get("force_sky_fill", False) else f"'{hit_obj.name if hit_obj else '?'}' solid at {(hit_loc - pos).length:.2f}m"
                mode = (f"sky_fill_area ({why}, {open_rays}/9 open, {ld.energy:.1f} W, sky colour "
                        f"{[round(float(v), 3) for v in colour]} B/R {colour[2] / colour[0]:.3f}, scale={w_scale:.2f})")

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
        for lcfg in lamps:
            lid = f"{prefix}{lcfg['id']}"
            ltype = lcfg.get("type", "POINT").upper()
            l_scale = id_scales.get(lcfg["id"], power_scale) if id_scales else power_scale
            energy = float(lcfg["power_w"]) * l_scale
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
            exp_ratio = nb_exp / own_exp
            pscale = float(area_cfg.get("neighbor_light_scale", exp_ratio))
            raw_id_scales = area_cfg.get("neighbor_light_id_scales") or {}
            id_scales = {
                k: (exp_ratio if v == "match_exposure" else float(v))
                for k, v in raw_id_scales.items()
            }
            print(f"[bake] Adding neighbor lights from '{nb_id}' (power_scale={pscale:.3f}, id_scales={id_scales})")
            add_area_lights(nb_cfg, prefix=f"nb_{nb_id}_", power_scale=pscale, id_scales=id_scales)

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


def apply_shed_interior_bake_offset(offset_m: float = 0.012) -> list[tuple[bpy.types.Object, list[float]]]:
    """During Cycles bake only, push part:shed interior mat_kapperij_wall vertices inward by offset_m
    (real shed planking thickness, >= 1 cm) so interior & exterior faces separated by 0-1 mm never
    self-intersect in Cycles rays. Restored verbatim before GLB export so bake-static.ts matches 0.0 mm."""
    saved: list[tuple[bpy.types.Object, list[float]]] = []
    shed = bpy.data.objects.get("part:shed")
    if shed is None or shed.type != "MESH" or offset_m <= 0.0:
        return saved
    mesh = shed.data
    mats = [s.material.name.lower() if s.material else "" for s in shed.material_slots]
    int_slots = {i for i, mn in enumerate(mats) if "kapperij" in mn}
    if not int_slots:
        return saved
    orig = [0.0] * (len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", orig)
    saved.append((shed, orig))

    int_verts: set[int] = set()
    ext_verts: set[int] = set()
    v_nrm: dict[int, Vector] = {}
    for p in mesh.polygons:
        if p.material_index in int_slots:
            for vi in p.vertices:
                int_verts.add(vi)
                v_nrm[vi] = v_nrm.get(vi, Vector((0.0, 0.0, 0.0))) + p.normal
        else:
            for vi in p.vertices:
                ext_verts.add(vi)
    moved = 0
    for vi in int_verts - ext_verts:
        n = v_nrm.get(vi)
        if n is not None and n.length > 1e-6:
            mesh.vertices[vi].co += n.normalized() * offset_m
            moved += 1
    mesh.update()
    print(f"[bake] Applied +{offset_m*1000:.1f} mm bake-only interior planking offset to {moved} part:shed kapperij_wall verts (0 shared ext verts)")
    return saved


def restore_bake_vertex_offsets(saved: list[tuple[bpy.types.Object, list[float]]]) -> None:
    for obj, orig in saved:
        obj.data.vertices.foreach_set("co", orig)
        obj.data.update()


def create_rotational_occluders(
    scene: bpy.types.Scene,
    gear_names: list[str],
    n_radial: int = 14,
    n_angles: int = 72,
    n_segs: int = 48,
) -> tuple[list[bpy.types.Object], list[bpy.types.Material]]:
    """Build temporary axisymmetric rotationally-averaged shadow/bounce occluders for spoked horizontal gears
    turning about their own vertical Z-axis. Measures exact azimuthal fill fraction fill(r) in [0, 1] by
    raycasting each gear's triangles vertically, then emits concentric ring slabs shaded with
    Mix(Transparent, Diffuse(oak), fac=fill(r)). Zero frozen spoke shadows; deleted before GLB export."""
    from mathutils.bvhtree import BVHTree

    occ_objs: list[bpy.types.Object] = []
    occ_mats: list[bpy.types.Material] = []
    if not gear_names:
        return occ_objs, occ_mats

    col = bpy.data.collections.new("WP22_RotOccluders")
    scene.collection.children.link(col)

    for gname in gear_names:
        obj = bpy.data.objects.get(gname)
        if obj is None or obj.type != "MESH":
            continue
        mw = obj.matrix_world
        mesh = obj.data
        verts_w = [mw @ v.co for v in mesh.vertices]
        if not verts_w:
            continue
        # Axis center is the gear's own world origin XY (spindle/upright-shaft vertical axis)
        cx, cy = float(mw.translation.x), float(mw.translation.y)
        zs = [v.z for v in verts_w]
        z_min, z_max = min(zs), max(zs)
        r_max = max(math.hypot(v.x - cx, v.y - cy) for v in verts_w)
        if r_max < 0.05 or (z_max - z_min) < 0.01:
            continue

        # World-space BVHTree of this gear alone
        polys = []
        for p in mesh.polygons:
            vs = p.vertices
            for k in range(1, len(vs) - 1):
                polys.append((vs[0], vs[k], vs[k + 1]))
        bvh = BVHTree.FromPolygons(verts_w, polys)

        # Measure azimuthal fill fraction & local z-span per radial bin
        bins = []
        dr = r_max / n_radial
        z_top_ray = z_max + 0.5
        z_bot_ray = z_min - 0.5
        for ir in range(n_radial):
            r0 = ir * dr
            r1 = (ir + 1) * dr
            rm = 0.5 * (r0 + r1)
            hits = 0
            z_lo_b, z_hi_b = z_max, z_min
            for ia in range(n_angles):
                th = 2.0 * math.pi * ia / n_angles
                px = cx + rm * math.cos(th)
                py = cy + rm * math.sin(th)
                loc_t, _, _, _ = bvh.ray_cast(Vector((px, py, z_top_ray)), Vector((0.0, 0.0, -1.0)), z_top_ray - z_bot_ray)
                if loc_t is not None:
                    hits += 1
                    if loc_t.z > z_hi_b:
                        z_hi_b = loc_t.z
                    loc_b, _, _, _ = bvh.ray_cast(Vector((px, py, z_bot_ray)), Vector((0.0, 0.0, 1.0)), z_top_ray - z_bot_ray)
                    if loc_b is not None and loc_b.z < z_lo_b:
                        z_lo_b = loc_b.z
            fill = hits / float(n_angles)
            if fill > 0.02:
                if z_hi_b <= z_lo_b + 0.01:
                    z_mid = 0.5 * (z_min + z_max)
                    z_lo_b, z_hi_b = z_mid - 0.06, z_mid + 0.06
                bins.append((r0, r1, z_lo_b, z_hi_b, fill))

        if not bins:
            continue

        occ_mesh = bpy.data.meshes.new(f"__rot_occ_{gname}")
        occ_obj = bpy.data.objects.new(f"__rot_occ_{gname}", occ_mesh)
        col.objects.link(occ_obj)
        bm = bmesh.new()

        for bi, (r0, r1, zb, zt, fill) in enumerate(bins):
            mat = bpy.data.materials.new(f"__rot_occ_mat_{gname}_{bi}")
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Base Color"].default_value = (0.14, 0.10, 0.07, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.78
            if fill >= 0.96:
                nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
            else:
                # 2-surface slab (top + bottom): set per-surface opacity so (1 - a)^2 = 1 - fill -> exact total occlusion = fill
                a_surf = 1.0 - math.sqrt(max(0.0, 1.0 - float(fill)))
                tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                mix = nt.nodes.new("ShaderNodeMixShader")
                mix.inputs["Fac"].default_value = float(a_surf)
                nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
                nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
                nt.links.new(mix.outputs["Shader"], out_n.inputs["Surface"])
            occ_mesh.materials.append(mat)
            occ_mats.append(mat)
            midx = len(occ_mesh.materials) - 1

            # Build clean annulus top & bottom faces + outer vertical band for this radial ring
            r_in = max(r0, 1e-3)
            vt_in, vt_out, vb_in, vb_out = [], [], [], []
            for s in range(n_segs):
                th = 2.0 * math.pi * s / n_segs
                ca, sa = math.cos(th), math.sin(th)
                vt_in.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, zt)))
                vt_out.append(bm.verts.new((cx + r1 * ca, cy + r1 * sa, zt)))
                vb_in.append(bm.verts.new((cx + r_in * ca, cy + r_in * sa, zb)))
                vb_out.append(bm.verts.new((cx + r1 * ca, cy + r1 * sa, zb)))
            for s in range(n_segs):
                sn = (s + 1) % n_segs
                for quad in (
                    (vt_in[s], vt_out[s], vt_out[sn], vt_in[sn]),
                    (vb_in[sn], vb_out[sn], vb_out[s], vb_in[s]),
                    (vb_out[s], vb_out[sn], vt_out[sn], vt_out[s]),
                ):
                    try:
                        f = bm.faces.new(quad)
                        f.material_index = midx
                    except ValueError:
                        pass

        bm.to_mesh(occ_mesh)
        bm.free()
        occ_mesh.update()
        occ_obj.visible_camera = False
        occ_objs.append(occ_obj)
        fills_str = ",".join(f"{b[4]:.2f}" for b in bins[::max(1, len(bins) // 6)])
        print(
            f"[bake] Rotational occluder for {gname}: R={r_max:.2f}m, z=[{z_min:.2f},{z_max:.2f}], "
            f"{len(bins)} radial rings (sample fills={fills_str})"
        )

    return occ_objs, occ_mats


def collect_visibility_eyes_blender(
    area_cfg: dict,
    repo_root: Path,
    extra_eyes_json: Path | None = None,
) -> list[Vector]:
    """Build a comprehensive set of camera/free-look eye positions in Blender Z-up from:
    1) All 12 tracks in app/public/models/mill.tracks.json (resampled every 0.45 m + +-0.25 m vertical),
    2) Interior free-look room grid inside room_exposures boxes (standing/low eye heights),
    3) Exterior stage-ring & yard look-around rings,
    4) Optional walk/look eye JSON from engine (--visibility-eyes-json)."""
    eyes_gl: list[tuple[float, float, float]] = []

    tracks_path = repo_root / "app" / "public" / "models" / "mill.tracks.json"
    if tracks_path.is_file():
        try:
            tdoc = json.loads(tracks_path.read_text())
            for tr in tdoc.get("tracks", []):
                pts = tr.get("points") or []
                for idx, p in enumerate(pts):
                    if isinstance(p, (list, tuple)) and len(p) >= 3:
                        eyes_gl.append((float(p[0]), float(p[1]), float(p[2])))
                        # Resample long segments at ~0.5 m spacing
                        if idx + 1 < len(pts):
                            q = pts[idx + 1]
                            dx, dy, dz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
                            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                            steps = min(20, int(dist / 0.55))
                            for s in range(1, steps):
                                f = s / steps
                                eyes_gl.append((p[0] + dx * f, p[1] + dy * f, p[2] + dz * f))
        except Exception as exc:
            print(f"[bake] WARN: failed loading tracks for visibility: {exc}")

    # Interior free-look samples inside every interior room_exposures box (step ~1.0 m)
    for r in area_cfg.get("room_exposures", []):
        if r.get("outdoors"):
            continue
        lo_b = r["bounds_min_b"]
        hi_b = r["bounds_max_b"]
        # Convert Blender Z-up bounds -> glTF Y-up for unified dedup
        x0, x1 = float(lo_b[0]) + 0.35, float(hi_b[0]) - 0.35
        z0, z1 = -float(hi_b[1]) + 0.35, -float(lo_b[1]) - 0.35
        y_floor = float(lo_b[2])
        y_ceil = float(hi_b[2])
        ys = [y for y in (y_floor + 0.95, y_floor + 1.55) if y < y_ceil - 0.2]
        if not ys:
            ys = [0.5 * (y_floor + y_ceil)]
        nx = max(1, int(round((x1 - x0) / 1.05)) + 1) if x1 > x0 else 1
        nz = max(1, int(round((z1 - z0) / 1.05)) + 1) if z1 > z0 else 1
        for ix in range(nx):
            fx = (ix + 0.5) / nx if nx > 1 else 0.5
            x = x0 + (x1 - x0) * fx if x1 > x0 else 0.5 * (lo_b[0] + hi_b[0])
            for iz in range(nz):
                fz = (iz + 0.5) / nz if nz > 1 else 0.5
                z = z0 + (z1 - z0) * fz if z1 > z0 else -0.5 * (lo_b[1] + hi_b[1])
                for y in ys:
                    eyes_gl.append((x, y, z))

    # Stage-ring & exterior look-around eyes (covers all 8 sides of weeg, plinth, thatch, eave roll, stage, shed, quay
    # from real walkable stage & yard viewpoints — no mid-air cameras over the shed roof!)
    for k in range(24):
        ang = 2.0 * math.pi * k / 24.0
        for r_st, y_st in ((5.8, 7.85), (5.8, 8.65), (7.4, 8.65)):
            eyes_gl.append((r_st * math.cos(ang), y_st, r_st * math.sin(ang)))
        if k % 2 == 0:
            for r_ex, y_ex in ((16.0, 2.2), (28.0, 9.5)):
                eyes_gl.append((r_ex * math.cos(ang), y_ex, r_ex * math.sin(ang)))

    if extra_eyes_json is not None and extra_eyes_json.is_file():
        try:
            doc = json.loads(extra_eyes_json.read_text())
            n_extra = 0
            if isinstance(doc, dict) and isinstance(doc.get("report"), dict):
                # Support engine's area-sweep.json: report.<track>[] = { eye: [x,y,z], ... }
                for tr_list in doc["report"].values():
                    if not isinstance(tr_list, list):
                        continue
                    for item in tr_list:
                        if isinstance(item, dict) and isinstance(item.get("eye"), (list, tuple)) and len(item["eye"]) >= 3:
                            p = item["eye"]
                            eyes_gl.append((float(p[0]), float(p[1]), float(p[2])))
                            n_extra += 1
            else:
                raw = doc.get("eyes", doc) if isinstance(doc, dict) else doc
                for p in raw:
                    if isinstance(p, dict) and "eye" in p:
                        p = p["eye"]
                    if isinstance(p, (list, tuple)) and len(p) >= 3:
                        eyes_gl.append((float(p[0]), float(p[1]), float(p[2])))
                        n_extra += 1
            print(f"[bake] Loaded {n_extra} extra designedPose/walk eyes from {extra_eyes_json}")
        except Exception as exc:
            print(f"[bake] WARN: failed loading extra eyes {extra_eyes_json}: {exc}")

    # Deduplicate eyes on a 0.35 m grid so dense track overlaps don't over-weight one static spot excessively
    dedup: dict[tuple[int, int, int], Vector] = {}
    for x, y, z in eyes_gl:
        key = (int(round(x / 0.35)), int(round(y / 0.35)), int(round(z / 0.35)))
        if key not in dedup:
            # glTF Y-up (x, y, z) -> Blender Z-up (x, -z, y)
            dedup[key] = Vector((x, -z, y))
    return list(dedup.values())


def compute_static_face_visibility(
    scene: bpy.types.Scene,
    static_objs: list[bpy.types.Object],
    moving_objs: list[bpy.types.Object],
    eyes_b: list[Vector],
    rays_per_eye: int = 900,
) -> dict[str, dict[int, float]]:
    """Cast Fibonacci-sphere BVH rays from every track/free-look eye to score every static polygon
    by how close (1/d^1.5) and how often it is actually seen. Moving parts are temporarily hidden so
    static surfaces behind moving runners/gears stay visible."""
    t0 = time.time()
    saved_hide = []
    for m in moving_objs:
        saved_hide.append((m, m.hide_viewport, m.hide_render))
        m.hide_viewport = True
        m.hide_render = True
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # Precompute uniform Fibonacci sphere directions
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs: list[Vector] = []
    for i in range(rays_per_eye):
        z = 1.0 - (2.0 * (i + 0.5)) / rays_per_eye
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        dirs.append(Vector((math.cos(th) * r, math.sin(th) * r, z)))

    static_set = {o.name for o in static_objs}
    scores: dict[str, dict[int, float]] = {o.name: {} for o in static_objs}
    total_hits = 0

    for eye in eyes_b:
        for d in dirs:
            ok, loc, nrm, fidx, hit_obj, _ = scene.ray_cast(depsgraph, eye, d, distance=65.0)
            if ok and hit_obj is not None and hit_obj.name in static_set:
                dist = max((loc - eye).length, 0.70)
                # Projected texel size weight: closer and more directly viewed faces need finer texels,
                # with a 0.25 grazing floor so oblique floors/walls stay sharply sampled too.
                cos_f = max(0.25, abs(float(nrm.dot(-d))))
                w = cos_f / (dist ** 1.5)
                od = scores[hit_obj.name]
                od[fidx] = od.get(fidx, 0.0) + w
                total_hits += 1

    # Restore moving object visibility
    for m, hv, hr in saved_hide:
        m.hide_viewport = hv
        m.hide_render = hr
    bpy.context.view_layer.update()

    # Safety floor for outward/eave thatch-body faces so no exterior thatch/eave-roll sliver ever misses rays
    for obj in static_objs:
        if obj.name != "part:thatch":
            continue
        od = scores[obj.name]
        mats = [s.material.name.lower() if s.material else "" for s in obj.material_slots]
        mw = obj.matrix_world
        mwn = mw.to_3x3().inverted_safe().transposed()
        bm_t = bmesh.new()
        bm_t.from_mesh(obj.data)
        bm_t.faces.ensure_lookup_table()
        added_th = 0
        for f in bm_t.faces:
            if f.index in od:
                continue
            mname = mats[f.material_index] if f.material_index < len(mats) else ""
            if "thatch_body" not in mname:
                continue
            wc = mw @ f.calc_center_median()
            wn = (mwn @ f.normal).normalized()
            rad = (wc.x * wn.x + wc.y * wn.y) / max(math.hypot(wc.x, wc.y), 1e-6)
            if rad > 0.25 or (wc.z < 8.55 and rad > -0.25):
                od[f.index] = 0.05
                added_th += 1
        bm_t.free()
        if added_th:
            print(f"[bake] Visibility floor: kept {added_th} outward/eave part:thatch faces visible")

    # Coplanar / smooth-surface visibility closure so discrete rays at 15-30 m distance can NEVER leave
    # checkerboard "missed" tiles/planks on a visible roof/wall while keeping true unseen backs/undersides
    # (opposite normal or >0.18 m out of plane) 100% excluded.
    total_coplanar_filled = 0
    for obj in static_objs:
        od = scores[obj.name]
        if not od:
            continue
        mw = obj.matrix_world
        mwn = mw.to_3x3().inverted_safe().transposed()
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        n_faces = len(bm.faces)
        w_ctr = [mw @ f.calc_center_median() for f in bm.faces]
        w_nrm = [(mwn @ f.normal).normalized() for f in bm.faces]

        # Pass 1: Connected smooth/coplanar flood-fill (same material, dihedral < 31 deg -> dot > 0.85)
        queue = list(od.keys())
        while queue:
            fi = queue.pop()
            f = bm.faces[fi]
            fv = od[fi]
            nf = w_nrm[fi]
            for e in f.edges:
                for nb in e.link_faces:
                    ni = nb.index
                    if ni in od or nb.material_index != f.material_index:
                        continue
                    if nf.dot(w_nrm[ni]) > 0.85:
                        od[ni] = fv * 0.70
                        queue.append(ni)
                        total_coplanar_filled += 1

        # Pass 2: Spatial coplanar-cluster fill for disconnected tiled/slatted meshes (e.g. shed pantiles)
        # Same object, same material, within 1.6 m, normal dot > 0.90, plane offset |dot(dc, n)| < 0.18 m
        cell_sz = 1.6
        grid: dict[tuple[int, int, int, int], list[tuple[Vector, Vector, float]]] = {}
        for fi, fv in od.items():
            f = bm.faces[fi]
            c = w_ctr[fi]
            key = (f.material_index, int(math.floor(c.x / cell_sz)), int(math.floor(c.y / cell_sz)), int(math.floor(c.z / cell_sz)))
            grid.setdefault(key, []).append((c, w_nrm[fi], fv))

        add_scores: dict[int, float] = {}
        for f in bm.faces:
            fi = f.index
            if fi in od:
                continue
            c = w_ctr[fi]
            n = w_nrm[fi]
            mi = f.material_index
            gx, gy, gz = int(math.floor(c.x / cell_sz)), int(math.floor(c.y / cell_sz)), int(math.floor(c.z / cell_sz))
            best = 0.0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        bucket = grid.get((mi, gx + dx, gy + dy, gz + dz))
                        if not bucket:
                            continue
                        for hc, hn, hv in bucket:
                            if n.dot(hn) < 0.90:
                                continue
                            dc = c - hc
                            if dc.length_squared > 2.56:  # 1.6 m radius
                                continue
                            if abs(dc.dot(hn)) > 0.18:  # must lie on same plane (never opposite/buried slab!)
                                continue
                            if hv > best:
                                best = hv
            if best > 0.0:
                add_scores[fi] = best * 0.65

        for fi, val in add_scores.items():
            od[fi] = val
            total_coplanar_filled += 1

        # Pass 3: 1-ring smooth-edge neighbor propagation for tiny border bevels (< 56 deg)
        bevel_add: dict[int, float] = {}
        for f in bm.faces:
            if f.index in od:
                continue
            best_nb = 0.0
            for e in f.edges:
                for nb in e.link_faces:
                    if nb.index != f.index and nb.index in od:
                        if f.normal.dot(nb.normal) > 0.55:
                            if od[nb.index] > best_nb:
                                best_nb = od[nb.index]
            if best_nb > 0.0:
                bevel_add[f.index] = best_nb * 0.25
        for fi, val in bevel_add.items():
            od[fi] = val
        bm.free()

    print(
        f"[bake] Visibility raycast: {len(eyes_b)} eyes x {rays_per_eye} rays = {len(eyes_b)*rays_per_eye:,} rays, "
        f"{total_hits:,} static hits, +{total_coplanar_filled:,} coplanar-filled in {time.time()-t0:.2f}s"
    )
    return scores


def relight_outdoor_faces(
    scene: bpy.types.Scene,
    static_objs: list[bpy.types.Object],
    hidden_objs: list[bpy.types.Object],
    eyes_b: list[Vector],
    res: int,
) -> np.ndarray:
    """--outdoor-los (outdoor_sight.py): of the faces packed as never seen, those an eye under the open sky has a clear
    line to get charts of their own in unused atlas space. Returns the texels (top-down rows) the charts take."""
    t0 = time.time()
    hidden = {o.name for o in hidden_objs}
    verts: list[Vector] = []
    polys: list[list[int]] = []
    for o in scene.objects:
        if o.type != "MESH" or o.name in hidden or not o.visible_get():
            continue
        mw, base = o.matrix_world, len(verts)
        verts.extend(mw @ v.co for v in o.data.vertices)
        polys.extend([base + i for i in p.vertices] for p in o.data.polygons)
    bvh = BVHTree.FromPolygons(verts, polys)

    def hits(origin, direction, distance) -> bool:
        return bvh.ray_cast(Vector(origin), Vector(direction), distance)[0] is not None

    eyes = np.array(under_sky([np.array(e, dtype=float) for e in eyes_b], hits))
    if not len(eyes):
        raise SystemExit("[bake] --outdoor-los found no eye under the open sky")

    packed: list[tuple[tuple[float, float], tuple[float, float]]] = []  # UV boxes of the faces already placed
    groups: list[dict] = []
    swatch_faces, swatch_area, seen_area = 0, 0.0, 0.0
    by_obj: dict[str, int] = {}
    for obj in static_objs:
        me, mw = obj.data, obj.matrix_world
        mwn = mw.to_3x3().inverted_safe().transposed()
        uvs = me.uv_layers["UVMap_Lightmap"].data
        found: list[tuple[list[int], np.ndarray, np.ndarray]] = []
        for poly in me.polygons:
            us = [uvs[i].uv.x for i in poly.loop_indices]
            vs = [uvs[i].uv.y for i in poly.loop_indices]
            if max(max(us), max(vs)) > 0.0065:  # the flat-fill swatch is [0, 0.006]^2
                packed.append(((min(us), min(vs)), (max(us), max(vs))))
                continue
            corners = np.array([mw @ me.vertices[i].co for i in poly.vertices], dtype=float)
            area = 0.5 * sum(float(np.linalg.norm(np.cross(corners[i] - corners[0], corners[i + 1] - corners[0]))) for i in range(1, len(corners) - 1))
            swatch_faces += 1
            swatch_area += area
            if area < 0.0004:
                continue
            normal = np.array((mwn @ poly.normal).normalized(), dtype=float)
            if sees(corners, normal, eyes, hits):
                found.append((list(poly.loop_indices), corners, normal))
                seen_area += area
        if not found:
            continue
        by_obj[obj.name] = len(found)
        for g in charts([f[1] for f in found], [f[2] for f in found]):
            groups.append({**g, "obj": obj, "loops": [found[i][0] for i in g["faces"]]})

    free = free_cells(np.array(packed, dtype=float), res, 0.0065)
    density, at, missed = fit(groups, free)
    lost: dict[str, int] = {}
    for g, origin in zip(groups, at):
        if origin is None:
            lost[g["obj"].name] = lost.get(g["obj"].name, 0) + 1
    print("[bake] --outdoor-los charts that did not fit, by object: " + (", ".join(f"{n} {k}" for n, k in sorted(lost.items(), key=lambda kv: -kv[1])) or "none"))
    mask = np.zeros((res, res), dtype=bool)
    for g, origin in zip(groups, at):
        if origin is None:
            continue
        uvs = g["obj"].data.uv_layers["UVMap_Lightmap"].data
        placed = chart_uv(g, origin, density, res)
        for loops, face_uv in zip(g["loops"], placed):
            for li, uv in zip(loops, face_uv):
                uvs[li].uv = (float(uv[0]), float(uv[1]))
        lo = np.floor(np.min([f.min(axis=0) for f in placed], axis=0) * res).astype(int) - 2
        hi = np.ceil(np.max([f.max(axis=0) for f in placed], axis=0) * res).astype(int) + 2
        mask[max(0, res - hi[1]):res - lo[1], max(0, lo[0]):hi[0]] = True
    for obj in static_objs:
        obj.data.update()
    top = ", ".join(f"{n} {k}" for n, k in sorted(by_obj.items(), key=lambda kv: -kv[1])[:12])
    print(
        f"[bake] --outdoor-los: {len(eyes)} of {len(eyes_b)} eyes are under the sky; {swatch_faces:,} faces ({swatch_area:.0f} m2) "
        f"were packed as never seen, {sum(by_obj.values()):,} of them ({seen_area:.0f} m2) are seen from outdoors -> {len(groups):,} charts "
        f"at {density:.1f} texels/m ({res} atlas), {missed} did not fit, {mask.mean() * 100:.1f}% of the atlas, {time.time() - t0:.1f}s"
    )
    print(f"[bake] --outdoor-los faces by object: {top}")
    return mask


def build_lightmap_uvs(
    static_specs: list[dict],
    pack_margin: float,
    default_min_island_px_1k: float = 0.0,
    visibility_scores: dict[str, dict[int, float]] | None = None,
) -> tuple[list[bpy.types.Object], list[str], dict]:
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
            elif len(mesh.uv_layers) == 2 and mesh.uv_layers[1].name != "UVMap_Lightmap":
                # Blender's glTF importer packs sparse [TEXCOORD_0, TEXCOORD_2] (grain UV on
                # *-projected parts, with no TEXCOORD_1 yet) into uv_layers[0..1]. Copy uv_layers[1]
                # into index 2 (TEXCOORD_2) before overwriting index 1 with UVMap_Lightmap (TEXCOORD_1).
                src_grain = mesh.uv_layers[1]
                buf = [0.0] * (len(mesh.loops) * 2)
                src_grain.data.foreach_get("uv", buf)
                grain_uv = mesh.uv_layers.new(name="UVMap_Grain")
                grain_uv.data.foreach_set("uv", buf)
                lm_uv = mesh.uv_layers[1]
                lm_uv.name = "UVMap_Lightmap"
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
                default_ang = 85.0 if (visibility_scores is not None or obj.name.startswith("obj:")) else 66.0
                angle_deg = float(spec.get("smart_angle_limit_deg", default_ang))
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

    # Step 1a: General visibility-weighted per-island UV scaling across ALL static objects!
    # Unseen islands (undersides, backs against walls, buried ends) shrink to minimum (0.04x linear -> 0.16% area);
    # visible islands scale smoothly by how close & how often tracks/free-look eyes see them.
    unseen_faces_by_obj: dict[str, set[int]] = {}
    if visibility_scores is not None:
        island_records: list[tuple[bpy.types.Object, list[int], float, float]] = []
        vis_densities: list[float] = []
        total_vis_area = 0.0
        total_unseen_area = 0.0
        for obj in objs:
            cset = cyl_face_sets.get(obj.name, set())
            od = visibility_scores.get(obj.name, {})
            bm_v = bmesh.new()
            bm_v.from_mesh(obj.data)
            bm_v.faces.ensure_lookup_table()
            uv_l = bm_v.loops.layers.uv["UVMap_Lightmap"]
            mw = obj.matrix_world

            key_to_faces: dict[tuple[int, int, int], list[int]] = {}
            face_keys: dict[int, list[tuple[int, int, int]]] = {}
            face_area: dict[int, float] = {}
            for f in bm_v.faces:
                if f.index in cset:
                    continue
                verts = [mw @ v.co for v in f.verts]
                fa = 0.0
                for i in range(1, len(verts) - 1):
                    fa += 0.5 * (verts[i] - verts[0]).cross(verts[i + 1] - verts[0]).length
                face_area[f.index] = fa
                ks = []
                for loop in f.loops:
                    uv = loop[uv_l].uv
                    k = (loop.vert.index, int(round(uv.x * 1e4)), int(round(uv.y * 1e4)))
                    ks.append(k)
                    key_to_faces.setdefault(k, []).append(f.index)
                face_keys[f.index] = ks

            visited: set[int] = set()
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
                a_isl = sum(face_area[fi] for fi in isl)
                v_isl = sum(od.get(fi, 0.0) for fi in isl)
                if v_isl > 0.0:
                    dens = v_isl / max(a_isl, 0.05)
                    vis_densities.append(dens)
                    total_vis_area += a_isl
                else:
                    dens = 0.0
                    total_unseen_area += a_isl
                island_records.append((obj, isl, a_isl, dens))
            bm_v.free()

        med_dens = float(np.median(vis_densities)) if vis_densities else 1.0
        # Apply per-island scale per object
        by_obj: dict[str, list[tuple[list[int], float]]] = {}
        for obj, isl, _, dens in island_records:
            by_obj.setdefault(obj.name, []).append((isl, dens))
        n_unseen_isl = 0
        n_vis_isl = 0
        for obj in objs:
            entries = by_obj.get(obj.name)
            if not entries:
                continue
            bm_v = bmesh.new()
            bm_v.from_mesh(obj.data)
            bm_v.faces.ensure_lookup_table()
            uv_l = bm_v.loops.layers.uv["UVMap_Lightmap"]
            unseen_set = unseen_faces_by_obj.setdefault(obj.name, set())
            for isl, dens in entries:
                if dens <= 0.0:
                    s_vis = 0.04
                    unseen_set.update(isl)
                    n_unseen_isl += 1
                else:
                    ratio = dens / max(med_dens, 1e-6)
                    s_vis = max(0.85, min(2.35, ratio ** 0.28))
                    n_vis_isl += 1
                us = [loop[uv_l].uv.x for fi in isl for loop in bm_v.faces[fi].loops]
                vs = [loop[uv_l].uv.y for fi in isl for loop in bm_v.faces[fi].loops]
                cu, cv = 0.5 * (min(us) + max(us)), 0.5 * (min(vs) + max(vs))
                for fi in isl:
                    for loop in bm_v.faces[fi].loops:
                        uv = loop[uv_l].uv
                        uv.x = cu + (uv.x - cu) * s_vis
                        uv.y = cv + (uv.y - cv) * s_vis
            bm_v.to_mesh(obj.data)
            bm_v.free()
            obj.data.update()
        tot_a = max(total_vis_area + total_unseen_area, 1e-6)
        print(
            f"[bake] Visibility UV weighting: {n_vis_isl} visible islands ({total_vis_area:.1f} m2, {100*total_vis_area/tot_a:.1f}%), "
            f"{n_unseen_isl} unseen islands shrunk to 0.04x ({total_unseen_area:.1f} m2, {100*total_unseen_area/tot_a:.1f}% reclaimed), "
            f"median vis density={med_dens:.2f}"
        )

    # Step 1b: Enforce minimum 1K texel width per UV1 island on visible thin parts (ropes, rails, barriers, thatch eave)
    # so no visible island collapses to sub-pixel slivers that miss rasterization or sample dark gutters.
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
        has_explicit_min = "min_island_px_1k" in spec
        min_px_1k = float(spec.get("min_island_px_1k", default_min_island_px_1k))
        if min_px_1k <= 0.0:
            continue
        # When visibility weighting is active, skip global min_px bloat on tiny obj:* prop children
        # (which create thousands of tiny islands that inflate pack_margin); always honor explicit hero guards!
        if visibility_scores is not None and (not has_explicit_min) and obj.name.startswith("obj:"):
            continue
        cset = cyl_face_sets.get(obj.name, set())
        uset = unseen_faces_by_obj.get(obj.name, set())
        bm_i = bmesh.new()
        bm_i.from_mesh(obj.data)
        bm_i.faces.ensure_lookup_table()
        uv_l = bm_i.loops.layers.uv["UVMap_Lightmap"]

        # Connected UV1 islands via shared (vert_index, quantized_uv) — skip unseen islands!
        key_to_faces: dict[tuple[int, int, int], list[int]] = {}
        face_keys: dict[int, list[tuple[int, int, int]]] = {}
        for f in bm_i.faces:
            if f.index in cset or f.index in uset:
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

    # Step 2: Multi-object pack ONLY VISIBLE non-cylindrical islands into [0, 1]^2 preserving relative weights!
    # Unseen islands (48,951+ undersides/backs/buried faces) are excluded from pack_islands so their margins
    # consume 0% of the atlas, and placed into a tiny flat-fill corner [0.001, 0.003]^2.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap_Lightmap"]
    bpy.context.view_layer.objects.active = objs[0]

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    has_excluded = bool(cyl_face_sets or any(unseen_faces_by_obj.values()))
    if has_excluded:
        for obj in objs:
            cset = cyl_face_sets.get(obj.name) or set()
            uset = unseen_faces_by_obj.get(obj.name) or set()
            bm_e = bmesh.from_edit_mesh(obj.data)
            bm_e.faces.ensure_lookup_table()
            for f in bm_e.faces:
                f.select = (f.index not in cset) and (f.index not in uset)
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

    # Remap packed visible UVs slightly inward [0.008, 0.996] so [0.000, 0.006]^2 is strictly reserved
    # as an isolated flat-fill swatch for unseen faces (zero overlap with any visible island or mip gutter).
    if unseen_faces_by_obj:
        for obj in objs:
            cset = cyl_face_sets.get(obj.name) or set()
            uset = unseen_faces_by_obj.get(obj.name) or set()
            bm_u = bmesh.new()
            bm_u.from_mesh(obj.data)
            bm_u.faces.ensure_lookup_table()
            uv_l = bm_u.loops.layers.uv["UVMap_Lightmap"]
            for f in bm_u.faces:
                if f.index in cset:
                    continue
                if f.index in uset:
                    for loop in f.loops:
                        loop[uv_l].uv = (0.0025, 0.0025)
                else:
                    for loop in f.loops:
                        u0, v0 = loop[uv_l].uv.x, loop[uv_l].uv.y
                        loop[uv_l].uv = (0.008 + u0 * 0.988, 0.008 + v0 * 0.988)
            bm_u.to_mesh(obj.data)
            bm_u.free()
            obj.data.update()

    # Step 2b: If continuous cylindrical strips exist, dedicate a seamless horizontal strip zone at v in [0.006, band_h]
    # and remap packed non-cylindrical islands cleanly into [0.005, 0.995] x [band_h + 0.010, 0.995].
    if cyl_bands:
        n_bands = len(cyl_bands)
        pad_v = 0.003 if n_bands > 10 else 0.006  # ~6 px at 2K / ~12 px at 4K between cylindrical bands
        band_h = min(0.22 if n_bands > 10 else 0.32, max(0.16, 0.014 * n_bands + 0.04)) if n_bands > 10 else min(0.32, max(0.20, 0.035 * n_bands + 0.06))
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
                if face.index in cset or face.index in (unseen_faces_by_obj.get(obj.name) or set()):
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

    # Compute top-20 most-seen (object, material) surfaces at 1024 / 2048 / 4096 tiers!
    top20_surfaces: list[dict] = []
    if visibility_scores is not None:
        surf_agg: dict[tuple[str, str], list[float]] = {}  # (obj, mat) -> [vis_sum, vis_world_a, vis_uv_a]
        for obj in objs:
            od = visibility_scores.get(obj.name, {})
            if not od:
                continue
            bm_s = bmesh.new()
            bm_s.from_mesh(obj.data)
            uv_l = bm_s.loops.layers.uv["UVMap_Lightmap"]
            mw = obj.matrix_world
            mats = [s.material.name if s.material else "default" for s in obj.material_slots]
            for f in bm_s.faces:
                fv = od.get(f.index, 0.0)
                if fv <= 0.0:
                    continue
                mname = mats[f.material_index] if f.material_index < len(mats) else "default"
                verts = [mw @ v.co for v in f.verts]
                fa = 0.0
                for i in range(1, len(verts) - 1):
                    fa += 0.5 * (verts[i] - verts[0]).cross(verts[i + 1] - verts[0]).length
                uvs = [loop[uv_l].uv for loop in f.loops]
                ua = 0.0
                for i in range(1, len(uvs) - 1):
                    a, b, c = uvs[0], uvs[i], uvs[i + 1]
                    ua += 0.5 * abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x))
                rec = surf_agg.setdefault((obj.name, mname), [0.0, 0.0, 0.0])
                rec[0] += fv
                rec[1] += fa
                rec[2] += ua
            bm_s.free()
        ranked = sorted(surf_agg.items(), key=lambda kv: -kv[1][0])[:25]
        for (oname, mname), (vsum, wa, ua) in ranked:
            px_1k = math.sqrt((ua * 1024.0 * 1024.0) / max(wa, 1e-6))
            top20_surfaces.append({
                "object": oname,
                "material": mname,
                "vis_score": round(vsum, 1),
                "visible_world_area_m2": round(wa, 2),
                "uv_area_frac": round(ua, 5),
                "px_per_m_1024": round(px_1k, 1),
                "px_per_m_2048": round(px_1k * 2.0, 1),
                "px_per_m_4096": round(px_1k * 4.0, 1),
            })
        print("[bake] Top 20 most-seen surfaces (visible faces only):")
        for idx_s, srec in enumerate(top20_surfaces[:20], 1):
            print(
                f"  #{idx_s:2d} {srec['object']:22s} {srec['material']:26s} vis={srec['vis_score']:7.1f} "
                f"area={srec['visible_world_area_m2']:6.1f}m2  1K={srec['px_per_m_1024']:5.1f}  "
                f"2K={srec['px_per_m_2048']:5.1f}  4K={srec['px_per_m_4096']:5.1f} px/m"
            )

    return objs, resolved_part_names, {
        "utilization": round(total_uv_area, 4),
        "objects": per_obj_stats,
        "top20_visibility": top20_surfaces[:20],
    }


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


def rasterize_uv_footprint(objs: list[bpy.types.Object], res: int, pad: float) -> np.ndarray:
    """Top-down boolean mask (res, res) of the lightmap texels within `pad` texels of these objects' UV triangles. With
    pad 0, the texels whose centres they cover; a triangle too small to cover any is still found with a pad."""
    mask = np.zeros((res, res), dtype=bool)
    reach = pad + 1e-3
    for obj in objs:
        if obj.type != "MESH" or "UVMap_Lightmap" not in obj.data.uv_layers:
            continue
        uv_layer = obj.data.uv_layers["UVMap_Lightmap"].data
        for poly in obj.data.polygons:
            pts = [(float(uv_layer[li].uv[0]) * (res - 1), (1.0 - float(uv_layer[li].uv[1])) * (res - 1)) for li in poly.loop_indices]
            for k in range(1, len(pts) - 1):
                tri = (pts[0], pts[k], pts[k + 1])
                xmin = max(0, int(math.floor(min(p[0] for p in tri) - pad)))
                xmax = min(res - 1, int(math.ceil(max(p[0] for p in tri) + pad)))
                ymin = max(0, int(math.floor(min(p[1] for p in tri) - pad)))
                ymax = min(res - 1, int(math.ceil(max(p[1] for p in tri) + pad)))
                if xmax < xmin or ymax < ymin:
                    continue
                xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
                ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]
                near = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=bool)
                sides = []
                for (ax, ay), (bx, by) in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    dx, dy = bx - ax, by - ay
                    t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
                    near |= (xs - ax - t * dx) ** 2 + (ys - ay - t * dy) ** 2 <= reach * reach
                    sides.append(dx * (ys - ay) - dy * (xs - ax))
                area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0])
                if abs(area) > 1e-9:
                    near |= (sides[0] * area >= 0) & (sides[1] * area >= 0) & (sides[2] * area >= 0)
                mask[ymin : ymax + 1, xmin : xmax + 1] |= near
    return mask


def rasterize_glass_uv_mask(
    static_objs: list[bpy.types.Object],
    glass_slots: dict[str, set[int]],
    res: int,
) -> np.ndarray:
    """Return top-down boolean mask (res, res) of all UVMap_Lightmap texels belonging to window-glass polygons."""
    mask = np.zeros((res, res), dtype=bool)
    if not glass_slots:
        return mask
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
            if len(pts) < 3:
                continue
            n_polys += 1
            x0, y0 = pts[0]
            for k in range(1, len(pts) - 1):
                x1, y1 = pts[k]
                x2, y2 = pts[k + 1]
                xmin = max(0, int(math.floor(min(x0, x1, x2))))
                xmax = min(res - 1, int(math.ceil(max(x0, x1, x2))))
                ymin = max(0, int(math.floor(min(y0, y1, y2))))
                ymax = min(res - 1, int(math.ceil(max(y0, y1, y2))))
                if xmax < xmin or ymax < ymin:
                    continue
                denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(denom) < 1e-8:
                    continue
                xs = np.arange(xmin, xmax + 1, dtype=np.float32)[None, :]
                ys = np.arange(ymin, ymax + 1, dtype=np.float32)[:, None]
                w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
                w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                mask[ymin : ymax + 1, xmin : xmax + 1] |= inside
    if n_polys:
        print(f"[bake] Neutralized {n_polys} window-glass polygons ({int(mask.sum())} texels -> 1.0 neutral, zero darkening)")
    return mask


def srgb_hex_to_linear_rgba(hex_str: str) -> tuple[float, float, float, float]:
    """Convert '#rrggbb' sRGB hex string to linear RGBA tuple."""
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return (0.3, 0.3, 0.3, 1.0)
    vals = []
    for i in (0, 2, 4):
        c = int(s[i : i + 2], 16) / 255.0
        vals.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (vals[0], vals[1], vals[2], 1.0)


def load_material_library(repo_root: Path) -> dict:
    """Load app/public/textures/library.json materials dict for hydrating stripped GLBs."""
    lib_path = repo_root / "app" / "public" / "textures" / "library.json"
    if not lib_path.is_file():
        return {}
    try:
        doc = json.loads(lib_path.read_text())
        return doc.get("materials", {}) if isinstance(doc, dict) else {}
    except Exception as exc:
        print(f"[bake] WARN: failed to load {lib_path}: {exc}")
        return {}


def extract_material_library_ids(mat: bpy.types.Material | None) -> tuple[str | None, str | None]:
    """Extract (material_id, variant_id) from glTF extras imported as Blender custom properties."""
    if mat is None:
        return None, None
    mid = mat.get("windmill_material_id")
    vid = mat.get("windmill_variant_id")
    if not mid:
        lib = mat.get("library")
        if isinstance(lib, dict) or hasattr(lib, "get"):
            mid = lib.get("material")
            vid = vid or lib.get("variant")
    return (str(mid) if mid else None), (str(vid) if vid else None)


def material_needs_library_hydration(mat: bpy.types.Material | None, lib_materials: dict) -> bool:
    """True when a material came from a stripped (0-image) GLB with unlinked Base Color and a library entry."""
    if mat is None or not lib_materials or is_transparent_window_glass(mat):
        return False
    mid, _ = extract_material_library_ids(mat)
    if not mid or mid not in lib_materials:
        return False
    if not mat.use_nodes or not mat.node_tree:
        return True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False
    return not bsdf.inputs["Base Color"].is_linked


def resolve_library_basecolor_png(
    lib_materials: dict,
    mid: str,
    vid: str | None,
    repo_root: Path,
    ktx_cache_dir: Path | None = None,
) -> tuple[Path | None, dict, dict]:
    """Resolve (basecolor_png_path, family_dict, variant_dict) from library.json -> assets/materials/*.png
    or (when only a KTX2 exists in app/public/textures/) auto-unpack via basisu into ktx_cache_dir."""
    mdata = lib_materials.get(mid) or {}
    variants = mdata.get("variants") or {}
    vdata = variants.get(vid) if vid and vid in variants else variants.get("default")
    if not vdata and variants:
        vdata = next(iter(variants.values()))
    vdata = vdata or {}
    bc_ktx = str((vdata.get("maps") or {}).get("1k", {}).get("basecolor", ""))
    png_path = None
    if bc_ktx:
        rel = bc_ktx
        for pref in ("textures/", "textures-phone/", "textures-preview/"):
            if rel.startswith(pref):
                rel = rel[len(pref) :]
                break
        stem = rel[:-5] if rel.endswith(".ktx2") else rel
        base_dir = repo_root / "assets" / "materials"
        for suffix in (".png", "_1k.png", "_2k.png"):
            cand = base_dir / f"{stem}{suffix}"
            if cand.is_file():
                png_path = cand
                break
        if png_path is None and ktx_cache_dir is not None:
            ktx_path = repo_root / "app" / "public" / bc_ktx
            if ktx_path.is_file():
                safe_name = f"{mid}__{vid or 'default'}".replace("/", "_")
                sub_dir = ktx_cache_dir / safe_name
                sub_dir.mkdir(parents=True, exist_ok=True)
                existing = next(sub_dir.glob("*_unpacked_rgba_RGBA32_level_0_*.png"), None)
                if existing is None:
                    import subprocess as _sp
                    _sp.run(
                        ["basisu", "-unpack", "-file", str(ktx_path), "-output_path", str(sub_dir), "-no_ktx"],
                        check=False,
                        stdout=_sp.DEVNULL,
                        stderr=_sp.DEVNULL,
                    )
                    existing = next(sub_dir.glob("*_unpacked_rgba_RGBA32_level_0_*.png"), None)
                    if existing is None:
                        existing = next(sub_dir.glob("*_unpacked_rgba_ASTC_LDR_4X4_RGBA_level_0_*.png"), None)
                if existing is not None and existing.is_file():
                    png_path = existing
    return png_path, mdata, vdata


def apply_shed_gain(nt: bpy.types.NodeTree, bc_inp, gain: tuple[float, float, float], dark_only: bool) -> None:
    """Multiply whatever feeds Base Color by the shed's calibrated gain, as the app's shader does (shed-surface.ts): all of
    it, or only the dark texels. Vector maths, so a gain over 1 is not clamped."""
    albedo = bc_inp.links[0].from_socket
    times = nt.nodes.new("ShaderNodeVectorMath")
    times.operation = "MULTIPLY"
    times.name = "shed calibration"
    nt.links.new(albedo, times.inputs[0])
    if not dark_only:
        times.inputs[1].default_value = gain
    else:
        luma = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(albedo, luma.inputs["Color"])
        weight = nt.nodes.new("ShaderNodeMapRange")
        weight.interpolation_type = "SMOOTHSTEP"
        weight.inputs["From Min"].default_value = DARK_FROM
        weight.inputs["From Max"].default_value = DARK_TO
        weight.inputs["To Min"].default_value = 1.0
        weight.inputs["To Max"].default_value = 0.0
        nt.links.new(luma.outputs["Val"], weight.inputs["Value"])
        extra = nt.nodes.new("ShaderNodeVectorMath")
        extra.operation = "SCALE"
        extra.inputs[0].default_value = tuple(g - 1.0 for g in gain)
        nt.links.new(weight.outputs["Result"], extra.inputs["Scale"])
        whole = nt.nodes.new("ShaderNodeVectorMath")
        whole.operation = "ADD"
        whole.inputs[0].default_value = (1.0, 1.0, 1.0)
        nt.links.new(extra.outputs["Vector"], whole.inputs[1])
        nt.links.new(whole.outputs["Vector"], times.inputs[1])
    nt.links.new(times.outputs["Vector"], bc_inp)


def hydrate_stripped_library_material(
    mat: bpy.types.Material,
    uv0_name: str | None,
    lib_materials: dict,
    repo_root: Path,
    img_cache: dict[str, bpy.types.Image],
    ktx_cache_dir: Path | None = None,
) -> bool:
    """Populate real wood/brick/thatch basecolor PNG + roughness/metallic/clearcoat onto a temporary bake copy of a
    stripped (0-image) GLB material so Cycles indirect diffuse/specular bounce matches the textured app."""
    if not material_needs_library_hydration(mat, lib_materials):
        return False
    mid, vid = extract_material_library_ids(mat)
    if not mid:
        return False
    png_path, mdata, vdata = resolve_library_basecolor_png(lib_materials, mid, vid, repo_root, ktx_cache_dir)
    if not mdata:
        return False

    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False

    bc_inp = bsdf.inputs["Base Color"]
    if png_path is not None and uv0_name:
        key = str(png_path)
        img = img_cache.get(key)
        if img is None:
            img = bpy.data.images.load(key, check_existing=False)
            img.colorspace_settings.name = "sRGB"
            img_cache[key] = img
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = uv0_name
        t_bc = nt.nodes.new("ShaderNodeTexImage")
        t_bc.image = img
        nt.links.new(uv_node.outputs["UV"], t_bc.inputs["Vector"])
        dg = vdata.get("diffuseGain", mdata.get("diffuseGain"))
        if isinstance(dg, (list, tuple)) and len(dg) >= 3:
            n_dg = nt.nodes.new("ShaderNodeMix")
            n_dg.data_type = "RGBA"
            n_dg.blend_type = "MULTIPLY"
            n_dg.inputs["Factor"].default_value = 1.0
            n_dg.inputs[7].default_value = (float(dg[0]), float(dg[1]), float(dg[2]), 1.0)
            nt.links.new(t_bc.outputs["Color"], n_dg.inputs[6])
            nt.links.new(n_dg.outputs[2], bc_inp)
        else:
            nt.links.new(t_bc.outputs["Color"], bc_inp)
        shed = shed_gains().get(vid) if mid == SHED_LIBRARY else None
        if shed:
            apply_shed_gain(nt, bc_inp, shed, vid in DARK_ONLY)
            print(f"[bake] Shed calibration: {mid}/{vid} x {shed}{' (dark texels)' if vid in DARK_ONLY else ''}")
        alpha_mode = str(vdata.get("alpha") or mdata.get("alpha") or "OPAQUE").upper()
        if alpha_mode in ("BLEND", "MASK") and "Alpha" in bsdf.inputs and not bsdf.inputs["Alpha"].is_linked:
            nt.links.new(t_bc.outputs["Alpha"], bsdf.inputs["Alpha"])
    elif vdata.get("color"):
        bc_inp.default_value = srgb_hex_to_linear_rgba(str(vdata["color"]))

    metallic = vdata.get("metallic", mdata.get("metallic"))
    if metallic is not None and "Metallic" in bsdf.inputs and not bsdf.inputs["Metallic"].is_linked:
        bsdf.inputs["Metallic"].default_value = float(metallic)

    roughness = vdata.get("roughness", mdata.get("roughness"))
    if roughness is not None and "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
        if isinstance(roughness, (list, tuple)) and len(roughness) >= 2:
            r_val = 0.5 * (float(roughness[0]) + float(roughness[1]))
        else:
            r_val = float(roughness)
        bsdf.inputs["Roughness"].default_value = max(0.05, min(1.0, r_val))

    clearcoat = vdata.get("clearcoat", mdata.get("clearcoat"))
    if clearcoat is not None and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = max(0.0, min(1.0, float(clearcoat)))
        cc_rough = vdata.get("clearcoatRoughness", mdata.get("clearcoatRoughness"))
        if cc_rough is not None and "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = max(0.02, min(1.0, float(cc_rough)))
        if "Coat IOR" in bsdf.inputs:
            bsdf.inputs["Coat IOR"].default_value = float(vdata.get("clearcoatIor", 1.333))

    return True


def prepare_reed_photo_band_pngs(
    material_repo: Path,
    ktx_cache_dir: Path,
    bake_albedo_doc: dict | None = None,
) -> dict[str, Path]:
    """Unpack mat-r12's real 4-band reed.ktx2 photo atlas into 4 calibrated tileable PNG maps
    matching lanes/mat-r12 reed-surface.ts L130-177, and check each band's linear RGB mean
    against surface-linear-rgb.json (acceptance target <= 5%)."""
    reed_ktx = material_repo / "app" / "public" / "textures" / "relief" / "reed.ktx2"
    if not reed_ktx.is_file():
        return {}
    sub = ktx_cache_dir / "reed_photo_bands"
    sub.mkdir(parents=True, exist_ok=True)
    raw_png = next(sub.glob("*_unpacked_rgba_RGBA32_level_0_*.png"), None)
    if raw_png is None:
        import subprocess as _sp
        _sp.run(
            ["basisu", "-unpack", "-file", str(reed_ktx), "-output_path", str(sub), "-no_ktx"],
            check=True,
            stdout=_sp.DEVNULL,
            stderr=_sp.DEVNULL,
        )
        raw_png = next(sub.glob("*_unpacked_rgba_RGBA32_level_0_*.png"), None)
        if raw_png is None:
            raw_png = next(sub.glob("*_unpacked_rgba_ASTC_LDR_4X4_RGBA_level_0_*.png"), None)
    if raw_png is None or not raw_png.is_file():
        return {}

    # Load via Blender's image API (no PIL dependency inside Blender Python!)
    im = bpy.data.images.load(str(raw_png), check_existing=False)
    w, h = im.size[0], im.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    # Blender image pixels are bottom-up; flip to top-down so row 0 matches KTX2 v=0
    srgb = buf.reshape(h, w, 4)[::-1, :, :3]
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power(np.clip((srgb + 0.055) / 1.055, 0.0, 1.0), 2.4))

    bh = h // 4
    b0 = lin[0:bh]          # v in [0.00, 0.25]: north-green-net
    b1 = lin[bh : 2 * bh]   # v in [0.25, 0.50]: upper-bare-reed (& cap-roll)
    b2 = lin[2 * bh : 3 * bh]  # v in [0.50, 0.75]: west-wire-over-straw
    b3 = lin[3 * bh : h]    # v in [0.75, 1.00]: north-bare-reed

    # Exact reed-surface.ts L131-177 linear transforms (including ~0.94 stem-cavity factor)
    bands_lin = {
        "north-green-net": np.maximum(0.001, (b0 - np.array([0.10, 0.16, 0.09])) * 1.13 + np.array([0.10, 0.16, 0.09]))
        * np.array([1.58, 1.53, 1.32]) * 0.94,
        "upper-bare-reed": np.maximum(0.001, (b1 - np.array([0.095, 0.060, 0.047])) * 1.22 + np.array([0.095, 0.060, 0.047]))
        * np.array([2.12, 1.97, 1.64]) * 0.94,
        "west-wire-over-straw": np.maximum(0.001, (b2 - np.array([0.27, 0.22, 0.14])) * 1.35 + np.array([0.27, 0.22, 0.14]))
        * np.array([1.44, 1.18, 0.96]),
        "north-bare-reed": np.maximum(0.001, (b3 - np.array([0.095, 0.079, 0.052])) * 1.20 + np.array([0.095, 0.079, 0.052]))
        * np.array([2.12, 1.91, 1.66]) * 0.92,
    }
    bands_lin["cap-roll"] = (
        np.maximum(0.001, (b1 - np.array([0.095, 0.060, 0.047])) * 1.22 + np.array([0.095, 0.060, 0.047]))
        * np.array([2.12, 1.97, 1.64]) * np.array([0.41, 0.47, 0.60])
    )

    sw = (bake_albedo_doc or {}).get("swatches") or {}
    gains = tower_gains()  # the tower thatch's calibration, the file the app's shader reads
    out_paths: dict[str, Path] = {}
    for k, arr in bands_lin.items():
        got = arr.mean(axis=(0, 1))
        if k in sw:
            ref = np.array(sw[k]["mean_linear_rgb"], dtype=np.float32)
            diff_pct = (got - ref) / np.maximum(ref, 1e-6) * 100.0
            print(
                f"[bake] Albedo map check {k:22s}: map={got.round(4).tolist()} "
                f"ref={ref.round(4).tolist()} diff={diff_pct.round(1).tolist()}%"
            )
        if k in gains:  # after the check above, which holds the photo's own transform to mat-r12's swatches
            arr = arr * np.array(gains[k], dtype=np.float32)
            print(f"[bake] Tower thatch calibration {k:22s}: gain={list(gains[k])} -> {arr.mean(axis=(0, 1)).round(4).tolist()}")
        srgb_out = linear_to_srgb(np.clip(arr, 0.0, 1.0))
        u8 = np.clip(np.round(srgb_out * 255.0), 0, 255).astype(np.uint8)
        p_out = sub / f"{k}.png"
        write_png_rgb(p_out, u8)
        out_paths[k] = p_out
    return out_paths


def apply_reed_photo_bounce_shader(
    mat: bpy.types.Material,
    band_pngs: dict[str, Path],
    img_cache: dict[str, bpy.types.Image],
    is_cap: bool = False,
) -> None:
    """Wire mat-r12's actual unpacked & calibrated reed.ktx2 basecolor maps into Cycles Principled BSDF
    using reed-surface.ts L85-171 exact world-space azimuthal/height zones (no constant-color fudge)."""
    if not mat.use_nodes or not mat.node_tree or not band_pngs:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return

    def load_tex(key: str, scale_u: float, scale_v: float, uv_sock) -> bpy.types.Node:
        p = str(band_pngs[key])
        im = img_cache.get(p)
        if im is None:
            im = bpy.data.images.load(p, check_existing=False)
            im.colorspace_settings.name = "sRGB"
            img_cache[p] = im
        n_map = nt.nodes.new("ShaderNodeMapping")
        n_map.inputs["Scale"].default_value = (scale_u, scale_v, 1.0)
        nt.links.new(uv_sock, n_map.inputs["Vector"])
        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_tex.image = im
        n_tex.extension = "REPEAT"
        nt.links.new(n_map.outputs["Vector"], n_tex.inputs["Vector"])
        return n_tex

    bc_in = bsdf.inputs["Base Color"]
    for lk in list(bc_in.links):
        nt.links.remove(lk)

    n_tc = nt.nodes.new("ShaderNodeTexCoord")
    if is_cap:
        t_cap = load_tex("cap-roll", 2.5, 2.5, n_tc.outputs["UV"])
        nt.links.new(t_cap.outputs["Color"], bc_in)
        return

    # World-space box/cylindrical tiling on octagon tower matching reed-surface.ts L80-171:
    # Blender Z-up pos = (x_gl, -z_gl, y_gl).
    n_geo = nt.nodes.new("ShaderNodeNewGeometry")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    n_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    n_norm = nt.nodes.new("ShaderNodeVectorMath"); n_norm.operation = "NORMALIZE"

    # warmFace = smoothstep(0.58, 0.91, dot(normalize((x_b, y_b)), (-0.96, +0.28)))
    n_dot_w = nt.nodes.new("ShaderNodeVectorMath"); n_dot_w.operation = "DOT_PRODUCT"
    n_dot_w.inputs[1].default_value = (-0.96, 0.28, 0.0)
    n_warm = nt.nodes.new("ShaderNodeMapRange")
    n_warm.interpolation_type = "SMOOTHSTEP"; n_warm.clamp = True
    n_warm.inputs["From Min"].default_value = 0.58
    n_warm.inputs["From Max"].default_value = 0.91

    # north = smoothstep(0.52, 0.91, dot(normalize((x_b, y_b)), (-0.23, +0.97)))
    n_dot_n = nt.nodes.new("ShaderNodeVectorMath"); n_dot_n.operation = "DOT_PRODUCT"
    n_dot_n.inputs[1].default_value = (-0.23, 0.97, 0.0)
    n_north = nt.nodes.new("ShaderNodeMapRange")
    n_north.interpolation_type = "SMOOTHSTEP"; n_north.clamp = True
    n_north.inputs["From Min"].default_value = 0.52
    n_north.inputs["From Max"].default_value = 0.91

    # onBand = 1 below z_b=9.60, 0 above
    n_band = nt.nodes.new("ShaderNodeMapRange")
    n_band.interpolation_type = "SMOOTHSTEP"; n_band.clamp = True
    n_band.inputs["From Min"].default_value = 9.55
    n_band.inputs["From Max"].default_value = 9.65
    n_band.inputs["To Min"].default_value = 1.0
    n_band.inputs["To Max"].default_value = 0.0

    # byDoor = warmFace * (1 - smoothstep(0.05, 0.68, z_gl=-y_b)) * (1 - smoothstep(8.82, 9.32, z_b))
    n_neg_y = nt.nodes.new("ShaderNodeMath"); n_neg_y.operation = "MULTIPLY"; n_neg_y.inputs[1].default_value = -1.0
    n_z_ok = nt.nodes.new("ShaderNodeMapRange")
    n_z_ok.interpolation_type = "SMOOTHSTEP"; n_z_ok.clamp = True
    n_z_ok.inputs["From Min"].default_value = 0.05; n_z_ok.inputs["From Max"].default_value = 0.68
    n_z_ok.inputs["To Min"].default_value = 1.0; n_z_ok.inputs["To Max"].default_value = 0.0
    n_h_ok = nt.nodes.new("ShaderNodeMapRange")
    n_h_ok.interpolation_type = "SMOOTHSTEP"; n_h_ok.clamp = True
    n_h_ok.inputs["From Min"].default_value = 8.82; n_h_ok.inputs["From Max"].default_value = 9.32
    n_h_ok.inputs["To Min"].default_value = 1.0; n_h_ok.inputs["To Max"].default_value = 0.0
    n_m1 = nt.nodes.new("ShaderNodeMath"); n_m1.operation = "MULTIPLY"
    n_m2 = nt.nodes.new("ShaderNodeMath"); n_m2.operation = "MULTIPLY"

    t_net = load_tex("north-green-net", 4.0, 4.0, n_tc.outputs["UV"])
    t_straw = load_tex("west-wire-over-straw", 4.5, 4.5, n_tc.outputs["UV"])
    t_upper = load_tex("upper-bare-reed", 3.5, 3.5, n_tc.outputs["UV"])
    t_nbare = load_tex("north-bare-reed", 4.0, 4.0, n_tc.outputs["UV"])

    mix_upper = nt.nodes.new("ShaderNodeMix"); mix_upper.data_type = "RGBA"
    mix_low = nt.nodes.new("ShaderNodeMix"); mix_low.data_type = "RGBA"
    mix_all = nt.nodes.new("ShaderNodeMix"); mix_all.data_type = "RGBA"

    nt.links.new(n_geo.outputs["Position"], n_sep.inputs["Vector"])
    nt.links.new(n_sep.outputs["X"], n_xy.inputs["X"])
    nt.links.new(n_sep.outputs["Y"], n_xy.inputs["Y"])
    nt.links.new(n_xy.outputs["Vector"], n_norm.inputs[0])
    nt.links.new(n_norm.outputs["Vector"], n_dot_w.inputs[0])
    nt.links.new(n_dot_w.outputs["Value"], n_warm.inputs["Value"])
    nt.links.new(n_norm.outputs["Vector"], n_dot_n.inputs[0])
    nt.links.new(n_dot_n.outputs["Value"], n_north.inputs["Value"])
    nt.links.new(n_sep.outputs["Z"], n_band.inputs["Value"])
    nt.links.new(n_sep.outputs["Y"], n_neg_y.inputs[0])
    nt.links.new(n_neg_y.outputs["Value"], n_z_ok.inputs["Value"])
    nt.links.new(n_sep.outputs["Z"], n_h_ok.inputs["Value"])
    nt.links.new(n_warm.outputs["Result"], n_m1.inputs[0])
    nt.links.new(n_z_ok.outputs["Result"], n_m1.inputs[1])
    nt.links.new(n_m1.outputs["Value"], n_m2.inputs[0])
    nt.links.new(n_h_ok.outputs["Result"], n_m2.inputs[1])

    nt.links.new(n_north.outputs["Result"], mix_upper.inputs["Factor"])
    nt.links.new(t_upper.outputs["Color"], mix_upper.inputs[6])
    nt.links.new(t_nbare.outputs["Color"], mix_upper.inputs[7])

    nt.links.new(n_m2.outputs["Value"], mix_low.inputs["Factor"])
    nt.links.new(t_net.outputs["Color"], mix_low.inputs[6])
    nt.links.new(t_straw.outputs["Color"], mix_low.inputs[7])

    nt.links.new(n_band.outputs["Result"], mix_all.inputs["Factor"])
    nt.links.new(mix_upper.outputs[2], mix_all.inputs[6])
    nt.links.new(mix_low.outputs[2], mix_all.inputs[7])
    nt.links.new(mix_all.outputs[2], bc_in)


def apply_wet_deck_bounce_shader(
    mat: bpy.types.Material,
    obj: bpy.types.Object,
    wet_doc: dict,
    img_cache: dict[str, bpy.types.Image],
) -> None:
    """Hydrate mat-r12's signed-off wet deck v4 material (diffuse wet-timber-srgb.png on UVMap_Grain +
    glossy rain-film clearcoat) onto part:stage stage-deck so Cycles bounces real overcast sky off the wet planks."""
    if not mat.use_nodes or not mat.node_tree:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    diff_path = Path(wet_doc["diffuse_srgb"])
    if diff_path.is_file():
        key = str(diff_path)
        img = img_cache.get(key)
        if img is None:
            img = bpy.data.images.load(key, check_existing=False)
            img.colorspace_settings.name = "sRGB"
            img_cache[key] = img
        for lk in list(bsdf.inputs["Base Color"].links):
            nt.links.remove(lk)
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "UVMap_Grain" if "UVMap_Grain" in obj.data.uv_layers else obj.data.uv_layers[0].name
        map_node = nt.nodes.new("ShaderNodeMapping")
        map_node.inputs["Scale"].default_value = (1.0, 2.0, 1.0)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(uv_node.outputs["UV"], map_node.inputs["Vector"])
        nt.links.new(map_node.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    r_rng = wet_doc.get("roughness", [0.36, 0.53])
    r_mean = 0.5 * (float(r_rng[0]) + float(r_rng[1])) if isinstance(r_rng, (list, tuple)) else float(r_rng)
    if "Roughness" in bsdf.inputs:
        for lk in list(bsdf.inputs["Roughness"].links):
            nt.links.remove(lk)
        bsdf.inputs["Roughness"].default_value = r_mean
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(wet_doc.get("coat_weight", 0.85))
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = float(wet_doc.get("coat_roughness", 0.075))
    if "Coat IOR" in bsdf.inputs:
        bsdf.inputs["Coat IOR"].default_value = float(wet_doc.get("water_ior", 1.333))
    print(
        f"[bake] Applied wet-deck v4 bounce on {obj.name}/{mat.name}: "
        f"diffuse={diff_path.name} (lin_mean={wet_doc.get('linear_mean')}), "
        f"rough={r_mean:.3f}, coat={wet_doc.get('coat_weight')}, "
        f"coat_rough={wet_doc.get('coat_roughness')}, IOR={wet_doc.get('water_ior')}"
    )


def prepare_temp_bake_materials(
    static_objs: list[bpy.types.Object],
    all_scene_meshes: list[bpy.types.Object],
    bake_cfg: dict,
    bake_img: bpy.types.Image,
    material_repo: Path = REPO_ROOT,
    bake_albedo_doc: dict | None = None,
    wet_deck_doc: dict | None = None,
) -> tuple[
    dict[str, list[bpy.types.Material | None]],
    list[bpy.types.Material],
    list[bpy.types.Node],
    dict[str, set[int]],
    list[bpy.types.Image],
]:
    """Duplicate materials onto temporary bake copies so we never mutate exported GLB materials.
    When the source GLB is stripped (0 embedded images, 0.80 default grey baseColorFactor), hydrate
    real library basecolor PNGs + metallic/roughness/clearcoat onto temp copies across ALL scene meshes so
    Cycles multi-bounce irradiance & probes match the textured app while keeping exported GLBs image-free."""
    orig_mats: dict[str, list[bpy.types.Material | None]] = {}
    temp_mats: list[bpy.types.Material] = []
    tex_nodes: list[bpy.types.Node] = []
    glass_slots: dict[str, set[int]] = {}

    lib_materials = load_material_library(material_repo)
    ktx_cache_dir = Path(tempfile.mkdtemp(prefix="wp22_ktx_hydr_"))
    print(f"[bake] Hydrating bounce materials from {material_repo} ({len(lib_materials)} library families)")
    reed_band_pngs = prepare_reed_photo_band_pngs(material_repo, ktx_cache_dir, bake_albedo_doc)
    img_cache: dict[str, bpy.types.Image] = {}
    shared_hydrated: dict[tuple[str, str | None], bpy.types.Material] = {}
    hydrated_slots = 0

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
        needs_hydr = any(material_needs_library_hydration(slot.material, lib_materials) for slot in obj.material_slots)

        if not is_static and not is_chalk_hero and not has_glass and not needs_hydr:
            continue

        if len(obj.data.materials) == 0:
            m = bpy.data.materials.new(f"__bake_default_{obj.name}")
            m.use_nodes = True
            obj.data.materials.append(m)
            temp_mats.append(m)

        uv0_name = obj.data.uv_layers[0].name if len(obj.data.uv_layers) > 0 else None

        for idx, slot in enumerate(obj.material_slots):
            src = slot.material
            is_glass = is_transparent_window_glass(src)
            can_share = (not is_static) and (not is_chalk_hero) and (not is_glass) and (src is not None)
            if can_share:
                share_key = (src.name, uv0_name)
                if share_key in shared_hydrated:
                    obj.material_slots[idx].material = shared_hydrated[share_key]
                    continue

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
            else:
                if hydrate_stripped_library_material(dup, uv0_name, lib_materials, material_repo, img_cache, ktx_cache_dir):
                    hydrated_slots += 1
                # Use the material work's actual unpacked & calibrated reed.ktx2 basecolor maps for roof v6 thatch & cap-roll
                # (part:weeg boards v2 & part:stage dry deck already use their actual hydrated maps from material_repo!).
                if reed_band_pngs:
                    src_l = src.name.lower() if src else ""
                    if obj.name == "part:thatch" and "thatch_body" in src_l:
                        apply_reed_photo_bounce_shader(dup, reed_band_pngs, img_cache, is_cap=False)
                    elif obj.name == "part:cap" and "thatch" in src_l:
                        apply_reed_photo_bounce_shader(dup, reed_band_pngs, img_cache, is_cap=True)
                if wet_deck_doc is not None:
                    src_l = src.name.lower() if src else ""
                    if obj.name == "part:stage" and ("stage_deck" in src_l or "stage-deck" in src_l or "chevron" in src_l):
                        apply_wet_deck_bounce_shader(dup, obj, wet_deck_doc, img_cache)
                # Real physical specular water reflection on Zaan river (glossy sky reflection, IOR=1.333):
                if obj.name == "part:water":
                    bsdf_w = next((n for n in dup.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if bsdf_w:
                        for lk in list(bsdf_w.inputs["Base Color"].links):
                            dup.node_tree.links.remove(lk)
                        bsdf_w.inputs["Base Color"].default_value = (0.12, 0.14, 0.16, 1.0)
                        if "Roughness" in bsdf_w.inputs:
                            for lk in list(bsdf_w.inputs["Roughness"].links):
                                dup.node_tree.links.remove(lk)
                            bsdf_w.inputs["Roughness"].default_value = 0.12
                        if "Specular IOR Level" in bsdf_w.inputs:
                            bsdf_w.inputs["Specular IOR Level"].default_value = 0.75
                        if "IOR" in bsdf_w.inputs:
                            bsdf_w.inputs["IOR"].default_value = 1.333
                if chalk_albedo is not None:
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
            elif can_share:
                shared_hydrated[(src.name, uv0_name)] = dup

            obj.material_slots[idx].material = dup

    temp_images = list(img_cache.values())
    if hydrated_slots > 0 or temp_images:
        print(
            f"[bake] Hydrated {hydrated_slots} stripped material slots with {len(temp_images)} library PNG textures "
            f"for physically accurate Cycles bounce (original 0-image materials preserved for GLB export)"
        )
    return orig_mats, temp_mats, tex_nodes, glass_slots, temp_images


def restore_materials(
    orig_mats: dict[str, list[bpy.types.Material | None]],
    temp_mats: list[bpy.types.Material],
    temp_images: list[bpy.types.Image] | None = None,
) -> None:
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
    if temp_images:
        for img in temp_images:
            if img.users == 0:
                bpy.data.images.remove(img)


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
        voronoi_src = mask & (out.max(axis=-1) > 1e-4)
        if not np.any(voronoi_src):
            voronoi_src = mask
        try:
            from scipy.ndimage import distance_transform_edt

            _, inds = distance_transform_edt(~voronoi_src, return_indices=True)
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

    # Optional rotationally-invariant moving parts (e.g., central vertical spindle-s / spindle-n) kept
    # visible during probe baking so they cast real central-pillar occlusion between opposite stones.
    prev_hide: dict[str, bool] = {}
    keep_names = list(probe_cfg.get("keep_visible", []))
    if keep_names:
        def _unhide_tree(obj: bpy.types.Object) -> None:
            if obj.name not in prev_hide:
                prev_hide[obj.name] = obj.hide_render
                obj.hide_render = False
            for ch in obj.children:
                _unhide_tree(ch)
        for kn in keep_names:
            root_o = bpy.data.objects.get(kn)
            if root_o is not None:
                _unhide_tree(root_o)
            else:
                for o in bpy.data.objects:
                    if o.name == kn or o.name.startswith(kn + "."):
                        _unhide_tree(o)
        if prev_hide:
            print(f"[bake] Probe keep_visible enabled for {len(prev_hide)} object(s): {keep_names}")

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

    # Restore light camera visibility & keep_visible hidden state
    if light_col:
        for lo in light_col.objects:
            if lo.name in prev_vis:
                lo.visible_camera = prev_vis[lo.name]
    for oname, was_hidden in prev_hide.items():
        o = bpy.data.objects.get(oname)
        if o is not None:
            o.hide_render = was_hidden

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
                alpha_inp = bsdf.inputs.get("Alpha")
                has_alpha = alpha_inp is not None and (alpha_inp.is_linked or float(alpha_inp.default_value) < 0.999)
                if has_alpha:
                    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                    mix_sh = nt.nodes.new("ShaderNodeMixShader")
                    if alpha_inp.is_linked:
                        nt.links.new(alpha_inp.links[0].from_socket, mix_sh.inputs["Fac"])
                    else:
                        mix_sh.inputs["Fac"].default_value = float(alpha_inp.default_value)
                    nt.links.new(tr.outputs["BSDF"], mix_sh.inputs[1])
                    nt.links.new(em.outputs["Emission"], mix_sh.inputs[2])
                    nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])
                else:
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
    args = parse_args()
    if args.verify_sh_axes:
        verify_cycles_sh_axes()
        return

    t_start = time.time()
    cfg_all = load_areas(args.config)
    if args.area not in cfg_all["areas"]:
        raise SystemExit(f"Unknown area '{args.area}'. Available: {list(cfg_all['areas'].keys())}")
    area_cfg = cfg_all["areas"][args.area]
    bake_cfg = area_cfg["bake"]

    glb_in = Path(args.glb).resolve()
    out_dir = Path(args.out).resolve()
    bake_name = bake_folder(out_dir, args.area, args.lamps_only)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_diff = args.samples if args.samples is not None else int(bake_cfg.get("samples_diffuse", 128))
    samples_ao = args.ao_samples if args.ao_samples is not None else int(bake_cfg.get("samples_ao", 64))
    ao_dist = float(bake_cfg.get("ao_distance_m", 1.25))
    ao_blend = float(bake_cfg.get("ao_blend", 0.22))
    margin_2k = int(bake_cfg.get("margin_px_2k", 16))
    pack_margin = float(bake_cfg.get("uv_pack_margin", 0.005))
    exposure_scale = float(args.exposure_scale if args.exposure_scale is not None else bake_cfg.get("exposure_scale", 1.0))

    # 1. Clean scene & import GLB (shim sparse [TEXCOORD_0, TEXCOORD_2] without TEXCOORD_1 so
    # Blender's glTF importer doesn't stop at TEXCOORD_1 and silently drop TEXCOORD_2 grain UVs!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[bake] Importing {glb_in} ...")
    import struct as _struct
    _raw_glb = glb_in.read_bytes()
    _clen = _struct.unpack_from("<I", _raw_glb, 12)[0]
    _gdoc = json.loads(_raw_glb[20 : 20 + _clen])
    _patched_tc2 = 0
    for _m in _gdoc.get("meshes", []):
        for _pr in _m.get("primitives", []):
            _a = _pr.get("attributes", {})
            if "TEXCOORD_2" in _a and "TEXCOORD_1" not in _a and "TEXCOORD_0" in _a:
                _a["TEXCOORD_1"] = _a["TEXCOORD_0"]
                _patched_tc2 += 1
    if _patched_tc2:
        _bin_chunk = _raw_glb[20 + _clen :]
        _jbytes = json.dumps(_gdoc, separators=(",", ":")).encode("utf-8")
        while len(_jbytes) % 4:
            _jbytes += b" "
        _shim_bytes = (
            _struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(_jbytes) + len(_bin_chunk))
            + _struct.pack("<II", len(_jbytes), 0x4E4F534A)
            + _jbytes
            + _bin_chunk
        )
        with tempfile.TemporaryDirectory() as _td:
            _shim_glb = Path(_td) / "mill_tc2_shim.glb"
            _shim_glb.write_bytes(_shim_bytes)
            print(f"[bake] Pre-import TEXCOORD_2 shim applied to {_patched_tc2} sparse primitives")
            bpy.ops.import_scene.gltf(filepath=str(_shim_glb))
        del _raw_glb, _gdoc, _bin_chunk, _jbytes, _shim_bytes
    else:
        del _raw_glb, _gdoc
        bpy.ops.import_scene.gltf(filepath=str(glb_in))
    sc = bpy.context.scene

    # 2. Configure Cycles Metal GPU & real 30 Nov overcast HDRI world
    device_mode = configure_cycles_metal(sc, samples=samples_diff, max_bounces=8)
    lighting_json = REPO_ROOT / cfg_all["lighting_preset_file"]
    preset_id = args.preset or cfg_all["default_preset"]
    preset = setup_world_hdri(
        sc,
        lighting_json,
        preset_id,
        rot_z_override_deg=area_cfg.get("world_rotation_z_deg"),
    )

    if args.lamps_only:
        darken_world(sc)
        print("[bake] --lamps-only: the world is black; window portals and sky fills are left out")

    # 3. Build lightmap UVs (TEXCOORD_1) on static objects (and their obj:* children)
    moving_objs = find_mesh_objects(area_cfg.get("moving_objects", []))
    vis_scores: dict[str, dict[int, float]] | None = None
    if bake_cfg.get("visibility_weighting", False):
        # Resolve static meshes first so visibility raycast scores all static faces
        pre_static: list[bpy.types.Object] = []
        seen_pre: set[str] = set()
        for sp in area_cfg["static_objects"]:
            ro = bpy.data.objects.get(sp["name"])
            if ro is not None:
                for mo in resolve_static_meshes(ro):
                    if mo.name not in seen_pre:
                        seen_pre.add(mo.name)
                        pre_static.append(mo)
        extra_eyes = Path(args.visibility_eyes_json).resolve() if args.visibility_eyes_json else None
        eyes_b = collect_visibility_eyes_blender(area_cfg, REPO_ROOT, extra_eyes)
        # Hide moving objects + rotating fixed-axis central shafts during visibility raycast so static
        # floors/walls behind them stay visible while those shafts still cast real shadows during Cycles bake.
        vis_hide = list(moving_objs) + find_mesh_objects(
            ["part:upright-shaft", "part:spindle-n", "part:spindle-s"]
        )
        vis_scores = compute_static_face_visibility(sc, pre_static, vis_hide, eyes_b, rays_per_eye=1600)

    default_min_px = float(bake_cfg.get("default_min_island_px_1k", 0.0))
    static_objs, static_part_names, uv_stats = build_lightmap_uvs(
        area_cfg["static_objects"],
        pack_margin=pack_margin,
        default_min_island_px_1k=default_min_px,
        visibility_scores=vis_scores,
    )
    outdoor_mask: np.ndarray | None = None
    if args.outdoor_los:
        if vis_scores is None:
            raise SystemExit("--outdoor-los needs the area's visibility weighting")
        outdoor_mask = relight_outdoor_faces(sc, static_objs, vis_hide, eyes_b, int(args.res_desktop))
    uv_stats["layout_sha256"] = uv_layout_sha256(
        {o.name: [tuple(d.uv) for d in o.data.uv_layers["UVMap_Lightmap"].data] for o in static_objs}
    )
    print(f"[bake] lightmap atlas layout {uv_stats['layout_sha256'][:16]}")
    if args.uv_dry_run:
        (out_dir / "uv_stats.json").write_text(json.dumps(uv_stats, indent=2) + "\n")
        print(f"[bake] UV dry-run complete -> {out_dir / 'uv_stats.json'}")
        return

    # 4. Add window portals & warm interior mill lamps (plus scaled neighboring area lights for seamless transitions)
    lights_info = setup_area_lights(sc, area_cfg, all_areas=cfg_all["areas"], lamps_only=args.lamps_only)

    # 5. Hide moving objects so static lightmaps & irradiance probes have ZERO frozen ghost shadows,
    # spawn axisymmetric rotationally-averaged occluders for spoked fixed-axis gears, and offset
    # coincident 0-1 mm part:shed interior planking inward by +12 mm for clean Cycles rays.
    shed_saved_verts = apply_shed_interior_bake_offset(0.012)
    rot_occ_objs, rot_occ_mats = create_rotational_occluders(sc, area_cfg.get("rotational_occluders", []))
    for m in moving_objs:
        m.hide_render = True

    # 6. Prepare temporary bake materials (preserving original materials for GLB export!)
    res_2k = int(args.res_desktop)
    res_1k = int(args.res_phone)
    bake_img = bpy.data.images.new(f"WP22_Bake_{args.area}", width=res_2k, height=res_2k, alpha=True, float_buffer=True)
    bake_img.colorspace_settings.name = "Linear Rec.709"

    all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    material_repo = Path(args.material_repo).resolve()
    bake_albedo_doc = json.loads(Path(args.bake_albedo_json).read_text()) if args.bake_albedo_json else None
    if bake_albedo_doc:
        print(f"[bake] Loaded measured linear diffuse bounce albedos from {args.bake_albedo_json}")
    wet_deck_doc = json.loads(Path(args.wet_deck_json).read_text()) if args.wet_deck_json else None
    if wet_deck_doc:
        # Enable reflective caustics + glossy blur filter so Cycles physically bounces glossy clearcoat
        # sky reflections off the wet stage deck up onto the diffuse green boarding & eave roll!
        sc.cycles.caustics_reflective = True
        sc.cycles.blur_glossy = 0.25
        print(f"[bake] Loaded wet-deck v4 bounce material from {args.wet_deck_json} (caustics_reflective=True, blur_glossy=0.25)")
    orig_mats, temp_mats, tex_nodes, glass_slots, temp_images = prepare_temp_bake_materials(
        static_objs, all_meshes, bake_cfg, bake_img, material_repo=material_repo, bake_albedo_doc=bake_albedo_doc, wet_deck_doc=wet_deck_doc
    )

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
    # --outdoor-los: its charts' texels are denoised and spread apart from everything else and laid on top, so every
    # other texel is the one the bake makes without the flag
    new_texels = None if outdoor_mask is None else (valid_mask | glass_mask) & outdoor_mask

    # Edge-preserving masked bilateral denoise in linear HDR space (crushes Cycles Monte-Carlo speckle
    # on smooth plaster/walls without crossing UV island seams or softening shadow boundaries)
    if bake_cfg.get("denoise_bilateral", True):
        t_dn = time.time()
        apart = [opaque_valid_mask] if new_texels is None else [opaque_valid_mask & ~new_texels, opaque_valid_mask & new_texels]
        for mask in apart:
            combined_raw = denoise_atlas_bilateral(
                combined_raw,
                mask,
                radius=int(bake_cfg.get("denoise_radius", 5)),
                sigma_s=float(bake_cfg.get("denoise_sigma_s", 3.0)),
                sigma_r=float(bake_cfg.get("denoise_sigma_r", 0.35)),
                passes=int(bake_cfg.get("denoise_passes", 2)),
            )
        print(f"[bake] Masked bilateral lightmap denoise done in {time.time()-t_dn:.2f}s")

    glass_fill, unseen_fill = flat_fills(args.lamps_only)
    if np.any(glass_mask):
        combined_raw[glass_mask] = glass_fill
        valid_mask = valid_mask | glass_mask

    # Choose HDR peak scale strictly from opaque baked texels, then dilate outward into ALL empty gutters for clean mipmaps
    max_hdr_scale = area_cfg["bake"].get("max_hdr_scale", 3.5)
    # (--outdoor-los's charts are left out of the choice, so they cannot change how any other texel is encoded)
    scale_mask = opaque_valid_mask if new_texels is None else opaque_valid_mask & ~new_texels
    hdr_scale = choose_hdr_scale(combined_raw, valid_mask=scale_mask, percentile=99.85, max_scale=max_hdr_scale)
    old_texels = valid_mask if new_texels is None else valid_mask & ~new_texels
    combined_lin = dilate_atlas_rgb(combined_raw, old_texels, iterations=margin_2k)
    if new_texels is not None:
        combined_lin = lay_over(combined_lin, combined_raw, new_texels, old_texels)
    if vis_scores is not None:
        # Paint the isolated bottom-left flat-fill swatch (Blender UV [0.000, 0.006]^2 -> top-down rows [H-sw..H, 0..sw])
        # for unseen faces with a clean dim neutral shadow fill (flat_fills: never 0 black-hole, never bright sky leak).
        sw = max(8, int(round(0.006 * res_2k)))
        combined_lin[res_2k - sw : res_2k, 0:sw, :] = unseen_fill
        print(f"[bake] Painted isolated unseen-face flat-fill swatch ({sw}x{sw} px @ {res_2k} -> {unseen_fill} linear)")
    if args.lamps_only:
        # The yard's and quay's islands are a few texels at most: a face no texel centre falls in takes its neighbour's
        # light from the gutter fill, and a bench or a millstone glows with a lamp from indoors. Paint them dark, with
        # the gutters round them (3 texels: the phone's half-size map reads that far), never another part's own texels.
        yard = [o for o in static_objs if outdoors(o.name)]
        dark = rasterize_uv_footprint(yard, res_2k, 3.0) & (rasterize_uv_footprint(yard, res_2k, 0.0) | ~valid_mask)
        combined_lin[dark] = unseen_fill
        print(f"[bake] --lamps-only: {len(yard)} outdoor meshes kept dark ({dark.mean() * 100:.1f}% of the atlas)")
    print(
        f"[bake] Combined lightmap stats (baked_mask={valid_mask.mean()*100:.1f}%): "
        f"median={np.median(combined_raw[valid_mask]):.3f}, p95={np.percentile(combined_raw[valid_mask], 95):.3f}, "
        f"p99.85={np.percentile(combined_raw[valid_mask], 99.85):.3f} -> hdr_scale={hdr_scale}"
    )

    # 8. Encode 2K & 1K PNG -> KTX2 via basisu (and remove intermediate PNGs once encoded, except 1K if review needs it)
    with tempfile.TemporaryDirectory() as td:
        png_2k = Path(td) / "lightmap_2k.png"
        png_1k = Path(td) / "lightmap_1k.png"
        enc_info = save_lightmap_pngs(combined_lin, hdr_scale, png_2k, png_1k, res_phone=res_1k)

        ktx_2k = out_dir / "lightmap_2k.ktx2"
        ktx_1k = out_dir / "lightmap_1k.ktx2"
        bytes_2k = encode_ktx2_lightmap(png_2k, ktx_2k, "2k")
        bytes_1k = encode_ktx2_lightmap(png_1k, ktx_1k, "1k")
        print(f"[bake] KTX2 encoded & validated: 1K={bytes_1k/1024:.1f} KB ({ktx_1k.name}), 2K={bytes_2k/1024:.1f} KB ({ktx_2k.name})")

        # Save a visual inspection copy of the lightmap atlas in review_dir if requested
        if args.review_dir:
            rdir = Path(args.review_dir).resolve()
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / f"{args.area}_lightmap_1k.png").write_bytes(png_1k.read_bytes())
        if args.save_pngs_dir:
            pdir = Path(args.save_pngs_dir).resolve()
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{args.area}_lightmap_phone.png").write_bytes(png_1k.read_bytes())
            (pdir / f"{args.area}_lightmap_desktop.png").write_bytes(png_2k.read_bytes())

        # 9. Bake 3D irradiance light probes (with moving objects still hidden!)
        probes_doc = None
        probes_bytes = 0
        extra_probes_meta: list[dict] = []
        extra_probes_bytes = 0
        if args.reuse_probes and (out_dir / "probes.json").exists():
            probes_path = out_dir / "probes.json"
            probes_doc = json.loads(probes_path.read_text())
            probes_bytes = probes_path.stat().st_size
            print(f"[bake] Reusing existing {probes_path.name} ({probes_bytes/1024:.1f} KB, {probes_doc.get('probe_count')} probes)")
        elif not args.skip_probes and "probe_volume" in area_cfg:
            probes_doc = bake_irradiance_probes(sc, area_cfg["probe_volume"], exposure_scale=exposure_scale)
            probes_path = out_dir / "probes.json"
            probes_path.write_text(json.dumps(probes_doc, separators=(",", ":")) + "\n")
            probes_bytes = probes_path.stat().st_size
            print(f"[bake] Wrote {probes_path.name} ({probes_bytes/1024:.1f} KB)")
        reuse_except = {x.strip() for x in (args.reuse_probes_except or "").split(",") if x.strip()}
        if args.reuse_probes and area_cfg.get("extra_probe_volumes"):
            for ep_cfg in area_cfg["extra_probe_volumes"]:
                ep_id = str(ep_cfg["id"])
                ep_fname = f"probes_{ep_id}.json"
                ep_path = out_dir / ep_fname
                if ep_id in reuse_except or not ep_path.exists():
                    ep_doc = bake_irradiance_probes(sc, ep_cfg, exposure_scale=exposure_scale)
                    ep_path.write_text(json.dumps(ep_doc, separators=(",", ":")) + "\n")
                    ep_bytes = ep_path.stat().st_size
                    print(f"[bake] Re-baked extra probes {ep_fname} ({ep_bytes/1024:.1f} KB, {ep_doc['probe_count']} probes)")
                else:
                    ep_doc = json.loads(ep_path.read_text())
                    ep_bytes = ep_path.stat().st_size
                    print(f"[bake] Reusing existing extra probes {ep_fname} ({ep_bytes/1024:.1f} KB, {ep_doc.get('probe_count')} probes)")
                extra_probes_bytes += ep_bytes
                extra_probes_meta.append({
                    "id": ep_id,
                    "url": f"bake/{bake_name}/{ep_fname}",
                    "bytes": ep_bytes,
                    "coord_space": "gltf_y_up",
                    "sh_convention": "threejs_sh3_l2_radiance",
                    "bounds_min": ep_doc["bounds_min"],
                    "bounds_max": ep_doc["bounds_max"],
                    "resolution": ep_doc["resolution"],
                    "probe_count": ep_doc["probe_count"],
                    **({"owns_bounds": True} if ep_cfg.get("owns_bounds") else {}),
                })
        elif not args.skip_probes and area_cfg.get("extra_probe_volumes"):
            for ep_cfg in area_cfg["extra_probe_volumes"]:
                ep_id = str(ep_cfg["id"])
                ep_doc = bake_irradiance_probes(sc, ep_cfg, exposure_scale=exposure_scale)
                ep_fname = f"probes_{ep_id}.json"
                ep_path = out_dir / ep_fname
                ep_path.write_text(json.dumps(ep_doc, separators=(",", ":")) + "\n")
                ep_bytes = ep_path.stat().st_size
                extra_probes_bytes += ep_bytes
                extra_probes_meta.append({
                    "id": ep_id,
                    "url": f"bake/{bake_name}/{ep_fname}",
                    "bytes": ep_bytes,
                    "coord_space": "gltf_y_up",
                    "sh_convention": "threejs_sh3_l2_radiance",
                    "bounds_min": ep_doc["bounds_min"],
                    "bounds_max": ep_doc["bounds_max"],
                    "resolution": ep_doc["resolution"],
                    "probe_count": ep_doc["probe_count"],
                    **({"owns_bounds": True} if ep_cfg.get("owns_bounds") else {}),
                })
                print(f"[bake] Wrote extra probes {ep_fname} ({ep_bytes/1024:.1f} KB, {ep_doc['probe_count']} probes)")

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

    # 11. Restore original materials, shed vertex coordinates & visibility, remove temporary lights & rotational occluders, and export GLB
    restore_materials(orig_mats, temp_mats, temp_images)
    restore_bake_vertex_offsets(shed_saved_verts)
    bpy.data.images.remove(bake_img)
    for ro in rot_occ_objs:
        md = ro.data
        bpy.data.objects.remove(ro, do_unlink=True)
        if md and md.users == 0:
            bpy.data.meshes.remove(md)
    for rm in rot_occ_mats:
        if rm.users == 0:
            bpy.data.materials.remove(rm)
    rot_col = bpy.data.collections.get("WP22_RotOccluders")
    if rot_col:
        bpy.data.collections.remove(rot_col)
    for m in moving_objs:
        m.hide_render = False
    light_col = bpy.data.collections.get("WP22_BakeLights")
    if light_col:
        for obj in list(light_col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(light_col)

    glb_out_path = out_dir / f"mill-{args.area}.glb"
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
    import hashlib as _hashlib

    src_glb_sha256 = _hashlib.sha256(glb_in.read_bytes()).hexdigest()
    room_exposures_meta: list[dict] = []
    for re_cfg in area_cfg.get("room_exposures") or []:
        rmin_gl, rmax_gl = blender_to_gltf_bounds(re_cfg["bounds_min_b"], re_cfg["bounds_max_b"])
        entry = {
            "id": str(re_cfg["id"]),
            "bounds_min": [round(v, 4) for v in rmin_gl],
            "bounds_max": [round(v, 4) for v in rmax_gl],
            "exposure_scale": float(re_cfg["exposure_scale"]),
            "calibration_rgb": [float(c) for c in re_cfg.get("calibration_rgb", [1.0, 1.0, 1.0])],
        }
        if re_cfg.get("outdoors"):
            entry["outdoors"] = True
        room_exposures_meta.append(entry)

    rel_base = f"bake/{bake_name}"
    manifest = {
        "schema": "windmill-bake-v1",
        "area": args.area,
        "label": area_cfg.get("label", args.area),
        "anchor": area_cfg.get("anchor"),
        "source_glb": str(glb_in.relative_to(REPO_ROOT)) if glb_in.is_relative_to(REPO_ROOT) else str(glb_in),
        "source_glb_sha256": src_glb_sha256,
        "preset": preset["id"],
        **({"lamps_only": True} if args.lamps_only else {}),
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
        **({"extra_probes": extra_probes_meta} if extra_probes_meta else {}),
        **({"room_exposures": room_exposures_meta} if room_exposures_meta else {}),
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
        "probes_bytes": probes_bytes + extra_probes_bytes,
    }
    if not args.lamps_only:  # the app's index lists the day bakes; the night one is asked for by name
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
