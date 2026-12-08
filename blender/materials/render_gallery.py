#!/usr/bin/env python3
"""Render WP-08 material gallery stills (lit sphere + true-scale flat swatch) in Blender 5.2 Cycles.

Outputs one studio gallery still per material into review/materials/<id>.png.
For multi-variant materials (e.g. reed-thatch + netted, cotton-sailcloth brown/ochre/orange-white,
mill-paint-greens dark/light/red/white), renders every variant cleanly in the same gallery image.

Run headless via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill material gallery batch 1" --kind stills -- \
    blender -b -P blender/materials/render_gallery.py -- --batch 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_materials import build_single_material

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
REVIEW_DIR = ROOT / "review" / "materials"


def configure_cycles(scene: bpy.types.Scene, samples: int = 48) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 8

    # Try Apple Silicon Metal GPU; fall back cleanly to CPU if headless lacks Metal
    used_gpu = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                used_gpu = True
            else:
                d.use = False
        if used_gpu:
            scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"
    print(f"Cycles device: {'METAL GPU' if used_gpu else 'CPU'} (samples={samples})")

    # Neutral AgX view transform calibrated to honest 30 Nov overcast Dutch daylight
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.35
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def make_studio_material(name: str, color: tuple[float, float, float], roughness: float = 0.85) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def setup_world_and_lights(scene: bpy.types.Scene) -> None:
    """Neutral Dutch overcast daylight (~6500K) + gentle directional key to reveal normals & roughness."""
    world = bpy.data.worlds.new("OvercastStudio")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.72, 0.74, 0.77, 1.0)
    bg.inputs["Strength"].default_value = 0.65
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Soft directional key from front-upper-left (reveals surface relief & roughness cleanly)
    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.shape = "RECTANGLE"
    key_data.size = 2.6
    key_data.size_y = 2.0
    key_data.energy = 260.0
    key_data.color = (1.0, 0.99, 0.97)
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.location = (-2.2, -3.0, 2.4)
    key_obj.rotation_euler = (Vector((0.1, 0.0, 0.55)) - key_obj.location).to_track_quat("-Z", "Y").to_euler()

    # Cool overcast rim/fill from upper-right
    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.shape = "RECTANGLE"
    fill_data.size = 3.0
    fill_data.size_y = 2.0
    fill_data.energy = 110.0
    fill_data.color = (0.88, 0.93, 1.0)
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_obj.location = (2.8, -2.0, 2.2)
    fill_obj.rotation_euler = (Vector((0.0, 0.0, 0.5)) - fill_obj.location).to_track_quat("-Z", "Y").to_euler()


def set_uv_scale(mesh: bpy.types.Mesh, scale_u: float, scale_v: float) -> None:
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        return
    for loop in uv_layer.data:
        loop.uv.x *= scale_u
        loop.uv.y *= scale_v


def create_sphere(
    name: str,
    location: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    tile_m: tuple[float, float],
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=location)
    obj = bpy.context.active_object
    obj.name = name
    # True physical circumference mapping: U wraps 2*pi*R, V wraps pi*R
    circ = 2.0 * math.pi * radius
    merid = math.pi * radius
    set_uv_scale(obj.data, circ / tile_m[0], merid / tile_m[1])
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(mat)
    return obj


def create_swatch(
    name: str,
    location: tuple[float, float, float],
    width_m: float,
    height_m: float,
    mat: bpy.types.Material,
    tile_m: tuple[float, float],
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=location, rotation=(math.radians(90.0), 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width_m, height_m, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    set_uv_scale(obj.data, width_m / tile_m[0], height_m / tile_m[1])
    obj.data.materials.append(mat)
    return obj


def add_backdrop_and_ruler(
    scene: bpy.types.Scene,
    swatch_x: float,
    swatch_w: float,
    swatch_z0: float,
    is_dark_material: bool = False,
) -> None:
    # Neutral mid-grey studio backdrop (slightly brighter behind very dark materials like tarred boards)
    bg_val = 0.24 if is_dark_material else 0.16
    floor_mat = make_studio_material("StudioFloor", (bg_val, bg_val, bg_val * 1.02), roughness=0.82)
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.data.materials.append(floor_mat)

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 2.2, 4.0), rotation=(math.radians(90.0), 0.0, 0.0))
    wall = bpy.context.active_object
    wall.data.materials.append(floor_mat)

    # Physical 10 cm alternating dark/light metric ruler bar right below the flat swatch
    ruler_dark = make_studio_material("RulerDark", (0.04, 0.04, 0.045), roughness=0.6)
    ruler_light = make_studio_material("RulerLight", (0.82, 0.82, 0.80), roughness=0.6)
    n_ticks = max(4, int(round(swatch_w / 0.10)))
    tick_w = swatch_w / n_ticks
    y_bar = 0.005
    z_bar = swatch_z0 - 0.032
    x_start = swatch_x - swatch_w / 2.0
    for i in range(n_ticks):
        bpy.ops.mesh.primitive_cube_add(
            size=1.0,
            location=(x_start + (i + 0.5) * tick_w, y_bar, z_bar),
        )
        b = bpy.context.active_object
        b.scale = (tick_w * 0.995, 0.012, 0.022)
        bpy.ops.object.transform_apply(scale=True)
        b.data.materials.append(ruler_light if i % 2 == 0 else ruler_dark)


def render_variant_still(
    manifest: dict[str, Any],
    variant: dict[str, Any],
    out_path: Path,
    samples: int = 48,
    width: int = 1280,
    height: int = 720,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, samples=samples)
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    setup_world_and_lights(scene)

    mat = build_single_material(manifest, variant, resolution="2k")
    tile_m = (float(manifest["scale_m"][0]), float(manifest["scale_m"][1]))
    is_overlay = manifest["pbr"].get("alpha_mode") == "BLEND"

    # Choose physical flat swatch size so macro pattern (planks, thatch, pantiles) reads cleanly at true scale:
    # e.g., 1.0 m x 1.0 m for <= 1.0 m tiles, 1.5 m x 1.5 m for >= 2.0 m tiles
    swatch_size = 1.0 if max(tile_m) <= 1.2 else 1.5
    sphere_r = 0.34 if swatch_size <= 1.0 else 0.44
    gap = 0.18
    sphere_x = -(swatch_size * 0.5 + gap * 0.5) * 0.65
    swatch_x = (sphere_r + gap * 0.5) * 0.85
    swatch_z0 = 0.08
    swatch_zc = swatch_z0 + swatch_size * 0.5

    # Determine if material is very dark (to lighten studio backdrop for readability)
    tgt_hex = variant["target_srgb_hex"].lstrip("#")
    lum = (int(tgt_hex[0:2], 16) + int(tgt_hex[2:4], 16) + int(tgt_hex[4:6], 16)) / (3.0 * 255.0)
    add_backdrop_and_ruler(scene, swatch_x, swatch_size, swatch_z0, is_dark_material=(lum < 0.22))

    if is_overlay:
        # Render alpha-blended dust/pigment overlay directly over a weathered oak substrate!
        oak_manifest_p = ASSETS_DIR / "weathered-oak" / "material.json"
        if oak_manifest_p.exists():
            oak_m = json.loads(oak_manifest_p.read_text())
            sub_mat = build_single_material(oak_m, oak_m["variants"][0], resolution="1k")
        else:
            sub_mat = make_studio_material("WoodSubstrate", (0.20, 0.14, 0.09), roughness=0.82)

        # Substrate sphere + slightly offset overlay sphere
        create_sphere("SubSphere", (sphere_x, 0.0, sphere_r), sphere_r - 0.002, sub_mat, (1.0, 1.0))
        create_sphere("OverlaySphere", (sphere_x, 0.0, sphere_r), sphere_r, mat, tile_m)
        # Substrate swatch + overlay swatch 3 mm in front
        create_swatch("SubSwatch", (swatch_x, 0.003, swatch_zc), swatch_size, swatch_size, sub_mat, (1.0, 1.0))
        create_swatch("OverlaySwatch", (swatch_x, 0.0, swatch_zc), swatch_size, swatch_size, mat, tile_m)
    else:
        create_sphere("MatSphere", (sphere_x, 0.0, sphere_r), sphere_r, mat, tile_m)
        create_swatch("MatSwatch", (swatch_x, 0.0, swatch_zc), swatch_size, swatch_size, mat, tile_m)

    # Subtle neutral framing camera looking straight at midpoint between sphere and flat swatch
    cam_data = bpy.data.cameras.new("GalleryCam")
    cam_data.lens = 50.0
    cam = bpy.data.objects.new("GalleryCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    mid_x = 0.5 * ((sphere_x - sphere_r) + (swatch_x + swatch_size * 0.5))
    mid_z = 0.5 * (swatch_z0 - 0.04 + swatch_z0 + swatch_size)
    dist = 2.65 if swatch_size <= 1.0 else 3.75
    cam.location = (mid_x, -dist, mid_z + 0.06)
    cam.rotation_euler = (Vector((mid_x, 0.0, mid_z)) - cam.location).to_track_quat("-Z", "Y").to_euler()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered gallery still: {out_path} (swatch={swatch_size:.2f}m, tile={tile_m[0]}x{tile_m[1]}m)")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4])
    ap.add_argument("--materials", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--samples", type=int, default=48)
    args = ap.parse_args(argv)

    manifests = []
    for mp in sorted(ASSETS_DIR.glob("*/material.json")):
        d = json.loads(mp.read_text())
        if args.materials and d["id"] not in args.materials:
            continue
        if args.batch and d["batch"] != args.batch:
            continue
        manifests.append(d)
    manifests.sort(key=lambda x: x["index"])

    for m in manifests:
        mid = m["id"]
        variants = m["variants"]
        for i, var in enumerate(variants):
            if len(variants) == 1:
                out_p = REVIEW_DIR / f"{mid}.png"
            else:
                out_p = REVIEW_DIR / f"{mid}_{var['id']}.png"
            render_variant_still(m, var, out_p, samples=args.samples)
            # Also copy/keep primary variant at review/materials/<mid>.png for uniform naming
            if len(variants) > 1 and i == 0:
                import shutil
                shutil.copy2(out_p, REVIEW_DIR / f"{mid}.png")


if __name__ == "__main__":
    main()
