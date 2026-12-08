#!/usr/bin/env python3
"""GPU Cycles baker for 3D geometric weathering masks (AO crevice, upward dust catcher,
edge curvature/pointiness, and normalized local height) directly onto each target mesh's
shipped TEXCOORD_0 (0..1 projection chart) in mill-grey.glb.

Output per target object in <out>/:
  - <name>_wear.png   (RGB 1024x1024):
      R = 3D full-scene Ambient Occlusion (0 = deep crevice/joint, 1 = exposed)
      G = Upward-facing dust catcher (smoothstep(0.15, 0.85, world_normal.z))
      B = Convex edge wear / pointiness (0 = flat/concave, 1 = sharp convex arris)
  - <name>_height.png (L 1024x1024):
      Normalized height within the object's vertical bounding box (0 = bottom, 1 = top)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import bpy
import numpy as np

TARGETS = [
    # Drive floor (drive-projected)
    "cam-wheel",
    "stone-wheel-s",
    "stone-wheel-n",
    "lantern",
    "lower-wallower",
    "upright-shaft",
    "floor-1",
    # Kapperij & Red Room (kapperij-projected)
    "tub",
    "kapperij-frame",
    "stamperpotten",
    "runner-s-1",
    "bed-s",
    # Open chalk runners (runner-projected)
    "runner-n-1",
    "runner-n-2",
]


def setup_cycles_gpu(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "CUDA", "OPTIX", "CPU"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type != "CPU"] if backend != "CPU" else list(prefs.devices)
            if devs:
                for d in prefs.devices:
                    d.use = (d.type != "CPU") if backend != "CPU" else True
                scene.cycles.device = "GPU" if backend != "CPU" else "CPU"
                print(f"Cycles device: {backend} ({len(devs)} dev)", flush=True)
                break
        except Exception:
            continue
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.margin = 12
    scene.render.bake.margin_type = "EXTEND"
    scene.view_settings.view_transform = "Raw"


def make_wear_material(z_min: float, z_max: float, ao_dist: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("_wear_bake_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(comb.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    # R: Full-scene 3D Ambient Occlusion (joint & crevice grime catcher)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 6
    ao.only_local = False
    ao.inputs["Distance"].default_value = ao_dist
    nt.links.new(ao.outputs["AO"], comb.inputs["Red"])

    # G: Upward-facing world normal dust catcher smoothstep(0.15, 0.85, N.z)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr_up = nt.nodes.new("ShaderNodeMapRange")
    mr_up.interpolation_type = "SMOOTHSTEP"
    mr_up.clamp = True
    mr_up.inputs["From Min"].default_value = 0.15
    mr_up.inputs["From Max"].default_value = 0.85
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(sep_n.outputs["Z"], mr_up.inputs["Value"])
    nt.links.new(mr_up.outputs["Result"], comb.inputs["Green"])

    # B: Convex edge wear from Geometry Pointiness (> 0.50 = convex edge)
    mr_edge = nt.nodes.new("ShaderNodeMapRange")
    mr_edge.interpolation_type = "SMOOTHSTEP"
    mr_edge.clamp = True
    mr_edge.inputs["From Min"].default_value = 0.505
    mr_edge.inputs["From Max"].default_value = 0.585
    nt.links.new(geom.outputs["Pointiness"], mr_edge.inputs["Value"])
    nt.links.new(mr_edge.outputs["Result"], comb.inputs["Blue"])

    return mat


def make_height_material(z_min: float, z_max: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("_height_bake_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr_z = nt.nodes.new("ShaderNodeMapRange")
    mr_z.clamp = True
    mr_z.inputs["From Min"].default_value = float(z_min)
    mr_z.inputs["From Max"].default_value = float(max(z_max, z_min + 0.05))
    nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
    nt.links.new(sep_p.outputs["Z"], mr_z.inputs["Value"])
    nt.links.new(mr_z.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def bake_target(obj: bpy.types.Object, mat: bpy.types.Material, size: int, out_png: Path, is_gray: bool = False) -> None:
    img = bpy.data.images.new(f"_bake_{obj.name}", width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    # Attach image texture node (active) to mat
    nt = mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node

    orig_mats = list(obj.data.materials)
    if not orig_mats:
        obj.data.materials.append(mat)
    else:
        for i in range(len(obj.data.materials)):
            obj.data.materials[i] = mat

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Ensure UV0 (shipped TEXCOORD_0) is active for bake
    if obj.data.uv_layers:
        obj.data.uv_layers.active_index = 0
        obj.data.uv_layers[0].active_render = True

    bpy.ops.object.bake(type="EMIT")

    # Read linear pixels and save cleanly as 8-bit PNG (top-down via PIL/numpy or Blender save)
    buf = np.empty(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape(size, size, 4)[::-1, :, :3]  # flip Blender bottom-up -> PNG top-down
    u8 = np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Restore original materials
    obj.data.materials.clear()
    for m in orig_mats:
        obj.data.materials.append(m)
    nt.nodes.remove(tex_node)
    bpy.data.images.remove(img)

    # Save via Blender image API so we don't depend on PIL inside Blender
    out_img = bpy.data.images.new("_save_tmp", width=size, height=size, alpha=False)
    out_img.colorspace_settings.name = "Non-Color"
    if is_gray:
        g = u8[::-1, :, 0].astype(np.float32) / 255.0
        flat = np.stack([g, g, g, np.ones_like(g)], axis=-1).ravel()
    else:
        rgb_f = u8[::-1, :, :3].astype(np.float32) / 255.0
        flat = np.concatenate([rgb_f, np.ones((size, size, 1), dtype=np.float32)], axis=-1).ravel()
    out_img.pixels.foreach_set(flat)
    out_img.filepath_raw = str(out_png.resolve())
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=24)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    bpy.context.view_layer.update()
    setup_cycles_gpu(args.samples)

    for name in TARGETS:
        obj = bpy.data.objects.get("part:" + name)
        if obj is None or obj.type != "MESH":
            print(f"  [warn] missing part:{name}", flush=True)
            continue
        t1 = time.monotonic()
        # World-space vertical bounds
        zs = [(obj.matrix_world @ v.co).z for v in obj.data.vertices]
        z_min, z_max = min(zs), max(zs)
        ao_dist = 0.45 if name in ("floor-1", "kapperij-frame", "stamperpotten") else 0.32

        m_wear = make_wear_material(z_min, z_max, ao_dist)
        bpy.context.scene.cycles.samples = args.samples
        bake_target(obj, m_wear, args.size, args.out / f"{name}_wear.png", is_gray=False)
        bpy.data.materials.remove(m_wear)

        m_h = make_height_material(z_min, z_max)
        bpy.context.scene.cycles.samples = 1
        bake_target(obj, m_h, args.size, args.out / f"{name}_height.png", is_gray=True)
        bpy.data.materials.remove(m_h)

        print(f"  [wear] {name:16s} z=[{z_min:.2f},{z_max:.2f}] baked in {time.monotonic()-t1:.1f}s", flush=True)

    print(f"Baked all wear masks into {args.out} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
