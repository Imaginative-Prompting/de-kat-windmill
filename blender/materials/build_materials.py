#!/usr/bin/env python3
"""Build the De Kat Blender PBR material library (blender/materials/windmill_materials.blend).

Reads every built assets/materials/<id>/material.json and constructs Principled BSDF materials
using the 2K PBR PNG maps (with relative paths so the .blend stays lightweight and portable).
Also usable as an importable Python module from other blender scripts:

    from materials.build_materials import build_all_materials, load_material_library

Run headless via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill build blender material library" --kind stills -- \
    blender -b -P blender/materials/build_materials.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import bpy

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
BLEND_OUT = Path(__file__).resolve().parent / "windmill_materials.blend"


def _load_image(abs_path: Path, colorspace: str) -> bpy.types.Image:
    norm = str(abs_path.resolve())
    for img in bpy.data.images:
        if img.filepath and str(Path(bpy.path.abspath(img.filepath)).resolve()) == norm:
            img.colorspace_settings.name = colorspace
            return img
    img = bpy.data.images.load(norm, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def build_single_material(
    manifest: dict[str, Any],
    variant: dict[str, Any],
    resolution: str = "2k",
    ao_strength: float = 0.35,
) -> bpy.types.Material:
    """Create or rebuild one Principled BSDF material from a manifest + variant dict."""
    bname = variant["blender_name"]
    mat = bpy.data.materials.get(bname)
    if mat is None:
        mat = bpy.data.materials.new(name=bname)

    try:
        mat.use_nodes = True
    except AttributeError:
        pass

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (240, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # UV coordinates scaled by physical tile size (1 UV unit = 1 metre when world-scale UVs are used;
    # mapping scale = 1 / scale_m converts metre-space UVs into texture tile UVs).
    # We keep Mapping scale = (1, 1, 1) by default for standard [0..1] tile UVs and store physical
    # tile scale_m in custom properties so both UV-tiled and metre-mapped meshes work cleanly.
    tc = nodes.new("ShaderNodeTexCoord")
    tc.location = (-960, 0)
    mp = nodes.new("ShaderNodeMapping")
    mp.location = (-740, 0)
    links.new(tc.outputs["UV"], mp.inputs["Vector"])

    fset = variant["files"][f"png_{resolution}"]
    pbr = manifest["pbr"]
    alpha_mode = variant.get("alpha_mode", pbr.get("alpha_mode", "OPAQUE"))
    is_blend = alpha_mode in ("BLEND", "MASK")

    # 1. Base Color (sRGB) + optional AO multiply
    bc_node = nodes.new("ShaderNodeTexImage")
    bc_node.location = (-440, 320)
    bc_node.label = "BaseColor"
    bc_node.image = _load_image(ROOT / fset["basecolor"], "sRGB")
    links.new(mp.outputs["Vector"], bc_node.inputs["Vector"])

    if "ao" in fset and not is_blend and ao_strength > 0.0:
        ao_node = nodes.new("ShaderNodeTexImage")
        ao_node.location = (-440, 60)
        ao_node.label = "AO"
        ao_node.image = _load_image(ROOT / fset["ao"], "Non-Color")
        links.new(mp.outputs["Vector"], ao_node.inputs["Vector"])

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.location = (-100, 240)
        mix.inputs[0].default_value = ao_strength
        links.new(bc_node.outputs["Color"], mix.inputs[6])
        links.new(ao_node.outputs["Color"], mix.inputs[7])
        bc_socket = mix.outputs[2]
    else:
        bc_socket = bc_node.outputs["Color"]

    # 2. Roughness (Non-Color)
    r_node = nodes.new("ShaderNodeTexImage")
    r_node.location = (-440, -200)
    r_node.label = "Roughness"
    r_node.image = _load_image(ROOT / fset["roughness"], "Non-Color")
    links.new(mp.outputs["Vector"], r_node.inputs["Vector"])
    r_socket = r_node.outputs["Color"]

    # Optional up-facing Normal.Z chalk-dust overlay (keeps vertical faces warm oak, dusts only tops & ledges!)
    chalk_cfg = variant.get("up_facing_chalk_overlay")
    if chalk_cfg:
        ov_path = ASSETS_DIR / chalk_cfg["overlay_material_id"] / f"basecolor_{resolution}.png"
        if ov_path.exists():
            ov_node = nodes.new("ShaderNodeTexImage")
            ov_node.location = (-440, 560)
            ov_node.label = "ChalkDustOverlay"
            ov_node.image = _load_image(ov_path, "sRGB")
            links.new(mp.outputs["Vector"], ov_node.inputs["Vector"])

            geom = nodes.new("ShaderNodeNewGeometry")
            geom.location = (-740, 720)
            sep = nodes.new("ShaderNodeSeparateXYZ")
            sep.location = (-540, 720)
            links.new(geom.outputs["Normal"], sep.inputs["Vector"])

            mr = nodes.new("ShaderNodeMapRange")
            mr.location = (-340, 720)
            mr.clamp = True
            mr.inputs["From Min"].default_value = float(chalk_cfg.get("normal_z_from", 0.42))
            mr.inputs["From Max"].default_value = float(chalk_cfg.get("normal_z_to", 0.85))
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = float(chalk_cfg.get("strength", 0.82))
            links.new(sep.outputs["Z"], mr.inputs["Value"])

            mul_mask = nodes.new("ShaderNodeMath")
            mul_mask.operation = "MULTIPLY"
            mul_mask.use_clamp = True
            mul_mask.location = (-120, 620)
            links.new(mr.outputs["Result"], mul_mask.inputs[0])
            links.new(ov_node.outputs["Alpha"], mul_mask.inputs[1])

            mix_chalk = nodes.new("ShaderNodeMix")
            mix_chalk.data_type = "RGBA"
            mix_chalk.blend_type = "MIX"
            mix_chalk.location = (60, 320)
            links.new(mul_mask.outputs["Value"], mix_chalk.inputs[0])
            links.new(bc_socket, mix_chalk.inputs[6])
            links.new(ov_node.outputs["Color"], mix_chalk.inputs[7])
            bc_socket = mix_chalk.outputs[2]

            mix_r = nodes.new("ShaderNodeMix")
            mix_r.data_type = "FLOAT"
            mix_r.location = (60, -140)
            links.new(mul_mask.outputs["Value"], mix_r.inputs[0])
            links.new(r_socket, mix_r.inputs[2])
            mix_r.inputs[3].default_value = 0.96
            r_socket = mix_r.outputs[0]

    links.new(bc_socket, bsdf.inputs["Base Color"])
    links.new(r_socket, bsdf.inputs["Roughness"])

    if is_blend:
        links.new(bc_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        # EEVEE / glTF alpha blend compatibility
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"

    # 3. Metallic (map or scalar)
    if "metallic" in fset:
        m_node = nodes.new("ShaderNodeTexImage")
        m_node.location = (-440, -460)
        m_node.label = "Metallic"
        m_node.image = _load_image(ROOT / fset["metallic"], "Non-Color")
        links.new(mp.outputs["Vector"], m_node.inputs["Vector"])
        links.new(m_node.outputs["Color"], bsdf.inputs["Metallic"])
    else:
        bsdf.inputs["Metallic"].default_value = float(pbr.get("metallic", 0.0))

    # 4. Normal Map (OpenGL, Non-Color)
    n_node = nodes.new("ShaderNodeTexImage")
    n_node.location = (-440, -720)
    n_node.label = "NormalGL"
    n_node.image = _load_image(ROOT / fset["normal"], "Non-Color")
    links.new(mp.outputs["Vector"], n_node.inputs["Vector"])

    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.location = (-100, -700)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = float(pbr.get("normal_strength", 1.0))
    links.new(n_node.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # 5. Emissive (optional, e.g. frosted hanging lantern glass)
    if "emissive" in fset:
        e_node = nodes.new("ShaderNodeTexImage")
        e_node.location = (-440, -980)
        e_node.label = "Emissive"
        e_node.image = _load_image(ROOT / fset["emissive"], "sRGB")
        links.new(mp.outputs["Vector"], e_node.inputs["Vector"])
        if "Emission Color" in bsdf.inputs:
            links.new(e_node.outputs["Color"], bsdf.inputs["Emission Color"])
        elif "Emission" in bsdf.inputs:
            links.new(e_node.outputs["Color"], bsdf.inputs["Emission"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(variant.get("emissive_strength", 1.0))

    # Double-sided setting
    mat.use_backface_culling = not bool(pbr.get("double_sided", False))

    # Metadata custom properties (exported/inspectable)
    is_wp21 = str(manifest.get("wp", "")).startswith("WP-21")
    lic_str = "Project footage + CC0 fine grain" if is_wp21 else "CC0 1.0 Universal"
    mat["windmill_material_id"] = manifest["id"]
    mat["windmill_variant_id"] = variant["id"]
    mat["windmill_scale_m_x"] = float(manifest["scale_m"][0])
    mat["windmill_scale_m_y"] = float(manifest["scale_m"][1])
    mat["windmill_license"] = lic_str
    mat["windmill_sources"] = ", ".join(f"{s['provider']}:{s['asset_id']}" for s in manifest["sources"])

    # Keep material in library even when unlinked + mark as Blender Asset
    mat.use_fake_user = True
    try:
        mat.asset_mark()
        if mat.asset_data is not None:
            mat.asset_data.description = f"{manifest['name']} — {variant['label']} (tile {manifest['scale_m'][0]}x{manifest['scale_m'][1]} m, {lic_str})"
            mat.asset_data.license = lic_str
    except Exception:
        pass

    return mat


def build_all_materials(resolution: str = "2k") -> dict[str, bpy.types.Material]:
    """Build all materials found under assets/materials/*/material.json plus reusable dust overlay node groups."""
    import sys as _sys
    _here = str(Path(__file__).resolve().parent)
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    try:
        from dust_overlay import ensure_dust_overlay_group
        ensure_dust_overlay_group("chalk")
        ensure_dust_overlay_group("ochre")
    except Exception as exc:
        print(f"Note: dust_overlay node groups skipped: {exc}")
    built: dict[str, bpy.types.Material] = {}
    manifests = sorted(ASSETS_DIR.glob("*/material.json"))
    for mp in manifests:
        manifest = json.loads(mp.read_text())
        for var in manifest["variants"]:
            mat = build_single_material(manifest, var, resolution=resolution)
            built[mat.name] = mat
    return built


def main() -> None:
    # Start from a clean empty scene so the library .blend contains only our materials
    bpy.ops.wm.read_factory_settings(use_empty=True)
    built = build_all_materials(resolution="2k")
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    # Convert image paths to relative so the library is portable across clones
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    except Exception as exc:
        print(f"Note: make_paths_relative skipped: {exc}")
    print(f"Saved Blender material library ({len(built)} materials) to {BLEND_OUT}")
    for k in sorted(built.keys()):
        print(f"  - {k}")


if __name__ == "__main__":
    main()
