#!/usr/bin/env python3
"""Apply WP-24b feathered camera-projection top-layer blends onto drive-uv.blend (IMG_2037)
and kapperij-uv.blend (IMG_2053) using UVMap_Footage over underlying WP-21/WP-21c tileables.

Mirrors blender/materials/apply_runner_projection.py:
  - Keeps UV0 (`UVMap`) for seamless tileable PBR materials (basecolor, roughness, AO, normal).
  - Layers feathered straight-alpha sRGB `*_albedo_1k.png` + `*_normal_1k.png` via `UVMap_Footage`
    (Clip extension) smoothly over the harmonized tileable base.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[2]
MAT_DIR = Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "materials"

if str(MAT_DIR) not in sys.path:
    sys.path.insert(0, str(MAT_DIR))


def _load_image(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    p_res = path.resolve()
    for im in bpy.data.images:
        if im.filepath and Path(bpy.path.abspath(im.filepath)).resolve() == p_res:
            return im
    im = bpy.data.images.load(str(p_res), check_existing=True)
    try:
        im.colorspace_settings.name = colorspace
    except Exception:
        pass
    return im


def _make_projected_material(base_mat: bpy.types.Material, blend_entry: dict, name_suffix: str) -> bpy.types.Material:
    mat = base_mat.copy()
    mat.name = f"{base_mat.name}_{name_suffix}"
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return mat

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = blend_entry["uv_layer"]
    uv_node.location = (-860, 760)

    alb_node = nt.nodes.new("ShaderNodeTexImage")
    alb_node.label = "WP24b_ProjectedAlbedo"
    alb_node.image = _load_image(ROOT / blend_entry["albedo_png"], "sRGB")
    alb_node.image.alpha_mode = "STRAIGHT"
    alb_node.extension = "CLIP"
    alb_node.location = (-560, 780)
    nt.links.new(uv_node.outputs["UV"], alb_node.inputs["Vector"])

    nrm_node = nt.nodes.new("ShaderNodeTexImage")
    nrm_node.label = "WP24b_ProjectedNormal"
    nrm_node.image = _load_image(ROOT / blend_entry["normal_png"], "Non-Color")
    nrm_node.extension = "CLIP"
    nrm_node.location = (-560, 520)
    nt.links.new(uv_node.outputs["UV"], nrm_node.inputs["Vector"])

    # Gentle colour-harmonization multiplier on underlying tileable base so mask edges vanish seamlessly
    gain = blend_entry.get("base_harmonize_gain_linear", [1.0, 1.0, 1.0])
    # Dampen extreme harmonization gains slightly (blend 50% toward 1.0) to preserve calibrated Neutral luminance
    g_soft = [0.5 + 0.5 * float(x) for x in gain]

    bc_in = bsdf.inputs["Base Color"]
    if bc_in.is_linked:
        orig_bc_sock = bc_in.links[0].from_socket
        nt.links.remove(bc_in.links[0])
    else:
        orig_bc_sock = None

    harm = nt.nodes.new("ShaderNodeMix")
    harm.data_type = "RGBA"
    harm.blend_type = "MULTIPLY"
    harm.location = (120, 420)
    harm.inputs[0].default_value = 1.0
    harm.inputs[7].default_value = (g_soft[0], g_soft[1], g_soft[2], 1.0)
    if orig_bc_sock is not None:
        nt.links.new(orig_bc_sock, harm.inputs[6])
    else:
        harm.inputs[6].default_value = tuple(bc_in.default_value)

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    mix_col.location = (320, 460)
    nt.links.new(alb_node.outputs["Alpha"], mix_col.inputs[0])
    nt.links.new(harm.outputs[2], mix_col.inputs[6])
    nt.links.new(alb_node.outputs["Color"], mix_col.inputs[7])
    nt.links.new(mix_col.outputs[2], bc_in)

    # Blend filmed normal relief smoothly into existing tangent normal!
    nrm_in = bsdf.inputs["Normal"]
    if nrm_in.is_linked:
        orig_nrm_sock = nrm_in.links[0].from_socket
        nt.links.remove(nrm_in.links[0])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.inputs["Strength"].default_value = 0.75
        nmap.location = (80, 160)
        nt.links.new(nrm_node.outputs["Color"], nmap.inputs["Color"])

        mix_n = nt.nodes.new("ShaderNodeMix")
        mix_n.data_type = "VECTOR"
        mix_n.location = (320, 160)
        nt.links.new(alb_node.outputs["Alpha"], mix_n.inputs[0])
        nt.links.new(orig_nrm_sock, mix_n.inputs[4])
        nt.links.new(nmap.outputs["Normal"], mix_n.inputs[5])
        nt.links.new(mix_n.outputs[1], nrm_in)

    return mat


def apply_wp24b_area(area_slug: str, apply_ochre_dust: bool = False) -> int:
    """Apply full catalog tileables + feathered WP-24b camera-projected overlays onto the open UV blend."""
    from build_materials import build_all_materials
    from dust_overlay import attach_dust_overlay

    lib = build_all_materials(resolution="2k")
    # Rebind every slot in scene to fresh catalog PBR materials first
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for sl in ob.material_slots:
            if sl.material:
                bk = sl.material.name.split(".")[0]
                if bk in lib:
                    sl.material = lib[bk]

    manifest = json.loads((ASSETS / area_slug / "blend_manifest.json").read_text())
    applied = 0
    for bid, entry in manifest.get("blends", {}).items():
        ob = bpy.data.objects.get(entry["object"])
        if ob is None or ob.type != "MESH":
            continue
        for sidx, sl in enumerate(ob.material_slots):
            if sl.material is None:
                continue
            # Keep iron bands/hoops metallic & crisp; project filmed wood/stone/floor onto primary surfaces!
            mname = sl.material.name.lower()
            if "iron" in mname and bid not in ("lantern",):
                continue
            pmat = _make_projected_material(sl.material, entry, f"proj_{bid}")
            if apply_ochre_dust and bid == "bed-s":
                attach_dust_overlay(pmat, preset="ochre", bed_center=(0.73, -1.66, 0.90), strength=0.14)
            ob.material_slots[sidx].material = pmat
            applied += 1

    print(f"Applied WP-24b feathered projection ({area_slug}) across {applied} material slots.")
    return applied
