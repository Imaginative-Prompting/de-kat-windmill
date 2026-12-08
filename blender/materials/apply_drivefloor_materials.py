#!/usr/bin/env python3
"""Apply WP-21c IMG_2037 footage-derived PBR materials to the drive-floor parts of mill.blend
(cam-wheel, lower-wallower, lantern, stone-wheel-n/s, upright-shaft, camshaft, spindle-n/s, floor-1),
with:
  1. Procedural AO grime darkening in recesses, cog roots, and hub corners (before dust),
  2. Reusable NG_ChalkDustOverlay restricted strictly to up-facing surfaces (Normal.Z > 0.52).

Usable standalone or imported by bake/render scripts:
    from materials.apply_drivefloor_materials import apply_drivefloor_materials
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_materials import build_all_materials
from dust_overlay import attach_dust_overlay, ensure_dust_overlay_group


def _slot_role(mat_name: str) -> str:
    """Classify an existing build_mill.py slot material into cog / iron / wood."""
    low = mat_name.lower()
    if "iron" in low or "metal" in low:
        return "iron"
    if "cog" in low or "dark" in low or "hornbeam" in low or "lattice" in low:
        return "cog"
    return "wood"


def _attach_recess_grime_ao(mat: bpy.types.Material, grime_strength: float = 0.62, ao_distance: float = 0.42, min_val: float = 0.36) -> None:
    """Multiply realistic oil/age grime darkening into recesses, cog roots, and hub corners via Ambient Occlusion."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or nodes.get("DriveGrimeAO") is not None:
        return

    bc_in = bsdf.inputs["Base Color"]
    if not bc_in.is_linked:
        return
    src_sock = bc_in.links[0].from_socket
    links.remove(bc_in.links[0])

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.name = "DriveGrimeAO"
    ao.samples = 8
    ao.only_local = False
    ao.inputs["Distance"].default_value = ao_distance
    ao.location = (bsdf.location.x - 620, bsdf.location.y + 260)

    mr = nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value = 0.14
    mr.inputs["From Max"].default_value = 0.88
    mr.inputs["To Min"].default_value = min_val
    mr.inputs["To Max"].default_value = 1.0
    mr.location = (bsdf.location.x - 420, bsdf.location.y + 260)
    links.new(ao.outputs["AO"], mr.inputs["Value"])

    # Warm dark grime colour tint (dark brown-charcoal grease in cog roots & crevices!)
    mix_g = nodes.new("ShaderNodeMix")
    mix_g.data_type = "RGBA"
    mix_g.blend_type = "MULTIPLY"
    mix_g.location = (bsdf.location.x - 220, bsdf.location.y + 160)
    mix_g.inputs[0].default_value = grime_strength
    links.new(src_sock, mix_g.inputs[6])
    links.new(mr.outputs["Result"], mix_g.inputs[7])
    links.new(mix_g.outputs[2], bc_in)


def apply_drivefloor_materials(apply_dust: bool = True) -> dict[str, bpy.types.Material]:
    """Upgrade all drive-floor meshes in the open mill.blend to WP-21c IMG_2037 footage PBR materials."""
    lib = build_all_materials(resolution="2k")
    if apply_dust:
        ensure_dust_overlay_group("chalk", rebuild=True)

    # Refresh baseline library materials across the whole mill first
    name_remap = {
        "mat_granite": "mat_runner_granite_rim",
        "mat_weathered_oak": "mat_weathered_oak",
        "mat_weathered_oak_dusted": "mat_weathered_oak_dusted",
        "mat_wrought_iron": "mat_wrought_iron",
        "mat_cast_iron": "mat_cast_iron",
        "mat_worn_pine_floor": "mat_worn_pine_floor",
        "mat_black_tarred_boarding": "mat_ext_tarred_boarding",
        "mat_red_pantiles": "mat_ext_red_pantiles",
        "mat_reed_thatch": "mat_ext_thatch_mossy",
        "mat_reed_thatch_netted": "mat_ext_thatch_netted",
    }
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            bk = slot.material.name.split(".")[0]
            tgt = name_remap.get(bk, bk)
            if tgt in lib:
                slot.material = lib[tgt]

    drive_center = (0.0, 0.0, 5.2)
    # Soft mid-tone dusty chalk for drive floor (subtle, NEVER blows out to pure white!)
    drive_chalk_lin = (0.48, 0.46, 0.41, 1.0)

    def make_aged_copy(
        base_mat: bpy.types.Material,
        tag: str,
        grime_strength: float,
        ao_dist: float,
        dust_strength: float,
        up_min: float = 0.55,
    ) -> bpy.types.Material:
        cname = f"{base_mat.name}_{tag}"
        mc = bpy.data.materials.get(cname)
        if mc is None:
            mc = base_mat.copy()
            mc.name = cname
            mc.use_fake_user = True
        # 1. Dark grime in recesses, cog roots & hub joints via AO
        _attach_recess_grime_ao(mc, grime_strength=grime_strength, ao_distance=ao_dist, min_val=0.34)
        # 2. Chalk dust strictly on UP-FACING surfaces ONLY (ao_weight=0.02 so crevices stay dark & grimy!)
        if apply_dust and dust_strength > 0.0:
            attach_dust_overlay(
                mc,
                preset="chalk",
                bed_center=drive_center,
                bed_radius=5.5,
                proximity_floor=0.55,
                strength=dust_strength,
                up_normal_min=up_min,
                up_normal_max=0.90,
                ao_weight=0.02,
                grain_scale=16.0,
                dust_color_linear=drive_chalk_lin,
            )
        return mc

    m_gear_pale = make_aged_copy(lib["mat_drive_oak_gear_pale"], "df", grime_strength=0.68, ao_dist=0.45, dust_strength=0.36, up_min=0.50)
    m_gear_warm = make_aged_copy(lib["mat_drive_oak_gear_warm"], "df", grime_strength=0.72, ao_dist=0.55, dust_strength=0.22, up_min=0.62)
    m_cogs = make_aged_copy(lib["mat_drive_gear_cogs"], "df", grime_strength=0.78, ao_dist=0.28, dust_strength=0.24, up_min=0.58)
    m_iron = make_aged_copy(lib["mat_drive_iron_bands"], "df", grime_strength=0.55, ao_dist=0.35, dust_strength=0.18, up_min=0.62)
    m_shaft = make_aged_copy(lib["mat_drive_upright_shaft"], "df", grime_strength=0.68, ao_dist=0.50, dust_strength=0.20, up_min=0.58)
    m_floor = make_aged_copy(lib["mat_drive_floor_boards"], "df", grime_strength=0.58, ao_dist=0.60, dust_strength=0.28, up_min=0.70)

    part_rules: dict[str, dict[str, bpy.types.Material]] = {
        "part:cam-wheel": {"wood": m_gear_pale, "cog": m_cogs, "iron": m_iron},
        "part:lower-wallower": {"wood": m_gear_pale, "cog": m_cogs, "iron": m_iron},
        "part:stone-wheel-n": {"wood": m_gear_warm, "cog": m_cogs, "iron": m_iron},
        "part:stone-wheel-s": {"wood": m_gear_warm, "cog": m_cogs, "iron": m_iron},
        "part:lantern": {"wood": m_gear_warm, "cog": m_iron, "iron": m_iron},
        "part:upright-shaft": {"wood": m_shaft, "cog": m_shaft, "iron": m_iron},
        "part:camshaft": {"wood": m_gear_pale, "cog": m_gear_pale, "iron": m_iron},
        "part:spindle-n": {"wood": m_shaft, "cog": m_shaft, "iron": m_iron},
        "part:spindle-s": {"wood": m_shaft, "cog": m_shaft, "iron": m_iron},
        "part:floor-1": {"wood": m_floor, "cog": m_floor, "iron": m_iron},
    }

    applied = 0
    for obj_name, role_map in part_rules.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            role = _slot_role(slot.material.name)
            if "cog" in slot.material.name.lower() or "sail_lattice" in slot.material.name.lower():
                role = "cog"
            slot.link = "OBJECT"
            slot.material = role_map[role]
            applied += 1

    print(f"Applied WP-21c Pass 2 drive-floor PBR materials (AO recess grime + up-facing chalk only) across {applied} slots.")
    return {
        "gear_pale": m_gear_pale,
        "gear_warm": m_gear_warm,
        "cogs": m_cogs,
        "iron": m_iron,
        "shaft": m_shaft,
        "floor": m_floor,
    }
