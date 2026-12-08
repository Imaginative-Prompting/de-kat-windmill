#!/usr/bin/env python3
"""Reusable procedural chalk-dust and Red Room ochre-dust Blender shader node groups.

Driven by:
  1. Up-facing world Normal.Z (where airborne dust settles),
  2. Ambient Occlusion / crevices (where dust piles in corners, curb lips, floor seams, lower stone edges),
  3. 3D world distance from the runner bed center (heaviest drift near the bed, fading smoothly outward),
  4. Multi-scale world-space procedural powder breakup (no flat tiling).

Colours and densities calibrated from the 4K footage:
  - Chalk dust: IMG_2036 frame 57 (WB-neutralized against white plaque -> #d6d3c6, matte roughness 0.94)
  - Ochre dust: IMG_2053 Red Room (ochre crust -> #c79247, matte roughness 0.92)

Usage:
    from materials.dust_overlay import ensure_dust_overlay_group, attach_dust_overlay
    attach_dust_overlay(mat, preset="chalk", bed_center=(x, y, z), strength=0.75)
"""
from __future__ import annotations

from typing import Literal

import bpy

DustPreset = Literal["chalk", "ochre"]

# WB-calibrated linear/sRGB presets sampled from IMG_2036 f57 & IMG_2053 Red Room
DUST_PRESETS: dict[str, dict] = {
    "chalk": {
        "group_name": "NG_ChalkDustOverlay",
        "srgb_hex": "#d6d3c6",
        # sRGB (0.839, 0.827, 0.776) -> linear (~0.672, 0.651, 0.565)
        "color_linear": (0.672, 0.651, 0.565, 1.0),
        "roughness": 0.94,
        "bed_radius": 3.0,
        "proximity_floor": 0.24,
        "strength": 0.72,
        "up_normal_min": 0.18,
        "up_normal_max": 0.80,
        "ao_weight": 0.62,
        "grain_scale": 14.0,
    },
    "ochre": {
        "group_name": "NG_OchreDustOverlay",
        "srgb_hex": "#c79247",
        # sRGB (0.780, 0.573, 0.278) -> linear (~0.571, 0.287, 0.063)
        "color_linear": (0.571, 0.287, 0.063, 1.0),
        "roughness": 0.92,
        "bed_radius": 2.8,
        "proximity_floor": 0.20,
        "strength": 0.74,
        "up_normal_min": 0.15,
        "up_normal_max": 0.78,
        "ao_weight": 0.65,
        "grain_scale": 16.0,
    },
}


def ensure_dust_overlay_group(preset: DustPreset = "chalk", rebuild: bool = False) -> bpy.types.ShaderNodeTree:
    """Create (or return existing) reusable NG_ChalkDustOverlay / NG_OchreDustOverlay node group."""
    cfg = DUST_PRESETS[preset]
    gname = cfg["group_name"]
    existing = bpy.data.node_groups.get(gname)
    if existing is not None:
        if not rebuild:
            return existing
        bpy.data.node_groups.remove(existing)

    ng = bpy.data.node_groups.new(gname, "ShaderNodeTree")
    iface = ng.interface

    # Group inputs
    def add_in(name: str, sock_type: str, default=None, min_v=None, max_v=None):
        s = iface.new_socket(name=name, in_out="INPUT", socket_type=sock_type)
        if default is not None:
            s.default_value = default
        if min_v is not None and hasattr(s, "min_value"):
            s.min_value = min_v
        if max_v is not None and hasattr(s, "max_value"):
            s.max_value = max_v
        return s

    def add_out(name: str, sock_type: str):
        return iface.new_socket(name=name, in_out="OUTPUT", socket_type=sock_type)

    add_in("Base Color", "NodeSocketColor", (0.5, 0.5, 0.5, 1.0))
    add_in("Roughness", "NodeSocketFloat", 0.70, 0.0, 1.0)
    add_in("Normal", "NodeSocketVector", (0.0, 0.0, 1.0))
    add_in("Dust Color", "NodeSocketColor", cfg["color_linear"])
    add_in("Dust Roughness", "NodeSocketFloat", cfg["roughness"], 0.0, 1.0)
    add_in("Bed Center", "NodeSocketVector", (0.0, 0.0, 0.85))
    add_in("Bed Radius", "NodeSocketFloat", cfg["bed_radius"], 0.2, 20.0)
    add_in("Proximity Floor", "NodeSocketFloat", cfg["proximity_floor"], 0.0, 1.0)
    add_in("Strength", "NodeSocketFloat", cfg["strength"], 0.0, 1.0)
    add_in("Up Normal Min", "NodeSocketFloat", cfg["up_normal_min"], -1.0, 1.0)
    add_in("Up Normal Max", "NodeSocketFloat", cfg["up_normal_max"], -1.0, 1.0)
    add_in("AO Crevice Weight", "NodeSocketFloat", cfg["ao_weight"], 0.0, 1.0)
    add_in("Grain Scale", "NodeSocketFloat", cfg["grain_scale"], 0.5, 100.0)

    add_out("Base Color", "NodeSocketColor")
    add_out("Roughness", "NodeSocketFloat")
    add_out("Normal", "NodeSocketVector")
    add_out("Dust Mask", "NodeSocketFloat")

    nodes = ng.nodes
    links = ng.links

    gin = nodes.new("NodeGroupInput")
    gin.location = (-1300, 0)
    gout = nodes.new("NodeGroupOutput")
    gout.location = (1050, 0)

    # Geometry (World Position & Normal)
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1100, 480)

    # 1. Up-facing Normal.Z mask
    sep_n = nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-860, 560)
    links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    mr_up = nodes.new("ShaderNodeMapRange")
    mr_up.interpolation_type = "SMOOTHSTEP"
    mr_up.clamp = True
    mr_up.location = (-640, 560)
    links.new(sep_n.outputs["Z"], mr_up.inputs["Value"])
    links.new(gin.outputs["Up Normal Min"], mr_up.inputs["From Min"])
    links.new(gin.outputs["Up Normal Max"], mr_up.inputs["From Max"])

    # 2. Crevice / corner Ambient Occlusion mask (catches chalk in curb lips, floor-pedestal seam, lower stone edges)
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.only_local = False
    ao.location = (-860, 260)
    ao.inputs["Distance"].default_value = 0.55

    ao_inv = nodes.new("ShaderNodeMath")
    ao_inv.operation = "SUBTRACT"
    ao_inv.location = (-660, 260)
    ao_inv.inputs[0].default_value = 1.0
    links.new(ao.outputs["AO"], ao_inv.inputs[1])

    mr_ao = nodes.new("ShaderNodeMapRange")
    mr_ao.interpolation_type = "SMOOTHSTEP"
    mr_ao.clamp = True
    mr_ao.location = (-460, 260)
    mr_ao.inputs["From Min"].default_value = 0.06
    mr_ao.inputs["From Max"].default_value = 0.58
    links.new(ao_inv.outputs["Value"], mr_ao.inputs["Value"])

    mul_ao = nodes.new("ShaderNodeMath")
    mul_ao.operation = "MULTIPLY"
    mul_ao.location = (-260, 260)
    links.new(mr_ao.outputs["Result"], mul_ao.inputs[0])
    links.new(gin.outputs["AO Crevice Weight"], mul_ao.inputs[1])

    # Combine up-facing + AO crevices smoothly: max(up, ao) + 0.30 * up * ao
    mx_up_ao = nodes.new("ShaderNodeMath")
    mx_up_ao.operation = "MAXIMUM"
    mx_up_ao.location = (-60, 440)
    links.new(mr_up.outputs["Result"], mx_up_ao.inputs[0])
    links.new(mul_ao.outputs["Value"], mx_up_ao.inputs[1])

    prod_up_ao = nodes.new("ShaderNodeMath")
    prod_up_ao.operation = "MULTIPLY"
    prod_up_ao.location = (-60, 280)
    links.new(mr_up.outputs["Result"], prod_up_ao.inputs[0])
    links.new(mul_ao.outputs["Value"], prod_up_ao.inputs[1])

    boost_up_ao = nodes.new("ShaderNodeMath")
    boost_up_ao.operation = "MULTIPLY_ADD"
    boost_up_ao.use_clamp = True
    boost_up_ao.location = (120, 380)
    links.new(prod_up_ao.outputs["Value"], boost_up_ao.inputs[0])
    boost_up_ao.inputs[1].default_value = 0.35
    links.new(mx_up_ao.outputs["Value"], boost_up_ao.inputs[2])

    # 3. Distance from runner bed center (XY horizontal distance weighted stronger than Z so beams above bed catch dust too!)
    sep_pos = nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-1040, -140)
    links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])

    sep_bed = nodes.new("ShaderNodeSeparateXYZ")
    sep_bed.location = (-1040, -320)
    links.new(gin.outputs["Bed Center"], sep_bed.inputs["Vector"])

    # Scale Z delta by 0.55 so overhead yoke/beams directly above the bed still get strong proximity dust
    dz = nodes.new("ShaderNodeMath")
    dz.operation = "SUBTRACT"
    dz.location = (-840, -240)
    links.new(sep_pos.outputs["Z"], dz.inputs[0])
    links.new(sep_bed.outputs["Z"], dz.inputs[1])

    dz_scaled = nodes.new("ShaderNodeMath")
    dz_scaled.operation = "MULTIPLY"
    dz_scaled.location = (-660, -240)
    links.new(dz.outputs["Value"], dz_scaled.inputs[0])
    dz_scaled.inputs[1].default_value = 0.55

    dx = nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    dx.location = (-840, -80)
    links.new(sep_pos.outputs["X"], dx.inputs[0])
    links.new(sep_bed.outputs["X"], dx.inputs[1])

    dy = nodes.new("ShaderNodeMath")
    dy.operation = "SUBTRACT"
    dy.location = (-840, -160)
    links.new(sep_pos.outputs["Y"], dy.inputs[0])
    links.new(sep_bed.outputs["Y"], dy.inputs[1])

    comb_d = nodes.new("ShaderNodeCombineXYZ")
    comb_d.location = (-480, -160)
    links.new(dx.outputs["Value"], comb_d.inputs["X"])
    links.new(dy.outputs["Value"], comb_d.inputs["Y"])
    links.new(dz_scaled.outputs["Value"], comb_d.inputs["Z"])

    vlen = nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    vlen.location = (-300, -160)
    links.new(comb_d.outputs["Vector"], vlen.inputs[0])

    # Falloff from 1.05 m (inside bed/curb) to Bed Radius -> maps 1.0 down to Proximity Floor
    mr_dist = nodes.new("ShaderNodeMapRange")
    mr_dist.interpolation_type = "SMOOTHSTEP"
    mr_dist.clamp = True
    mr_dist.location = (-100, -160)
    mr_dist.inputs["From Min"].default_value = 1.05
    links.new(gin.outputs["Bed Radius"], mr_dist.inputs["From Max"])
    mr_dist.inputs["To Min"].default_value = 1.0
    links.new(gin.outputs["Proximity Floor"], mr_dist.inputs["To Max"])
    links.new(vlen.outputs["Value"], mr_dist.inputs["Value"])

    # 4. World-space procedural powder breakup (macro patchy drift + fine powder grain)
    noise_macro = nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-860, -520)
    noise_macro.inputs["Scale"].default_value = 1.8
    noise_macro.inputs["Detail"].default_value = 5.0
    noise_macro.inputs["Roughness"].default_value = 0.65
    links.new(geom.outputs["Position"], noise_macro.inputs["Vector"])

    noise_fine = nodes.new("ShaderNodeTexNoise")
    noise_fine.location = (-860, -760)
    noise_fine.inputs["Detail"].default_value = 7.0
    noise_fine.inputs["Roughness"].default_value = 0.72
    links.new(geom.outputs["Position"], noise_fine.inputs["Vector"])
    links.new(gin.outputs["Grain Scale"], noise_fine.inputs["Scale"])

    # Modulate dust density gently (0.76..1.16) so edges feel like settled powder, never synthetic plastic
    mr_patch = nodes.new("ShaderNodeMapRange")
    mr_patch.clamp = True
    mr_patch.location = (-560, -520)
    mr_patch.inputs["From Min"].default_value = 0.25
    mr_patch.inputs["From Max"].default_value = 0.78
    mr_patch.inputs["To Min"].default_value = 0.76
    mr_patch.inputs["To Max"].default_value = 1.16
    links.new(noise_macro.outputs["Fac"], mr_patch.inputs["Value"])

    # Multiply surface catch * distance * powder patch * Strength
    m1 = nodes.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    m1.location = (280, 260)
    links.new(boost_up_ao.outputs["Value"], m1.inputs[0])
    links.new(mr_dist.outputs["Result"], m1.inputs[1])

    m2 = nodes.new("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    m2.location = (440, 260)
    links.new(m1.outputs["Value"], m2.inputs[0])
    links.new(mr_patch.outputs["Result"], m2.inputs[1])

    m_fac = nodes.new("ShaderNodeMath")
    m_fac.operation = "MULTIPLY"
    m_fac.use_clamp = True
    m_fac.location = (600, 260)
    links.new(m2.outputs["Value"], m_fac.inputs[0])
    links.new(gin.outputs["Strength"], m_fac.inputs[1])

    # Subtle luminance grain on dust colour (0.92..1.05)
    mr_grain = nodes.new("ShaderNodeMapRange")
    mr_grain.clamp = True
    mr_grain.location = (-460, -760)
    mr_grain.inputs["From Min"].default_value = 0.2
    mr_grain.inputs["From Max"].default_value = 0.8
    mr_grain.inputs["To Min"].default_value = 0.91
    mr_grain.inputs["To Max"].default_value = 1.05
    links.new(noise_fine.outputs["Fac"], mr_grain.inputs["Value"])

    vm_dust = nodes.new("ShaderNodeVectorMath")
    vm_dust.operation = "SCALE"
    vm_dust.location = (440, -140)
    links.new(gin.outputs["Dust Color"], vm_dust.inputs[0])
    links.new(mr_grain.outputs["Result"], vm_dust.inputs["Scale"])

    # Output 1: Dusted Base Color (Blender 5.2 RGBA Mix indices: 0=Fac, 6=A, 7=B -> 2=Result)
    mix_col = nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    mix_col.location = (800, 180)
    links.new(m_fac.outputs["Value"], mix_col.inputs[0])
    links.new(gin.outputs["Base Color"], mix_col.inputs[6])
    links.new(vm_dust.outputs["Vector"], mix_col.inputs[7])
    links.new(mix_col.outputs[2], gout.inputs["Base Color"])

    # Output 2: Dusted Roughness (Blender 5.2 FLOAT Mix indices: 0=Fac, 2=A, 3=B -> 0=Result)
    mix_r = nodes.new("ShaderNodeMix")
    mix_r.data_type = "FLOAT"
    mix_r.location = (800, -40)
    links.new(m_fac.outputs["Value"], mix_r.inputs[0])
    links.new(gin.outputs["Roughness"], mix_r.inputs[2])
    links.new(gin.outputs["Dust Roughness"], mix_r.inputs[3])
    links.new(mix_r.outputs[0], gout.inputs["Roughness"])

    # Output 3: Softened powdery Normal (blends incoming Normal slightly toward geometry normal under thick dust)
    n_fac = nodes.new("ShaderNodeMath")
    n_fac.operation = "MULTIPLY"
    n_fac.location = (600, -260)
    links.new(m_fac.outputs["Value"], n_fac.inputs[0])
    n_fac.inputs[1].default_value = 0.42

    mix_n = nodes.new("ShaderNodeMix")
    mix_n.data_type = "VECTOR"
    mix_n.location = (760, -260)
    links.new(n_fac.outputs["Value"], mix_n.inputs[0])
    links.new(gin.outputs["Normal"], mix_n.inputs[4])
    links.new(geom.outputs["Normal"], mix_n.inputs[5])

    norm_n = nodes.new("ShaderNodeVectorMath")
    norm_n.operation = "NORMALIZE"
    norm_n.location = (920, -260)
    links.new(mix_n.outputs[1], norm_n.inputs[0])
    links.new(norm_n.outputs["Vector"], gout.inputs["Normal"])

    # Output 4: Raw Dust Mask (useful for debug/bake passes)
    links.new(m_fac.outputs["Value"], gout.inputs["Dust Mask"])

    ng.use_fake_user = True
    return ng


def attach_dust_overlay(
    mat: bpy.types.Material,
    preset: DustPreset = "chalk",
    bed_center: tuple[float, float, float] = (0.0, 0.0, 0.85),
    bed_radius: float | None = None,
    proximity_floor: float | None = None,
    strength: float | None = None,
    up_normal_min: float | None = None,
    up_normal_max: float | None = None,
    ao_weight: float | None = None,
    grain_scale: float | None = None,
    dust_color_linear: tuple[float, float, float, float] | None = None,
) -> bpy.types.ShaderNode | None:
    """Splice NG_ChalkDustOverlay (or NG_OchreDustOverlay) directly before Principled BSDF.

    Idempotent: if this material already has a dust overlay node attached, updates its parameters in place.
    """
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return None
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return None

    ng = ensure_dust_overlay_group(preset)
    node_name = f"DustOverlay_{preset}"
    dnode = nodes.get(node_name)
    if dnode is None:
        dnode = nodes.new("ShaderNodeGroup")
        dnode.name = node_name
        dnode.label = f"{preset.title()} Dust Overlay"
        dnode.node_tree = ng
        dnode.location = (bsdf.location.x - 240, bsdf.location.y)

        # Splice Base Color
        bc_in = bsdf.inputs["Base Color"]
        if bc_in.is_linked:
            src_sock = bc_in.links[0].from_socket
            links.remove(bc_in.links[0])
            links.new(src_sock, dnode.inputs["Base Color"])
        else:
            dnode.inputs["Base Color"].default_value = tuple(bc_in.default_value)
        links.new(dnode.outputs["Base Color"], bc_in)

        # Splice Roughness
        r_in = bsdf.inputs["Roughness"]
        if r_in.is_linked:
            src_sock = r_in.links[0].from_socket
            links.remove(r_in.links[0])
            links.new(src_sock, dnode.inputs["Roughness"])
        else:
            dnode.inputs["Roughness"].default_value = float(r_in.default_value)
        links.new(dnode.outputs["Roughness"], r_in)

        # Splice Normal (only if BSDF already has a Normal input linked; otherwise avoid overriding flat default)
        n_in = bsdf.inputs["Normal"]
        if n_in.is_linked:
            src_sock = n_in.links[0].from_socket
            links.remove(n_in.links[0])
            links.new(src_sock, dnode.inputs["Normal"])
            links.new(dnode.outputs["Normal"], n_in)

    dnode.inputs["Bed Center"].default_value = tuple(bed_center)
    if bed_radius is not None:
        dnode.inputs["Bed Radius"].default_value = float(bed_radius)
    if proximity_floor is not None:
        dnode.inputs["Proximity Floor"].default_value = float(proximity_floor)
    if strength is not None:
        dnode.inputs["Strength"].default_value = float(strength)
    if up_normal_min is not None:
        dnode.inputs["Up Normal Min"].default_value = float(up_normal_min)
    if up_normal_max is not None:
        dnode.inputs["Up Normal Max"].default_value = float(up_normal_max)
    if ao_weight is not None:
        dnode.inputs["AO Crevice Weight"].default_value = float(ao_weight)
    if grain_scale is not None:
        dnode.inputs["Grain Scale"].default_value = float(grain_scale)
    if dust_color_linear is not None:
        dnode.inputs["Dust Color"].default_value = tuple(dust_color_linear)

    return dnode
