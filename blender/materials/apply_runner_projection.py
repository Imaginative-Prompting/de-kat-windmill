#!/usr/bin/env python3
"""Apply WP-24 camera-projected runner-area atlases (feathered, colour-harmonized)
as the top layer over WP-21 footage-derived tileable PBR materials on runner-uv.blend,
with pale chalk-whitened curb timber, neutral grey round pedestal base, reusable
NG_ChalkDustOverlay (normal.Z + AO + bed distance) across the north runner area,
and NG_OchreDustOverlay across the south Red Room.

Usable both standalone (save blended .blend) and imported by render/bake scripts:
    from materials.apply_runner_projection import apply_runner_projection_materials
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import bpy

ROOT = Path(__file__).resolve().parents[2]
BLEND_MANIFEST = ROOT / "assets" / "materials" / "runner-projected" / "blend_manifest.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_materials import build_all_materials, _load_image
from dust_overlay import attach_dust_overlay, ensure_dust_overlay_group


def _make_projected_blend_material(
    name: str,
    base_bc_path: Path,
    base_n_path: Path,
    base_r_path: Path,
    base_ao_path: Path | None,
    proj_entry: dict[str, Any],
    base_uv_scale: tuple[float, float] = (1.0, 1.0),
    harmonize_strength: float = 0.85,
    normal_strength: float = 1.05,
    top_bed_bc_path: Path | None = None,
    top_bed_n_path: Path | None = None,
    top_bed_r_path: Path | None = None,
    proj_desat_gain: tuple[float, float, float] = (0.94, 0.96, 1.00),
    base_hsv: tuple[float, float, float] | None = None,
    proj_hsv: tuple[float, float, float] | None = None,
) -> bpy.types.Material:
    """Create a Principled BSDF blending a feathered UVMap_Footage projection over a WP-21 tileable PBR base."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (1020, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (660, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Base UV coordinate (original 'UVMap' for tileable WP-21 PBR maps)
    uv_base = nodes.new("ShaderNodeUVMap")
    uv_base.uv_map = "UVMap"
    uv_base.location = (-1220, 120)
    mp_base = nodes.new("ShaderNodeMapping")
    mp_base.location = (-1000, 120)
    mp_base.inputs["Scale"].default_value = (base_uv_scale[0], base_uv_scale[1], 1.0)
    links.new(uv_base.outputs["UV"], mp_base.inputs["Vector"])

    # Base Albedo, Roughness, Normal, AO
    bc_base = nodes.new("ShaderNodeTexImage")
    bc_base.location = (-720, 320)
    bc_base.image = _load_image(base_bc_path, "sRGB")
    links.new(mp_base.outputs["Vector"], bc_base.inputs["Vector"])
    base_col_sock = bc_base.outputs["Color"]

    r_base = nodes.new("ShaderNodeTexImage")
    r_base.location = (-720, -180)
    r_base.image = _load_image(base_r_path, "Non-Color")
    links.new(mp_base.outputs["Vector"], r_base.inputs["Vector"])
    base_r_sock = r_base.outputs["Color"]

    n_base = nodes.new("ShaderNodeTexImage")
    n_base.location = (-720, -460)
    n_base.image = _load_image(base_n_path, "Non-Color")
    links.new(mp_base.outputs["Vector"], n_base.inputs["Vector"])
    base_n_sock = n_base.outputs["Color"]

    if base_ao_path is not None and base_ao_path.exists():
        ao_base = nodes.new("ShaderNodeTexImage")
        ao_base.location = (-720, 60)
        ao_base.image = _load_image(base_ao_path, "Non-Color")
        links.new(mp_base.outputs["Vector"], ao_base.inputs["Vector"])
        mix_ao = nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.location = (-440, 260)
        mix_ao.inputs[0].default_value = 0.25
        links.new(base_col_sock, mix_ao.inputs[6])
        links.new(ao_base.outputs["Color"], mix_ao.inputs[7])
        base_col_sock = mix_ao.outputs[2]

    # Harmonize base tileable colour smoothly toward projected film pixels so the feathered edge is invisible
    raw_gain = proj_entry.get("base_harmonize_linear_gain", [1.0, 1.0, 1.0])
    gain = [
        1.0 + harmonize_strength * (raw_gain[i] * proj_desat_gain[i] - 1.0)
        for i in range(3)
    ]
    vm_harm = nodes.new("ShaderNodeVectorMath")
    vm_harm.operation = "MULTIPLY"
    vm_harm.location = (-260, 260)
    vm_harm.inputs[1].default_value = (gain[0], gain[1], gain[2])
    links.new(base_col_sock, vm_harm.inputs[0])
    base_col_sock = vm_harm.outputs["Vector"]

    # Optional HSV calibration on base (e.g. pale chalk-whitened curb timber or neutral grey pedestal stone)
    if base_hsv is not None:
        hsv_b = nodes.new("ShaderNodeHueSaturation")
        hsv_b.location = (-100, 260)
        hsv_b.inputs["Hue"].default_value = base_hsv[0]
        hsv_b.inputs["Saturation"].default_value = base_hsv[1]
        hsv_b.inputs["Value"].default_value = base_hsv[2]
        links.new(base_col_sock, hsv_b.inputs["Color"])
        base_col_sock = hsv_b.outputs["Color"]

    # Optional Normal.Z split on bed-n (flat top = swept chalk bed/lip, vertical side = chalk-whitened curb / grey pedestal)
    if top_bed_bc_path is not None and top_bed_n_path is not None and top_bed_r_path is not None:
        geom = nodes.new("ShaderNodeNewGeometry")
        geom.location = (-920, 740)
        sep = nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-720, 740)
        links.new(geom.outputs["Normal"], sep.inputs["Vector"])
        mr = nodes.new("ShaderNodeMapRange")
        mr.location = (-520, 740)
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.48
        mr.inputs["From Max"].default_value = 0.82
        links.new(sep.outputs["Z"], mr.inputs["Value"])

        top_bc = nodes.new("ShaderNodeTexImage")
        top_bc.location = (-640, 560)
        top_bc.image = _load_image(top_bed_bc_path, "sRGB")
        links.new(mp_base.outputs["Vector"], top_bc.inputs["Vector"])

        mix_top = nodes.new("ShaderNodeMix")
        mix_top.data_type = "RGBA"
        mix_top.blend_type = "MIX"
        mix_top.location = (80, 360)
        links.new(mr.outputs["Result"], mix_top.inputs[0])
        links.new(base_col_sock, mix_top.inputs[6])
        links.new(top_bc.outputs["Color"], mix_top.inputs[7])
        base_col_sock = mix_top.outputs[2]

    # Top layer: UVMap_Footage camera-projected feathered albedo + derived normal
    uv_proj = nodes.new("ShaderNodeUVMap")
    uv_proj.uv_map = proj_entry["uv_layer"]
    uv_proj.location = (-920, -760)

    proj_bc = nodes.new("ShaderNodeTexImage")
    proj_bc.location = (-600, -760)
    proj_bc.extension = "CLIP"
    proj_bc.image = _load_image(ROOT / proj_entry["albedo_png"], "sRGB")
    proj_bc.image.alpha_mode = "STRAIGHT"
    links.new(uv_proj.outputs["UV"], proj_bc.inputs["Vector"])

    # Gentle linear exposure/WB balance on filmed pixels so interior Cycles lighting doesn't double-warm them
    vm_proj = nodes.new("ShaderNodeVectorMath")
    vm_proj.operation = "MULTIPLY"
    vm_proj.location = (-280, -700)
    vm_proj.inputs[1].default_value = proj_desat_gain
    links.new(proj_bc.outputs["Color"], vm_proj.inputs[0])
    proj_col_sock = vm_proj.outputs["Vector"]

    if proj_hsv is not None:
        hsv_p = nodes.new("ShaderNodeHueSaturation")
        hsv_p.location = (-100, -700)
        hsv_p.inputs["Hue"].default_value = proj_hsv[0]
        hsv_p.inputs["Saturation"].default_value = proj_hsv[1]
        hsv_p.inputs["Value"].default_value = proj_hsv[2]
        links.new(proj_col_sock, hsv_p.inputs["Color"])
        proj_col_sock = hsv_p.outputs["Color"]

    # Blend projected albedo ON TOP of harmonized WP-21 tileable using feathered C1 smoothstep alpha
    mix_proj = nodes.new("ShaderNodeMix")
    mix_proj.data_type = "RGBA"
    mix_proj.blend_type = "MIX"
    mix_proj.location = (260, 240)
    links.new(proj_bc.outputs["Alpha"], mix_proj.inputs[0])
    links.new(base_col_sock, mix_proj.inputs[6])
    links.new(proj_col_sock, mix_proj.inputs[7])
    links.new(mix_proj.outputs[2], bsdf.inputs["Base Color"])

    # Blend projected normal detail ON TOP of tileable PBR normal using feathered alpha
    proj_n = nodes.new("ShaderNodeTexImage")
    proj_n.location = (-600, -1040)
    proj_n.extension = "CLIP"
    proj_n.image = _load_image(ROOT / proj_entry["normal_png"], "Non-Color")
    links.new(uv_proj.outputs["UV"], proj_n.inputs["Vector"])

    mul_na = nodes.new("ShaderNodeMath")
    mul_na.operation = "MULTIPLY"
    mul_na.location = (-160, -920)
    links.new(proj_bc.outputs["Alpha"], mul_na.inputs[0])
    mul_na.inputs[1].default_value = 0.65

    mix_n = nodes.new("ShaderNodeMix")
    mix_n.data_type = "RGBA"
    mix_n.blend_type = "MIX"
    mix_n.location = (120, -480)
    links.new(mul_na.outputs["Value"], mix_n.inputs[0])
    links.new(base_n_sock, mix_n.inputs[6])
    links.new(proj_n.outputs["Color"], mix_n.inputs[7])

    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.location = (320, -480)
    nmap.space = "TANGENT"
    nmap.inputs["Strength"].default_value = normal_strength
    links.new(mix_n.outputs[2], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    links.new(base_r_sock, bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0
    mat.use_fake_user = True
    return mat


def _clone_and_dust_object_slots(
    obj_name: str,
    suffix: str,
    preset: str,
    bed_center: tuple[float, float, float],
    **dust_kwargs,
) -> None:
    """Duplicate an object's material(s) cleanly and attach NG_ChalkDustOverlay / NG_OchreDustOverlay."""
    obj = bpy.data.objects.get(obj_name)
    if obj is None or obj.type != "MESH":
        return
    for idx, slot in enumerate(obj.material_slots):
        if slot.material is None:
            continue
        base_mat = slot.material
        new_name = f"{base_mat.name}_{suffix}_{idx}"
        mat_copy = bpy.data.materials.get(new_name)
        if mat_copy is None:
            mat_copy = base_mat.copy()
            mat_copy.name = new_name
            mat_copy.use_fake_user = True
        slot.link = "OBJECT"
        slot.material = mat_copy
        attach_dust_overlay(mat_copy, preset=preset, bed_center=bed_center, **dust_kwargs)


def apply_runner_projection_materials() -> dict[str, bpy.types.Material]:
    """Upgrade all materials in the currently open runner-uv.blend with WP-21 tileables,
    feathered WP-24 camera-projected top layers on all 5 projected runner-area meshes,
    pale chalk-whitened curb & neutral grey round pedestal base, and reusable
    NG_ChalkDustOverlay (north runner area) + NG_OchreDustOverlay (south Red Room)."""
    bm = json.loads(BLEND_MANIFEST.read_text())
    blends = bm["blends"]
    lib = build_all_materials(resolution="2k")
    ensure_dust_overlay_group("chalk", rebuild=True)
    ensure_dust_overlay_group("ochre", rebuild=True)
    AM = ROOT / "assets" / "materials"

    # Locate north chalk bed & south Red Room bed world centers dynamically from spindles
    # (part:spindle-n/s have their object origin directly on the bed axis; part:bed-n/s have world origin (0,0,0)!)
    bed_n_obj = bpy.data.objects.get("part:spindle-n")
    if bed_n_obj is not None:
        t = bed_n_obj.matrix_world.translation
        bed_n_center = (float(t.x), float(t.y), 0.90)
    else:
        bed_n_center = (-0.726, 1.663, 0.90)

    bed_s_obj = bpy.data.objects.get("part:spindle-s")
    if bed_s_obj is not None:
        ts = bed_s_obj.matrix_world.translation
        bed_s_center = (float(ts.x), float(ts.y), 0.90)
    else:
        bed_s_center = (0.726, -1.663, 0.90)

    # 1. Refresh all standard WP-08 / WP-21 materials on every mesh in the scene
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
            base_key = slot.material.name.split(".")[0]
            target_name = name_remap.get(base_key, base_key)
            if target_name in lib:
                slot.material = lib[target_name]

    # 2. Construct the 6 feathered projected-over-tileable materials
    proj_mats: dict[str, bpy.types.Material] = {}

    # Runner 1 & Runner 2: pale cream-grey granite base + real filmed red X top layer + subtle edge/lower-stone chalk dust
    for r_id in ("runner-n-1", "runner-n-2"):
        m = _make_projected_blend_material(
            name=f"mat_proj_{r_id.replace('-', '_')}",
            base_bc_path=AM / "runner-granite-red" / "rim_basecolor_2k.png",
            base_n_path=AM / "runner-granite-red" / "rim_normal_2k.png",
            base_r_path=AM / "runner-granite-red" / "rim_roughness_2k.png",
            base_ao_path=AM / "runner-granite-red" / "rim_ao_2k.png",
            proj_entry=blends[r_id],
            base_uv_scale=(2.0, 2.0),
            harmonize_strength=0.92,
            normal_strength=1.15,
            proj_desat_gain=(0.82, 0.85, 0.90),
        )
        # Subtle chalk dust on up-facing stone shoulders & crevices/lower rim (preserves crisp red X!)
        attach_dust_overlay(
            m,
            preset="chalk",
            bed_center=bed_n_center,
            bed_radius=2.5,
            proximity_floor=0.35,
            strength=0.40,
            up_normal_min=0.25,
            up_normal_max=0.85,
            ao_weight=0.65,
            grain_scale=18.0,
        )
        proj_mats[r_id] = m

    # Bed-n round pedestal base + swept chalk bed top:
    # Vertical round pedestal below curb = cool-neutral grey concrete/stone (#898a88, zero brown!)
    # Flat bed top (Normal.Z > 0.5) = bright swept chalk bed (#dcd8cc)
    m_stone = _make_projected_blend_material(
        name="mat_proj_bed_n_stone",
        base_bc_path=AM / "chalk-bed-curb" / "curb_basecolor_2k.png",
        base_n_path=AM / "chalk-bed-curb" / "curb_normal_2k.png",
        base_r_path=AM / "chalk-bed-curb" / "curb_roughness_2k.png",
        base_ao_path=AM / "chalk-bed-curb" / "curb_ao_2k.png",
        proj_entry=blends["bed-n-stone"],
        base_uv_scale=(2.0, 2.0),
        harmonize_strength=0.25,
        normal_strength=0.90,
        top_bed_bc_path=AM / "chalk-bed-curb" / "bed_basecolor_2k.png",
        top_bed_n_path=AM / "chalk-bed-curb" / "bed_normal_2k.png",
        top_bed_r_path=AM / "chalk-bed-curb" / "bed_roughness_2k.png",
        proj_desat_gain=(0.82, 0.92, 1.06),
        base_hsv=(0.50, 0.10, 0.66),   # cool-neutral grey round pedestal base!
        proj_hsv=(0.50, 0.22, 0.90),   # neutralize warm cast on pedestal shadow projection!
    )
    attach_dust_overlay(
        m_stone,
        preset="chalk",
        bed_center=bed_n_center,
        bed_radius=2.6,
        proximity_floor=0.40,
        strength=0.66,
        up_normal_min=0.35,
        up_normal_max=0.80,
        ao_weight=0.78,
        grain_scale=16.0,
    )
    proj_mats["bed-n-stone"] = m_stone

    # Bed-n wooden CURB rim: pale, chalk-whitened timber (#bbb6aa on vertical rim, chalk-piled white on flat lip!)
    # Uses chalk-bed-curb wood-plaster base instead of dark brown oak so it reads pale chalk-whitened timber!
    m_curb = _make_projected_blend_material(
        name="mat_proj_bed_n_curb",
        base_bc_path=AM / "chalk-bed-curb" / "curb_basecolor_2k.png",
        base_n_path=AM / "weathered-oak" / "chalk-dusted_normal_2k.png",
        base_r_path=AM / "chalk-bed-curb" / "curb_roughness_2k.png",
        base_ao_path=AM / "weathered-oak" / "chalk-dusted_ao_2k.png",
        proj_entry=blends["bed-n-curb"],
        base_uv_scale=(2.5, 1.5),
        harmonize_strength=0.20,
        normal_strength=0.85,
        top_bed_bc_path=AM / "chalk-bed-curb" / "bed_basecolor_2k.png",
        top_bed_n_path=AM / "chalk-bed-curb" / "bed_normal_2k.png",
        top_bed_r_path=AM / "chalk-bed-curb" / "bed_roughness_2k.png",
        proj_desat_gain=(0.86, 0.94, 1.06),
        base_hsv=(0.50, 0.36, 1.20),   # pale chalk-whitened warm-beige timber (contrasts cleanly with cool grey pedestal below!)
        proj_hsv=(0.50, 0.42, 1.22),   # lift & desaturate curb projection to pale chalk-whitened wood!
    )
    attach_dust_overlay(
        m_curb,
        preset="chalk",
        bed_center=bed_n_center,
        bed_radius=2.6,
        proximity_floor=0.45,
        strength=0.78,
        up_normal_min=0.05,
        up_normal_max=0.68,
        ao_weight=0.75,
        grain_scale=15.0,
    )
    proj_mats["bed-n-curb"] = m_curb

    # Base structural posts: rough-hewn oak post + projected verified right-foreground post + runner-area chalk dust
    m_post = _make_projected_blend_material(
        name="mat_proj_base_post",
        base_bc_path=AM / "runner-post-timber" / "basecolor_2k.png",
        base_n_path=AM / "runner-post-timber" / "normal_2k.png",
        base_r_path=AM / "runner-post-timber" / "roughness_2k.png",
        base_ao_path=AM / "runner-post-timber" / "ao_2k.png",
        proj_entry=blends["base-post"],
        base_uv_scale=(1.5, 1.5),
        harmonize_strength=0.65,
        normal_strength=1.15,
        proj_desat_gain=(0.88, 0.90, 0.95),
    )
    attach_dust_overlay(
        m_post,
        preset="chalk",
        bed_center=bed_n_center,
        bed_radius=3.8,
        proximity_floor=0.22,
        strength=0.64,
        up_normal_min=0.10,
        up_normal_max=0.75,
        ao_weight=0.68,
        grain_scale=14.0,
    )
    proj_mats["base-post"] = m_post

    # Floor-0: chalk-dusted wide pine ground-floor boards + projected nearby floor + heavy chalk drift hugging bed base!
    m_floor = _make_projected_blend_material(
        name="mat_proj_floor_0",
        base_bc_path=AM / "runner-floor-boards" / "basecolor_2k.png",
        base_n_path=AM / "runner-floor-boards" / "normal_2k.png",
        base_r_path=AM / "runner-floor-boards" / "roughness_2k.png",
        base_ao_path=AM / "runner-floor-boards" / "ao_2k.png",
        proj_entry=blends["floor-0"],
        base_uv_scale=(4.0, 4.0),
        harmonize_strength=0.90,
        normal_strength=1.0,
        proj_desat_gain=(0.90, 0.94, 1.00),
    )
    attach_dust_overlay(
        m_floor,
        preset="chalk",
        bed_center=bed_n_center,
        bed_radius=2.6,
        proximity_floor=0.26,
        strength=0.76,
        up_normal_min=0.45,
        up_normal_max=0.85,
        ao_weight=0.88,
        grain_scale=12.0,
    )
    proj_mats["floor-0"] = m_floor

    # 3. Assign blended projected materials to the exact slots on all 5 target meshes
    def assign_slot(obj_name: str, slot_idx: int, mat: bpy.types.Material) -> None:
        obj = bpy.data.objects.get(obj_name)
        if obj and obj.type == "MESH" and slot_idx < len(obj.material_slots):
            obj.material_slots[slot_idx].link = "OBJECT"
            obj.material_slots[slot_idx].material = mat

    assign_slot("part:runner-n-1", 0, proj_mats["runner-n-1"])
    assign_slot("part:runner-n-2", 0, proj_mats["runner-n-2"])
    assign_slot("part:bed-n", 0, proj_mats["bed-n-curb"])
    assign_slot("part:bed-n", 1, proj_mats["bed-n-stone"])
    assign_slot("part:base", 0, proj_mats["base-post"])
    assign_slot("part:floor-0", 0, proj_mats["floor-0"])

    # 4. Apply chalk-dust overlay across ALL remaining north runner-area timbers (spindle, yoke/frame beams, sweeps, kapperij)
    for runner_wood in ("part:spindle-n", "part:runner-frame-n", "part:sweeps-n"):
        _clone_and_dust_object_slots(
            runner_wood,
            suffix="chalkdust",
            preset="chalk",
            bed_center=bed_n_center,
            bed_radius=2.8,
            proximity_floor=0.45,
            strength=0.84,
            up_normal_min=-0.15,
            up_normal_max=0.65,
            ao_weight=0.72,
            grain_scale=16.0,
        )

    if "part:kapperij-frame" in bpy.data.objects and "mat_kapperij_beam" in lib:
        assign_slot("part:kapperij-frame", 0, lib["mat_kapperij_beam"])
        _clone_and_dust_object_slots(
            "part:kapperij-frame",
            suffix="chalkdust",
            preset="chalk",
            bed_center=bed_n_center,
            bed_radius=4.5,
            proximity_floor=0.18,
            strength=0.52,
            up_normal_min=0.15,
            up_normal_max=0.78,
            ao_weight=0.60,
            grain_scale=14.0,
        )

    # 5. Apply Red Room materials + reusable NG_OchreDustOverlay centered on the south bed!
    for rs in ("part:runner-s-1", "part:runner-s-2"):
        if rs in bpy.data.objects and "mat_red_room_runner" in lib:
            assign_slot(rs, 0, lib["mat_red_room_runner"])
            _clone_and_dust_object_slots(
                rs,
                suffix="ochredust",
                preset="ochre",
                bed_center=bed_s_center,
                bed_radius=2.4,
                proximity_floor=0.35,
                strength=0.48,
                up_normal_min=0.18,
                up_normal_max=0.80,
                ao_weight=0.68,
            )
    if "part:bed-s" in bpy.data.objects and "mat_red_room_bed" in lib:
        assign_slot("part:bed-s", 1, lib["mat_red_room_bed"])
        _clone_and_dust_object_slots(
            "part:bed-s",
            suffix="ochredust",
            preset="ochre",
            bed_center=bed_s_center,
            bed_radius=2.6,
            proximity_floor=0.40,
            strength=0.72,
            up_normal_min=0.05,
            up_normal_max=0.72,
            ao_weight=0.75,
        )
    for red_wood in ("part:spindle-s", "part:runner-frame-s", "part:sweeps-s", "part:red-room"):
        _clone_and_dust_object_slots(
            red_wood,
            suffix="ochredust",
            preset="ochre",
            bed_center=bed_s_center,
            bed_radius=3.0,
            proximity_floor=0.25,
            strength=0.68,
            up_normal_min=0.10,
            up_normal_max=0.75,
            ao_weight=0.65,
        )

    print(
        f"Applied WP-24 feathered projection blends + pale chalk-whitened curb + grey pedestal "
        f"+ NG_ChalkDustOverlay (bed_n={tuple(round(c,2) for c in bed_n_center)}) "
        f"+ NG_OchreDustOverlay (bed_s={tuple(round(c,2) for c in bed_s_center)})."
    )
    return proj_mats
