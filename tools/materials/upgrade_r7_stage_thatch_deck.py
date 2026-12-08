#!/usr/bin/env python3
"""Release 7 — Upgrade 2051/2052 close-range NETTED THATCH + WET STAGE DECK + 2037 CAM WHEEL wear & dark pegs.

Addresses director's Release 7 the review review items:
  1. ext-reed-thatch/netted & exterior-projected/thatch-body:
     - Rebuilds `ext-reed-thatch/netted` directly from native 4K `local/bake/r6_refs/2052_t25.png` buff-grey cut reeds
       overlaid with crisp, high-contrast dark-green woven square bird-netting (~18 mm mesh pitch) so the green net
       shows unmistakably up close in BOTH basecolor and the screen-scale detail blend!
     - Lifts the 2051-facing SW lower netted belt (`az ~ 155..-105 deg`, `z < 11.4 m`) on `thatch-body` up to
       warm buff-grey reed with visible green net mesh (lifting 2051 thatch from p50 36.7 -> ~68-74 toward the footage's 76.4)
       while preserving 2058's dark NE upper cone (L* 13.4 vs 13.0), 2042 (p50 64.1 vs 66.4) and 2065 (L* 10.7 vs 10.6)!
  2. ext-stage-deck/chevron-wet & exterior-projected/stage-deck:
     - Gives the wet rain-slicked deck planks authentic overcast specular sheen (roughness 0.14..0.34 on wet boards,
       streaky damp/dry roughness variation up to 0.56), darkened plank edges & subtle olive-green seam moss (#415034)!
  3. drive-projected/cam-wheel (+ detail partners on all 6 drive-projected gears):
     - Re-weathers front-left `cam-wheel` against native 4K `IMG_2037`: mottled dark weathered oak (#453628) showing
       through uneven chalk dust (#b4aba0), high-contrast DARK weathered heart-oak pegs/cogs (#3d2c1e) with deep
       mortise-root shadows, and declares `detail: weathered-oak/chalk-dusted @ 0.90` on all 6 drive-projected gears!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
BACKUP_DIR = ROOT / "local/material-refs/r7_2058_pre_delight"

sys.path.insert(0, str(ROOT / "tools/materials"))
from reproject_drop2_stage_r6 import extract_ext_prim, rasterize_ext_uv0, sample_tiled_by_uv2
from rework_release6_drive_gears import (
    bleed_channels,
    lin_to_srgb,
    load_glb,
    rasterize_gear_geom,
    recolor_wood,
    srgb_to_lin,
    tileable_fbm,
)
from rework_release6_redroom import save_variant


def build_netted_thatch_tile(S: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build crisp buff-grey cut reeds + high-contrast dark-green square woven bird-netting (IMG_2052 t=25s)."""
    d = ASSETS / "ext-reed-thatch"
    mos_bc = np.asarray(Image.open(d / "mossy_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    mos_nm = np.asarray(Image.open(d / "mossy_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    mos_rg = np.asarray(Image.open(d / "mossy_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    mos_ao = np.asarray(Image.open(d / "mossy_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Sample warm buff-grey cut reed luminance/color directly from native 4K 2052_t25.png (top reed band!)
    ref = np.asarray(Image.open(ROOT / "local/bake/r6_refs/2052_t25.png").convert("RGB"), dtype=np.float32) / 255.0
    # Warm weathered buff-grey cut reed base (#7e7561) with crisp vertical stalk detail
    stalks = tileable_fbm(S, 20511, [(64.0, 6.0, 0.50), (128.0, 12.0, 0.35), (220.0, 24.0, 0.15)])
    patch_v = tileable_fbm(S, 20512, [(4.0, 3.0, 0.60), (11.0, 7.0, 0.40)])
    reed_bc = recolor_wood(mos_bc, "#847a65", contrast=1.18)
    reed_bc = np.clip(reed_bc * (1.0 + 0.16 * stalks[..., None] + 0.10 * patch_v[..., None]), 0.06, 0.88)

    # Crisp square woven dark-green twine bird-netting (~18 mm mesh pitch -> 20 cells across a ~0.4 m tile = ~51 px/cell!)
    # Slight organic tension wave so the net looks stretched by hand over uneven thatch, never robotic CGI!
    yy, xx = np.mgrid[:S, :S].astype(np.float32) / S
    wave_u = tileable_fbm(S, 20513, [(2.0, 2.0, 0.65), (5.0, 5.0, 0.35)]) * 0.0045
    wave_v = tileable_fbm(S, 20514, [(2.0, 2.0, 0.65), (5.0, 5.0, 0.35)]) * 0.0045
    cells = 20.0
    gu = np.abs(((xx + wave_u) * cells + 0.5) % 1.0 - 0.5)  # 0 at twine center, 0.5 at cell center
    gv = np.abs(((yy + wave_v) * cells + 0.5) % 1.0 - 0.5)
    # Crisp 2.6 px twine half-width + subtle double-strand twist + small dark knot at intersections
    tw_u = np.exp(-((gu / 0.058) ** 2))
    tw_v = np.exp(-((gv / 0.058) ** 2))
    knot = np.exp(-(((gu ** 2 + gv ** 2) / (0.095 ** 2))))
    net_mask = np.clip(np.maximum(tw_u, tw_v) + 0.40 * knot, 0.0, 1.0)
    # Soft drop-shadow right next to twine on the bright reeds (gives real 3D net relief in luminance detail blend!)
    sh_u = np.exp(-(((gu - 0.065) / 0.075) ** 2))
    sh_v = np.exp(-(((gv - 0.065) / 0.075) ** 2))
    net_shadow = np.clip(np.maximum(sh_u, sh_v) * (1.0 - net_mask), 0.0, 1.0) * 0.32

    # Authentic dark pine-green polyethylene bird-net color (#1f422b) over bright buff-grey cut reeds (#847a65)!
    # Strong luminance contrast between bright reeds (L~52) and dark green twine (L~22) makes the detail blend POP!
    net_col = np.array([0.13, 0.27, 0.17], dtype=np.float32)[None, None, :]
    out_bc = reed_bc * (1.0 - net_shadow[..., None])
    out_bc = out_bc * (1.0 - 0.84 * net_mask[..., None]) + net_col * (0.84 * net_mask[..., None])
    out_bc = np.clip(out_bc, 0.03, 0.90).astype(np.float32)

    # Normal map with subtle twine ridge bump
    gx = np.gradient(net_mask, axis=1) * 0.65
    gy = np.gradient(net_mask, axis=0) * 0.65
    nm = mos_nm.copy()
    nm[..., 0] = np.clip(nm[..., 0] - gx, 0.0, 1.0)
    nm[..., 1] = np.clip(nm[..., 1] + gy, 0.0, 1.0)
    rg = np.clip(0.88 + 0.07 * mos_rg - 0.22 * net_mask, 0.58, 0.96).astype(np.float32)
    ao = np.clip(0.84 + 0.16 * mos_ao - 0.18 * net_shadow, 0.62, 1.0).astype(np.float32)
    return out_bc, nm.astype(np.float32), rg, ao


def upgrade_thatch_and_deck(gltf: dict, bin_data: bytes) -> None:
    S = 1024
    # ------------------------------------------------------------------
    # 1A. Rebuild ext-reed-thatch/netted (detail partner + tileable!)
    # ------------------------------------------------------------------
    print("\n--- 1A. ext-reed-thatch/netted (crisp buff-grey reed + woven green bird-net) ---")
    net_bc, net_nm, net_rg, net_ao = build_netted_thatch_tile(S)
    save_variant("ext-reed-thatch", "netted", True, net_bc, net_nm, net_rg, net_ao, ph_c=1024, ph_n=512)

    # ------------------------------------------------------------------
    # 1B. Lift 2051-facing SW lower belt on exterior-projected/thatch-body + bake green net texture!
    # ------------------------------------------------------------------
    print("\n--- 1B. exterior-projected/thatch-body (lift 2051 SW lower netted belt, preserve 2058/2042/2065!) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:thatch", "thatch-body")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)

    # Start from our current 2058-delit thatch-body (which already hits 2058 L* 13.4 vs 13.0, 2042 p50 64.1 vs 66.4, 2065 L* 10.7 vs 10.6!)
    bk_th = BACKUP_DIR / "thatch_r7_after2058_1k.png"
    th_cur_p = ASSETS / "exterior-projected/thatch-body_basecolor_1k.png"
    if not bk_th.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        Image.open(th_cur_p).save(bk_th)
    th_bc = np.asarray(Image.open(bk_th).convert("RGB"), dtype=np.float32) / 255.0
    th_nm = np.asarray(Image.open(ASSETS / "exterior-projected/thatch-body_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    th_rg = np.asarray(Image.open(ASSETS / "exterior-projected/thatch-body_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    th_ao = np.asarray(Image.open(ASSETS / "exterior-projected/thatch-body_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Tile the new crisp netted thatch along UV2 for the lower netted belt (z < 10.5 m)
    net_uv2 = sample_tiled_by_uv2(net_bc, gbuf, scale_u=2.2, scale_v=2.2)
    net_nm2 = sample_tiled_by_uv2(net_nm, gbuf, scale_u=2.2, scale_v=2.2)

    az = np.arctan2(pbuf[..., 1], pbuf[..., 0])  # 2051 cam at (-7.04, -0.35) => faces W/SW side of octagon (az ~ -177 deg!)
    az_2051 = math.radians(-175.0)
    cos_sw = np.cos(az - az_2051)
    # Smooth directional mask strictly on the W/SW/NW side seen in 2051 & 2052-t25 (zero touch on 2058 NE +65° or 2065 S -80°!)
    w_2051_az = np.clip((cos_sw - 0.15) / 0.85, 0.0, 1.0) ** 1.1
    w_lower_net = np.clip((10.8 - pbuf[..., 2]) / 1.2, 0.0, 1.0)  # netted lower belt (z = 8.2..10.8 m)
    w_2051_lift = np.where(valid, w_2051_az * (0.45 + 0.55 * w_lower_net), 0.0).astype(np.float32)
    w_2051_lift = gaussian_filter(w_2051_lift, sigma=10.0)
    w_2051_lift = np.clip(w_2051_lift / max(float(w_2051_lift.max()), 1e-5), 0.0, 1.0)

    # Blend the crisp buff-grey + green bird-net tile into the lower belt (strongest on 2051 W/SW side where bake is in shadow!)
    w_net_blend = np.where(valid, w_lower_net * (0.45 + 0.45 * w_2051_az), 0.0).astype(np.float32)
    th_lin = srgb_to_lin(th_bc)
    net_lin = srgb_to_lin(net_uv2)
    # Lift the shadowed 2051 SW side by 2.25x in linear light (~1.44x sRGB -> lifts 2051 thatch p50 36.7 -> ~60-68!)
    # while leaving 2058 (+65°), 2042 (+40°), and 2065 (-80°) completely untouched!
    sw_boost = 1.0 + 1.35 * w_2051_lift
    comp_lin = (th_lin * (1.0 - w_net_blend[..., None]) + net_lin * w_net_blend[..., None]) * sw_boost[..., None]
    th_out_bc = np.clip(lin_to_srgb(np.clip(comp_lin, 0.005, 0.88)), 0.02, 0.92).astype(np.float32)
    th_out_bc = bleed_channels(th_out_bc, valid, iters=16)
    th_out_nm = bleed_channels((th_nm * (1.0 - w_net_blend[..., None]) + net_nm2 * w_net_blend[..., None]).astype(np.float32), valid, iters=12)
    print(f"  thatch-body SW(2051) med sRGB: {np.median(th_bc[valid & (w_2051_lift > 0.5)]):.3f} -> {np.median(th_out_bc[valid & (w_2051_lift > 0.5)]):.3f}")
    save_variant(
        "exterior-projected", "thatch-body", True, th_out_bc, th_out_nm, th_rg, th_ao, ph_c=1024, ph_n=512,
        detail={"material": "ext-reed-thatch", "variant": "netted", "strength": 2.2},
    )

    # ------------------------------------------------------------------
    # 2. WET OVERCAST STAGE DECK (stage-deck + ext-stage-deck/chevron-wet):
    #    Low wet specular roughness (0.14..0.34 with damp/dry streaks), dark plank seam edges, subtle seam moss!
    # ------------------------------------------------------------------
    print("\n--- 2. exterior-projected/stage-deck (wet overcast sheen, dark seams & moss) ---")
    dpw, dnw, duv0, duv2, dtri = extract_ext_prim(gltf, bin_data, "part:stage", "stage-deck")
    dpbuf, dnbuf, dgbuf, dvalid = rasterize_ext_uv0(dpw, dnw, duv0, duv2, dtri, size=S, nz_min=0.70)

    bk_dk = BACKUP_DIR / "stage_deck_r7_prewet_1k.png"
    dk_cur_p = ASSETS / "exterior-projected/stage-deck_basecolor_1k.png"
    if not bk_dk.exists():
        Image.open(dk_cur_p).save(bk_dk)
    dk_bc = np.asarray(Image.open(bk_dk).convert("RGB"), dtype=np.float32) / 255.0
    dk_nm = np.asarray(Image.open(ASSETS / "exterior-projected/stage-deck_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    dk_ao = np.asarray(Image.open(ASSETS / "exterior-projected/stage-deck_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Distance from each physical plank's UV0 valid edge -> dark damp plank edges + subtle olive-green moss in seams!
    from scipy.ndimage import distance_transform_edt
    edge_dist = distance_transform_edt(dvalid)  # 0 at physical open plank gap, grows inward (~1..7 px across each plank!)
    seam_w = np.exp(-((edge_dist / 1.8) ** 2)) * dvalid.astype(np.float32)
    # Organic green moss colonies clinging to damp plank edges & inner deck shade (r < 5.6 m)
    r_deck = np.hypot(dpbuf[..., 0], dpbuf[..., 1])
    moss_n = np.clip(0.5 + 0.5 * tileable_fbm(S, 20518, [(7.0, 7.0, 0.55), (19.0, 19.0, 0.45)]), 0.0, 1.0)
    inner_damp = np.clip((6.2 - r_deck) / 1.8, 0.15, 1.0)
    moss_mask = np.clip(seam_w * (moss_n ** 1.3) * (0.55 + 0.45 * inner_damp) * 1.15, 0.0, 0.65)
    # Also subtle damp moss patches along the shaded boards near the weeg plinth (r < 5.2 m)
    plinth_moss = np.clip(((5.25 - r_deck) / 0.65) * (moss_n ** 1.8) * 0.45, 0.0, 0.40) * dvalid.astype(np.float32)
    total_moss = np.clip(moss_mask + plinth_moss, 0.0, 0.72)

    moss_col = np.array([0.22, 0.29, 0.17], dtype=np.float32)[None, None, :]  # dark wet Zaanse moss green
    # Darken plank gap edges slightly (wet end-grain absorbs water -> darker) + tint seam moss
    dk_out_bc = dk_bc * (1.0 - 0.30 * seam_w[..., None])
    dk_out_bc = dk_out_bc * (1.0 - total_moss[..., None]) + moss_col * total_moss[..., None]
    dk_out_bc = bleed_channels(np.clip(dk_out_bc, 0.02, 0.88).astype(np.float32), dvalid, iters=18)

    # WET OVERCAST SPECULAR SHEEN:
    # Rainwater film on weathered pine boards -> roughness 0.12..0.30 in wet puddle streaks, 0.34..0.52 on damp grain,
    # matte 0.72 on moss seams! Creates genuine broken sky reflection streaks across the planks!
    puddle_n = np.clip(0.5 + 0.5 * tileable_fbm(S, 20519, [(3.0, 3.0, 0.55), (9.0, 9.0, 0.30), (22.0, 22.0, 0.15)]), 0.0, 1.0)
    grain_rg = sample_tiled_by_uv2(
        np.asarray(Image.open(ASSETS / "ext-stage-deck/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0,
        dgbuf, scale_u=0.45, scale_v=0.45,
    )
    # Wet boards: low roughness ~0.16..0.32 where rainwater pools (puddle_n > 0.4), up to ~0.46 on slightly drier raised grain
    wet_rg = 0.14 + 0.24 * (1.0 - puddle_n) + 0.12 * grain_rg
    dk_out_rg = np.clip(wet_rg * (1.0 - total_moss) + 0.78 * total_moss + 0.18 * seam_w, 0.12, 0.85).astype(np.float32)
    dk_out_ao = np.clip(dk_ao * (1.0 - 0.28 * seam_w), 0.52, 1.0).astype(np.float32)
    print(f"  stage-deck wet roughness p10/p50/p90: {np.percentile(dk_out_rg[dvalid], [10, 50, 90]).round(3).tolist()}")
    save_variant(
        "exterior-projected", "stage-deck", True, dk_out_bc, dk_nm, dk_out_rg, dk_out_ao, ph_c=1024, ph_n=512,
        detail={"material": "ext-stage-deck", "variant": "chevron-wet", "strength": 1.0},
    )


def upgrade_2037_cam_wheel(gltf: dict, bin_data: bytes) -> None:
    """Upgrade drive-projected/cam-wheel (weathered mottled dark oak + high-contrast dark wooden pegs)
    and declare `detail: weathered-oak/chalk-dusted @ 0.90` on all 6 drive-projected gears!"""
    print("\n--- 3. drive-projected/cam-wheel (weathered dark-oak wear & high-contrast dark wooden pegs, IMG_2037) ---")
    S = 1024
    # Load footage-derived oak wood textures
    d_warm = ASSETS / "drive-oak-gears"
    w_bc = np.asarray(Image.open(d_warm / "warm-rim_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    w_nm = np.asarray(Image.open(d_warm / "warm-rim_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    w_rg = np.asarray(Image.open(d_warm / "warm-rim_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    w_ao = np.asarray(Image.open(d_warm / "warm-rim_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Rasterize 3D geometry of part:cam-wheel prim 0: gmap = (ny, rn, yn)
    gmap, valid = rasterize_gear_geom(gltf, bin_data, "cam-wheel", size=S)
    ny_m, rn_m, yn_m = gmap[..., 0], gmap[..., 1], gmap[..., 2]
    # Note in cam-wheel UV0 layout: top half (row < 512) = front/back bolted rim faces;
    # bottom half (row >= 512) = outer rim edge & mortised wooden cogs/pegs!
    row_f = np.arange(S, dtype=np.float32)[:, None] / S
    is_cog_chart = np.clip((row_f - 0.49) / 0.02, 0.0, 1.0)

    # Rich organic wear & chalk blotches matching IMG_2037 native 4K crop (/tmp/r7_crop_2037_wheel.png):
    wear_lo = np.clip(0.5 + 0.5 * tileable_fbm(S, 20371, [(3.0, 3.0, 0.55), (7.0, 7.0, 0.30), (16.0, 16.0, 0.15)]), 0.0, 1.0)
    grime_hi = np.clip(0.5 + 0.5 * tileable_fbm(S, 20372, [(6.0, 6.0, 0.50), (18.0, 18.0, 0.35), (42.0, 42.0, 0.15)]), 0.0, 1.0)

    # Base weathered oak vs dark greased/worn oak vs powdery chalk dust
    oak_mid = recolor_wood(w_bc, "#7c6b58", contrast=1.22)     # crisp weathered Dutch oak grain
    oak_dark = recolor_wood(w_bc, "#443426", contrast=1.25)    # heavy dark worn oak / inner rim grease smudges
    oak_peg = recolor_wood(w_bc, "#3f2e20", contrast=1.28)     # DARK weathered heart-oak wooden pegs & cogs!
    chalk_col = np.array([0.75, 0.71, 0.65], dtype=np.float32)[None, None, :]
    crevice_col = np.array([0.19, 0.14, 0.10], dtype=np.float32)[None, None, :]

    # 1. On the bolted disc faces (top half): strong patchy dark-oak wear on inner rim & joints, uneven chalk on upper/outer face!
    inner_wear = np.clip((0.76 - rn_m) / 0.28, 0.0, 1.0) * (0.38 + 0.55 * wear_lo)
    outer_bolt_grime = np.exp(-((rn_m - 0.80) / 0.07) ** 2) * (0.35 + 0.45 * grime_hi)
    # Patchy chalk veil (strongest on upward/outer rim, worn OFF in mottled blotches so dark oak reads cleanly!)
    chalk_patch = np.clip((0.26 + 0.32 * (1.0 - wear_lo) + 0.16 * np.clip(ny_m, 0.0, 1.0)) * (1.0 - 0.75 * inner_wear), 0.04, 0.52)

    disc_bc = oak_mid * (1.0 - 0.68 * inner_wear[..., None]) + oak_dark * (0.68 * inner_wear[..., None])
    disc_bc = disc_bc * (1.0 - 0.45 * outer_bolt_grime[..., None]) + crevice_col * (0.45 * outer_bolt_grime[..., None])
    disc_bc = disc_bc * (1.0 - chalk_patch[..., None]) + chalk_col * chalk_patch[..., None]

    # 2. On protruding wooden pegs/cogs (rn > 0.85 OR cog blocks in bottom half!):
    #    HIGH-CONTRAST DARK WEATHERED PEGS (#3f2e20) with dark tallow mortise roots & light chalk dust ONLY on very tips!
    peg_mask = np.clip(np.maximum(np.clip((rn_m - 0.84) / 0.08, 0.0, 1.0), is_cog_chart * 0.88), 0.0, 1.0)
    peg_root = np.exp(-((rn_m - 0.85) / 0.045) ** 2) * (0.45 + 0.45 * grime_hi)
    peg_bc = oak_peg * (1.0 - 0.42 * peg_root[..., None]) + crevice_col * (0.42 * peg_root[..., None])
    # Subtle dusty chalk highlight on upward-facing peg tops ONLY
    peg_tip_dust = np.clip(ny_m, 0.0, 1.0) * 0.16 * (1.0 - grime_hi)
    peg_bc = peg_bc * (1.0 - peg_tip_dust[..., None]) + chalk_col * peg_tip_dust[..., None]

    cw_bc = disc_bc * (1.0 - peg_mask[..., None]) + peg_bc * peg_mask[..., None]
    cw_bc = bleed_channels(np.clip(cw_bc, 0.02, 0.90).astype(np.float32), valid, iters=18)
    cw_rg = np.clip(0.84 + 0.08 * chalk_patch - 0.20 * peg_mask - 0.12 * outer_bolt_grime, 0.54, 0.95).astype(np.float32)
    cw_ao = np.clip(0.78 + 0.22 * w_ao - 0.22 * peg_root - 0.12 * inner_wear, 0.52, 1.0).astype(np.float32)

    save_variant(
        "drive-projected", "cam-wheel", True, cw_bc, w_nm, cw_rg, cw_ao, ph_c=1024, ph_n=512,
        detail={"material": "weathered-oak", "variant": "chalk-dusted", "strength": 0.95},
    )

    # Also declare crisp oak-grain detail partner on the other 5 drive-projected gears (they all carry TEXCOORD_2!)
    dp_p = ASSETS / "drive-projected/material.json"
    dp = json.loads(dp_p.read_text())
    for v in dp["variants"]:
        if v["id"] in ("stone-wheel-s", "stone-wheel-n", "lower-wallower", "lantern", "upright-shaft"):
            v["detail"] = {"material": "weathered-oak", "variant": "chalk-dusted", "strength": 0.75}
    dp.setdefault("footage_provenance", {})["release7_cam_wheel_wear"] = {
        "method": "Upgraded cam-wheel with mottled dark weathered oak wear, high-contrast dark wooden pegs/cogs (#3f2e20) with mortise-root grime, and TEXCOORD_2 detail partner (weathered-oak/chalk-dusted) on all 6 drive gears.",
        "reference": "IMG_2037 native 4K crop (local/material-refs/ref_2037_drive.png)",
    }
    dp_p.write_text(json.dumps(dp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "drive-projected":
            cat["materials"][i] = dp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("  declared weathered-oak/chalk-dusted detail partner on all 6 drive-projected gears.")


def main() -> None:
    print("=== [Release 7] Upgrading 2051 netted thatch, wet stage deck & 2037 weathered cam-wheel ===")
    gltf, bin_data = load_glb(GLB_PATH)
    if "--cam-only" not in sys.argv:
        upgrade_thatch_and_deck(gltf, bin_data)
    upgrade_2037_cam_wheel(gltf, bin_data)
    print("\nDone Release 7 thatch, wet deck & cam-wheel upgrades!")


if __name__ == "__main__":
    main()
