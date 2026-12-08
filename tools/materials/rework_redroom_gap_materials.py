#!/usr/bin/env python3
"""Hero-shot material upgrade for the Red Room look-in stance (`06-red-room.png` vs `f000598.jpg` & `f001554.jpg`):

  1. chalk-bed-curb/curb (`mat_chalk_curb`, `part:bed-s` wooden lip/curb, `uv_scale_m = [1.5, 1.5]`):
     Replaces the flat untextured cream blob + flat normal map with worn, heavily chalk-dusted Dutch oak timber
     calibrated directly to `f000598.jpg` & `f001554.jpg`: visible longitudinal wood grain, stave/plank joinery lines,
     dark worn brown chamfered edges/scuffs (`~#3c3026`), and mottled powdery cool grey-white chalk dust (`~#8d8a83`),
     with carved wood-grain + bevel normal relief, seam AO, and high matte chalk roughness (`0.84..0.96`).

  2. chalk-bed-curb/bed (`mat_chalk_bed`, `part:bed-s` crushed chalk grinding bed, `uv_scale_m = [1.5, 1.5]`):
     Upgrades flat blurry cream to granular cool-neutral crushed chalk powder with micro-lump normal relief & subtle
     abrasive runner-stone tracks.

  3. runner-floor-boards/default (`mat_runner_floor_boards`, `part:floor-0` ground floor, `uv_scale_m = [2.0, 2.0]`):
     Replaces the blown-out warm cream (`#cbc3b4`, rendering at `0.93` sRGB in `06-red-room.png`) and blurry puff
     with the real gap floor (`f000598.jpg` & `f001554.jpg`): dark aged weathered pine floorboards (`~#413932`)
     with crisp dark recessed board seams (`~#1c1815`, strong normal crease + deep AO) and uneven granular cool
     grey-white chalk dust (`~#868580`..`#a4a29b`) tracked across the planks (`median sRGB ~#625e58`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"

sys.path.insert(0, str(ROOT / "tools/materials"))
from rework_release6_drive_gears import lin_to_srgb, srgb_to_lin, tileable_fbm, to_hex
from rework_release6_redroom import save_variant


def fbm01(size: int, seed: int, bands: list[tuple[float, float, float]]) -> np.ndarray:
    f = tileable_fbm(size, seed, bands)
    return np.clip(0.5 + 0.22 * f, 0.0, 1.0).astype(np.float32)


def load_tex(path: Path, size: int, mode: str = "RGB") -> np.ndarray:
    im = Image.open(path).convert(mode).resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def height_to_normal(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Periodic Sobel height-to-tangent-space-normal (100% tileable!)."""
    hp = np.pad(h.astype(np.float32), 1, mode="wrap")
    gx = (
        (hp[0:-2, 2:] + 2.0 * hp[1:-1, 2:] + hp[2:, 2:])
        - (hp[0:-2, 0:-2] + 2.0 * hp[1:-1, 0:-2] + hp[2:, 0:-2])
    ) * (0.25 * strength)
    gy = (
        (hp[2:, 0:-2] + 2.0 * hp[2:, 1:-1] + hp[2:, 2:])
        - (hp[0:-2, 0:-2] + 2.0 * hp[0:-2, 1:-1] + hp[0:-2, 2:])
    ) * (0.25 * strength)
    nx = -gx
    ny = gy
    nz = np.ones_like(nx)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
    return np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def blend_normals(n1: np.ndarray, n2: np.ndarray, w2: float = 0.5) -> np.ndarray:
    a = n1 * 2.0 - 1.0
    b = n2 * 2.0 - 1.0
    nx = a[..., 0] * (1.0 - w2) + b[..., 0] * w2
    ny = a[..., 1] * (1.0 - w2) + b[..., 1] * w2
    nz = np.maximum(a[..., 2] * (1.0 - w2) + b[..., 2] * w2, 0.25)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
    return np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def build_chalk_curb(S: int = 1024) -> None:
    """Build footage-calibrated worn chalk-dusted wooden bed curb (`chalk-bed-curb/curb`)."""
    print("\n--- 1. chalk-bed-curb/curb (worn chalk-dusted oak lip vs f000598 & f001554) ---")
    # Base oak wood grain from kapperij-timber/wall-boards (rich weathered Dutch mill wood with plank seams!)
    oak_bc = load_tex(ASSETS / "kapperij-timber/wall-boards_basecolor_1k.png", S, "RGB")
    oak_nm = load_tex(ASSETS / "kapperij-timber/wall-boards_normal_1k.png", S, "RGB")
    oak_rg = load_tex(ASSETS / "kapperij-timber/wall-boards_roughness_1k.png", S, "L")
    oak_ao = load_tex(ASSETS / "kapperij-timber/wall-boards_ao_1k.png", S, "L")

    # Recolor oak base to chalk-rubbed pale weathered oak (with "dust": "in-texture", calibrated under final neutral
    # c923745 ground-floor bake via surface-pair.py at gf-2053-rr-corridor: target sRGB (87,83,83), Y=0.1183, R/B=1.046!)
    oak_lin = srgb_to_lin(oak_bc)
    oak_med = np.maximum(np.median(oak_lin.reshape(-1, 3), axis=0), 1e-4)
    wood_tgt = srgb_to_lin(np.array([0.61, 0.54, 0.52], dtype=np.float32))
    wood_lin = np.clip(oak_lin * (wood_tgt / oak_med)[None, None, :], 0.04, 0.74)

    # Add plank/stave edge grooves (6 broad rim timbers across 1.5 m -> 25 cm wide segments + subtle staggered cross-joints)
    ys, xs = np.mgrid[0:S, 0:S]
    u = xs / float(S)
    v = ys / float(S)
    n_planks = 6
    v_p = (v * n_planks) % 1.0
    plank_id = np.floor(v * n_planks).astype(np.int32)
    # Dark worn chamfered bevels along each plank edge!
    edge_dist = np.minimum(v_p, 1.0 - v_p)
    seam_groove = np.exp(-((edge_dist / 0.024) ** 2))
    edge_wear = np.exp(-((edge_dist / 0.110) ** 2))  # darker worn oak along raised chamfered lip edges!

    # Subtle per-plank tone variation + cross-butt stave joints
    plank_gain = 1.0 + 0.16 * np.sin(plank_id * 2.3 + 0.7)
    cross_joint = np.zeros((S, S), dtype=np.float32)
    for pid in range(n_planks):
        u_j = (0.17 + pid * 0.37) % 1.0
        du = np.minimum(np.abs(u - u_j), 1.0 - np.abs(u - u_j))
        cross_joint = np.maximum(cross_joint, np.where(plank_id == pid, np.exp(-((du / 0.0050) ** 2)), 0.0))
    all_seams = np.clip(seam_groove + 0.85 * cross_joint, 0.0, 1.0)

    # Multi-scale anisotropic wood-grain chalk dust deposition (chalk packs into grain grooves & flats, rubs off raised dark edges!)
    fbm_broad = fbm01(S, 598, [(3.0, 3.0, 1.0), (6.0, 6.0, 0.5)])
    fbm_streak = fbm01(S, 1554, [(4.0, 16.0, 1.0), (10.0, 36.0, 0.6)])
    fbm_fine = fbm01(S, 2053, [(24.0, 24.0, 1.0), (56.0, 56.0, 0.55)])

    oak_lum = 0.2126 * oak_bc[..., 0] + 0.7152 * oak_bc[..., 1] + 0.0722 * oak_bc[..., 2]
    grain_recess = np.clip((0.55 - oak_lum) * 1.4, 0.0, 1.0)

    # Dust coverage mask: chalk dust rubbed into grain & flats (0.12..0.72) while dark worn grain/edges stay legible!
    dust_w = np.clip(
        0.42 + 0.24 * (fbm_broad - 0.5) + 0.20 * (fbm_streak - 0.5) + 0.14 * (fbm_fine - 0.5) + 0.20 * grain_recess
        - 0.22 * edge_wear - 0.32 * all_seams,
        0.08, 0.74,
    )

    # Powdery warm-neutral chalk dust rubbed across the weathered oak rim (calibrated to c923745 neutral bake!)
    chalk_base = srgb_to_lin(np.array([0.81, 0.74, 0.71], dtype=np.float32))
    chalk_var = 0.90 + 0.20 * fbm_fine
    chalk_lin = chalk_base[None, None, :] * chalk_var[..., None]

    # Combine chalk-rubbed weathered oak + soft plank joinery + powdery chalk dust
    wood_shaded = wood_lin * plank_gain[..., None] * (1.0 - 0.14 * edge_wear[..., None]) * (1.0 - 0.30 * all_seams[..., None])
    bc_lin = wood_shaded * (1.0 - dust_w[..., None]) + chalk_lin * dust_w[..., None]
    bc = np.clip(lin_to_srgb(bc_lin), 0.14, 0.96).astype(np.float32)

    # Subtle wood-grain + joinery normal map (soft worn rim, not blocky bricks!)
    h_curb = -0.34 * all_seams - 0.08 * edge_wear + 0.12 * fbm_fine * dust_w + 0.22 * oak_lum
    nm_curb = blend_normals(oak_nm, height_to_normal(h_curb, strength=2.4), w2=0.48)
    # Rubbed worn wooden rim catches authentic grazing window sheen (roughness ~0.34..0.52 matching f000598!),
    # while chalk-filled grain hollows stay matte (0.86..0.95)!
    rg_curb = np.clip(0.35 + 0.15 * oak_rg + 0.50 * dust_w + 0.08 * all_seams - 0.06 * edge_wear, 0.32, 0.96).astype(np.float32)
    ao_curb = np.clip(0.84 + 0.16 * oak_ao * (1.0 - 0.22 * all_seams) * (1.0 - 0.06 * edge_wear), 0.80, 1.0).astype(np.float32)

    save_variant("chalk-bed-curb", "curb", True, bc, nm_curb, rg_curb, ao_curb, ph_c=1024, ph_n=512, detail=None)


def build_chalk_bed(S: int = 1024) -> None:
    """Build granular crushed chalk powder bed (`chalk-bed-curb/bed`) calibrated to ground-floor bounce."""
    print("\n--- 2. chalk-bed-curb/bed (granular crushed chalk powder + stone tracks) ---")
    fbm_broad = fbm01(S, 101, [(4.0, 4.0, 1.0), (8.0, 8.0, 0.5)])
    fbm_mid = fbm01(S, 202, [(14.0, 14.0, 1.0), (28.0, 28.0, 0.6)])
    fbm_grit = fbm01(S, 303, [(42.0, 42.0, 1.0), (96.0, 96.0, 0.5)])
    # Swept scraper tracks + abrasive dust ridges along U
    tracks = fbm01(S, 404, [(4.0, 24.0, 1.0), (10.0, 56.0, 0.6)])

    # Bright fine powdery warm-white Champagne chalk bed (with "dust": "in-texture", soft powder not dark mottled stone!)
    base_rgb = np.array([0.87, 0.85, 0.81], dtype=np.float32)
    mod = 0.94 + 0.08 * (fbm_broad - 0.5) + 0.08 * (fbm_mid - 0.5) + 0.08 * (fbm_grit - 0.5) + 0.10 * (tracks - 0.5)
    bc = np.clip(base_rgb[None, None, :] * mod[..., None], 0.70, 0.96).astype(np.float32)

    h_bed = 0.35 * fbm_mid + 0.32 * fbm_grit + 0.42 * tracks
    nm_bed = height_to_normal(h_bed, strength=2.6)
    rg_bed = np.clip(0.90 + 0.08 * (fbm_grit - 0.5), 0.84, 0.98).astype(np.float32)
    ao_bed = np.clip(0.90 + 0.12 * (tracks - 0.5) + 0.08 * (fbm_mid - 0.5), 0.78, 1.0).astype(np.float32)

    save_variant("chalk-bed-curb", "bed", True, bc, nm_bed, rg_bed, ao_bed, ph_c=512, ph_n=256, detail=None)


def build_runner_floor_boards(S: int = 1024) -> None:
    """Build footage-calibrated chalk-dusted dark pine ground-floor planks (`runner-floor-boards/default`)
    matching `f000598.jpg` & `f001554.jpg` gap floor (cool grey-white chalk dust over dark boards with crisp board lines!).
    """
    print("\n--- 3. runner-floor-boards/default (gap floor vs f000598 & f001554) ---")
    # Start from worn-pine-floor's authentic wood grain + plank structure (NOT the washed-out cream puff!)
    pine_bc = load_tex(ASSETS / "worn-pine-floor/basecolor_1k.png", S, "RGB")
    pine_nm = load_tex(ASSETS / "worn-pine-floor/normal_1k.png", S, "RGB")
    pine_rg = load_tex(ASSETS / "worn-pine-floor/roughness_1k.png", S, "L")
    pine_ao = load_tex(ASSETS / "worn-pine-floor/ao_1k.png", S, "L")

    # Recolor bare pine planks to neutral weathered Dutch mill floorboards (with "dust": "in-texture",
    # calibrated under final neutral c923745 bake via surface-pair.py: target sRGB (90,92,94), Y=0.1207, R/B=0.962!)
    pine_lin = srgb_to_lin(pine_bc)
    pine_med = np.maximum(np.median(pine_lin.reshape(-1, 3), axis=0), 1e-4)
    board_tgt = srgb_to_lin(np.array([0.55, 0.50, 0.48], dtype=np.float32))
    board_lin = np.clip(pine_lin * (board_tgt / pine_med)[None, None, :], 0.04, 0.60)

    # Crisp dark recessed horizontal plank seams (10 wide boards across 2.0 m = 20 cm Dutch floorboards!)
    ys, xs = np.mgrid[0:S, 0:S]
    u = xs / float(S)
    v = ys / float(S)
    n_boards = 10
    v_b = (v * n_boards) % 1.0
    board_id = np.floor(v * n_boards).astype(np.int32)
    edge_d = np.minimum(v_b, 1.0 - v_b)
    seam_long = np.exp(-((edge_d / 0.028) ** 2))
    bevel_d = np.exp(-((edge_d / 0.080) ** 2))

    # Staggered butt-end cross-joints between floorboards + subtle per-board tonal variation
    cross_j = np.zeros((S, S), dtype=np.float32)
    for bid in range(n_boards):
        u_j = (0.11 + bid * 0.43) % 1.0
        du = np.minimum(np.abs(u - u_j), 1.0 - np.abs(u - u_j))
        cross_j = np.maximum(cross_j, np.where(board_id == bid, np.exp(-((du / 0.0040) ** 2)), 0.0))
    seams = np.clip(seam_long + 0.85 * cross_j, 0.0, 1.0)
    board_var = 0.82 + 0.34 * ((np.sin(board_id * 3.1 + 0.4) * 0.5 + 0.5))

    # Granular uneven grey-white chalk dust tracked across the boards (cool-tinted to counter warm bake bounce!)
    fbm_broad = fbm01(S, 701, [(3.0, 3.0, 1.0), (6.0, 6.0, 0.5)])
    scuff = fbm01(S, 702, [(5.0, 18.0, 1.0), (14.0, 40.0, 0.55)])
    fbm_grit = fbm01(S, 703, [(34.0, 34.0, 1.0), (84.0, 84.0, 0.5)])

    # Heavy powdery light chalk-grey dust tracked across the corridor boards (0.58..0.92), softening board seams like f000598!
    pine_lum = 0.2126 * pine_bc[..., 0] + 0.7152 * pine_bc[..., 1] + 0.0722 * pine_bc[..., 2]
    dust_cov = np.clip(
        0.74 + 0.22 * (fbm_broad - 0.5) + 0.20 * (scuff - 0.5) + 0.18 * (fbm_grit - 0.5)
        - 0.10 * bevel_d - 0.36 * seams,
        0.24, 0.94,
    )

    # Neutral powdery chalk-grey dust trimmed -13% linear Y and -5% R/B to land dead-center on (90,92,94) Y=0.1207 R/B=0.962!
    chalk_tgt = srgb_to_lin(np.array([0.87, 0.83, 0.84], dtype=np.float32))
    chalk_lin = chalk_tgt[None, None, :] * (0.90 + 0.20 * fbm_grit)[..., None]

    # Soft chalk-filled plank seams (no stark cartoon black outlines!)
    wood_final = board_lin * board_var[..., None] * (1.0 - 0.12 * bevel_d[..., None]) * (1.0 - 0.30 * seams[..., None])
    bc_lin = wood_final * (1.0 - dust_cov[..., None]) + chalk_lin * dust_cov[..., None]
    bc_lin *= (1.0 - 0.16 * (seam_long ** 2))[..., None]
    bc = np.clip(lin_to_srgb(bc_lin), 0.22, 0.96).astype(np.float32)

    # Subtle chalk-filled plank-seam + fine dusty wood-grain normal map & soft AO
    h_floor = -0.45 * seams - 0.08 * bevel_d + 0.14 * pine_lum + 0.14 * fbm_grit * dust_cov
    nm_floor = blend_normals(pine_nm, height_to_normal(h_floor, strength=2.4), w2=0.52)
    rg_floor = np.clip(0.82 + 0.08 * pine_rg + 0.10 * dust_cov + 0.04 * seams, 0.78, 0.97).astype(np.float32)
    ao_floor = np.clip(pine_ao * (1.0 - 0.25 * seams) * (1.0 - 0.06 * bevel_d), 0.62, 1.0).astype(np.float32)

    save_variant("runner-floor-boards", "default", False, bc, nm_floor, rg_floor, ao_floor, ph_c=1024, ph_n=512, detail=None)


def build_redroom_pale_wall_planks(S: int = 1024) -> None:
    """Build the pale weathered grey horizontal Red Room exterior planks (`kapperij-timber/floor-stained` ->
    `mat_kapperij_floor`, `scale_m = [1.2, 1.2]`) calibrated directly to `f000598.jpg` (#7d848a/#606062) & `f001551.jpg` (#74706b):
    6 wide horizontal silvery-grey weathered mill boards (20 cm each) with crisp horizontal board seams, subtle smooth
    dusty pine grain (NO dark brown zebra streaks!), faint nail marks, and matte dusty timber roughness.
    """
    print("\n--- 4. kapperij-timber/floor-stained (Red Room pale weathered horizontal planks vs f000598 & f001551) ---")
    pine_bc = load_tex(ASSETS / "worn-pine-floor/basecolor_1k.png", S, "RGB")
    pine_nm = load_tex(ASSETS / "worn-pine-floor/normal_1k.png", S, "RGB")
    pine_rg = load_tex(ASSETS / "worn-pine-floor/roughness_1k.png", S, "L")
    pine_ao = load_tex(ASSETS / "worn-pine-floor/ao_1k.png", S, "L")

    # Gentle high-pass attenuation of wood grain so planks read as smooth dusty weathered grey mill boarding, never streaky brown!
    pine_lum = 0.2126 * pine_bc[..., 0] + 0.7152 * pine_bc[..., 1] + 0.0722 * pine_bc[..., 2]
    pine_med_l = float(np.median(pine_lum))
    grain_mod = np.clip(1.0 + 0.32 * (pine_lum - pine_med_l) / max(pine_med_l, 0.1), 0.80, 1.18)

    # 6 wide horizontal planks across 1.2 m (20 cm Dutch planks matching f000598 & f001551!)
    ys, xs = np.mgrid[0:S, 0:S]
    u = xs / float(S)
    v = ys / float(S)
    n_planks = 6
    v_p = (v * n_planks) % 1.0
    pid = np.floor(v * n_planks).astype(np.int32)
    edge_d = np.minimum(v_p, 1.0 - v_p)
    seam_h = np.exp(-((edge_d / 0.022) ** 2))
    bevel_h = np.exp(-((edge_d / 0.068) ** 2))

    # Staggered vertical butt-end joints + subtle per-plank pale grey-taupe tone variation
    cross_v = np.zeros((S, S), dtype=np.float32)
    for k in range(n_planks):
        u_j = (0.14 + k * 0.41) % 1.0
        du = np.minimum(np.abs(u - u_j), 1.0 - np.abs(u - u_j))
        cross_v = np.maximum(cross_v, np.where(pid == k, np.exp(-((du / 0.0038) ** 2)), 0.0))
    seams = np.clip(seam_h + 0.80 * cross_v, 0.0, 1.0)
    plank_tone = 0.90 + 0.20 * (np.sin(pid * 2.7 + 0.5) * 0.5 + 0.5)

    # Multi-scale horizontal fibrous weathering & powdery chalk-grey dust film
    fbm_broad = fbm01(S, 596, [(3.0, 3.0, 1.0), (6.0, 6.0, 0.5)])
    fbm_fiber = fbm01(S, 1551, [(4.0, 26.0, 1.0), (10.0, 64.0, 0.55)])
    fbm_fine = fbm01(S, 5980, [(32.0, 32.0, 1.0), (72.0, 72.0, 0.5)])

    # Cool pale silvery-grey target albedo calibrated to f000598 (#858f94, Y=0.554, R/B=0.90)
    base_rgb = srgb_to_lin(np.array([0.565, 0.600, 0.640], dtype=np.float32))
    patina = (
        plank_tone
        * grain_mod
        * (0.88 + 0.24 * fbm_broad)
        * (0.91 + 0.18 * fbm_fiber)
        * (0.95 + 0.10 * fbm_fine)
    )
    bc_lin = base_rgb[None, None, :] * (patina ** 1.35)[..., None]
    # Clear weathered horizontal board seams matching f000598 without stark black lines
    bc_lin *= (1.0 - 0.12 * bevel_h[..., None]) * (1.0 - 0.62 * seams[..., None])
    bc_lin *= (1.0 - 0.30 * (seam_h ** 2))[..., None]
    bc = np.clip(lin_to_srgb(bc_lin), 0.08, 0.88).astype(np.float32)

    h_wall = -0.95 * seams - 0.14 * bevel_h + 0.12 * grain_mod + 0.08 * fbm_fiber
    nm_wall = blend_normals(pine_nm, height_to_normal(h_wall, strength=3.4), w2=0.68)
    rg_wall = np.clip(0.84 + 0.08 * pine_rg + 0.06 * (fbm_fine - 0.5) + 0.06 * seams, 0.78, 0.97).astype(np.float32)
    ao_wall = np.clip(pine_ao * (1.0 - 0.62 * seams) * (1.0 - 0.10 * bevel_h), 0.30, 1.0).astype(np.float32)

    save_variant("red-room-pigment", "stain-overlay", True, bc, nm_wall, rg_wall, ao_wall, ph_c=1024, ph_n=512, detail=None)
    # Flip red-room-pigment/stain-overlay from BLEND to OPAQUE so part:red-room walls render solid opaque planks!
    rr_mp = ASSETS / "red-room-pigment/material.json"
    rr_m = json.loads(rr_mp.read_text())
    for v_ent in rr_m.get("variants", []):
        if v_ent.get("id") == "stain-overlay":
            v_ent["alpha_mode"] = "OPAQUE"
    rr_mp.write_text(json.dumps(rr_m, indent=2) + "\n")


def build_redroom_dark_green_frame(S: int = 1024) -> None:
    """Build the near-black heritage dark green Red Room viewing window frame (`mill-paint-greens/dark-green` ->
    `mat_mill_green_dark`, `scale_m = [1.0, 1.0]`) calibrated to `f000598.jpg` (replacing bright saturated teal!).
    """
    print("\n--- 5. mill-paint-greens/dark-green (Red Room near-black dark green window frame vs f000598) ---")
    oak_nm = load_tex(ASSETS / "worn-pine-floor/normal_1k.png", S, "RGB")
    fbm_broad = fbm01(S, 801, [(4.0, 4.0, 1.0), (10.0, 10.0, 0.5)])
    fbm_brush = fbm01(S, 802, [(6.0, 32.0, 1.0), (16.0, 72.0, 0.55)])
    fbm_fine = fbm01(S, 803, [(36.0, 36.0, 1.0), (80.0, 80.0, 0.5)])

    # Near-black heritage dark forest green (#1c231e median — subtle low-saturation bottle green matching f000598 #22201d, zero cyan/teal pop!)
    base_rgb = np.array([0.115, 0.142, 0.118], dtype=np.float32)
    mod = 0.82 + 0.22 * (fbm_broad - 0.5) + 0.16 * (fbm_brush - 0.5) + 0.12 * (fbm_fine - 0.5)
    bc = np.clip(base_rgb[None, None, :] * mod[..., None], 0.035, 0.24).astype(np.float32)

    h_paint = 0.35 * fbm_brush + 0.25 * fbm_fine
    nm_paint = blend_normals(oak_nm, height_to_normal(h_paint, strength=1.4), w2=0.55)
    # Satin-matte heritage oil paint (0.58..0.74 so window muntins catch subtle dark sheen like f000598!)
    rg_paint = np.clip(0.64 + 0.12 * (fbm_broad - 0.5) + 0.08 * (fbm_fine - 0.5), 0.52, 0.78).astype(np.float32)
    ao_paint = np.clip(0.92 + 0.08 * (fbm_brush - 0.5), 0.78, 1.0).astype(np.float32)

    save_variant("mill-paint-greens", "dark-green", True, bc, nm_paint, rg_paint, ao_paint, ph_c=512, ph_n=256, detail=None)


def main() -> None:
    only = set()
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        only = set(sys.argv[2].split(","))
    if not only or "curb" in only:
        build_chalk_curb(S=1024)
    if not only or "bed" in only:
        build_chalk_bed(S=1024)
    if not only or "floor" in only:
        build_runner_floor_boards(S=1024)
    if not only or "wall" in only:
        build_redroom_pale_wall_planks(S=1024)
    if not only or "frame" in only:
        build_redroom_dark_green_frame(S=1024)

    # Update provenance notes + "dust": "in-texture" in manifests & sync catalog.json
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    by_id = {m["id"]: i for i, m in enumerate(cat["materials"])}
    for mid, note in (
        ("chalk-bed-curb", "Hero-shot rework vs IMG_2053 f000598 & f001554 (dust: in-texture): dark worn Dutch oak bed lip with rubbed grazing sheen (roughness 0.32-0.54 on bare wood) + chalk-filled grain recesses, and powdery neutral crushed chalk bed."),
        ("runner-floor-boards", "Hero-shot rework vs IMG_2053 f000598 & f001554 (dust: in-texture): light powdery chalk-grey dust over weathered pine floorboards with crisp recessed board seams calibrated to shaded corridor light."),
        ("red-room-pigment", "Hero-shot rework vs IMG_2053 f000598 & f001551: OPAQUE pale weathered grey horizontal Red Room exterior planks (stain-overlay / mat_red_room_stain_overlay) with crisp horizontal board seams."),
        ("mill-paint-greens", "Hero-shot rework vs IMG_2053 f000598: near-black dark heritage green Red Room viewing window frame (dark-green / mat_mill_green_dark) replacing bright saturated teal."),
    ):
        mp = ASSETS / mid / "material.json"
        m = json.loads(mp.read_text())
        if mid in ("chalk-bed-curb", "runner-floor-boards"):
            m["dust"] = "in-texture"
        if mid == "chalk-bed-curb":
            # Allow rubbed wooden rim sheen down to 0.32 while chalk pockets stay matte 0.96!
            m.pop("roughness_range", None)
            m.setdefault("pbr", {})["roughness_range"] = [0.32, 0.96]
        fp = m.get("footage_provenance")
        if isinstance(fp, dict):
            fp["red_room_gap_hero_rework"] = note
        else:
            m["footage_provenance"] = {"previous": fp, "red_room_gap_hero_rework": note}
        mp.write_text(json.dumps(m, indent=2) + "\n")
        if mid in by_id:
            cat["materials"][by_id[mid]] = m
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("\nDone Red Room look-in hero-shot material rework!")


if __name__ == "__main__":
    main()
