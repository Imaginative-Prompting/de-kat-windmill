#!/usr/bin/env python3
"""Principled UV0-to-UV1 lightmap de-lighting for all 6 `exterior-projected` variants against
`app/public/bake/stage-exterior`'s final lightmap (`lightmap_2k.ktx2`), `mill-stage-exterior.glb`,
and `manifest.json` (`threejs_lightMapIntensity`, `calibration_rgb`, `exposure=0.92`, `NeutralToneMapping`).

Eliminates the lit-twice exterior projection mismatch (2058 building p50 45.6 vs the footage's 30.1 on sky-lit
roof/thatch; 2065 building p50 20.4 vs the footage's 26.1 on vertical shed walls; -5 Lab b* overcast blue cast
on both) so app ≈ the frame by construction at both 2058 and 2065.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
import register_exterior_projected as reg_ext  # noqa: E402

BAKE_DIR = ROOT / "app" / "public" / "bake" / "stage-exterior"
LIGHTING_JSON = ROOT / "app" / "public" / "env" / "lighting.json"
BAKED_PROJ = ROOT / "local" / "projection" / "exterior" / "baked"
ASSETS = ROOT / "assets" / "materials"
OUT_MAT = ASSETS / "exterior-projected"
OUT_DESK = ROOT / "app" / "public" / "textures" / "exterior-projected"
OUT_PHONE = ROOT / "app" / "public" / "textures-phone" / "exterior-projected"
OUT_PREV = ROOT / "app" / "public" / "textures-preview" / "exterior-projected"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def neutral_tonemap(color_lin: np.ndarray) -> np.ndarray:
    """Exact Khronos PBR Neutral tone mapping matching Three.js NeutralToneMapping."""
    start_comp = 0.8 - 0.04
    desat = 0.15
    x = np.minimum(color_lin[..., 0], np.minimum(color_lin[..., 1], color_lin[..., 2]))
    offset = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = color_lin - offset[..., None]
    peak = np.maximum(c[..., 0], np.maximum(c[..., 1], c[..., 2]))
    out = c.copy()
    hi = peak >= start_comp
    if np.any(hi):
        p = peak[hi]
        d = 1.0 - start_comp
        new_p = 1.0 - d * d / (p + d - start_comp)
        ch = c[hi] * (new_p / np.maximum(p, 1e-6))[:, None]
        g = 1.0 - 1.0 / (desat * (p - new_p) + 1.0)
        out[hi] = ch * (1.0 - g[:, None]) + new_p[:, None] * g[:, None]
    return np.clip(out, 0.0, 1.0)


def inv_neutral_tonemap(display_lin: np.ndarray) -> np.ndarray:
    """Invert Khronos PBR Neutral tone mapping monotonically per channel."""
    target = np.clip(display_lin, 0.0, 0.985)
    c_lo = np.zeros_like(target)
    c_hi = np.full_like(target, 6.0)
    for _ in range(16):
        mid = 0.5 * (c_lo + c_hi)
        tm = neutral_tonemap(mid)
        less = tm < target
        c_lo = np.where(less, mid, c_lo)
        c_hi = np.where(less, c_hi, mid)
    return 0.5 * (c_lo + c_hi)


def load_stage_exterior_lightmap() -> tuple[np.ndarray, dict[str, Any], float]:
    """Unpack stage-exterior/lightmap_2k.ktx2 and return linear irradiance LM_lin * (I_lm / pi) * cal_rgb."""
    man = json.loads((BAKE_DIR / "manifest.json").read_text())
    lighting = json.loads(LIGHTING_JSON.read_text()) if LIGHTING_JSON.exists() else {}
    presets = lighting.get("presets", [])
    exposure = float(presets[0].get("threejs", {}).get("toneMappingExposure", 0.92)) if presets else 0.92

    tmp = Path(tempfile.mkdtemp(prefix="r5_ext_lm_"))
    try:
        subprocess.run(
            ["basisu", "-unpack", "-output_path", str(tmp), str(BAKE_DIR / "lightmap_2k.ktx2")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cands = sorted(tmp.glob("lightmap_2k*rgb*level_0*.png"))
        if not cands:
            raise RuntimeError(f"Failed to unpack stage-exterior lightmap_2k.ktx2 in {tmp}")
        lm_srgb = cv2.imread(str(cands[0]))[:, :, ::-1].astype(np.float32) / 255.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    lm_lin = srgb_to_lin(lm_srgb)
    i_pi = float(man["lightmap"]["threejs_lightMapIntensity"]) / math.pi
    cal = np.array(man["exposure"]["calibration_rgb"], dtype=np.float32)
    lm_irr = (lm_lin * i_pi * cal[None, None, :]).astype(np.float32)
    return lm_irr, man, exposure


def load_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    with open(path, "rb") as f:
        f.read(12)
        clen, _ = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(clen))
        blen, _ = struct.unpack("<II", f.read(8))
        bin_data = f.read(blen)
    return gltf, bin_data


def get_acc(gltf: dict[str, Any], bin_data: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=dt, count=acc["count"] * cnt, offset=off).astype(np.float32)
    return arr.reshape(acc["count"], cnt) if cnt > 1 else arr


def bilinear_sample(img: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(ux * (w - 1), 0.0, w - 1.001)
    y = np.clip(vy * (h - 1), 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def bleed_rgb(rgb: np.ndarray, valid: np.ndarray, iters: int = 40) -> np.ndarray:
    out = rgb.copy()
    m = valid.copy()
    fill = np.median(out[m], axis=0) if np.any(m) else np.array([0.8, 0.85, 0.95], dtype=np.float32)
    out[~m] = fill
    k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        if np.all(m):
            break
        m_u8 = m.astype(np.uint8)
        dil = cv2.dilate(m_u8, k) > 0
        grow = dil & (~m)
        if not np.any(grow):
            break
        num = cv2.boxFilter(out * m_u8[..., None], -1, (3, 3), normalize=False)
        den = cv2.boxFilter(m_u8.astype(np.float32), -1, (3, 3), normalize=False)
        out[grow] = num[grow] / np.maximum(den[grow, None], 1e-4)
        m = dil
    return out


def rasterize_uv0_irradiance(
    gltf: dict[str, Any],
    bin_data: bytes,
    lm_irr: np.ndarray,
    var_id: str,
    size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize exterior-facing stage-exterior lightmap irradiance into UV0 (size x size) for `var_id`."""
    irr_buf = np.zeros((size, size, 3), dtype=np.float32)
    lum_buf = np.zeros((size, size), dtype=np.float32)

    mats = gltf["materials"]
    n_tris_lit = 0
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        for p in gltf["meshes"][node["mesh"]]["primitives"]:
            lib = mats[p["material"]].get("extras", {}).get("library", {})
            if lib.get("material") != "exterior-projected" or lib.get("variant") != var_id:
                continue
            uv0 = get_acc(gltf, bin_data, p["attributes"]["TEXCOORD_0"])
            uv1 = get_acc(gltf, bin_data, p["attributes"]["TEXCOORD_1"])
            tris = get_acc(gltf, bin_data, p["indices"]).astype(np.int64).reshape(-1, 3)

            # Fast pre-filter: skip triangles whose center & vertices are all completely dark interior backfaces
            tc1 = uv1[tris].mean(axis=1)
            c_irr = bilinear_sample(lm_irr, tc1[:, 0], tc1[:, 1])
            v0_irr = bilinear_sample(lm_irr, uv1[tris[:, 0], 0], uv1[tris[:, 0], 1])
            v1_irr = bilinear_sample(lm_irr, uv1[tris[:, 1], 0], uv1[tris[:, 1], 1])
            v2_irr = bilinear_sample(lm_irr, uv1[tris[:, 2], 0], uv1[tris[:, 2], 1])
            tri_max_y = np.maximum(
                np.maximum(c_irr[:, 1], v0_irr[:, 1]),
                np.maximum(v1_irr[:, 1], v2_irr[:, 1]),
            )
            lit_idx = np.where(tri_max_y > 0.035)[0]
            n_tris_lit += len(lit_idx)

            for ti in lit_idx:
                i0, i1, i2 = tris[ti]
                p0 = uv0[i0] * (size - 1)
                p1 = uv0[i1] * (size - 1)
                p2 = uv0[i2] * (size - 1)
                x_min = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
                x_max = min(size - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
                y_min = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
                y_max = min(size - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
                if x_min > x_max or y_min > y_max:
                    continue
                denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
                if abs(denom) < 1e-6:
                    continue
                inv_d = 1.0 / denom
                xs = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :]
                ys = np.arange(y_min, y_max + 1, dtype=np.float32)[:, None]
                w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) * inv_d
                w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) * inv_d
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                if not np.any(inside):
                    continue
                wy, wx = np.where(inside)
                b0, b1, b2 = w0[wy, wx], w1[wy, wx], w2[wy, wx]
                u1_s = b0 * uv1[i0, 0] + b1 * uv1[i1, 0] + b2 * uv1[i2, 0]
                v1_s = b0 * uv1[i0, 1] + b1 * uv1[i1, 1] + b2 * uv1[i2, 1]
                s_irr = bilinear_sample(lm_irr, u1_s, v1_s)
                s_y = 0.2126 * s_irr[:, 0] + 0.7152 * s_irr[:, 1] + 0.0722 * s_irr[:, 2]
                gy = y_min + wy
                gx = x_min + wx
                # Keep exterior-facing max irradiance whenever front/back triangles overlap in UV0
                better = (s_y > 0.035) & (s_y > lum_buf[gy, gx])
                if np.any(better):
                    by, bx = gy[better], gx[better]
                    irr_buf[by, bx] = s_irr[better]
                    lum_buf[by, bx] = s_y[better]

    valid = lum_buf > 0.035
    if not np.any(valid):
        raise RuntimeError(f"No lit exterior triangles rasterized for {var_id}!")

    # Edge-bleed + gentle low-pass so dividing by irradiance never introduces lightmap texel noise or seam halos
    irr_bled = bleed_rgb(irr_buf, valid, iters=64)
    irr_smooth = cv2.GaussianBlur(irr_bled, (0, 0), sigmaX=12.0)
    # Clamp safely so deep under-eave shadows never explode albedo into white noise
    irr_safe = np.clip(irr_smooth, 0.18, 2.20).astype(np.float32)
    print(
        f"  [E_uv0/{var_id:11s}] lit_tris={n_tris_lit:5d} valid_px={valid.mean()*100:4.1f}% "
        f"E_rgb p50={np.median(irr_safe[valid], axis=0).round(3).tolist()} "
        f"E_Y p10/50/90={np.percentile(irr_safe[valid, 1], [10, 50, 90]).round(3).tolist()}"
    )
    return irr_safe, valid


def clean_observed_photo(var_id: str, proj_rgba_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load raw observed camera projection and apply exact WP-24c hygiene masks (matching register_exterior_projected)."""
    rgba = np.asarray(Image.open(proj_rgba_path).convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    alpha = (rgba[..., 3] > 0.5).astype(np.float32)

    if var_id == "shed-roof":
        h_r, w_r = alpha.shape
        alpha[int(0.19 * h_r):int(0.245 * h_r), int(0.40 * w_r):int(0.455 * w_r)] = 0.0
        west_g_bleed = (rgb[..., 1] > rgb[..., 0] * 1.02) & (rgb[..., 1] > 0.25)
        west_g_bleed[:h_r // 2, :] = False
        alpha[west_g_bleed] = 0.0
        east_under_stage = np.zeros_like(alpha, dtype=bool)
        east_under_stage[:h_r // 2, int(0.54 * w_r):] = True
        k_sliv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        wide_east = cv2.morphologyEx((alpha[:h_r // 2] > 0.5).astype(np.uint8), cv2.MORPH_OPEN, k_sliv) > 0
        alpha[:h_r // 2][east_under_stage[:h_r // 2] & (~wide_east)] = 0.0

    if var_id == "shed-walls":
        h_w, w_w = alpha.shape[:2]
        alpha[:int(0.46 * h_w), :int(0.50 * w_w)] = 0.0
        eave_red = (rgb[..., 0] - rgb[..., 1] > 0.025) & (rgb[..., 0] > 0.14)
        eave_red[int(0.36 * h_w):, :] = False
        alpha[eave_red] = 0.0

    if var_id == "stage-skirt":
        alpha[:, :int(alpha.shape[1] * 0.45)] = 0.0

    if var_id == "thatch-body":
        alpha[int(alpha.shape[0] * 0.965):, :] = 0.0

    k3 = np.ones((3, 3), np.uint8)
    alpha_u8 = (alpha > 0.5).astype(np.uint8)
    closed = cv2.morphologyEx(alpha_u8, cv2.MORPH_CLOSE, k3)
    pinholes = (closed > 0) & (alpha_u8 == 0)
    if np.any(pinholes):
        rgb_u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        inpainted = cv2.inpaint(rgb_u8, pinholes.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        rgb = np.where(pinholes[..., None], inpainted.astype(np.float32) / 255.0, rgb)
    return rgb, closed.astype(np.float32)


def delight_and_composite(
    var_id: str,
    base: dict[str, np.ndarray],
    proj_rgba_path: Path,
    irr_uv0: np.ndarray,
    exposure: float,
    feather_px: int,
) -> tuple[dict[str, np.ndarray], float]:
    """De-light the observed pixels against `irr_uv0 * exposure * ao`, then harmonize base PBR to match."""
    obs_rgb, alpha = clean_observed_photo(var_id, proj_rgba_path)
    obs = alpha > 0.5

    # Exact Three.js inverse rendering:
    # display_lin = NeutralToneMapping(exposure * (albedo_lin * irr_uv0 * ao + indirectSpecular))
    # For exterior surfaces scaled by library.ts line 393 (`radiance *= bakedLum / envLum`),
    # indirectSpecular ≈ 0.030 * irr_uv0 * ao (linear overcast sky bounce!).
    disp_lin = srgb_to_lin(obs_rgb)
    scene_lin = inv_neutral_tonemap(disp_lin)
    ao = np.clip(base["ao"], 0.45, 1.0).astype(np.float32)
    irr_use = np.maximum(irr_uv0, 0.78) if var_id == "stage-skirt" else irr_uv0
    eff_light = np.maximum(exposure * irr_use * ao[..., None], 0.14)
    spec_k = 0.036 if var_id == "shed-roof" else (0.031 if var_id == "thatch-body" else 0.028)
    spec_floor = spec_k * exposure * irr_use * ao[..., None]
    scene_diff = np.maximum(scene_lin - spec_floor, 0.05 * scene_lin)
    delit_lin = np.clip(scene_diff / eff_light, 0.0020, 0.85).astype(np.float32)

    base_lin = srgb_to_lin(base["bc"])
    # Harmonize UNCOVERED tileable PBR base -> de-lit photo (NEVER pull the de-lit photo back!)
    if obs.sum() > 256:
        if var_id == "shed-roof":
            # Harmonize East (y<512, IMG_2058) and West (y>=512, IMG_2065) roof slopes independently to their de-lit medians!
            half = base_lin.shape[0] // 2
            for y0, y1 in ((0, half), (half, base_lin.shape[0])):
                sub_obs = obs[y0:y1]
                if sub_obs.sum() > 256:
                    p_med = np.median(delit_lin[y0:y1][sub_obs], axis=0)
                    b_med = np.median(base_lin[y0:y1][sub_obs], axis=0)
                    bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.04, 1.80)
                    base_lin[y0:y1] = np.clip(base_lin[y0:y1] * bg[None, None, :], 0.0025, 0.85)
        elif var_id == "drying-shed":
            # Separate roof (y<512), drying racks (y>=512, x<512), tarred walls (y>=512, x>=512)
            half = base_lin.shape[0] // 2
            for ys, xs in ((slice(0, half), slice(None)), (slice(half, None), slice(0, half)), (slice(half, None), slice(half, None))):
                sub_obs = obs[ys, xs]
                if sub_obs.sum() > 256:
                    p_med = np.median(delit_lin[ys, xs][sub_obs], axis=0)
                    b_med = np.median(base_lin[ys, xs][sub_obs], axis=0)
                    bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.12, 2.20)
                    base_lin[ys, xs] = np.clip(base_lin[ys, xs] * bg[None, None, :], 0.0025, 0.85)
        elif var_id == "shed-walls":
            # Harmonize tarred-boarding base (including clean scrubbed east wall!) to de-lit observed black tarred walls
            obs_vals = delit_lin[obs]
            dark_mask = obs_vals.mean(axis=1) < 0.08
            p_med = np.median(obs_vals[dark_mask], axis=0) if dark_mask.sum() > 256 else np.median(obs_vals, axis=0)
            b_med = np.median(base_lin.reshape(-1, 3), axis=0)
            bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.12, 2.00)
            base_lin = np.clip(base_lin * bg[None, None, :], 0.0025, 0.85)
        elif var_id == "stage-deck":
            # Preserve dark weathered grey-brown wet oak for the unprojected stage underside & rim (IMG_2058)
            dark_wet_target = srgb_to_lin(np.array([0.215, 0.200, 0.185], dtype=np.float32))
            b_med = np.median(base_lin.reshape(-1, 3), axis=0)
            bg = np.clip(dark_wet_target / np.maximum(b_med, 1e-4), 0.10, 1.0)
            base_lin = np.clip(base_lin * bg[None, None, :], 0.0025, 0.85)
        elif var_id == "thatch-body":
            # Harmonize mossy upper (y < 836) and netted lower (y >= 836) thatch bases to their de-lit photo medians!
            split_y = 836
            for y0, y1 in ((0, split_y), (split_y, base_lin.shape[0])):
                sub_obs = obs[y0:y1]
                if sub_obs.sum() > 256:
                    p_med = np.median(delit_lin[y0:y1][sub_obs], axis=0)
                    b_med = np.median(base_lin[y0:y1][sub_obs], axis=0)
                    bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.15, 2.20)
                    base_lin[y0:y1] = np.clip(base_lin[y0:y1] * bg[None, None, :], 0.0020, 0.85)
            # Preserve subtle high-frequency reed-blade crispness on close-up stage views (zero net brightness shift!)
            base_blur = cv2.GaussianBlur(base_lin, (0, 0), 4.0)
            hi_ratio = np.clip((base_lin + 0.03) / (base_blur + 0.03), 0.82, 1.22)
            delit_lin = np.clip(delit_lin * (0.60 + 0.40 * hi_ratio), 0.0020, 0.85)
        else:
            # stage-skirt: keep the muted weathered sage-green octagon skirt (zero neon mint glow!)
            p_med = np.median(delit_lin[obs], axis=0)
            b_med = np.median(base_lin.reshape(-1, 3), axis=0)
            bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.25, 0.92)
            base_lin = np.clip(base_lin * bg[None, None, :], 0.0020, 0.85)

    # Edge-bleed de-lit photo slightly past mask boundary before smoothstep feathering (zero dark/bright seam!)
    delit_bled = bleed_rgb(delit_lin, obs, iters=12)
    dist = cv2.distanceTransform(obs.astype(np.uint8), cv2.DIST_L2, 5)
    soft_a = np.clip(dist / max(float(feather_px), 1.0), 0.0, 1.0)
    soft_a = soft_a * soft_a * (3.0 - 2.0 * soft_a)

    comp_lin = base_lin * (1.0 - soft_a[..., None]) + delit_bled * soft_a[..., None]
    comp_bc = lin_to_srgb(comp_lin)

    # Matte weathered exterior roughness floor (eliminates artificial semi-gloss blue-sky Fresnel glare
    # on grazing clay pantile eaves, tarred boarding, and weathered octagon skirt paint in IMG_2058/2065!)
    rg_out = base["rg"].copy()
    if var_id == "shed-roof":
        rg_out = np.clip(0.86 + 0.10 * (rg_out - 0.75) / 0.15, 0.85, 0.96).astype(np.float32)
    elif var_id == "shed-walls":
        rg_out = np.clip(0.84 + 0.10 * (rg_out - 0.69) / 0.15, 0.82, 0.95).astype(np.float32)
    elif var_id == "stage-skirt":
        rg_out = np.clip(0.78 + 0.08 * (rg_out - 0.49) / 0.10, 0.74, 0.88).astype(np.float32)
    elif var_id == "drying-shed":
        rg_out = np.clip(np.maximum(rg_out, 0.84), 0.84, 0.96).astype(np.float32)

    # Preserve subtle photo-derived luminance micro-relief on normal map (30% blend)
    proj_luma = 0.2126 * obs_rgb[..., 0] + 0.7152 * obs_rgb[..., 1] + 0.0722 * obs_rgb[..., 2]
    gx = cv2.Sobel(proj_luma, cv2.CV_32F, 1, 0, ksize=3) * 0.35
    gy = cv2.Sobel(proj_luma, cv2.CV_32F, 0, 1, ksize=3) * 0.35
    vn = base["nm"] * 2.0 - 1.0
    vn[..., 0] = vn[..., 0] - gx * soft_a * 0.35
    vn[..., 1] = vn[..., 1] + gy * soft_a * 0.35
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    comp_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)

    print(
        f"    -> de-lit obs_med={reg_ext.to_hex(lin_to_srgb(np.median(delit_lin[obs], axis=0)))} "
        f"base_med={reg_ext.to_hex(lin_to_srgb(np.median(base_lin.reshape(-1, 3), axis=0)))} "
        f"comp_med={reg_ext.to_hex(np.median(comp_bc.reshape(-1, 3), axis=0))} rg_med={float(np.median(rg_out)):.2f}"
    )
    return {"bc": comp_bc, "nm": comp_nm, "rg": rg_out, "ao": base["ao"]}, float(obs.mean() * 100.0)


def main() -> None:
    bc_only = "--basecolor-only" in sys.argv
    bc_orm_only = "--bc-orm-only" in sys.argv
    print(f"=== [Release 5] De-lighting all 6 exterior-projected variants against stage-exterior lightmap (bc_only={bc_only}, bc_orm={bc_orm_only}) ===")
    lm_irr, man, exposure = load_stage_exterior_lightmap()
    print(
        f"Loaded stage-exterior lightmap_2k (I_lm={man['lightmap']['threejs_lightMapIntensity']}, "
        f"cal_rgb={man['exposure']['calibration_rgb']}, exposure={exposure:.3f})"
    )
    gltf, bin_data = load_glb(BAKE_DIR / "mill-stage-exterior.glb")

    mdoc = json.loads((OUT_MAT / "material.json").read_text())
    by_id = {v["id"]: v for v in mdoc["variants"]}
    total_phone = 0

    for var_id, bname, part_name, slots, ph_c, ph_n, fpx, label in reg_ext.VARIANTS_SPEC:
        irr_uv0, _ = rasterize_uv0_irradiance(gltf, bin_data, lm_irr, var_id, size=1024)
        base = reg_ext.make_base_pack(var_id, size=1024)
        proj_p = BAKED_PROJ / f"{var_id}-albedo.png"
        pack, cov_pct = delight_and_composite(var_id, base, proj_p, irr_uv0, exposure, feather_px=fpx)

        bc, nm, rg, ao = pack["bc"], pack["nm"], pack["rg"], pack["ao"]
        orm = np.stack([ao, rg, np.zeros_like(ao)], axis=-1)
        med_hex = reg_ext.to_hex(np.median(bc.reshape(-1, 3), axis=0))

        # Write 1k + 2k PNG & desktop KTX2
        if bc_only:
            channels = (("basecolor", bc, "RGB"),)
        elif bc_orm_only:
            channels = (("basecolor", bc, "RGB"), ("roughness", rg, "L"), ("orm", orm, "RGB"))
        else:
            channels = (
                ("basecolor", bc, "RGB"),
                ("normal", nm, "RGB"),
                ("roughness", rg, "L"),
                ("ao", ao, "L"),
                ("orm", orm, "RGB"),
            )
        for ch, arr, mode in channels:
            p1 = OUT_MAT / f"{var_id}_{ch}_1k.png"
            p2 = OUT_MAT / f"{var_id}_{ch}_2k.png"
            reg_ext.save_png(arr, p1, mode)
            im2 = Image.open(p1).resize((2048, 2048), Image.Resampling.LANCZOS)
            im2.save(p2, optimize=True)
            km = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
            reg_ext.encode_ktx2(p1, OUT_DESK / f"{var_id}_{ch}_1k.ktx2", km)
            reg_ext.encode_ktx2(p2, OUT_DESK / f"{var_id}_{ch}_2k.ktx2", km)

        # Phone & preview KTX2 tiers
        tmp = OUT_PHONE / f"_tmp_r5_{var_id}"
        tmp.mkdir(parents=True, exist_ok=True)
        ph_bytes = 0
        try:
            ph_bc = bc if ph_c == 1024 else reg_ext.box_downscale_srgb(bc, ph_c)
            pv_bc = reg_ext.box_downscale_srgb(bc, 128)
            tier_items = [
                ("bc.png", ph_bc, OUT_PHONE / f"{var_id}_basecolor.ktx2", "phone_color"),
                ("pv_bc.png", pv_bc, OUT_PREV / f"{var_id}_basecolor.ktx2", "preview_color"),
            ]
            if not bc_only:
                ph_orm = reg_ext.box_downscale_linear(orm, 512)
                pv_orm = reg_ext.box_downscale_linear(orm, 128)
                tier_items += [
                    ("orm.png", ph_orm, OUT_PHONE / f"{var_id}_orm.ktx2", "phone_orm"),
                    ("pv_orm.png", pv_orm, OUT_PREV / f"{var_id}_orm.ktx2", "preview_orm"),
                ]
            if not bc_only and not bc_orm_only:
                ph_nm = nm if ph_n == 1024 else reg_ext.box_downscale_linear(nm, ph_n)
                if ph_n != 1024:
                    vn = ph_nm * 2.0 - 1.0
                    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
                    ph_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
                tier_items.append(("nm.png", ph_nm, OUT_PHONE / f"{var_id}_normal.ktx2", "phone_normal"))

            for fname, arr, dst, km in tier_items:
                tp = tmp / fname
                reg_ext.save_png(arr, tp, "RGB")
                b = reg_ext.encode_ktx2(tp, dst, km)
                if "pv_" not in fname:
                    ph_bytes += b
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        total_phone += ph_bytes
        if var_id in by_id:
            by_id[var_id]["achieved_median_srgb_hex"] = med_hex
            by_id[var_id]["delight_mode"] = "stage-exterior-lightmap-uv0"
        print(f"  saved exterior-projected/{var_id:11s} med={med_hex} cov={cov_pct:4.1f}% phone={ph_bytes/1024:5.1f} KB")

    mdoc.setdefault("footage_provenance", {})["delight_stage_exterior"] = {
        "method": "UV0-to-UV1 lightmap inverse rendering against app/public/bake/stage-exterior/lightmap_2k.ktx2 + mill-stage-exterior.glb (NeutralToneMapping, exposure=0.92, threejs_lightMapIntensity=7.068583, calibration_rgb=[1.05,1.02,0.96], orm.r AO).",
        "status": "OBSERVED_DELIT",
    }
    (OUT_MAT / "material.json").write_text(json.dumps(mdoc, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = mdoc
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Finished de-lighting all 6 exterior-projected variants (total phone={total_phone/1024:.1f} KB) and synced catalog.json.")


if __name__ == "__main__":
    main()
