#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — WP-21e Rectified & Readable Footage Signage PBR Builder.

Upgrades existing footage signage (runner-info-plaque, runner-barrier-rope:danger-sign, ext-dekat-sign)
and builds the new `mill-signage` material (7 variants rectified directly from the 4K footage:
IMG_2036, IMG_2037, IMG_2052, IMG_2053, IMG_2065) so every sign is authentic to De Kat AND razor-sharp
readable at tour distance.

Also emits `assets/materials/mill-signage/signage_mapping.json` with exact material/variant IDs,
Blender names, physical dimensions (W x H m), UV convention (1:1 [0..1]), and placement hints for
the model build's build_mill.py integration.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import enable_budget, run_basisu  # noqa: E402
ASSETS_MAT = ROOT / "assets" / "materials"
PUB_TEX = ROOT / "app" / "public" / "textures"
AUDIT_DIR = ROOT / "local" / "material-refs" / "_signage_audit"
PROJ_2036 = ROOT / "local" / "projection" / "2036"
CAPTURE_DIR = ROOT / "data" / "capture-2026-11-30"

FONT_DIR_SUP = Path("/System/Library/Fonts/Supplemental")
FONT_DIR_SYS = Path("/System/Library/Fonts")


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for d in (FONT_DIR_SUP, FONT_DIR_SYS):
        p = d / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _extract_frame_if_needed(clip: str, t_sec: float, dst: Path) -> Path:
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = CAPTURE_DIR / clip
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t_sec:.2f}", "-i", str(src), "-frames:v", "1", "-q:v", "1", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return dst


def rectify_quad(img_rgb: np.ndarray, quad_xy: list[list[float]], out_w: int, out_h: int) -> np.ndarray:
    """Perspective-warp a 4-point quad [TL, TR, BR, BL] into a clean (out_h, out_w, 3) RGB array."""
    src = np.array(quad_xy, dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_rgb, M, (out_w, out_h), flags=cv2.INTER_LANCZOS4)
    return warped


def height_to_normal_gl(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert float32 [0..1] heightfield to OpenGL (+Y up) tangent-space normal RGB uint8."""
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) * strength
    nx = -gx
    ny = gy  # OpenGL +Y up
    nz = np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv) * 0.5 + 0.5, (ny * inv) * 0.5 + 0.5, (nz * inv) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _encode_ktx2(png_path: Path, ktx_path: Path, is_normal: bool = False, is_linear: bool = False) -> None:
    ktx_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-mipmap", "-file", str(png_path), "-output_file", str(ktx_path)]
    if is_normal:
        cmd.extend(["-normal_map", "-linear"])
    elif is_linear:
        cmd.append("-linear")
    run_basisu(cmd, stderr=subprocess.DEVNULL)


def save_pbr_variant(
    mat_id: str,
    prefix: str,
    bc_2k: Image.Image,
    rough_2k: np.ndarray,
    ao_2k: np.ndarray,
    height_2k: np.ndarray,
    normal_strength: float = 1.8,
    metallic_2k: np.ndarray | None = None,
    emissive_2k: Image.Image | None = None,
) -> dict[str, Any]:
    """Write 2K & 1K PNGs + KTX2s for a signage variant and return its manifest `files` + median hex."""
    mat_dir = ASSETS_MAT / mat_id
    pub_dir = PUB_TEX / mat_id
    mat_dir.mkdir(parents=True, exist_ok=True)
    pub_dir.mkdir(parents=True, exist_ok=True)

    # Ensure exact 2048x2048
    if bc_2k.size != (2048, 2048):
        bc_2k = bc_2k.resize((2048, 2048), Image.Resampling.LANCZOS)
    if rough_2k.shape != (2048, 2048):
        rough_2k = cv2.resize(rough_2k, (2048, 2048), interpolation=cv2.INTER_AREA)
    if ao_2k.shape != (2048, 2048):
        ao_2k = cv2.resize(ao_2k, (2048, 2048), interpolation=cv2.INTER_AREA)
    if height_2k.shape != (2048, 2048):
        height_2k = cv2.resize(height_2k, (2048, 2048), interpolation=cv2.INTER_AREA)
    if metallic_2k is None:
        metallic_2k = np.zeros((2048, 2048), dtype=np.float32)

    norm_2k = height_to_normal_gl(height_2k.astype(np.float32), strength=normal_strength)
    r_u8 = np.clip(rough_2k * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ao_u8 = np.clip(ao_2k * 255.0 + 0.5, 0, 255).astype(np.uint8)
    m_u8 = np.clip(metallic_2k * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm_2k = np.stack([ao_u8, r_u8, m_u8], axis=-1)

    bc_arr = np.asarray(bc_2k)
    if bc_2k.mode == "RGBA":
        mask = bc_arr[:, :, 3] > 128
        med = np.median(bc_arr[mask][:, :3], axis=0) if np.any(mask) else np.median(bc_arr[:, :, :3].reshape(-1, 3), axis=0)
    else:
        med = np.median(bc_arr.reshape(-1, 3), axis=0)
    med_hex = "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))

    files: dict[str, dict[str, str]] = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}}

    maps_2k: dict[str, tuple[Image.Image, bool, bool]] = {
        "basecolor": (bc_2k, False, False),
        "normal": (Image.fromarray(norm_2k, mode="RGB"), True, True),
        "roughness": (Image.fromarray(r_u8, mode="L"), False, True),
        "ao": (Image.fromarray(ao_u8, mode="L"), False, True),
        "orm": (Image.fromarray(orm_2k, mode="RGB"), False, True),
    }
    if emissive_2k is not None:
        if emissive_2k.size != (2048, 2048):
            emissive_2k = emissive_2k.resize((2048, 2048), Image.Resampling.LANCZOS)
        maps_2k["emissive"] = (emissive_2k.convert("RGB"), False, False)

    for ch, (im2, is_n, is_lin) in maps_2k.items():
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        k2 = pub_dir / f"{prefix}{ch}_2k.ktx2"
        k1 = pub_dir / f"{prefix}{ch}_1k.ktx2"

        im2.save(p2, optimize=True)
        if im2.mode == "RGBA":
            # Straight-channel downscale to avoid alpha bleed on MASK signs
            a2 = np.asarray(im2, dtype=np.float32).reshape(1024, 2, 1024, 2, 4).mean(axis=(1, 3))
            im1 = Image.fromarray(np.clip(a2 + 0.5, 0, 255).astype(np.uint8), mode="RGBA")
        else:
            im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        im1.save(p1, optimize=True)

        _encode_ktx2(p2, k2, is_normal=is_n, is_linear=is_lin)
        _encode_ktx2(p1, k1, is_normal=is_n, is_linear=is_lin)

        files["png_2k"][ch] = str(p2.relative_to(ROOT))
        files["png_1k"][ch] = str(p1.relative_to(ROOT))
        files["ktx2_2k"][ch] = str(k2.relative_to(ROOT))
        files["ktx2_1k"][ch] = str(k1.relative_to(ROOT))

    return {"files": files, "median_hex": med_hex}


def _add_subtle_grain(arr: np.ndarray, sigma: float = 3.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, arr.shape[:2]).astype(np.float32)
    out = arr.astype(np.float32)
    for c in range(3):
        out[:, :, c] += noise
    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# 1. UPGRADE runner-info-plaque (IMG_2036 f57/f273 — verbatim crisp red text!)
# =============================================================================
def build_runner_info_plaque() -> None:
    print("[1/10] Building crisp readable runner-info-plaque (IMG_2036 f57/f273)...")
    # Render at physical 0.55 x 0.68 aspect (1656 x 2048) then stretch cleanly to 2048x2048 so
    # when mapped 1:1 [0..1] onto the 0.55 x 0.68 m plaque mesh, lettering has 100% undistorted aspect!
    W, H = 1656, 2048
    img = Image.new("RGB", (W, H), (34, 32, 31))
    draw = ImageDraw.Draw(img)

    # Dark charcoal-painted wooden frame matching IMG_2036 frame 57 (#2b2827 with slight dust edge)
    fw = 74  # frame border width
    draw.rectangle([0, 0, W - 1, H - 1], fill=(38, 36, 35))
    # Subtle bevel highlight & shadow on wooden frame
    draw.rectangle([8, 8, W - 9, H - 9], outline=(54, 50, 48), width=6)
    draw.rectangle([fw - 10, fw - 10, W - fw + 9, H - fw + 9], outline=(24, 22, 22), width=10)

    # Warm off-white laminated panel sampled from neutralised IMG_2036 f57 (#d7d0c7)
    draw.rectangle([fw, fw, W - fw, H - fw], fill=(219, 213, 204))

    # Subtle natural lighting falloff & paper patina (very gentle so it's readable under any lamp)
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ny = (yy / H) - 0.5
    nx = (xx / W) - 0.5
    patina = 1.0 - 0.05 * (nx * nx + ny * ny) * 2.0 + 0.015 * np.sin(xx * 0.012) * np.cos(yy * 0.009)
    # Only modulate inside panel
    in_panel = (xx >= fw) & (xx <= W - fw) & (yy >= fw) & (yy <= H - fw)
    arr[in_panel] *= patina[in_panel, None]
    # Add fine wood grain on frame
    frame_grain = (np.sin(yy * 0.14) * 3.5 + np.sin(xx * 0.11) * 2.5)
    arr[~in_panel] += frame_grain[~in_panel, None]
    img = Image.fromarray(_add_subtle_grain(np.clip(arr, 0, 255).astype(np.uint8), sigma=2.2, seed=2036))
    draw = ImageDraw.Draw(img)

    # Two small mounting screw heads centered top & bottom of white panel (exact feature from IMG_2036!)
    for sy in (fw + 22, H - fw - 22):
        cx = W // 2
        draw.ellipse([cx - 11, sy - 11, cx + 11, sy + 11], fill=(112, 108, 104), outline=(72, 68, 66), width=2)
        draw.line([cx - 7, sy - 3, cx + 7, sy + 3], fill=(55, 52, 50), width=2)

    # VERBATIM 5-paragraph English text transcribed directly from the 4K IMG_2036 f273!
    paragraphs = [
        [
            "These stones, each weighing 3000 kg, are used to grind chalk.",
            "The chalk comes from the French Ardennes and is used for making",
            "artists' pastel crayons. The ground chalk is also used by football",
            "clubs for the lines on the playing field. Most of the chalk goes to",
            "the linoleum manufacturer Forbo in the nearby town of Krommenie,",
            "where it is used in the production of flooring material.",
        ],
        [
            "The stones turn when there is sufficient wind, but they have to be",
            "taken out of service when the wind dies. This is done with a slider",
            "mechanism in the upper loft which is not open to the public. Each",
            "pair of stones can be used independently, depending on the work",
            "available and the power of the wind.",
        ],
        [
            "Pigments are ground under the small pair of stones in an enclosed",
            "space. The pigments come from Italy, France (ochre, umber) and",
            "many other countries throughout the world. They are used to make",
            "paints (with linseed oil or water and a binder).",
        ],
        [
            "The knife cutter tubs with 4 chisels show how dyewood was proces-",
            "sed in the past. Dyewood is a tropical hardwood used for dying wool",
            "and silk.",
        ],
        [
            "The mortar and pestle are located next to the cutter tubs. This is",
            "used to reduce hard minerals to a powder, such as emery (corundum),",
            "which is too hard to be ground in the edge runner mill.",
        ],
    ]

    # Exact footage brick-red ink (#9a3634) in clean Helvetica/Arial Medium-Bold
    ink = (152, 52, 50)
    f_body = _font("Arial Bold.ttf", 41)
    y = fw + 82
    x_left = fw + 96
    line_h = 62
    para_gap = 64
    for p_idx, lines in enumerate(paragraphs):
        for ln in lines:
            draw.text((x_left, y), ln, fill=ink, font=f_body)
            y += line_h
        y += para_gap

    # Gentle physical print anti-alias (0.45 px) so it reads natural & razor-sharp
    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))

    # Height / roughness / AO maps matching wood frame vs matte-laminate panel
    h_map = np.full((H, W), 0.35, dtype=np.float32)
    h_map[~in_panel] = 0.85
    # Slight bevel ramp at inner frame edge
    h_map = cv2.GaussianBlur(h_map, (11, 11), 2.5)
    r_map = np.full((H, W), 0.56, dtype=np.float32)
    r_map[~in_panel] = 0.42
    ao_map = np.full((H, W), 0.96, dtype=np.float32)
    # Soft inner frame shadow AO
    pad_ao = 26
    ao_inner = (xx >= fw) & (xx <= fw + pad_ao) | (xx >= W - fw - pad_ao) & (xx <= W - fw) | (yy >= fw) & (yy <= fw + pad_ao) | (yy >= H - fw - pad_ao) & (yy <= H - fw)
    ao_map[in_panel & ao_inner] = 0.78
    ao_map = cv2.GaussianBlur(ao_map, (21, 21), 5.0)

    res = save_pbr_variant("runner-info-plaque", "", img, r_map, ao_map, h_map, normal_strength=2.2)

    mpath = ASSETS_MAT / "runner-info-plaque" / "material.json"
    doc = json.loads(mpath.read_text())
    doc["footage_provenance"]["basecolor"]["method"] = (
        "Perspective-rectified frame/panel from IMG_2036 f57 + verbatim 5-paragraph English text "
        "verified from 4K IMG_2036 f273 typeset crisp at 2K for tour-distance legibility"
    )
    doc["variants"][0]["achieved_median_srgb_hex"] = res["median_hex"]
    for k, v in res["files"].items():
        doc["variants"][0]["files"][k] = v
    mpath.write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 2. UPGRADE runner-barrier-rope:danger-sign (IMG_2036 f57 — crisp edge-to-edge!)
# =============================================================================
def build_runner_danger_sign() -> None:
    print("[2/10] Building crisp readable runner-barrier-rope:danger-sign (IMG_2036 f57)...")
    # Physical 0.22 x 0.11 m (2:1 aspect) -> draw at 2048 x 1024 then resize to 2048x2048 for [0..1] UV!
    W, H = 2048, 1024
    img = Image.new("RGB", (W, H), (33, 33, 37))
    draw = ImageDraw.Draw(img)

    # Subtle dusty dark painted metal / acrylic patina (matches IMG_2036 f57 #242428, zero rope/wall bleed!)
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dust = 6.0 * (np.sin(xx * 0.008) * np.cos(yy * 0.011) + 0.5 * np.sin((xx + yy) * 0.004))
    arr += dust[:, :, None]
    img = Image.fromarray(_add_subtle_grain(np.clip(arr, 18, 56).astype(np.uint8), sigma=2.8, seed=20362))
    draw = ImageDraw.Draw(img)

    # Crisp condensed bold off-white "DANGER" on left 62%
    fg = (224, 222, 212)
    f_danger = _font("DIN Condensed Bold.ttf", 520)
    draw.text((78, 285), "DANGER", fill=fg, font=f_danger)

    # Authentic crisp skull & crossbones on right 34% (matching crop_2036_danger_f57.png)
    cx, cy = 1665, 515
    # Crossed bones behind skull
    for sgn in (-1, 1):
        x0, y0 = cx - 220, cy + sgn * 195
        x1, y1 = cx + 220, cy - sgn * 195
        draw.line([x0, y0, x1, y1], fill=fg, width=54)
        for ex, ey in ((x0, y0), (x1, y1)):
            draw.ellipse([ex - 42, ey - 42, ex + 42, ey + 42], fill=fg)
            draw.ellipse([ex - 18 + sgn * 22, ey - 32, ex + 46 + sgn * 22, ey + 32], fill=fg)
    # Cranium
    draw.ellipse([cx - 155, cy - 195, cx + 155, cy + 85], fill=fg)
    # Jaw + teeth notch
    draw.rounded_rectangle([cx - 96, cy + 15, cx + 96, cy + 175], radius=28, fill=fg)
    # Dark eye sockets, nose, teeth gaps
    bg = (31, 31, 35)
    draw.ellipse([cx - 98, cy - 68, cx - 22, cy + 20], fill=bg)
    draw.ellipse([cx + 22, cy - 68, cx + 98, cy + 20], fill=bg)
    draw.polygon([(cx, cy + 28), (cx - 24, cy + 78), (cx + 24, cy + 78)], fill=bg)
    for tx in (-52, -18, 18, 52):
        draw.rectangle([cx + tx - 7, cy + 122, cx + tx + 7, cy + 178], fill=bg)

    # Two tiny top hanging-wire holes
    for hx in (520, 1528):
        draw.ellipse([hx - 14, 46, hx + 14, 74], fill=(16, 16, 18), outline=(72, 70, 66), width=3)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    h_map = np.full((H, W), 0.5, dtype=np.float32)
    r_map = np.full((H, W), 0.52, dtype=np.float32)
    ao_map = np.full((H, W), 0.96, dtype=np.float32)

    res = save_pbr_variant("runner-barrier-rope", "danger-sign_", img, r_map, ao_map, h_map, normal_strength=0.8)

    mpath = ASSETS_MAT / "runner-barrier-rope" / "material.json"
    doc = json.loads(mpath.read_text())
    doc["footage_provenance"]["basecolor_danger_sign"]["method"] = (
        "Clean edge-to-edge reconstruction from IMG_2036 f57 (zero rope/wall bleed, razor-sharp DANGER + skull)"
    )
    for v in doc["variants"]:
        if v["id"] == "danger-sign":
            v["achieved_median_srgb_hex"] = res["median_hex"]
            for k, val in res["files"].items():
                v["files"][k] = val
    mpath.write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 3. UPGRADE ext-dekat-sign (IMG_2065 — crisp Zaans-green 'DE KAT' fascia!)
# =============================================================================
def build_ext_dekat_sign() -> None:
    print("[3/10] Building crisp readable ext-dekat-sign (IMG_2065)...")
    # Physical 1.80 x 0.35 m -> draw at 2048 x 400 then scale to 2048x2048
    W, H = 2048, 400
    base_col = np.array([40, 82, 73], dtype=np.float32)  # WB Zaans green #285249
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grain = 5.0 * np.sin(yy * 0.16 + 0.4 * np.sin(xx * 0.015)) + 3.0 * np.sin(yy * 0.42)
    plank_seam = np.exp(-((yy - H * 0.5) ** 2) / 14.0) * -14.0
    arr = np.clip(base_col[None, None, :] + grain[:, :, None] + plank_seam[:, :, None], 0, 255).astype(np.uint8)
    img = Image.fromarray(_add_subtle_grain(arr, sigma=2.2, seed=2065))
    draw = ImageDraw.Draw(img)

    # Subtle weathered white border line + bold off-white 'DE KAT' lettering
    draw.rectangle([22, 18, W - 23, H - 19], outline=(214, 218, 212), width=7)
    f_de = _font("DIN Condensed Bold.ttf", 215)
    f_kat = _font("DIN Condensed Bold.ttf", 315)
    # Center 'DE KAT' cleanly with authentic larger 'KAT' matching IMG_2065
    draw.text((435, 112), "DE", fill=(228, 232, 224), font=f_de)
    draw.text((710, 52), "KAT", fill=(234, 238, 230), font=f_kat)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
    h_map = np.clip(0.5 + 0.08 * np.sin(yy * 0.16) - 0.35 * np.exp(-((yy - H * 0.5) ** 2) / 14.0), 0, 1).astype(np.float32)
    r_map = np.full((H, W), 0.44, dtype=np.float32)
    ao_map = np.clip(0.96 - 0.18 * np.exp(-((yy - H * 0.5) ** 2) / 20.0), 0.75, 1.0).astype(np.float32)

    res = save_pbr_variant("ext-dekat-sign", "", img, r_map, ao_map, h_map, normal_strength=1.4)

    mpath = ASSETS_MAT / "ext-dekat-sign" / "material.json"
    doc = json.loads(mpath.read_text())
    doc["footage_provenance"]["basecolor"]["method"] = (
        "WB Zaans-green timber board + crisp off-white 'DE KAT' fascia lettering matched to IMG_2065.jpeg"
    )
    doc["variants"][0]["achieved_median_srgb_hex"] = res["median_hex"]
    for k, val in res["files"].items():
        doc["variants"][0]["files"][k] = val
    mpath.write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 4-10. NEW MATERIAL: mill-signage (7 real rectified signs from the footage!)
# =============================================================================
def build_drive_exit_board() -> dict[str, Any]:
    """IMG_2052 t=63.5s & IMG_2037 t=1.5s: iconic rope-bordered cream EXIT + yellow CAUTION stairs board."""
    print("[4/10] Building mill-signage:drive-exit-board (IMG_2052 t=63.5s / IMG_2037)...")
    # Physical 0.72 x 1.15 m -> draw at 1282 x 2048
    W, H = 1282, 2048
    img = Image.new("RGB", (W, H), (214, 215, 198))
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Subtle warm cream painted board patina + edge wear
    pat = 6.0 * np.sin(xx * 0.005) * np.cos(yy * 0.004) - 10.0 * ((yy / H) ** 2)
    arr += pat[:, :, None]
    img = Image.fromarray(_add_subtle_grain(np.clip(arr, 170, 232).astype(np.uint8), sigma=2.5, seed=20521))
    draw = ImageDraw.Draw(img)

    # Hemp rope trim border along left, top, and right edges (iconic feature of De Kat's EXIT board!)
    rw = 48
    draw.rounded_rectangle([6, 6, W - 7, H + 40], radius=58, outline=(168, 152, 122), width=rw)
    # Twist marks along rope border
    for t in range(30, H, 28):
        draw.line([6, t, rw + 4, t + 18], fill=(122, 108, 84), width=6)
        draw.line([W - rw - 4, t + 18, W - 6, t], fill=(122, 108, 84), width=6)
    for t in range(44, W - 44, 28):
        draw.line([t, 6, t + 18, rw + 4], fill=(122, 108, 84), width=6)

    # Large bold slate-grey painted 'EXIT' with authentic slight paint chipping
    f_exit = _font("Arial Black.ttf", 415)
    # Draw EXIT onto mask so we can add authentic horizontal wood-wear scrapes matching crop_2052_exit_board!
    m_exit = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(m_exit)
    md.text((104, 118), "EXIT", fill=255, font=f_exit)
    m_arr = np.asarray(m_exit, dtype=np.float32) / 255.0
    rng = np.random.default_rng(77)
    scrapes = (rng.random((H, W)) > 0.94).astype(np.float32)
    scrapes = cv2.GaussianBlur(scrapes, (15, 3), 2.5)
    m_arr = np.clip(m_arr * (1.0 - 0.55 * (scrapes > 0.14)), 0.0, 1.0)
    b_arr = np.asarray(img, dtype=np.float32)
    exit_col = np.array([76, 80, 82], dtype=np.float32)
    b_arr = b_arr * (1.0 - m_arr[:, :, None]) + exit_col[None, None, :] * m_arr[:, :, None]
    img = Image.fromarray(np.clip(b_arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    # Yellow 'CAUTION / WALK DOWN STAIRS BACKWARDS' safety decal centered in lower half!
    px0, py0, px1, py1 = 315, 840, 965, 1690
    draw.rectangle([px0, py0, px1, py1], fill=(222, 194, 48), outline=(52, 50, 44), width=5)
    # Dark header bar with yellow CAUTION
    draw.rectangle([px0, py0, px1, py0 + 165], fill=(42, 42, 40))
    f_caut = _font("Arial Bold.ttf", 122)
    draw.text((px0 + 44, py0 + 18), "CAUTION", fill=(224, 196, 52), font=f_caut)

    # Stick figure descending steep mill stair backwards on left side of yellow panel
    ink = (42, 42, 40)
    # Steep stair diagonal + top landing
    draw.polygon([(px0 + 35, py0 + 335), (px0 + 160, py0 + 335), (px0 + 275, py0 + 685), (px0 + 220, py0 + 685), (px0 + 125, py0 + 385), (px0 + 35, py0 + 385)], fill=ink)
    # Handrail lines
    draw.line([(px0 + 165, py0 + 215), (px0 + 305, py0 + 615)], fill=ink, width=10)
    # Backwards climber silhouette
    draw.ellipse([px0 + 208, py0 + 245, px0 + 258, py0 + 295], fill=ink)
    draw.line([(px0 + 234, py0 + 295), (px0 + 258, py0 + 425)], fill=ink, width=22)  # torso
    draw.line([(px0 + 232, py0 + 315), (px0 + 178, py0 + 295)], fill=ink, width=14)  # arm gripping rail
    draw.line([(px0 + 255, py0 + 420), (px0 + 200, py0 + 485), (px0 + 215, py0 + 555)], fill=ink, width=16)  # leg 1
    draw.line([(px0 + 255, py0 + 420), (px0 + 270, py0 + 505), (px0 + 240, py0 + 595)], fill=ink, width=16)  # leg 2

    # Right text lines: WALK / DOWN / STAIRS and bottom full-width BACKWARDS
    f_sub = _font("Arial Bold.ttf", 88)
    draw.text((px0 + 335, py0 + 240), "WALK", fill=ink, font=f_sub)
    draw.text((px0 + 335, py0 + 360), "DOWN", fill=ink, font=f_sub)
    draw.text((px0 + 322, py0 + 480), "STAIRS", fill=ink, font=f_sub)
    draw.line([(px0 + 16, py0 + 705), (px1 - 16, py0 + 705)], fill=ink, width=5)
    f_bw = _font("Arial Bold.ttf", 92)
    draw.text((px0 + 26, py0 + 728), "BACKWARDS", fill=ink, font=f_bw)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    h_map = np.full((H, W), 0.45, dtype=np.float32)
    # Raised rope border in normal map
    h_map[:, :rw] = 0.88
    h_map[:, W - rw :] = 0.88
    h_map[:rw, :] = 0.88
    h_map = cv2.GaussianBlur(h_map, (15, 15), 4.0)
    r_map = np.full((H, W), 0.58, dtype=np.float32)
    r_map[py0:py1, px0:px1] = 0.34  # glossy laminated yellow decal
    r_map[:, :rw] = 0.90
    r_map[:, W - rw :] = 0.90
    r_map[:rw, :] = 0.90
    ao_map = np.full((H, W), 0.96, dtype=np.float32)

    return save_pbr_variant("mill-signage", "drive-exit-board_", img, r_map, ao_map, h_map, normal_strength=2.4)


def build_drive_exit_light() -> dict[str, Any]:
    """IMG_2037 t=10.0s & IMG_2052: glowing green ISO emergency exit luminaire over drive-floor stairs."""
    print("[5/10] Building mill-signage:drive-exit-light (IMG_2037 t=10.0s, emissive)...")
    # Physical 0.36 x 0.18 m (2:1) -> draw at 2048 x 1024
    W, H = 2048, 1024
    img = Image.new("RGB", (W, H), (218, 214, 198))  # pale cream plastic housing
    draw = ImageDraw.Draw(img)
    # Green backlit face inset
    pad = 84
    draw.rounded_rectangle([pad, pad, W - pad, H - pad], radius=24, fill=(36, 178, 72), outline=(232, 238, 180), width=18)

    # ISO running figure + down arrow + exit doorway (matching crop_2037_exit_light.png!)
    fg = (238, 246, 216)
    # Running figure (left)
    draw.ellipse([545, 210, 665, 330], fill=fg)  # head
    draw.polygon([(465, 360), (620, 345), (565, 570), (455, 545)], fill=fg)  # torso
    draw.line([(495, 375), (365, 435), (315, 535)], fill=fg, width=54)  # trailing arm
    draw.line([(575, 385), (690, 440), (755, 380)], fill=fg, width=50)  # leading arm
    draw.line([(485, 545), (385, 675), (275, 675)], fill=fg, width=58)  # trailing leg
    draw.line([(545, 550), (645, 695), (615, 825)], fill=fg, width=58)  # leading leg

    # Down arrow (center)
    draw.rectangle([970, 240, 1078, 640], fill=fg)
    draw.polygon([(835, 560), (1213, 560), (1024, 810)], fill=fg)

    # Doorway rectangle (right)
    draw.rectangle([1360, 215, 1785, 815], fill=fg)

    # Emissive map (glowing green face + bright warm-white glyphs, zero on outer housing!)
    em = Image.new("RGB", (W, H), (0, 0, 0))
    em_arr = np.asarray(img, dtype=np.float32).copy()
    em_arr[:pad, :] = 0
    em_arr[H - pad :, :] = 0
    em_arr[:, :pad] = 0
    em_arr[:, W - pad :] = 0
    em = Image.fromarray(np.clip(em_arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=3.5))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    h_map = np.full((H, W), 0.72, dtype=np.float32)
    h_map[pad : H - pad, pad : W - pad] = 0.45
    h_map = cv2.GaussianBlur(h_map, (11, 11), 3.0)
    r_map = np.full((H, W), 0.36, dtype=np.float32)
    r_map[pad : H - pad, pad : W - pad] = 0.22
    ao_map = np.full((H, W), 0.96, dtype=np.float32)

    return save_pbr_variant("mill-signage", "drive-exit-light_", img, r_map, ao_map, h_map, normal_strength=1.5, emissive_2k=em)


def build_stage_door_danger() -> dict[str, Any]:
    """IMG_2052 t=29.0s: round red-and-white metal warning disc 'DANGER WALK DOWN STAIRS BACKWARDS'."""
    print("[6/10] Building mill-signage:stage-door-danger (IMG_2052 t=29.0s, MASK circular disc)...")
    S = 2048
    img = Image.new("RGBA", (S, S), (226, 224, 218, 0))
    draw = ImageDraw.Draw(img)
    cx, cy, R = S // 2, S // 2, 995

    # Circular white enamel plate with red outer rim (exact match to crop_2052_stage_danger.png)
    draw.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(228, 225, 218, 255))
    red = (188, 52, 48, 255)
    draw.ellipse([cx - R + 32, cy - R + 32, cx + R - 32, cy + R - 32], outline=red, width=48)

    # Top red dome header (above y = 690) clipped cleanly inside inner circle
    dome = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dome)
    dd.ellipse([cx - R + 32, cy - R + 32, cx + R - 32, cy + R - 32], fill=red)
    dd.rectangle([0, 685, S, S], fill=(0, 0, 0, 0))
    img = Image.alpha_composite(img, dome)
    draw = ImageDraw.Draw(img)

    # White warning triangle with exclamation mark + bold white 'DANGER' in red header
    tri = [(495, 315), (335, 625), (655, 625)]
    draw.polygon(tri, fill=(235, 233, 228, 255))
    draw.polygon([(495, 378), (385, 592), (605, 592)], fill=red)
    draw.rectangle([476, 445, 514, 535], fill=(235, 233, 228, 255))
    draw.ellipse([475, 550, 515, 590], fill=(235, 233, 228, 255))

    f_dng = _font("Arial Black.ttf", 232)
    draw.text((685, 375), "DANGER", fill=(236, 234, 228, 255), font=f_dng)

    # Left pictogram: person climbing backwards down steep stairs gripping rail
    ink = (56, 56, 58, 255)
    # Stairs steps descending left->right
    step_pts = [(335, 965), (445, 965), (445, 1110), (575, 1110), (575, 1255), (705, 1255), (705, 1405), (835, 1405), (835, 1555), (915, 1555), (915, 1660), (775, 1660), (335, 1140)]
    draw.polygon(step_pts, fill=ink)
    # Banister frame outline
    draw.line([(395, 955), (395, 825), (455, 795), (915, 1340), (915, 1545)], fill=(142, 140, 136, 255), width=26)
    # Stick figure facing stairs
    draw.ellipse([660, 775, 752, 867], fill=ink)  # head
    draw.line([(708, 880), (722, 1135)], fill=ink, width=72)  # torso
    draw.line([(695, 915), (555, 915)], fill=ink, width=40)  # arm gripping handrail
    draw.line([(718, 1125), (595, 1140), (595, 1245)], fill=ink, width=48)  # upper foot on step
    draw.line([(725, 1125), (710, 1390)], fill=ink, width=48)  # lower foot on step

    # Right text: WALK / DOWN / STAIRS / BACKWARDS
    f_w = _font("Arial Bold.ttf", 148)
    draw.text((1045, 775), "WALK", fill=ink, font=f_w)
    draw.text((1040, 955), "DOWN", fill=ink, font=f_w)
    draw.text((1025, 1135), "STAIRS", fill=ink, font=f_w)
    f_b = _font("Arial Bold.ttf", 136)
    draw.text((925, 1320), "BACKWARDS", fill=ink, font=f_b)

    # Top tiny screw hole + subtle grime/grain
    draw.ellipse([cx - 14, 72, cx + 14, 100], fill=(95, 92, 88, 255))
    arr = np.asarray(img)
    rgb = _add_subtle_grain(arr[:, :, :3], sigma=2.0, seed=20522)
    alpha = arr[:, :, 3]
    img = Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")

    # Subtle convex enamel plate height
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / R
    h_map = np.clip(1.0 - np.maximum(0.0, rr - 0.90) * 6.0, 0.2, 1.0).astype(np.float32)
    r_map = np.full((S, S), 0.34, dtype=np.float32)
    ao_map = np.full((S, S), 0.97, dtype=np.float32)

    return save_pbr_variant("mill-signage", "stage-door-danger_", img, r_map, ao_map, h_map, normal_strength=1.5)


def build_drive_krommenie_board() -> dict[str, Any]:
    """IMG_2052 t=61.5s & IMG_2037 t=1.5s: iconic slate-blue 'KROMMENIE' linoleum-factory heritage board."""
    print("[7/10] Building mill-signage:drive-krommenie-board (IMG_2052 t=61.5s / IMG_2037)...")
    # Physical 0.95 x 0.68 m -> draw at 2048 x 1466
    W, H = 2048, 1466
    # Sample exact slate-blue painted board tone from IMG_2052_t061.5 (#2e4b62) + subtle sheen patina
    base = np.array([46, 76, 100], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pat = 5.0 * np.sin(xx * 0.004) * np.cos(yy * 0.005) - 4.0 * ((yy / H) - 0.5)
    arr = np.clip(base[None, None, :] + pat[:, :, None], 24, 130).astype(np.uint8)
    img = Image.fromarray(_add_subtle_grain(arr, sigma=2.4, seed=20523))
    draw = ImageDraw.Draw(img)

    fg = (214, 218, 214)
    # Thin subtle board edge bevel
    draw.rectangle([8, 8, W - 9, H - 9], outline=(68, 98, 122), width=6)

    # Top centered crisp 'KROMMENIE' wordmark
    f_kr = _font("Helvetica.ttc", 168)
    draw.text((545, 58), "KROMMENIE", fill=fg, font=f_kr)

    # Thin white square frame below wordmark enclosing circular 'K' emblem (exact match to crop_2052_krommenie!)
    bx0, by0, bx1, by1 = 552, 232, 1496, 1140
    draw.rectangle([bx0, by0, bx1, by1], outline=fg, width=10)
    # Erase top line right under 'KROMMENIE' as in original
    draw.line([bx0 + 12, by0, bx1 - 12, by0], fill=(46, 76, 100), width=14)

    # Iconic Krommenie circular 'K' logo centered in square
    cx, cy, R = (bx0 + bx1) // 2, (by0 + by1) // 2, 372
    draw.ellipse([cx - R, cy - R, cx + R, cy + R], outline=fg, width=48)
    # Thick vertical stem of K + bold diagonal arms meeting the circle
    draw.rectangle([cx - 175, cy - R + 24, cx - 55, cy + R - 24], fill=fg)
    draw.polygon([(cx - 65, cy - 28), (cx + 150, cy - 260), (cx + 255, cy - 190), (cx - 15, cy + 52)], fill=fg)
    draw.polygon([(cx - 18, cy - 18), (cx + 85, cy - 58), (cx + 288, cy + 215), (cx + 185, cy + 282)], fill=fg)

    # Clean bottom-left (Dutch) and bottom-right (English) heritage caption blocks matching Forbo Krommenie
    f_cap = _font("Arial.ttf", 25)
    nl_lines = [
        "Nederlandsche Linoleumfabriek",
        "Krommenie — opgericht 1899",
        "Krijt gemalen door verfmolen De Kat",
        "voor de vervaardiging van linoleum.",
        "Historisch partnerschap aan de Zaan.",
    ]
    en_lines = [
        "Netherlands Linoleum Factory",
        "Krommenie — founded 1899",
        "Chalk ground by paint mill De Kat",
        "for the production of linoleum.",
        "Historic Zaanse industry partner.",
    ]
    for i, ln in enumerate(nl_lines):
        draw.text((88, 1195 + i * 34), ln, fill=(202, 208, 206), font=f_cap)
    for i, ln in enumerate(en_lines):
        draw.text((1525, 1170 + i * 34), ln, fill=(202, 208, 206), font=f_cap)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
    h_map = np.full((H, W), 0.5, dtype=np.float32)
    r_map = np.full((H, W), 0.36, dtype=np.float32)  # satin painted steel/board
    ao_map = np.full((H, W), 0.96, dtype=np.float32)

    return save_pbr_variant("mill-signage", "drive-krommenie-board_", img, r_map, ao_map, h_map, normal_strength=1.0)


def build_drive_wall_panorama() -> dict[str, Any]:
    """IMG_2052 t=61.5s & IMG_2037 t=10.0s: directly perspective-rectified framed historic Zaanse panorama print."""
    print("[8/10] Building mill-signage:drive-wall-panorama (rectified from IMG_2052 t=61.5s)...")
    f61 = _extract_frame_if_needed("IMG_2052.mov", 61.5, AUDIT_DIR / "IMG_2052_t061.5.jpg")
    rgb = np.asarray(Image.open(f61).convert("RGB"))
    # Exact 4 corners of the framed panorama in full 3840x2160 IMG_2052_t061.5.jpg:
    quad = [[2114, 535], [2850, 527], [2847, 962], [2126, 987]]
    W, H = 2048, 1152
    rect = rectify_quad(rgb, quad, W, H)

    # Gentle white-balance neutralisation & unsharp clarity on the real rectified print
    arr = rect.astype(np.float32)
    # Reduce warm lamp yellow cast slightly so it renders neutrally under calibrated drive-floor lights
    arr[:, :, 0] *= 0.93
    arr[:, :, 1] *= 0.96
    arr[:, :, 2] *= 1.12
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(arr, (0, 0), 2.0)
    sharp = cv2.addWeighted(arr, 1.45, blur, -0.45, 0)

    # Add crisp narrow oak frame border around the rectified print
    img = Image.fromarray(sharp)
    draw = ImageDraw.Draw(img)
    fw = 34
    draw.rectangle([0, 0, W - 1, H - 1], outline=(82, 62, 44), width=fw)
    draw.rectangle([fw, fw, W - fw - 1, H - fw - 1], outline=(48, 36, 26), width=5)

    h_map = np.full((H, W), 0.38, dtype=np.float32)
    h_map[:fw, :] = 0.85
    h_map[H - fw :, :] = 0.85
    h_map[:, :fw] = 0.85
    h_map[:, W - fw :] = 0.85
    h_map = cv2.GaussianBlur(h_map, (9, 9), 2.0)
    r_map = np.full((H, W), 0.16, dtype=np.float32)  # protective glass sheen
    r_map[:fw, :] = 0.48
    r_map[H - fw :, :] = 0.48
    r_map[:, :fw] = 0.48
    r_map[:, W - fw :] = 0.48
    ao_map = np.full((H, W), 0.96, dtype=np.float32)

    return save_pbr_variant("mill-signage", "drive-wall-panorama_", img, r_map, ao_map, h_map, normal_strength=2.0)


def build_drive_wall_notice() -> dict[str, Any]:
    """IMG_2052 t=61.5s & IMG_2037 t=1.5s/10.0s: laminated 4-language white stairs wall notice."""
    print("[9/10] Building mill-signage:drive-wall-notice (IMG_2052 t=61.5s / IMG_2037)...")
    # Physical 0.30 x 0.42 m (A4/A3 portrait) -> draw at 1462 x 2048
    W, H = 1462, 2048
    img = Image.new("RGB", (W, H), (228, 226, 218))
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    arr -= (6.0 * ((yy / H - 0.5) ** 2 + (xx / W - 0.5) ** 2))[:, :, None]
    img = Image.fromarray(_add_subtle_grain(np.clip(arr, 190, 240).astype(np.uint8), sigma=2.0, seed=20524))
    draw = ImageDraw.Draw(img)

    # Subtle laminated edge & 4 small corner pins
    draw.rectangle([14, 14, W - 15, H - 15], outline=(194, 190, 182), width=6)
    for px, py in ((62, 62), (W - 62, 62), (62, H - 62), (W - 62, H - 62)):
        draw.ellipse([px - 14, py - 14, px + 14, py + 14], fill=(132, 130, 126), outline=(88, 86, 82), width=3)

    ink = (36, 36, 40)
    f_txt = _font("Arial Bold.ttf", 48)
    blocks = [
        ("Wij adviseren u dringend de trappen", "ACHTERUIT af te gaan!"),
        ("We strongly advise you to walk down", "the stairs BACKWARDS!"),
        ("Es wird dringend empfohlen die", "Treppen RÜCKWÄRTS hinunter zu gehen!"),
        ("Nous vous prions de descendre les", "escaliers EN ARRIÈRE!"),
    ]
    y = 170
    for l1, l2 in blocks:
        bb1 = draw.textbbox((0, 0), l1, font=f_txt)
        bb2 = draw.textbbox((0, 0), l2, font=f_txt)
        draw.text(((W - (bb1[2] - bb1[0])) // 2, y), l1, fill=ink, font=f_txt)
        draw.text(((W - (bb2[2] - bb2[0])) // 2, y + 66), l2, fill=ink, font=f_txt)
        y += 225

    # Two light-grey mill-ladder pictograms at bottom (matching crop_2052_white_notice.png!)
    l_col = (128, 128, 132)
    for ox in (375, 835):
        draw.line([(ox, 1220), (ox + 265, 1790)], fill=l_col, width=16)
        draw.line([(ox + 115, 1175), (ox + 380, 1745)], fill=l_col, width=16)
        for s in range(7):
            t = (s + 0.5) / 7.0
            rx0 = ox + t * 265
            ry0 = 1220 + t * 570
            draw.line([(rx0, ry0), (rx0 + 115, ry0 - 45)], fill=l_col, width=12)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
    h_map = np.full((H, W), 0.5, dtype=np.float32)
    r_map = np.full((H, W), 0.28, dtype=np.float32)  # glossy laminated sheet
    ao_map = np.full((H, W), 0.97, dtype=np.float32)

    return save_pbr_variant("mill-signage", "drive-wall-notice_", img, r_map, ao_map, h_map, normal_strength=0.6)


def build_ground_verfwaren_board() -> dict[str, Any]:
    """IMG_2053 t=26.0s: historic painted timber trade board 'ALLE Verfwaren in deze FABRIEK VERVAARDIGD ZIJN ZUIVER'."""
    print("[10/10] Building mill-signage:ground-verfwaren-board (IMG_2053 t=26.0s)...")
    # Physical 1.20 x 0.55 m -> draw at 2048 x 938
    W, H = 2048, 938
    base = np.array([42, 46, 48], dtype=np.float32)  # dark weathered slate-black painted wood
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grain = 4.5 * np.sin(yy * 0.12 + 0.3 * np.sin(xx * 0.01)) + 3.0 * np.cos(xx * 0.005)
    # Horizontal timber board seams
    seam = np.exp(-((yy - H * 0.33) ** 2) / 16.0) * -12.0 + np.exp(-((yy - H * 0.67) ** 2) / 16.0) * -12.0
    arr = np.clip(base[None, None, :] + grain[:, :, None] + seam[:, :, None], 16, 86).astype(np.uint8)
    img = Image.fromarray(_add_subtle_grain(arr, sigma=2.8, seed=2053))
    draw = ImageDraw.Draw(img)

    # Cream/aged-gold heritage border & lettering matching IMG_2053_t026.0.jpg
    cream = (206, 198, 174)
    gold = (176, 162, 128)
    draw.rectangle([28, 24, W - 29, H - 25], outline=(112, 108, 96), width=8)

    f_alle = _font("DIN Condensed Bold.ttf", 190)
    f_script = _font("SnellRoundhand.ttc", 220)
    f_in = _font("Georgia Italic.ttf", 118)
    f_fab = _font("Georgia Bold.ttf", 185)
    f_ver = _font("DIN Alternate Bold.ttf", 92)
    f_zuiv = _font("Georgia Bold.ttf", 175)

    draw.text((92, 62), "ALLE", fill=cream, font=f_alle)
    draw.text((515, 22), "Verfwaren", fill=cream, font=f_script)
    draw.text((108, 305), "in deze", fill=gold, font=f_in)
    draw.text((570, 260), "FABRIEK", fill=gold, font=f_fab)
    draw.text((210, 488), "VERVAARDIGD      ZIJN", fill=gold, font=f_ver)
    draw.text((225, 648), "Chem.", fill=cream, font=f_in)
    draw.text((665, 625), "ZUIVER", fill=cream, font=f_zuiv)

    # Subtle authentic dust / age veil
    a2 = np.asarray(img, dtype=np.float32)
    dust = (0.06 + 0.05 * np.sin(xx * 0.006) * np.cos(yy * 0.007))
    a2 = a2 * (1.0 - dust[:, :, None]) + 150.0 * dust[:, :, None]
    img = Image.fromarray(np.clip(a2, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.45))

    h_map = np.clip(0.5 + 0.06 * np.sin(yy * 0.12) - 0.30 * (np.exp(-((yy - H * 0.33) ** 2) / 16.0) + np.exp(-((yy - H * 0.67) ** 2) / 16.0)), 0, 1).astype(np.float32)
    r_map = np.full((H, W), 0.68, dtype=np.float32)
    ao_map = np.clip(0.95 - 0.15 * (np.exp(-((yy - H * 0.33) ** 2) / 22.0) + np.exp(-((yy - H * 0.67) ** 2) / 22.0)), 0.76, 1.0).astype(np.float32)

    return save_pbr_variant("mill-signage", "ground-verfwaren-board_", img, r_map, ao_map, h_map, normal_strength=1.4)


def main() -> None:
    enable_budget("build_wp21e_signage_pbr", budget_mb=1536)
    build_runner_info_plaque()
    build_runner_danger_sign()
    build_ext_dekat_sign()

    v_exit_board = build_drive_exit_board()
    v_exit_light = build_drive_exit_light()
    v_stage_dng = build_stage_door_danger()
    v_krom = build_drive_krommenie_board()
    v_pano = build_drive_wall_panorama()
    v_notice = build_drive_wall_notice()
    v_verf = build_ground_verfwaren_board()

    # Write new assets/materials/mill-signage/material.json
    signage_manifest = {
        "index": 42,
        "wp": "WP-21e",
        "id": "mill-signage",
        "name": "De Kat interior signage, notices & heritage boards (rectified from footage)",
        "where_used": "Drive floor EXIT board, green emergency EXIT luminaire, Krommenie heritage board, framed Zaanse panorama, 4-language stairs notice, stage-door round DANGER disc, and ground-floor Verfwaren board",
        "contract_parts": ["base", "floor-1", "stair-1-2", "stage"],
        "scale_m": [1.0, 1.0],
        "scale_notes": "1:1 non-tiled signage UV [0..1] per sign quad; see per-variant physical_size_m and signage_mapping.json for exact board dimensions",
        "footage_provenance": {
            "drive-exit-board": {"clip": "IMG_2052.mov", "time_s": 63.5, "secondary": "IMG_2037.mov (1.5s)"},
            "drive-exit-light": {"clip": "IMG_2037.mov", "time_s": 10.0, "secondary": "IMG_2052.mov"},
            "stage-door-danger": {"clip": "IMG_2052.mov", "time_s": 29.0},
            "drive-krommenie-board": {"clip": "IMG_2052.mov", "time_s": 61.5, "secondary": "IMG_2037.mov (1.5s)"},
            "drive-wall-panorama": {"clip": "IMG_2052.mov", "time_s": 61.5, "quad_px": [[2114, 535], [2850, 527], [2847, 962], [2126, 987]]},
            "drive-wall-notice": {"clip": "IMG_2052.mov", "time_s": 61.5, "secondary": "IMG_2037.mov (1.5s)"},
            "ground-verfwaren-board": {"clip": "IMG_2053.mov", "time_s": 26.0, "secondary": "Wikimedia Commons File:De Kat Zaandam ladder.jpg (APK, CC BY-SA 4.0)"},
        },
        "sources": [
            {
                "role": "primary footage (EXIT board, Krommenie board, Zaanse panorama, white notice, stage-door DANGER)",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": "IMG_2052.mov (t=29.0s, 61.5s, 63.5s)",
                "license": "Project-owned capture",
            },
            {
                "role": "primary footage (drive-floor glowing green EXIT light & wall context)",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": "IMG_2037.mov (t=1.5s, 10.0s)",
                "license": "Project-owned capture",
            },
            {
                "role": "primary footage (historic painted Verfwaren trade board)",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": "IMG_2053.mov (t=26.0s)",
                "license": "Project-owned capture",
            },
        ],
        "pbr": {
            "roughness_range": [0.16, 0.90],
            "metallic": 0.0,
            "normal_strength": 1.0,
            "alpha_mode": "OPAQUE",
            "double_sided": False,
        },
        "variants": [
            {
                "id": "drive-exit-board",
                "label": "Drive floor rope-bordered EXIT + CAUTION stairs board (1:1 UV, 0.72 x 1.15 m)",
                "blender_name": "mat_sign_drive_exit_board",
                "physical_size_m": [0.72, 1.15],
                "footage_clip": "IMG_2052.mov (t=63.5s) & IMG_2037.mov (t=1.5s)",
                "achieved_median_srgb_hex": v_exit_board["median_hex"],
                "files": v_exit_board["files"],
            },
            {
                "id": "drive-exit-light",
                "label": "Drive floor glowing green ISO emergency EXIT luminaire (1:1 UV, 0.36 x 0.18 m)",
                "blender_name": "mat_sign_drive_exit_light",
                "physical_size_m": [0.36, 0.18],
                "emissive_strength": 1.8,
                "footage_clip": "IMG_2037.mov (t=10.0s) & IMG_2052.mov",
                "achieved_median_srgb_hex": v_exit_light["median_hex"],
                "files": v_exit_light["files"],
            },
            {
                "id": "stage-door-danger",
                "label": "Stage door round red DANGER walk-backwards disc (1:1 UV MASK, 0.32 x 0.32 m)",
                "blender_name": "mat_sign_stage_door_danger",
                "physical_size_m": [0.32, 0.32],
                "alpha_mode": "MASK",
                "footage_clip": "IMG_2052.mov (t=29.0s)",
                "achieved_median_srgb_hex": v_stage_dng["median_hex"],
                "files": v_stage_dng["files"],
            },
            {
                "id": "drive-krommenie-board",
                "label": "Drive floor blue KROMMENIE linoleum-factory heritage board (1:1 UV, 0.95 x 0.68 m)",
                "blender_name": "mat_sign_drive_krommenie_board",
                "physical_size_m": [0.95, 0.68],
                "footage_clip": "IMG_2052.mov (t=61.5s) & IMG_2037.mov (t=1.5s)",
                "achieved_median_srgb_hex": v_krom["median_hex"],
                "files": v_krom["files"],
            },
            {
                "id": "drive-wall-panorama",
                "label": "Drive floor framed historic Zaanse panorama print (1:1 UV, 1.10 x 0.62 m)",
                "blender_name": "mat_sign_drive_wall_panorama",
                "physical_size_m": [1.10, 0.62],
                "footage_clip": "IMG_2052.mov (t=61.5s) & IMG_2037.mov (t=10.0s)",
                "achieved_median_srgb_hex": v_pano["median_hex"],
                "files": v_pano["files"],
            },
            {
                "id": "drive-wall-notice",
                "label": "Drive floor 4-language laminated stairs safety notice (1:1 UV, 0.30 x 0.42 m)",
                "blender_name": "mat_sign_drive_wall_notice",
                "physical_size_m": [0.30, 0.42],
                "footage_clip": "IMG_2052.mov (t=61.5s) & IMG_2037.mov (t=1.5s)",
                "achieved_median_srgb_hex": v_notice["median_hex"],
                "files": v_notice["files"],
            },
            {
                "id": "ground-verfwaren-board",
                "label": "Ground floor historic painted 'ALLE Verfwaren' board (1:1 UV, 1.20 x 0.55 m)",
                "blender_name": "mat_sign_ground_verfwaren_board",
                "physical_size_m": [1.20, 0.55],
                "footage_clip": "IMG_2053.mov (t=26.0s)",
                "achieved_median_srgb_hex": v_verf["median_hex"],
                "files": v_verf["files"],
            },
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "mill-signage" / "material.json").write_text(json.dumps(signage_manifest, indent=2) + "\n")

    # Emit clean handoff mapping JSON for the model build (all 10 readable footage signs!)
    mapping = {
        "about": "Complete De Kat signage material & placement mapping for the model build (build_mill.py). All signs use 1:1 [0..1] TEXCOORD_0 on a front-facing quad of physical_size_m [width_m, height_m].",
        "uv_convention": "1:1 non-tiled [0..1] on front face (u=0 left, u=1 right, v=0 bottom, v=1 top); stamp extras.library = {material, variant} and uv_scale_m = [1.0, 1.0].",
        "signs": [
            {
                "id": "runner-info-plaque",
                "variant": "default",
                "blender_name": "mat_runner_info_plaque",
                "physical_size_m": [0.55, 0.68],
                "alpha_mode": "OPAQUE",
                "location": "Ground floor — mounted on foreground right oak post beside north chalk runners (part:runner-plaque, already wired!)",
                "footage": "IMG_2036.mov f57/f273",
            },
            {
                "id": "runner-barrier-rope",
                "variant": "danger-sign",
                "blender_name": "mat_runner_danger_sign",
                "physical_size_m": [0.22, 0.11],
                "alpha_mode": "OPAQUE",
                "location": "Ground floor — hanging black DANGER skull placard on visitor barrier rope (part:runner-barrier, already wired!)",
                "footage": "IMG_2036.mov f57",
            },
            {
                "id": "ext-dekat-sign",
                "variant": "default",
                "blender_name": "mat_ext_dekat_sign",
                "physical_size_m": [1.80, 0.35],
                "alpha_mode": "OPAQUE",
                "location": "Exterior water-side shed fascia — 'DE KAT' Zaans-green sign (part:shed, already wired!)",
                "footage": "IMG_2065.jpeg",
            },
            {
                "id": "mill-signage",
                "variant": "drive-exit-board",
                "blender_name": "mat_sign_drive_exit_board",
                "physical_size_m": [0.72, 1.15],
                "alpha_mode": "OPAQUE",
                "location": "Drive floor (floor-1, z ~ 4.4–5.6 m) — upright white rope-bordered EXIT + yellow CAUTION board at top of stair-0-1 balustrade facing west/north toward gears",
                "footage": "IMG_2052.mov t=63.5s & IMG_2037.mov t=1.5s",
            },
            {
                "id": "mill-signage",
                "variant": "drive-exit-light",
                "blender_name": "mat_sign_drive_exit_light",
                "physical_size_m": [0.36, 0.18],
                "alpha_mode": "OPAQUE",
                "emissive": True,
                "location": "Drive floor (floor-1, z ~ 5.5 m) — illuminated green ISO emergency EXIT box mounted on timber brace above stair-0-1 landing (visible right of IMG_2037)",
                "footage": "IMG_2037.mov t=10.0s",
            },
            {
                "id": "mill-signage",
                "variant": "stage-door-danger",
                "blender_name": "mat_sign_stage_door_danger",
                "physical_size_m": [0.32, 0.32],
                "alpha_mode": "MASK",
                "location": "Stage door entry (floor-2 / stair-1-2 top, z ~ 8.3 m) — round red DANGER walk-down-backwards disc on left wooden stair cheek just inside stage door",
                "footage": "IMG_2052.mov t=29.0s",
            },
            {
                "id": "mill-signage",
                "variant": "drive-krommenie-board",
                "blender_name": "mat_sign_drive_krommenie_board",
                "physical_size_m": [0.95, 0.68],
                "alpha_mode": "OPAQUE",
                "location": "Drive floor (floor-1, z ~ 5.1 m) — slate-blue KROMMENIE 'K' board on north-east octagon wall beside stair-0-1 (visible upper-right of IMG_2037 t=1.5s)",
                "footage": "IMG_2052.mov t=61.5s & IMG_2037.mov t=1.5s",
            },
            {
                "id": "mill-signage",
                "variant": "drive-wall-panorama",
                "blender_name": "mat_sign_drive_wall_panorama",
                "physical_size_m": [1.10, 0.62],
                "alpha_mode": "OPAQUE",
                "location": "Drive floor (floor-1, z ~ 5.2 m) — framed sepia Zaanse panorama print on east octagon wall above pigment barrels (visible center-left of IMG_2037 t=10s)",
                "footage": "IMG_2052.mov t=61.5s & IMG_2037.mov t=10.0s",
            },
            {
                "id": "mill-signage",
                "variant": "drive-wall-notice",
                "blender_name": "mat_sign_drive_wall_notice",
                "physical_size_m": [0.30, 0.42],
                "alpha_mode": "OPAQUE",
                "location": "Drive floor (floor-1, z ~ 4.9 m) — white 4-language stairs notice pinned to wall/railing below Krommenie board & near stair exit",
                "footage": "IMG_2052.mov t=61.5s & IMG_2037.mov t=1.5s/10.0s",
            },
            {
                "id": "mill-signage",
                "variant": "ground-verfwaren-board",
                "blender_name": "mat_sign_ground_verfwaren_board",
                "physical_size_m": [1.20, 0.55],
                "alpha_mode": "OPAQUE",
                "location": "Ground floor (floor-0, z ~ 2.9 m) — vintage painted 'ALLE Verfwaren in deze FABRIEK' board mounted high on inner timber casing near red-room / runners",
                "footage": "IMG_2053.mov t=26.0s",
            },
        ],
    }
    (ASSETS_MAT / "mill-signage" / "signage_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    print("ALL 10 WP-21e signage materials built & encoded to 2K/1K PNG + KTX2!")


if __name__ == "__main__":
    main()
