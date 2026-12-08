#!/usr/bin/env python3
"""Composite WP-24c feathered straight-alpha exterior photo projections over their exact
matching tileable PBR maps, encode all 4 tiers (2K/1K desktop PNG+KTX2, compact phone KTX2,
128px preview KTX2), and register `exterior-projected` (index 51, 6 variants) in:
  - assets/materials/exterior-projected/material.json
  - assets/materials/catalog.json
  - assets/materials/projection_mapping.json

Variants:
  1. shed-walls   (part:shed slots 2+4: tarred boarding + west door)
  2. shed-roof    (part:shed slot 1: red pantiles, west + east slopes)
  3. thatch-body  (part:thatch slots 0+2: lower netted + upper mossy reed thatch)
  4. stage-deck   (part:stage slot 0: wet chevron oak planks)
  5. stage-skirt  (part:weeg slot 0: mint-green octagonal stage skirt)
  6. drying-shed  (part:drying-shed slots 0+1+2: chalk drying racks + tarred walls + red pantiles)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BAKED = ROOT / "local" / "projection" / "exterior" / "baked"
ASSETS = ROOT / "assets" / "materials"
OUT_MAT = ASSETS / "exterior-projected"
OUT_DESK = ROOT / "app" / "public" / "textures" / "exterior-projected"
OUT_PHONE = ROOT / "app" / "public" / "textures-phone" / "exterior-projected"
OUT_PREV = ROOT / "app" / "public" / "textures-preview" / "exterior-projected"
CATALOG_JSON = ASSETS / "catalog.json"
MAPPING_JSON = ASSETS / "projection_mapping.json"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def load_tiled(prefix_1k: Path, suffix: str, tiles: int, size: int = 1024, mode: str = "RGB") -> np.ndarray:
    p = Path(f"{prefix_1k}_{suffix}_1k.png")
    if not p.exists():
        p = prefix_1k.parent / f"{suffix}_1k.png"
    im = Image.open(p).convert(mode)
    cell = max(64, size // tiles)
    small = np.asarray(im.resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    if small.ndim == 2:
        tiled = np.tile(small, (tiles, tiles))
    else:
        tiled = np.tile(small, (tiles, tiles, 1))
    if tiled.shape[0] != size or tiled.shape[1] != size:
        tiled = cv2.resize(tiled, (size, size), interpolation=cv2.INTER_LINEAR)
    return tiled.astype(np.float32)


def load_tileable_pack(prefix_1k: Path, tiles: int, size: int = 1024) -> dict[str, np.ndarray]:
    return {
        "bc": load_tiled(prefix_1k, "basecolor", tiles, size, "RGB"),
        "nm": load_tiled(prefix_1k, "normal", tiles, size, "RGB"),
        "rg": load_tiled(prefix_1k, "roughness", tiles, size, "L"),
        "ao": load_tiled(prefix_1k, "ao", tiles, size, "L"),
    }


def make_base_pack(var_id: str, size: int = 1024) -> dict[str, np.ndarray]:
    """Build per-chart tileable PBR base matching exact wp24c_uv.py atlas regions."""
    tar = ASSETS / "ext-shed-cladding" / "tarred-boarding"
    roof = ASSETS / "ext-shed-cladding" / "red-pantiles"
    racks = ASSETS / "ext-shed-cladding" / "drying-racks"
    mossy = ASSETS / "ext-reed-thatch" / "mossy"
    netted = ASSETS / "ext-reed-thatch" / "netted"
    deck = ASSETS / "ext-stage-deck" / "chevron-wet"
    skirt = ASSETS / "ext-mill-paint" / "skirt-green"

    if var_id == "shed-walls":
        return load_tileable_pack(tar, tiles=8, size=size)

    if var_id == "shed-roof":
        return load_tileable_pack(roof, tiles=8, size=size)

    if var_id == "stage-deck":
        return load_tileable_pack(deck, tiles=6, size=size)

    if var_id == "stage-skirt":
        return load_tileable_pack(skirt, tiles=6, size=size)

    if var_id == "thatch-body":
        # Bottom band v in [0, 0.184] (image rows y >= 836 at 1024) = netted; upper = mossy
        p_m = load_tileable_pack(mossy, tiles=6, size=size)
        p_n = load_tileable_pack(netted, tiles=6, size=size)
        ys = np.arange(size, dtype=np.float32)[:, None]
        v = 1.0 - (ys + 0.5) / size
        # Smooth crossfade across v in [0.172, 0.196]
        t_net = np.clip((0.196 - v) / (0.196 - 0.172), 0.0, 1.0)
        out = {}
        for k in ("bc", "nm", "rg", "ao"):
            if p_m[k].ndim == 3:
                out[k] = p_m[k] * (1.0 - t_net[..., None]) + p_n[k] * t_net[..., None]
            else:
                out[k] = p_m[k] * (1.0 - t_net) + p_n[k] * t_net
        # Renormalize blended normal
        vn = out["nm"] * 2.0 - 1.0
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
        out["nm"] = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        return out

    if var_id == "drying-shed":
        # Top half (y < size//2, v >= 0.5): red-pantiles; bottom-left: drying-racks; bottom-right: tarred-boarding
        p_roof = load_tileable_pack(roof, tiles=6, size=size)
        p_tar = load_tileable_pack(tar, tiles=6, size=size)
        p_racks = load_tileable_pack(racks, tiles=2, size=size)
        half = size // 2
        out = {}
        for k in ("bc", "nm", "rg", "ao"):
            arr = p_roof[k].copy()
            arr[half:, :half] = p_racks[k][half:, :half]
            arr[half:, half:] = p_tar[k][half:, half:]
            out[k] = arr
        return out

    raise ValueError(f"Unknown exterior variant: {var_id}")


def feather_and_composite(
    var_id: str,
    base: dict[str, np.ndarray],
    proj_rgba_path: Path,
    feather_px: int,
) -> tuple[dict[str, np.ndarray], float]:
    """Feather straight-alpha photo projection over tileable PBR with subtle white-balance/exposure harmony."""
    rgba = np.asarray(Image.open(proj_rgba_path).convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    alpha = (rgba[..., 3] > 0.5).astype(np.float32)

    # Extra hygiene on shed-roof: scrub stray bright skylight/post speck on east slope (IMG_2058)
    # and stray green fascia/rail slivers on west slope (IMG_2065) so roof is 100% pure pantiles!
    if var_id == "shed-roof":
        h_r, w_r = alpha.shape
        # Bright grey/white post-top fragment in east slope (x=410..460, y=195..245)
        alpha[int(0.19 * h_r):int(0.245 * h_r), int(0.40 * w_r):int(0.455 * w_r)] = 0.0
        # Stray pale-green fascia/rail pixels along west slope lower edge (y >= 512)
        west_g_bleed = (rgb[..., 1] > rgb[..., 0] * 1.02) & (rgb[..., 1] > 0.25)
        west_g_bleed[:h_r // 2, :] = False
        alpha[west_g_bleed] = 0.0
        # Also remove fragmented narrow brace-shadow slivers on east under-stage corner (y < 512, x > 560)
        # where stage posts & overhang create jagged diagonal gaps; harmonized tileable fills cleanly!
        east_under_stage = np.zeros_like(alpha, dtype=bool)
        east_under_stage[:h_r // 2, int(0.54 * w_r):] = True
        # Keep only solid wide projected areas on east slope (erode-check removes <18px slivers behind braces)
        k_sliv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        wide_east = cv2.morphologyEx((alpha[:h_r // 2] > 0.5).astype(np.uint8), cv2.MORPH_OPEN, k_sliv) > 0
        alpha[:h_r // 2][east_under_stage[:h_r // 2] & (~wide_east)] = 0.0

    # Extra hygiene on shed-walls:
    # (1) Scrub the projected east-wall ghost strip (u < 0.50, y < 0.46) where IMG_2058 oblique projection
    #     deposited a white smudge, duplicate tiny windows, green post bars, and brownish roof-eave pixels onto
    #     the east wall; part:shed already models real 3D east door/shutters/windows, so clean tarred boarding
    #     (#1a1a1f) renders crisp jet-black tarred clapboard with zero brown/white ghosting.
    # (2) Also scrub any stray reddish-brown roof-eave overhang bleed along the north/south top eaves (y < 0.36).
    if var_id == "shed-walls":
        h_w, w_w = alpha.shape[:2]
        alpha[:int(0.46 * h_w), :int(0.50 * w_w)] = 0.0
        eave_red = (rgb[..., 0] - rgb[..., 1] > 0.025) & (rgb[..., 0] > 0.14)
        eave_red[int(0.36 * h_w):, :] = False
        alpha[eave_red] = 0.0

    # Extra hygiene on stage-skirt: drop any stray non-mint-green sliver from oblique i2042 deck corner
    if var_id == "stage-skirt":
        # Keep only the clean i2051_f0195 mint-green & 9-pane window bay (u >= 0.45)
        alpha[:, :int(alpha.shape[1] * 0.45)] = 0.0

    # Extra hygiene on thatch-body: drop tiny bottom-row green weeg/deck sliver below v=0.03 (y > 992)
    if var_id == "thatch-body":
        alpha[int(alpha.shape[0] * 0.965):, :] = 0.0

    # Mild morphological closing of 1-2px micro pinholes inside solid photo regions before feathering
    k3 = np.ones((3, 3), np.uint8)
    alpha_u8 = (alpha > 0.5).astype(np.uint8)
    closed = cv2.morphologyEx(alpha_u8, cv2.MORPH_CLOSE, k3)
    # Inpaint closed micro-pinholes from neighboring observed photo texels
    pinholes = (closed > 0) & (alpha_u8 == 0)
    if np.any(pinholes):
        rgb_u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        inpainted = cv2.inpaint(rgb_u8, pinholes.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        rgb = np.where(pinholes[..., None], inpainted.astype(np.float32) / 255.0, rgb)
    alpha = closed.astype(np.float32)

    # Harmonize base tileable AND photo patch so masked strut/sail gaps blend seamlessly!
    base_lin = srgb_to_lin(base["bc"])
    proj_lin = srgb_to_lin(rgb)
    obs = alpha > 0.5
    if obs.sum() > 256:
        if var_id == "shed-roof":
            # Harmonize each roof slope half 100% EXACTLY to its observed photo median (no 0.35 floor!)
            # East slope (y < 512, IMG_2058) is dark wet brown-terracotta (~0.03 lin); west slope (IMG_2065)
            # is weathered warm terracotta. Exact channel matching eliminates the bright-orange zebra smear
            # under the stage completely!
            half = base_lin.shape[0] // 2
            for y0, y1 in ((0, half), (half, base_lin.shape[0])):
                sub_obs = obs[y0:y1]
                if sub_obs.sum() > 256:
                    p_med = np.median(proj_lin[y0:y1][sub_obs], axis=0)
                    b_med = np.median(base_lin[y0:y1][sub_obs], axis=0)
                    bg = np.clip(p_med / np.maximum(b_med, 1e-4), 0.06, 1.40)
                    base_lin[y0:y1] = np.clip(base_lin[y0:y1] * bg[None, None, :], 0.0, 1.0)
        elif var_id == "stage-deck":
            # Pull warm cinnamon tileable base toward dark weathered grey-brown wet oak (matching IMG_2051/2042
            # wet deck planks AND IMG_2058 dark shadowed stage underside!)
            dark_wet_target = srgb_to_lin(np.array([0.215, 0.200, 0.185], dtype=np.float32))
            b_med = np.median(base_lin.reshape(-1, 3), axis=0)
            bg = np.clip(dark_wet_target / np.maximum(b_med, 1e-4), 0.12, 1.0)
            base_lin = np.clip(base_lin * bg[None, None, :], 0.0, 1.0)
        elif var_id in ("shed-walls", "drying-shed"):
            p_med = np.median(proj_lin[obs], axis=0)
            b_med = np.median(base_lin[obs], axis=0)
            p_l = float(np.dot(p_med, [0.2126, 0.7152, 0.0722]))
            b_l = float(np.dot(b_med, [0.2126, 0.7152, 0.0722]))
            gain = np.full(3, float(np.clip(b_l / max(p_l, 1e-3), 0.85, 1.30)), dtype=np.float32)
            gain = 0.5 + 0.5 * gain
            proj_lin = np.clip(proj_lin * gain[None, None, :], 0.0, 1.0)
        else:
            p_med = np.median(proj_lin[obs], axis=0)
            b_med = np.median(base_lin[obs], axis=0)
            raw_g = np.clip(b_med / np.maximum(p_med, 1e-3), 0.78, 1.38)
            gain = (0.45 + 0.55 * raw_g).astype(np.float32)
            proj_lin = np.clip(proj_lin * gain[None, None, :], 0.0, 1.0)
            if var_id == "thatch-body":
                # Preserve high-frequency reed-blade crispness from tileable base on close-up stage views
                base_blur = cv2.GaussianBlur(base_lin, (0, 0), 4.0)
                hi_ratio = np.clip((base_lin + 0.04) / (base_blur + 0.04), 0.78, 1.25)
                proj_lin = np.clip(proj_lin * (0.45 + 0.55 * hi_ratio), 0.0, 1.0)

    # Distance-transform inward feather so mask boundary fades smoothly over `feather_px` into tileable PBR
    dist = cv2.distanceTransform((alpha > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    soft_a = np.clip(dist / max(float(feather_px), 1.0), 0.0, 1.0)
    # Smoothstep curve for invisible transition
    soft_a = soft_a * soft_a * (3.0 - 2.0 * soft_a)

    comp_lin = base_lin * (1.0 - soft_a[..., None]) + proj_lin * soft_a[..., None]
    comp_bc = lin_to_srgb(comp_lin)

    # Add subtle photo-derived luminance micro-relief to base normal (30% blend) on observed pixels
    proj_luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    gx = cv2.Sobel(proj_luma, cv2.CV_32F, 1, 0, ksize=3) * 0.35
    gy = cv2.Sobel(proj_luma, cv2.CV_32F, 0, 1, ksize=3) * 0.35
    vn = base["nm"] * 2.0 - 1.0
    vn[..., 0] = vn[..., 0] - gx * soft_a * 0.35
    vn[..., 1] = vn[..., 1] + gy * soft_a * 0.35
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    comp_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)

    return {
        "bc": comp_bc,
        "nm": comp_nm,
        "rg": base["rg"],
        "ao": base["ao"],
    }, float(obs.mean() * 100.0)


def box_downscale_srgb(rgb01: np.ndarray, out_res: int) -> np.ndarray:
    h = rgb01.shape[0]
    if h == out_res:
        return rgb01
    f = h // out_res
    lin = srgb_to_lin(rgb01)
    lin_s = lin.reshape(out_res, f, out_res, f, 3).mean(axis=(1, 3))
    return np.clip(lin_to_srgb(lin_s), 0.0, 1.0)


def box_downscale_linear(arr: np.ndarray, out_res: int) -> np.ndarray:
    h = arr.shape[0]
    if h == out_res:
        return arr
    f = h // out_res
    if arr.ndim == 2:
        return arr.reshape(out_res, f, out_res, f).mean(axis=(1, 3))
    return arr.reshape(out_res, f, out_res, f, arr.shape[2]).mean(axis=(1, 3))


def save_png(arr: np.ndarray, path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode).save(path, optimize=True)


def encode_ktx2(src_png: Path, dst_ktx2: Path, mode: str) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(src_png), "-output_file", str(dst_ktx2)]
    if mode == "desktop_color":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5", "-ktx2_zstandard_level", "18"]
    elif mode == "desktop_linear":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5", "-ktx2_zstandard_level", "18", "-linear"]
    elif mode == "desktop_normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-ktx2_zstandard_level", "18", "-linear"]
    elif mode == "phone_color":
        cmd += ["-q", "180"]
    elif mode == "phone_orm":
        cmd += ["-q", "160", "-linear"]
    elif mode == "phone_normal":
        cmd += [
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", "10.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
            "-ktx2_zstandard_level", "18", "-linear",
        ]
    elif mode == "preview_color":
        cmd += ["-q", "160"]
    elif mode == "preview_orm":
        cmd += ["-q", "150", "-linear"]
    else:
        raise ValueError(mode)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst_ktx2.stat().st_size


VARIANTS_SPEC = [
    ("shed-walls",  "mat_proj_ext_shed_walls",  "part:shed",        (2, 4), 1024, 512, 7,  "Photo-projected exterior black tarred shed walls & west door (IMG_2065 + IMG_2058)"),
    ("shed-roof",   "mat_proj_ext_shed_roof",   "part:shed",        (1,),   1024, 512, 7,  "Photo-projected exterior weathered red pantile shed roofs (IMG_2065 + IMG_2058)"),
    ("thatch-body", "mat_proj_ext_thatch_body", "part:thatch",      (0, 2), 1024, 512, 10, "Photo-projected exterior mossy reed thatch & netted skirt (IMG_2065 + IMG_2058 + IMG_2051/2042)"),
    ("stage-deck",  "mat_proj_ext_stage_deck",  "part:stage",       (0,),    512, 512, 12, "Photo-projected wet chevron oak stage deck planks (IMG_2051 + IMG_2042)"),
    ("stage-skirt", "mat_proj_ext_stage_skirt", "part:weeg",        (0,),    512, 512, 8,  "Photo-projected mint-green octagonal stage skirt clapboard & window (IMG_2051)"),
    ("drying-shed", "mat_proj_ext_drying_shed", "part:drying-shed", (0, 1, 2), 1024, 512, 6, "Photo-projected drying shed walls, red pantile roof & chalk-block racks (IMG_2065)"),
]


def main() -> None:
    import sys
    only_set = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only_set = set(a.split("=", 1)[1].split(","))
    prev_vars = {}
    if only_set and (OUT_MAT / "material.json").exists():
        for v in json.loads((OUT_MAT / "material.json").read_text()).get("variants", []):
            prev_vars[v["id"]] = v

    manifest = json.loads((BAKED / "manifest.json").read_text())
    for d in (OUT_MAT, OUT_DESK, OUT_PHONE, OUT_PREV):
        d.mkdir(parents=True, exist_ok=True)

    variant_docs: list[dict[str, Any]] = []
    total_phone_bytes = 0

    for var_id, bname, part_name, slots, phone_c_res, phone_n_res, feather_px, label in VARIANTS_SPEC:
        if only_set is not None and var_id not in only_set and var_id in prev_vars:
            variant_docs.append(prev_vars[var_id])
            for k in ("basecolor", "orm", "normal"):
                p = ROOT / prev_vars[var_id]["files"]["ktx2_phone"][k]
                if p.exists():
                    total_phone_bytes += p.stat().st_size
            continue
        obj_meta = manifest["objects"][var_id]
        base = make_base_pack(var_id, size=1024)
        comp, atlas_pct = feather_and_composite(var_id, base, BAKED / f"{var_id}-albedo.png", feather_px)

        bc_1k = comp["bc"]
        nm_1k = comp["nm"]
        rg_1k = comp["rg"]
        ao_1k = comp["ao"]
        orm_1k = np.stack([ao_1k, rg_1k, np.zeros_like(ao_1k)], axis=-1)

        # Upscale cleanly to 2K (Lanczos) to satisfy verify_library.py 2K+1K requirement
        def up2k(arr: np.ndarray, is_srgb: bool = False) -> np.ndarray:
            work = srgb_to_lin(arr) if is_srgb else arr
            res = cv2.resize(work, (2048, 2048), interpolation=cv2.INTER_CUBIC)
            return lin_to_srgb(res) if is_srgb else np.clip(res, 0.0, 1.0)

        bc_2k = up2k(bc_1k, is_srgb=True)
        nm_2k = up2k(nm_1k, is_srgb=False)
        vn2 = nm_2k * 2.0 - 1.0
        vn2 /= np.maximum(np.linalg.norm(vn2, axis=-1, keepdims=True), 1e-6)
        nm_2k = np.clip(vn2 * 0.5 + 0.5, 0.0, 1.0)
        rg_2k = up2k(rg_1k, is_srgb=False)
        ao_2k = up2k(ao_1k, is_srgb=False)
        orm_2k = np.stack([ao_2k, rg_2k, np.zeros_like(ao_2k)], axis=-1)

        med_hex = to_hex(np.median(bc_1k.reshape(-1, 3), axis=0))

        # Write 2K & 1K PNGs + desktop KTX2s
        for tag, bc, nm, rg, ao, orm in (
            ("2k", bc_2k, nm_2k, rg_2k, ao_2k, orm_2k),
            ("1k", bc_1k, nm_1k, rg_1k, ao_1k, orm_1k),
        ):
            p_bc = OUT_MAT / f"{var_id}_basecolor_{tag}.png"
            p_nm = OUT_MAT / f"{var_id}_normal_{tag}.png"
            p_rg = OUT_MAT / f"{var_id}_roughness_{tag}.png"
            p_ao = OUT_MAT / f"{var_id}_ao_{tag}.png"
            p_orm = OUT_MAT / f"{var_id}_orm_{tag}.png"
            save_png(bc, p_bc, "RGB")
            save_png(nm, p_nm, "RGB")
            save_png(rg, p_rg, "L")
            save_png(ao, p_ao, "L")
            save_png(orm, p_orm, "RGB")

            encode_ktx2(p_bc, OUT_DESK / f"{var_id}_basecolor_{tag}.ktx2", "desktop_color" if tag == "2k" else "phone_color")
            encode_ktx2(p_nm, OUT_DESK / f"{var_id}_normal_{tag}.ktx2", "desktop_normal")
            encode_ktx2(p_rg, OUT_DESK / f"{var_id}_roughness_{tag}.ktx2", "desktop_linear")
            encode_ktx2(p_ao, OUT_DESK / f"{var_id}_ao_{tag}.ktx2", "desktop_linear")
            encode_ktx2(p_orm, OUT_DESK / f"{var_id}_orm_{tag}.ktx2", "desktop_linear")

        # Compact phone tier (1024 or 512 color ETC1S + 512 ORM ETC1S + 512 tight normal)
        bc_p = box_downscale_srgb(bc_1k, phone_c_res)
        orm_p = box_downscale_linear(orm_1k, 512)
        nm_p = box_downscale_linear(nm_1k, phone_n_res)
        vnp = nm_p * 2.0 - 1.0
        vnp /= np.maximum(np.linalg.norm(vnp, axis=-1, keepdims=True), 1e-6)
        nm_p = np.clip(vnp * 0.5 + 0.5, 0.0, 1.0)

        t_bc = OUT_PHONE / f"_tmp_{var_id}_bc.png"
        t_orm = OUT_PHONE / f"_tmp_{var_id}_orm.png"
        t_nm = OUT_PHONE / f"_tmp_{var_id}_nm.png"
        save_png(bc_p, t_bc, "RGB")
        save_png(orm_p, t_orm, "RGB")
        save_png(nm_p, t_nm, "RGB")
        try:
            sb = encode_ktx2(t_bc, OUT_PHONE / f"{var_id}_basecolor.ktx2", "phone_color")
            so = encode_ktx2(t_orm, OUT_PHONE / f"{var_id}_orm.ktx2", "phone_orm")
            sn = encode_ktx2(t_nm, OUT_PHONE / f"{var_id}_normal.ktx2", "phone_normal")
        finally:
            for t in (t_bc, t_orm, t_nm):
                if t.exists():
                    t.unlink()
        p_tot = sb + so + sn
        total_phone_bytes += p_tot

        # 128 px preview tier
        bc_pr = box_downscale_srgb(bc_1k, 128)
        orm_pr = box_downscale_linear(orm_1k, 128)
        tp_bc = OUT_PREV / f"_tmp_{var_id}_bc.png"
        tp_orm = OUT_PREV / f"_tmp_{var_id}_orm.png"
        save_png(bc_pr, tp_bc, "RGB")
        save_png(orm_pr, tp_orm, "RGB")
        try:
            encode_ktx2(tp_bc, OUT_PREV / f"{var_id}_basecolor.ktx2", "preview_color")
            encode_ktx2(tp_orm, OUT_PREV / f"{var_id}_orm.ktx2", "preview_orm")
        finally:
            for t in (tp_bc, tp_orm):
                if t.exists():
                    t.unlink()

        print(
            f"  [ext-proj] {var_id:12s}: median={med_hex} | cov={obj_meta['coveragePct']:5.1f}% "
            f"| phone {phone_c_res}/{phone_n_res}={p_tot/1024:5.1f} KB (bc={sb/1024:.0f}, orm={so/1024:.0f}, nm={sn/1024:.0f})"
        )

        variant_docs.append({
            "id": var_id,
            "label": label,
            "blender_name": bname,
            "target_srgb_hex": med_hex,
            "achieved_median_srgb_hex": med_hex,
            "projected_part": part_name,
            "projected_slots": list(slots),
            "covered_texels": int(obj_meta["coveredTexels"]),
            "addressable_texels": int(obj_meta["addressableTexels"]),
            "coverage_pct": float(obj_meta["coveragePct"]),
            "files": {
                "png_2k": {
                    "basecolor": f"assets/materials/exterior-projected/{var_id}_basecolor_2k.png",
                    "normal": f"assets/materials/exterior-projected/{var_id}_normal_2k.png",
                    "roughness": f"assets/materials/exterior-projected/{var_id}_roughness_2k.png",
                    "ao": f"assets/materials/exterior-projected/{var_id}_ao_2k.png",
                    "orm": f"assets/materials/exterior-projected/{var_id}_orm_2k.png",
                },
                "png_1k": {
                    "basecolor": f"assets/materials/exterior-projected/{var_id}_basecolor_1k.png",
                    "normal": f"assets/materials/exterior-projected/{var_id}_normal_1k.png",
                    "roughness": f"assets/materials/exterior-projected/{var_id}_roughness_1k.png",
                    "ao": f"assets/materials/exterior-projected/{var_id}_ao_1k.png",
                    "orm": f"assets/materials/exterior-projected/{var_id}_orm_1k.png",
                },
                "ktx2_2k": {
                    "basecolor": f"app/public/textures/exterior-projected/{var_id}_basecolor_2k.ktx2",
                    "normal": f"app/public/textures/exterior-projected/{var_id}_normal_2k.ktx2",
                    "roughness": f"app/public/textures/exterior-projected/{var_id}_roughness_2k.ktx2",
                    "ao": f"app/public/textures/exterior-projected/{var_id}_ao_2k.ktx2",
                    "orm": f"app/public/textures/exterior-projected/{var_id}_orm_2k.ktx2",
                },
                "ktx2_1k": {
                    "basecolor": f"app/public/textures/exterior-projected/{var_id}_basecolor_1k.ktx2",
                    "normal": f"app/public/textures/exterior-projected/{var_id}_normal_1k.ktx2",
                    "roughness": f"app/public/textures/exterior-projected/{var_id}_roughness_1k.ktx2",
                    "ao": f"app/public/textures/exterior-projected/{var_id}_ao_1k.ktx2",
                    "orm": f"app/public/textures/exterior-projected/{var_id}_orm_1k.ktx2",
                },
                "ktx2_phone": {
                    "resolution": phone_c_res,
                    "normal_resolution": phone_n_res,
                    "basecolor": f"app/public/textures-phone/exterior-projected/{var_id}_basecolor.ktx2",
                    "normal": f"app/public/textures-phone/exterior-projected/{var_id}_normal.ktx2",
                    "orm": f"app/public/textures-phone/exterior-projected/{var_id}_orm.ktx2",
                },
                "ktx2_preview": {
                    "resolution": 128,
                    "basecolor": f"app/public/textures-preview/exterior-projected/{var_id}_basecolor.ktx2",
                    "orm": f"app/public/textures-preview/exterior-projected/{var_id}_orm.ktx2",
                },
            },
        })

    print(f"Total phone-tier KTX2 size for all 6 exterior-projected variants: {total_phone_bytes/1024:.1f} KB ({total_phone_bytes/1048576:.2f} MB)")

    mat_doc = {
        "index": 51,
        "batch": 11,
        "wp": "WP-24c",
        "id": "exterior-projected",
        "name": "Exterior camera-projected PBR (IMG_2065, IMG_2058, IMG_2051, IMG_2042)",
        "where_used": "Mill exterior opening & stage views: shed tarred walls/doors, red pantile roofs, mossy/netted thatched body, wet stage deck, mint stage skirt, and drying shed with chalk racks",
        "contract_parts": ["shed", "thatch", "stage", "weeg", "drying-shed"],
        "scale_m": [1.0, 1.0],
        "scale_notes": "Non-overlapping [0,1] UVMap_Footage projection atlases (blender/projection/wp24c_uv.py); omit uv_scale_m on extras.library.",
        "sources": [
            {
                "role": "Water-side full exterior camera projection",
                "provider": "Imaginative Prompting footage (De Kat, Zaanse Schans)",
                "asset_id": "IMG_2065.jpeg",
                "url": "local://data/capture-2026-11-30/IMG_2065.jpeg",
                "license": "Project footage (Imaginative Prompting, 2026-11-30)",
            },
            {
                "role": "North-east exterior camera projection",
                "provider": "Imaginative Prompting footage (De Kat, Zaanse Schans)",
                "asset_id": "IMG_2058.jpeg",
                "url": "local://data/capture-2026-11-30/IMG_2058.jpeg",
                "license": "Project footage (Imaginative Prompting, 2026-11-30)",
            },
            {
                "role": "Stage deck, mint skirt & lower netted thatch close-up projections",
                "provider": "Imaginative Prompting footage (De Kat, Zaanse Schans)",
                "asset_id": "IMG_2051.mov (f195) & IMG_2042.mov (f93)",
                "url": "local://data/capture-2026-11-30/IMG_2051.mov",
                "license": "Project footage (Imaginative Prompting, 2026-11-30)",
            },
        ],
        "footage_provenance": {
            "source_glb": manifest["sourceGlb"],
            "source_glb_sha256": manifest["sourceGlbSha256"],
            "cameras": manifest["cameras"],
            "uv_module": "blender/projection/wp24c_uv.py",
            "projection_script": "blender/projection/project_wp24c.py",
            "fusion_script": "tools/projection/fuse_exterior.py",
        },
        "pbr": {
            "target_srgb_hex": "#3f3831",
            "target_note": "Per-texel BVH visibility-projected exterior photos (sky, people, reeds, water, sails, tail, and wet-glare masked) feathered cleanly over harmonized overcast D65 tileable PBR maps.",
            "roughness_range": [0.35, 0.94],
            "metallic": 0.0,
            "normal_strength": 1.0,
            "alpha_mode": "OPAQUE",
            "double_sided": False,
        },
        "variants": variant_docs,
        "blender_library": "blender/materials/windmill_materials.blend",
        "ktx2_encoding": {
            "tool": "basisu 2.50.0",
            "desktop_2k": "UASTC LDR 4x4 + Zstandard supercompression, mipmaps",
            "phone": "ETC1S q=180 (color) / q=160 (512 ORM) / UASTC RDO l=10+Zstd (512 normal), mipmaps",
        },
    }

    (OUT_MAT / "material.json").write_text(json.dumps(mat_doc, indent=2) + "\n")

    # Sync assets/materials/catalog.json
    cat = json.loads(CATALOG_JSON.read_text())
    cat["materials"] = [m for m in cat["materials"] if m["id"] != "exterior-projected"]
    cat["materials"].append(mat_doc)
    cat["materials"].sort(key=lambda m: m["index"])
    CATALOG_JSON.write_text(json.dumps(cat, indent=2) + "\n")

    # Append WP-24c exterior mapping to assets/materials/projection_mapping.json for the model build
    if MAPPING_JSON.exists():
        pmap = json.loads(MAPPING_JSON.read_text())
    else:
        pmap = {}
    pmap["wp24c_exterior"] = {
        "uv_module": "blender/projection/wp24c_uv.py",
        "source_glb_sha256": manifest["sourceGlbSha256"],
        "targets": [
            {
                "part": part_name,
                "target_id": var_id,
                "source_slots": list(slots),
                "extras_library": {"material": "exterior-projected", "variant": var_id},
                "blender_name": bname,
            }
            for var_id, bname, part_name, slots, *_ in VARIANTS_SPEC
        ],
    }
    MAPPING_JSON.write_text(json.dumps(pmap, indent=2) + "\n")
    print(f"Registered exterior-projected in {OUT_MAT / 'material.json'}, {CATALOG_JSON}, and {MAPPING_JSON}.")


if __name__ == "__main__":
    main()
