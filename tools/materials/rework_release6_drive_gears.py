#!/usr/bin/env python3
"""Release 6 Area (1): Drive-floor gears & shafts on footage-derived tileables + 3D-geometry wear,
grease, and chalk dust calibrated region-by-region to IMG_2037 frames.

Eliminates ALL smeared camera-projection artifacts on `drive-projected` (`stone-wheel-s`,
`stone-wheel-n`, `lower-wallower`, `lantern`, `cam-wheel`, `upright-shaft`) while bringing
every gear's warm Dutch oak colour, chalk-dusted horizontal ledges, and tallow-greased cog/stave
wear directly to IMG_2037. Also calibrates `drive-upright-shaft` (spindle-s/n), `drive-oak-gears`,
`drive-iron-bands`, and `mill-props:apron-yellow` across all 4 KTX2 tiers.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
import register_exterior_projected as reg_ext  # noqa: E402

ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"
PHONE = ROOT / "app" / "public" / "textures-phone"
PREVIEW = ROOT / "app" / "public" / "textures-preview"
GLB_PATH = ROOT / "blender" / "out" / "mill-grey.glb"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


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
    if acc.get("normalized", False):
        if acc["componentType"] == 5120:
            arr = np.maximum(arr / 127.0, -1.0)
        elif acc["componentType"] == 5121:
            arr = arr / 255.0
        elif acc["componentType"] == 5122:
            arr = np.maximum(arr / 32767.0, -1.0)
        elif acc["componentType"] == 5123:
            arr = arr / 65535.0
    return arr.reshape(acc["count"], cnt) if cnt > 1 else arr


def tileable_fbm(size: int, seed: int, bands: list[tuple[float, float, float]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None].astype(np.float32) * size
    fx = np.fft.fftfreq(size)[None, :].astype(np.float32) * size
    acc = np.zeros((size, size), dtype=np.float32)
    for sx, sy, w in bands:
        k2 = (fx / max(sx, 1e-3)) ** 2 + (fy / max(sy, 1e-3)) ** 2
        spec = np.exp(-0.5 * k2) * np.where((fx == 0) & (fy == 0), 0.0, 1.0)
        ph = rng.uniform(0.0, math.tau, (size, size)).astype(np.float32)
        f = np.fft.ifft2(spec * (np.cos(ph) + 1j * np.sin(ph))).real.astype(np.float32)
        f = (f - f.mean()) / max(float(f.std()), 1e-6)
        acc += w * f
    acc = (acc - acc.mean()) / max(float(acc.std()), 1e-6)
    return acc


def load_tiled_wood(src_dir: Path, prefix: str, tiles: int, size: int = 1024, rotate_90: bool = False) -> dict[str, np.ndarray]:
    out = {}
    for ch, mode in (("basecolor", "RGB"), ("normal", "RGB"), ("roughness", "L"), ("ao", "L")):
        p = src_dir / f"{prefix}{ch}_1k.png"
        im = Image.open(p).convert(mode)
        if rotate_90:
            im = im.transpose(Image.Transpose.ROTATE_90)
        cell = max(64, size // tiles)
        small = np.asarray(im.resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        tiled = np.tile(small, (tiles, tiles) if small.ndim == 2 else (tiles, tiles, 1))
        if tiled.shape[0] != size or tiled.shape[1] != size:
            tiled = cv2.resize(tiled, (size, size), interpolation=cv2.INTER_LINEAR)
        if ch == "normal" and rotate_90:
            # Rotate tangent normal X/Y by 90 deg CCW: (nx, ny) -> (-ny, nx)
            vn = tiled * 2.0 - 1.0
            nx, ny, nz = vn[..., 0].copy(), vn[..., 1].copy(), vn[..., 2].copy()
            vn[..., 0], vn[..., 1], vn[..., 2] = -ny, nx, nz
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            tiled = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        out[ch] = tiled.astype(np.float32)
    return out


def bleed_channels(arr: np.ndarray, valid: np.ndarray, iters: int = 24) -> np.ndarray:
    out = arr.copy()
    m = valid.copy()
    fill = np.median(out[m], axis=0) if np.any(m) else np.zeros(arr.shape[-1], dtype=np.float32)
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


def rasterize_gear_geom(gltf: dict[str, Any], bin_data: bytes, var_id: str, size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize 3D mesh attributes `(ny, r_norm, y_norm)` into UV0 (`size x size`) for a `drive-projected` gear.

    Returns `(geom_map[H,W,3], valid[H,W])`:
      - ch0: `ny` in [-1, 1] (upward normal -> chalk dust on horizontal top ledges!)
      - ch1: `r_norm` in [0, 1] (normalized radial distance from wheel/shaft axis -> cog/rim wear!)
      - ch2: `y_norm` in [0, 1] (normalized height along axis -> vertical lantern/shaft wear band!)
    """
    mats = gltf["materials"]
    all_pos, all_nrm, all_uv0, all_tris = [], [], [], []
    v_off = 0
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        for p in gltf["meshes"][node["mesh"]]["primitives"]:
            lib = mats[p["material"]].get("extras", {}).get("library", {})
            if lib.get("material") != "drive-projected" or lib.get("variant") != var_id:
                continue
            pos = get_acc(gltf, bin_data, p["attributes"]["POSITION"])
            nrm = get_acc(gltf, bin_data, p["attributes"]["NORMAL"])
            nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
            uv0 = get_acc(gltf, bin_data, p["attributes"]["TEXCOORD_0"])
            tris = get_acc(gltf, bin_data, p["indices"]).astype(np.int64).reshape(-1, 3)
            all_pos.append(pos)
            all_nrm.append(nrm)
            all_uv0.append(uv0)
            all_tris.append(tris + v_off)
            v_off += len(pos)

    if not all_pos:
        return np.zeros((size, size, 3), dtype=np.float32), np.zeros((size, size), dtype=bool)

    pos = np.vstack(all_pos)
    nrm = np.vstack(all_nrm)
    uv0 = np.vstack(all_uv0)
    tris = np.vstack(all_tris)

    # Center in object/local space (glTF Y-up: Y is vertical shaft axis for horizontal wheels; cam-wheel is vertical disc!)
    ctr = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    d = pos - ctr[None, :]
    if var_id == "cam-wheel":
        # Vertical disc rotating around horizontal camshaft -> radius in the wheel plane (2 largest bbox axes!)
        spans = pos.max(axis=0) - pos.min(axis=0)
        ax_thin = int(np.argmin(spans))
        plane_axes = [a for a in (0, 1, 2) if a != ax_thin]
        r = np.sqrt(d[:, plane_axes[0]] ** 2 + d[:, plane_axes[1]] ** 2)
    else:
        # Horizontal wheel or vertical shaft -> radial distance in XZ plane!
        r = np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2)
    r_max = max(float(np.percentile(r, 99.5)), 1e-4)
    r_norm = np.clip(r / r_max, 0.0, 1.0)
    y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
    y_norm = np.clip((pos[:, 1] - y_min) / max(y_max - y_min, 1e-4), 0.0, 1.0)
    attrs = np.stack([nrm[:, 1], r_norm, y_norm], axis=-1).astype(np.float32)

    gbuf = np.zeros((size, size, 3), dtype=np.float32)
    wbuf = np.zeros((size, size), dtype=np.float32)

    for i0, i1, i2 in tris:
        p0 = uv0[i0] * (size - 1)
        p1 = uv0[i1] * (size - 1)
        p2 = uv0[i2] * (size - 1)
        x_min = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x_max = min(size - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y_min_px = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y_max_px = min(size - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x_min > x_max or y_min_px > y_max_px:
            continue
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :]
        ys = np.arange(y_min_px, y_max_px + 1, dtype=np.float32)[:, None]
        w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) * inv_d
        w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        wy, wx = np.where(inside)
        b0, b1, b2 = w0[wy, wx, None], w1[wy, wx, None], w2[wy, wx, None]
        val = b0 * attrs[i0] + b1 * attrs[i1] + b2 * attrs[i2]
        gy = y_min_px + wy
        gx = x_min + wx
        gbuf[gy, gx] += val
        wbuf[gy, gx] += 1.0

    valid = wbuf > 0.5
    if np.any(valid):
        gbuf[valid] /= wbuf[valid, None]
        gbuf = bleed_channels(gbuf, valid, iters=20)
    return gbuf, valid


def recolor_wood(bc: np.ndarray, target_hex: str, contrast: float = 1.0) -> np.ndarray:
    """Shift tileable oak basecolor cleanly in linear space to `target_hex` while preserving crisp wood grain."""
    t_rgb = np.array([int(target_hex[i:i + 2], 16) / 255.0 for i in (1, 3, 5)], dtype=np.float32)
    t_lin = srgb_to_lin(t_rgb)
    b_lin = srgb_to_lin(bc)
    b_med = np.median(b_lin.reshape(-1, 3), axis=0)
    rel = b_lin / np.maximum(b_med[None, None, :], 1e-4)
    if contrast != 1.0:
        rel = np.power(np.clip(rel, 0.05, 4.0), contrast)
    out_lin = np.clip(t_lin[None, None, :] * rel, 0.005, 0.92)
    return lin_to_srgb(out_lin).astype(np.float32)


def build_drive_gear_atlas(
    var_id: str,
    gmap: np.ndarray,
    wood_warm: dict[str, np.ndarray],
    wood_pale: dict[str, np.ndarray],
    wood_vert: dict[str, np.ndarray],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a clean, zero-smear, footage-derived gear atlas with 3D-geometry-masked wear, grease & chalk dust."""
    S = 1024
    ny = gmap[..., 0]
    rn = gmap[..., 1]
    yn = gmap[..., 2]

    # Organic uneven wear & chalk-drift modulation (low + medium frequency, never noisy speckle)
    drift = np.clip(0.5 + 0.28 * tileable_fbm(S, seed, [(3.0, 3.0, 0.65), (8.0, 8.0, 0.35)]), 0.0, 1.0)
    grime_n = np.clip(0.5 + 0.30 * tileable_fbm(S, seed + 17, [(5.0, 5.0, 0.55), (14.0, 14.0, 0.45)]), 0.0, 1.0)

    chalk_col = np.array([0.765, 0.715, 0.645], dtype=np.float32)[None, None, :]  # warm champagne-ochre mill chalk dust
    grease_col = np.array([0.235, 0.160, 0.105], dtype=np.float32)[None, None, :]  # dark tallow/beeswax cog grease

    if var_id in ("stone-wheel-s", "stone-wheel-n"):
        # Big horizontal overhead crown wheels (IMG_2037 upper right & upper left):
        # Rich aged warm golden-chestnut Dutch oak rim & cogs, deep walnut-oak underside,
        # tallow grease root band around cog shoulder, and subtle powdery chalk dust on top horizontal ledges!
        rim_w = np.clip((rn - 0.68) / 0.18, 0.0, 1.0)
        cog_root = np.exp(-((rn - 0.87) / 0.055) ** 2) * (0.55 + 0.45 * grime_n)
        up_dust = np.clip((ny - 0.48) / 0.38, 0.0, 1.0) * (0.10 + 0.14 * drift)
        under_w = np.clip((-ny - 0.22) / 0.48, 0.0, 1.0)

        if var_id == "stone-wheel-s":
            bc_rim = recolor_wood(wood_warm["basecolor"], "#885b33", contrast=1.10)
            bc_body = recolor_wood(wood_warm["basecolor"], "#674427", contrast=1.08)
        else:
            bc_rim = recolor_wood(wood_warm["basecolor"], "#6d4829", contrast=1.08)
            bc_body = recolor_wood(wood_warm["basecolor"], "#52351e", contrast=1.06)
        bc = bc_body * (1.0 - rim_w[..., None]) + bc_rim * rim_w[..., None]
        # Deep warm chocolate-oak shadow tone on underside while keeping wood grain crisp
        bc = bc * (1.0 - 0.28 * under_w[..., None])
        # Tallow grease & iron-peg grime right along cog root ring (real wear!)
        bc = bc * (1.0 - 0.42 * cog_root[..., None]) + grease_col * (0.42 * cog_root[..., None])
        # Subtle powdery chalk dust settled on upward-facing rim & cross-arm ledges
        bc = bc * (1.0 - up_dust[..., None]) + chalk_col * up_dust[..., None]

        nm = wood_warm["normal"]
        # Burnished slightly smoother oak on meshing outer cogs (r > 0.86), matte chalk-dusted tops
        rg = np.clip(wood_warm["roughness"] * 0.90 - 0.18 * np.clip((rn - 0.86) / 0.12, 0.0, 1.0) + 0.10 * up_dust, 0.54, 0.94)
        ao = np.clip(0.82 + 0.18 * wood_warm["ao"] - 0.12 * cog_root, 0.68, 1.0)

    elif var_id == "lower-wallower":
        # Mid-left horizontal pinion above cam-wheel (IMG_2037 center-left):
        # Warm chalk-dusted taupe-oak (#826e58), gentle powdery chalk on top flange, warm rubbed oak & grease at cog roots!
        up_dust = np.clip((ny - 0.42) / 0.42, 0.0, 1.0) * (0.16 + 0.18 * drift)
        cog_grime = np.clip((rn - 0.76) / 0.20, 0.0, 1.0) * (0.24 + 0.24 * grime_n)
        bc = recolor_wood(wood_warm["basecolor"], "#806b54", contrast=0.98)
        bc = bc * (1.0 - cog_grime[..., None]) + grease_col * (0.58 * cog_grime[..., None])
        bc = bc * (1.0 - up_dust[..., None]) + chalk_col * up_dust[..., None]
        nm = wood_warm["normal"]
        rg = np.clip(0.84 - 0.16 * cog_grime + 0.08 * up_dust, 0.62, 0.95)
        ao = np.clip(0.84 + 0.16 * wood_warm["ao"] - 0.10 * cog_grime, 0.72, 1.0)

    elif var_id == "lantern":
        # Center-left vertical caged stave pinion (IMG_2037 center-left):
        # Rich warm weathered golden-umber oak staves & rings (#845e3c),
        # dark tallow meshing wear across mid-stave waist (yn ~ 0.35..0.65), gentle chalk on top flange!
        waist_wear = np.exp(-((yn - 0.50) / 0.22) ** 2) * (1.0 - np.abs(ny)) * (0.36 + 0.34 * grime_n)
        up_dust = np.clip((ny - 0.45) / 0.38, 0.0, 1.0) * (0.14 + 0.16 * drift)
        bc = recolor_wood(wood_vert["basecolor"], "#88603c", contrast=1.06)
        bc = bc * (1.0 - 0.40 * waist_wear[..., None]) + grease_col * (0.40 * waist_wear[..., None])
        bc = bc * (1.0 - up_dust[..., None]) + chalk_col * up_dust[..., None]
        nm = wood_vert["normal"]
        rg = np.clip(0.80 - 0.22 * waist_wear + 0.10 * up_dust, 0.52, 0.95)
        ao = np.clip(0.84 + 0.16 * wood_vert["ao"] - 0.10 * waist_wear, 0.70, 1.0)

    elif var_id == "cam-wheel":
        # Foreground vertical gear (IMG_2037 bottom-left):
        # Warm dusty taupe-tan chalk-coated oak (#8a7a68) — warm aged oak showing through chalk veil,
        # rich dark tallow/grease wear at outer cog roots & timber joints!
        cog_zone = np.clip((rn - 0.78) / 0.18, 0.0, 1.0)
        cog_grime = np.exp(-((rn - 0.82) / 0.070) ** 2) * (0.36 + 0.38 * grime_n)
        dust_veil = np.clip(0.18 + 0.24 * drift + 0.14 * np.clip(ny, 0.0, 1.0) - 0.20 * cog_zone, 0.06, 0.50)

        bc_base = recolor_wood(wood_pale["basecolor"], "#887764", contrast=1.00)
        bc_cog = recolor_wood(wood_warm["basecolor"], "#785f46", contrast=1.06)
        bc = bc_base * (1.0 - 0.65 * cog_zone[..., None]) + bc_cog * (0.65 * cog_zone[..., None])
        bc = bc * (1.0 - 0.40 * cog_grime[..., None]) + grease_col * (0.40 * cog_grime[..., None])
        bc = bc * (1.0 - dust_veil[..., None]) + chalk_col * dust_veil[..., None]
        nm = wood_pale["normal"]
        rg = np.clip(0.86 + 0.07 * dust_veil - 0.18 * cog_zone, 0.64, 0.96)
        ao = np.clip(0.84 + 0.16 * wood_pale["ao"] - 0.12 * cog_grime, 0.70, 1.0)

    elif var_id == "upright-shaft":
        # Central vertical octagonal oak shaft (IMG_2037 upper center-left):
        # Rich aged warm dark-honey oak (#654830) with light mill dust!
        dust_veil = np.clip(0.05 + 0.10 * drift + 0.08 * np.clip(ny, 0.0, 1.0), 0.02, 0.20)
        bc = recolor_wood(wood_vert["basecolor"], "#674930", contrast=1.04)
        bc = bc * (1.0 - dust_veil[..., None]) + chalk_col * dust_veil[..., None]
        nm = wood_vert["normal"]
        rg = np.clip(0.84 + 0.08 * dust_veil, 0.76, 0.95)
        ao = np.clip(0.84 + 0.16 * wood_vert["ao"], 0.72, 1.0)

    else:
        raise ValueError(f"Unsupported drive gear variant: {var_id}")

    return (
        np.clip(bc, 0.02, 0.94).astype(np.float32),
        np.clip(nm, 0.0, 1.0).astype(np.float32),
        np.clip(rg, 0.45, 0.97).astype(np.float32),
        np.clip(ao, 0.65, 1.0).astype(np.float32),
    )


def save_material_variant(
    mid: str,
    vid: str,
    multi_variant: bool,
    bc: np.ndarray,
    nm: np.ndarray,
    rg: np.ndarray,
    ao: np.ndarray,
    metal: np.ndarray | None = None,
    ph_c: int = 512,
    ph_n: int = 512,
    bc_orm_only: bool = False,
) -> tuple[str, int]:
    mat_dir = ASSETS / mid
    desk_dir = KTX2 / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    prefix = f"{vid}_" if multi_variant else ""
    met = np.zeros_like(rg) if metal is None else metal
    orm = np.stack([ao, rg, met], axis=-1)

    channels = [("basecolor", bc, "RGB"), ("roughness", rg, "L"), ("ao", ao, "L"), ("orm", orm, "RGB")]
    if not bc_orm_only:
        channels.append(("normal", nm, "RGB"))
    if metal is not None:
        channels.append(("metallic", met, "L"))

    for ch, arr, mode in channels:
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        reg_ext.save_png(arr, p1, mode)
        Image.open(p1).resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        km = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        reg_ext.encode_ktx2(p1, desk_dir / f"{prefix}{ch}_1k.ktx2", km)
        reg_ext.encode_ktx2(p2, desk_dir / f"{prefix}{ch}_2k.ktx2", km)

    tmp = ph_dir / f"_tmp_r6_{vid}"
    tmp.mkdir(parents=True, exist_ok=True)
    ph_bytes = 0
    try:
        ph_bc = bc if ph_c == 1024 else reg_ext.box_downscale_srgb(bc, ph_c)
        ph_orm = reg_ext.box_downscale_linear(orm, 512)
        pv_bc = reg_ext.box_downscale_srgb(bc, 128)
        pv_orm = reg_ext.box_downscale_linear(orm, 128)
        items = [
            ("bc.png", ph_bc, ph_dir / f"{prefix}basecolor.ktx2", "phone_color"),
            ("orm.png", ph_orm, ph_dir / f"{prefix}orm.ktx2", "phone_orm"),
            ("pv_bc.png", pv_bc, pv_dir / f"{prefix}basecolor.ktx2", "preview_color"),
            ("pv_orm.png", pv_orm, pv_dir / f"{prefix}orm.ktx2", "preview_orm"),
        ]
        if not bc_orm_only:
            ph_nm = nm if ph_n == 1024 else reg_ext.box_downscale_linear(nm, ph_n)
            if ph_n != 1024:
                vn = ph_nm * 2.0 - 1.0
                vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
                ph_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
            items.append(("nm.png", ph_nm, ph_dir / f"{prefix}normal.ktx2", "phone_normal"))
        for fname, arr, dst, km in items:
            tp = tmp / fname
            reg_ext.save_png(arr, tp, "RGB")
            b = reg_ext.encode_ktx2(tp, dst, km)
            if "pv_" not in fname:
                ph_bytes += b
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    med_hex = to_hex(np.median(bc.reshape(-1, 3), axis=0))
    # Sync material.json + catalog.json
    m_path = mat_dir / "material.json"
    if m_path.exists():
        mj = json.loads(m_path.read_text())
        for v in mj.get("variants", []):
            if v["id"] == vid:
                if "achieved_median_srgb_hex" in v:
                    v["achieved_median_srgb_hex"] = med_hex
                if "median_hex" in v:
                    v["median_hex"] = med_hex
        m_path.write_text(json.dumps(mj, indent=2) + "\n")
    cat_path = ASSETS / "catalog.json"
    cj = json.loads(cat_path.read_text())
    for m in cj.get("materials", []):
        if m["id"] == mid:
            for v in m.get("variants", []):
                if v["id"] == vid:
                    if "achieved_median_srgb_hex" in v:
                        v["achieved_median_srgb_hex"] = med_hex
                    if "median_hex" in v:
                        v["median_hex"] = med_hex
    cat_path.write_text(json.dumps(cj, indent=2) + "\n")
    print(f"  saved {mid}/{vid:15s} med={med_hex} rg={float(np.median(rg)):.2f} phone={ph_bytes/1024:5.1f} KB")
    return med_hex, ph_bytes


def main() -> None:
    bc_orm_only = "--bc-orm-only" in sys.argv
    print(f"=== [Release 6 Area 1] Drive-floor gears & shafts on footage-derived tileables (IMG_2037) bc_orm_only={bc_orm_only} ===")
    gltf, bin_data = load_glb(GLB_PATH)

    # Load crisp footage-derived tileable wood grain bases
    wood_warm = load_tiled_wood(ASSETS / "drive-oak-gears", "warm-rim_", tiles=3, size=1024, rotate_90=False)
    wood_pale = load_tiled_wood(ASSETS / "drive-oak-gears", "pale-dusted_", tiles=3, size=1024, rotate_90=False)
    wood_vert = load_tiled_wood(ASSETS / "drive-upright-shaft", "", tiles=3, size=1024, rotate_90=False)

    # 1. Rework all 6 drive-projected gear/shaft atlases (100% smear-free tileable oak + 3D-geometry wear/grease/chalk)
    gear_specs = [
        ("stone-wheel-s", 20371, 1024, 512),
        ("stone-wheel-n", 20372, 1024, 512),
        ("lower-wallower", 20373, 512, 512),
        ("lantern", 20374, 512, 512),
        ("cam-wheel", 20375, 1024, 512),
        ("upright-shaft", 20376, 512, 512),
    ]
    for vid, seed, ph_c, ph_n in gear_specs:
        gmap, valid = rasterize_gear_geom(gltf, bin_data, vid, size=1024)
        bc, nm, rg, ao = build_drive_gear_atlas(vid, gmap, wood_warm, wood_pale, wood_vert, seed)
        save_material_variant("drive-projected", vid, True, bc, nm, rg, ao, ph_c=ph_c, ph_n=ph_n, bc_orm_only=bc_orm_only)

    # Sync provenance note in drive-projected/material.json + catalog.json
    dp_p = ASSETS / "drive-projected" / "material.json"
    dp_doc = json.loads(dp_p.read_text())
    dp_doc.setdefault("footage_provenance", {})["release6_drive_gears"] = {
        "method": "Replaced smeared camera projections on rotating drive-floor gears (stone-wheel-s/n, lower-wallower, lantern, cam-wheel, upright-shaft) with footage-derived tileable Dutch oak grain + 3D-geometry-driven chalk dust (upward ledges), tallow/beeswax grease wear (cog roots & lantern meshing waist), and warm IMG_2037 colour calibration.",
        "reference": "IMG_2037.mov",
    }
    dp_p.write_text(json.dumps(dp_doc, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "drive-projected":
            cat["materials"][i] = dp_doc
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")

    # 2. Calibrate drive-upright-shaft (spindle-s & spindle-n above yellow apron — warm aged oak matching IMG_2037!)
    print("\n--- Supporting drive-floor tileables (spindle shaft, oak gears, iron bands, yellow apron) ---")
    sh_raw = load_tiled_wood(ASSETS / "drive-upright-shaft", "", tiles=1, size=1024)
    sh_drift = np.clip(0.5 + 0.25 * tileable_fbm(1024, 20377, [(2.5, 4.0, 0.65), (7.0, 12.0, 0.35)]), 0.0, 1.0)
    sh_bc = recolor_wood(sh_raw["basecolor"], "#805c3c", contrast=1.02)
    chalk_c = np.array([0.765, 0.715, 0.645], dtype=np.float32)[None, None, :]
    sh_dust = 0.06 + 0.10 * sh_drift
    sh_bc = np.clip(sh_bc * (1.0 - sh_dust[..., None]) + chalk_c * sh_dust[..., None], 0.02, 0.94)
    save_material_variant("drive-upright-shaft", "default", False, sh_bc, sh_raw["normal"], np.clip(sh_raw["roughness"], 0.78, 0.94), np.clip(0.86 + 0.14 * sh_raw["ao"], 0.74, 1.0), bc_orm_only=bc_orm_only)

    # 3. Calibrate drive-oak-gears (warm-rim & pale-dusted — used on camshaft & shared oak gear surfaces)
    wr_raw = load_tiled_wood(ASSETS / "drive-oak-gears", "warm-rim_", tiles=1, size=1024)
    save_material_variant("drive-oak-gears", "warm-rim", True, recolor_wood(wr_raw["basecolor"], "#885d38", 1.06), wr_raw["normal"], np.clip(wr_raw["roughness"], 0.72, 0.92), np.clip(0.84 + 0.16 * wr_raw["ao"], 0.72, 1.0), bc_orm_only=bc_orm_only)
    pd_raw = load_tiled_wood(ASSETS / "drive-oak-gears", "pale-dusted_", tiles=1, size=1024)
    save_material_variant("drive-oak-gears", "pale-dusted", True, recolor_wood(pd_raw["basecolor"], "#8e7e6c", 0.98), pd_raw["normal"], np.clip(pd_raw["roughness"], 0.80, 0.95), np.clip(0.86 + 0.14 * pd_raw["ao"], 0.74, 1.0), bc_orm_only=bc_orm_only)

    # 4. Calibrate drive-iron-bands (warm weathered hand-forged iron with soft chalk-dust patina — blends naturally on cam-wheel!)
    ir_dir = ASSETS / "drive-iron-bands"
    ir_bc = np.asarray(Image.open(ir_dir / "basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    ir_nm = np.asarray(Image.open(ir_dir / "normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    ir_rg = np.asarray(Image.open(ir_dir / "roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    ir_ao = np.asarray(Image.open(ir_dir / "ao_1k.png").convert("L"), dtype=np.float32) / 255.0
    ir_mt = np.asarray(Image.open(ir_dir / "metallic_1k.png").convert("L"), dtype=np.float32) / 255.0
    ir_drift = np.clip(0.5 + 0.28 * tileable_fbm(1024, 20378, [(4.0, 4.0, 0.60), (11.0, 11.0, 0.40)]), 0.0, 1.0)
    ir_bc_new = recolor_wood(ir_bc, "#50443b", contrast=0.82)
    ir_dust = 0.16 + 0.18 * ir_drift
    ir_bc_new = np.clip(ir_bc_new * (1.0 - ir_dust[..., None]) + chalk_c * ir_dust[..., None], 0.05, 0.85)
    ir_rg_new = np.clip(0.70 + 0.16 * ir_rg + 0.10 * ir_dust, 0.70, 0.92)
    ir_mt_new = np.clip(ir_mt * (1.0 - 0.60 * ir_dust), 0.12, 0.65)
    save_material_variant("drive-iron-bands", "default", False, ir_bc_new, ir_nm, ir_rg_new, np.clip(0.84 + 0.16 * ir_ao, 0.72, 1.0), metal=ir_mt_new, bc_orm_only=bc_orm_only)

    # 5. Calibrate mill-props:apron-yellow (rich warm golden-mustard canvas #ad823a matching IMG_2037!)
    mp_dir = ASSETS / "mill-props"
    ay_bc = np.asarray(Image.open(mp_dir / "apron-yellow_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    ay_nm = np.asarray(Image.open(mp_dir / "apron-yellow_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    ay_rg = np.asarray(Image.open(mp_dir / "apron-yellow_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    ay_ao = np.asarray(Image.open(mp_dir / "apron-yellow_ao_1k.png").convert("L"), dtype=np.float32) / 255.0
    ay_bc_new = recolor_wood(ay_bc, "#ab8038", contrast=0.95)
    save_material_variant("mill-props", "apron-yellow", True, ay_bc_new, ay_nm, np.clip(np.maximum(ay_rg, 0.86), 0.86, 0.96), np.clip(0.88 + 0.12 * ay_ao, 0.78, 1.0), bc_orm_only=bc_orm_only)

    print("\nDone! Run `verify_library.py` + `cd app && npm run assets && npx vite build --outDir dist-check` + `proof.mjs --only 2037`.")


if __name__ == "__main__":
    main()
