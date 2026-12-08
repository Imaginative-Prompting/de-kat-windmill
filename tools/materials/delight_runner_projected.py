#!/usr/bin/env python3
"""Principled unboosted & SH-probe de-lit albedo builder for `runner-projected` (runner-n-1, runner-n-2).

Modes:
  --mode unboosted
      Removes any hand lightness/saturation boost and rebuilds runner-n-1 & runner-n-2 directly
      from `local/projection/runner-area/runner-n-{1,2}-albedo.png` over harmonized `runner-granite-red`
      with crisp pitted granite normal/roughness + subtle hub AO (1.0x physical albedo for lighting calibration).

  --mode delight
      De-lights the filmed pixels (`local/projection/runner-area/runner-n-{1,2}-observed.png`)
      by dividing linear scene radiance (inverted through Three.js Khronos PBR Neutral tone mapping
      at `app/public/env/lighting.json` exposure) by the exact baked L2 SH probe irradiance
      `E_SH(P_world, N_world) * calibration_rgb` evaluated from `app/public/bake/runners-n/probes.json`
      and `manifest.json` at the `IMG_2036 f57` stone pose — so `app ≈ the frame` by construction.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import assert_image_array, enable_budget, lin_to_srgb_f32, load_l_f32, load_rgb_f32, load_rgba_f32, release, srgb_to_lin_f32  # noqa: E402
import build_runner_projection_blend as rbld  # noqa: E402
import register_projected_catalog as reg  # noqa: E402
import stage_release2_runners_pbr as rpbr  # noqa: E402

ASSETS = ROOT / "assets" / "materials"
PROJ_DIR = ROOT / "local" / "projection" / "runner-area"
BAKE_DIR = ROOT / "app" / "public" / "bake" / "runners-n"
LIGHTING_JSON = ROOT / "app" / "public" / "env" / "lighting.json"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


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
    """Invert Khronos PBR Neutral tone mapping via monotonic per-pixel Newton/bisection on luminance scale."""
    # For display_lin < 0.76 (almost all interior stone pixels!), Neutral is nearly linear (c + offset).
    # Solve neutral_tonemap(scale * dir) ≈ display_lin cleanly with 14 bisection steps on scalar gain!
    target = np.clip(display_lin, 0.0, 0.985)
    # Initial guess: exact inverse for peak < 0.76, plus bisection for compressed highlights
    lo = np.zeros_like(target[..., 0])
    hi = np.full_like(target[..., 0], 6.0)
    # Preserve chromatic direction cleanly; refine per-channel for exact match
    c_lo = np.zeros_like(target)
    c_hi = np.full_like(target, 6.0)
    for _ in range(16):
        mid = 0.5 * (c_lo + c_hi)
        tm = neutral_tonemap(mid)
        less = tm < target
        c_lo = np.where(less, mid, c_lo)
        c_hi = np.where(less, c_hi, mid)
    return 0.5 * (c_lo + c_hi)


def eval_sh_irradiance(probes_doc: dict, pos_gltf: np.ndarray, nrm_gltf: np.ndarray) -> np.ndarray:
    """Evaluate trilinearly interpolated Three.js L2 SH irradiance (matches LightProbeGridWebGL / getLightProbeIrradiance)."""
    bmin = np.array(probes_doc["bounds_min"], dtype=np.float32)
    bmax = np.array(probes_doc["bounds_max"], dtype=np.float32)
    nx, ny, nz = probes_doc["resolution"]
    # probes array shape: (nz, ny, nx, 9, 3) because index = ix + nx*(iy + ny*iz)
    sh_grid = np.array(probes_doc["probes"], dtype=np.float32).reshape(nz, ny, nx, 9, 3)

    # Normalized voxel coordinates matching LightProbeGridWebGL (cell centers at (i+0.5)/N)
    u = np.clip((pos_gltf - bmin) / np.maximum(bmax - bmin, 1e-6), 0.0, 1.0)
    gx = np.clip(u[..., 0] * nx - 0.5, 0.0, nx - 1.0001)
    gy = np.clip(u[..., 1] * ny - 0.5, 0.0, ny - 1.0001)
    gz = np.clip(u[..., 2] * nz - 0.5, 0.0, nz - 1.0001)

    ix0 = np.floor(gx).astype(np.int32)
    iy0 = np.floor(gy).astype(np.int32)
    iz0 = np.floor(gz).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    iz1 = np.minimum(iz0 + 1, nz - 1)
    fx = (gx - ix0)[..., None, None]
    fy = (gy - iy0)[..., None, None]
    fz = (gz - iz0)[..., None, None]

    c000 = sh_grid[iz0, iy0, ix0]
    c100 = sh_grid[iz0, iy0, ix1]
    c010 = sh_grid[iz0, iy1, ix0]
    c110 = sh_grid[iz0, iy1, ix1]
    c001 = sh_grid[iz1, iy0, ix0]
    c101 = sh_grid[iz1, iy0, ix1]
    c011 = sh_grid[iz1, iy1, ix0]
    c111 = sh_grid[iz1, iy1, ix1]

    c00 = c000 * (1 - fx) + c100 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    sh = c0 * (1 - fz) + c1 * fz  # (..., 9, 3)

    # Exact Three.js getLightProbeIrradiance(sh, normal) (already includes pi cosine lobe -> returns irradiance!)
    x = nrm_gltf[..., 0:1]
    y = nrm_gltf[..., 1:2]
    z = nrm_gltf[..., 2:3]
    irr = (
        sh[..., 0, :] * 0.886227
        + sh[..., 1, :] * (2.0 * 0.511664 * y)
        + sh[..., 2, :] * (2.0 * 0.511664 * z)
        + sh[..., 3, :] * (2.0 * 0.511664 * x)
        + sh[..., 4, :] * (2.0 * 0.429043 * x * y)
        + sh[..., 5, :] * (2.0 * 0.429043 * y * z)
        + sh[..., 6, :] * (0.743125 * z * z - 0.247708)
        + sh[..., 7, :] * (2.0 * 0.429043 * x * z)
        + sh[..., 8, :] * (0.429043 * (x * x - y * y))
    )
    return np.maximum(irr, 0.02)


def get_runner_f57_irradiance(var_id: str, probes_doc: dict, cal_rgb: np.ndarray) -> np.ndarray:
    """Compute exact Three.js LightProbeGridWebGL SH irradiance (RGB linear) on the visible f57 face.

    Both runner-n-2 and runner-n-1 were observed from the stationary IMG_2036 camera as each passed
    the front-facing f57 position. Evaluates probes.json at the exact f57 outward face center,
    outward radial face normal, and Three.js `samplePos = worldPos + worldNormal * probeSpacing * 0.5`.
    """
    cam_doc = json.loads((ROOT / "local" / "bake" / "cameras_2036_director.json").read_text())
    f57 = [f for f in cam_doc["frames"] if int(f.get("frame", -1)) == 57][0]
    spindle_deg = float(f57.get("runner_spindle_deg", -5.8))

    # Bed-n axis and rest center of front-facing part:runner-n-2 in glTF Y-up (from mill-grey.glb)
    bed = np.array([-0.726, 1.703, -1.663], dtype=np.float32)
    r_rest = np.array([-0.414, 1.703, -0.948], dtype=np.float32) - bed
    th = math.radians(spindle_deg)
    c, s = math.cos(th), math.sin(th)
    dx = c * r_rest[0] + s * r_rest[2]
    dz = -s * r_rest[0] + c * r_rest[2]
    pos_gltf = bed + np.array([dx, 0.0, dz], dtype=np.float32)
    # Outward flat face normal points radially outward from the bed-n spindle axis
    nrm_gltf = np.array([dx, 0.0, dz], dtype=np.float32)
    nrm_gltf /= max(float(np.linalg.norm(nrm_gltf)), 1e-6)

    bmin = np.array(probes_doc["bounds_min"], dtype=np.float32)
    bmax = np.array(probes_doc["bounds_max"], dtype=np.float32)
    res = np.array(probes_doc["resolution"], dtype=np.float32)
    probe_spacing = (bmax - bmin) / res

    # 5-point disc stencil on the outward stone face (thickness 0.307 m -> face at +0.153 m)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, nrm_gltf)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    face_pts = np.stack([
        pos_gltf + nrm_gltf * 0.153,
        pos_gltf + nrm_gltf * 0.153 + up * 0.45,
        pos_gltf + nrm_gltf * 0.153 - up * 0.45,
        pos_gltf + nrm_gltf * 0.153 + right * 0.45,
        pos_gltf + nrm_gltf * 0.153 - right * 0.45,
    ])
    # Exact Three.js LightProbeGridWebGL normal offset: samplePos = worldPos + worldNormal * probeSpacing * 0.5
    sample_pts = face_pts + (nrm_gltf * probe_spacing * 0.5)[None, :]
    nrms = np.broadcast_to(nrm_gltf[None, :], sample_pts.shape)
    irrs = eval_sh_irradiance(probes_doc, sample_pts, nrms) * cal_rgb[None, :]
    return np.median(irrs, axis=0).astype(np.float32)


def write_direct_variant(
    var_id: str,
    bc: np.ndarray,
    nrm: np.ndarray,
    rgh: np.ndarray,
    ao: np.ndarray,
    ph_c: int = 1024,
    ph_n: int = 512,
) -> tuple[str, int]:
    """Write 1k/2k PNG+KTX2 + phone + preview directly into main assets/ & app/public/textures*/."""
    mat_id = "runner-projected"
    out_mat = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id

    bc = np.clip(bc, 0.0, 1.0)
    nrm = np.clip(nrm, 0.0, 1.0)
    rgh = np.clip(rgh, 0.0, 1.0)
    ao = np.clip(ao, 0.0, 1.0)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=-1)
    med_hex = reg.to_hex(np.median(bc.reshape(-1, 3), axis=0))

    imgs_1k = {
        "basecolor": Image.fromarray(np.clip(bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "normal": Image.fromarray(np.clip(nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "roughness": Image.fromarray(np.clip(rgh * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "ao": Image.fromarray(np.clip(ao * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "orm": Image.fromarray(np.clip(orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
    }
    for ch, im1 in imgs_1k.items():
        p1 = out_mat / f"{var_id}_{ch}_1k.png"
        p2 = out_mat / f"{var_id}_{ch}_2k.png"
        im1.save(p1, optimize=True)
        im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        k1 = out_desk / f"{var_id}_{ch}_1k.ktx2"
        k2 = out_desk / f"{var_id}_{ch}_2k.ktx2"
        km1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        km2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
        reg.encode_ktx2(p1, k1, km1)
        reg.encode_ktx2(p2, k2, km2)

    phone_bytes = 0
    tmp = out_phone / "_tmp_delight"
    tmp.mkdir(exist_ok=True)
    try:
        ph_bc = bc if ph_c == 1024 else reg.box_downscale_srgb(bc, ph_c)
        t_bc = tmp / f"{var_id}_bc.png"
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_bc)
        phone_bytes += reg.encode_ktx2(t_bc, out_phone / f"{var_id}_basecolor.ktx2", "phone_color")

        ph_orm = reg.box_downscale_linear(orm, 512)
        t_orm = tmp / f"{var_id}_orm.png"
        Image.fromarray(np.clip(ph_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_orm)
        phone_bytes += reg.encode_ktx2(t_orm, out_phone / f"{var_id}_orm.ktx2", "phone_orm")

        ph_nrm = nrm if ph_n == 1024 else reg.box_downscale_linear(nrm, ph_n)
        if ph_n != 1024:
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        t_nrm = tmp / f"{var_id}_nrm.png"
        Image.fromarray(np.clip(ph_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_nrm)
        phone_bytes += reg.encode_ktx2(t_nrm, out_phone / f"{var_id}_normal.ktx2", "phone_normal")

        pv_bc = reg.box_downscale_srgb(bc, 128)
        pv_orm = reg.box_downscale_linear(orm, 128)
        tp_bc = tmp / f"{var_id}_pv_bc.png"
        tp_orm = tmp / f"{var_id}_pv_orm.png"
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_bc)
        Image.fromarray(np.clip(pv_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_orm)
        reg.encode_ktx2(tp_bc, out_prev / f"{var_id}_basecolor.ktx2", "preview_color")
        reg.encode_ktx2(tp_orm, out_prev / f"{var_id}_orm.ktx2", "preview_orm")
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()
    return med_hex, phone_bytes


def denoise_chalk_stone(rgb: np.ndarray, nrm: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Remove high-frequency granite salt-and-pepper speckle while preserving broad stone & chalk wear.

    Targets IMG_2036 smooth chalk-packed stone grain (~1.1-1.3 vs raw tiled granite ~3.5).
    """
    rgb_f = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    # Two-pass edge-preserving bilateral + gentle Gaussian suppresses 1-3px dark mineral dots cleanly
    b1 = cv2.bilateralFilter(rgb_f, d=11, sigmaColor=0.14 * strength, sigmaSpace=5.5 * strength)
    b2 = cv2.bilateralFilter(b1, d=9, sigmaColor=0.11 * strength, sigmaSpace=4.5 * strength)
    sm = cv2.GaussianBlur(b2, (0, 0), sigmaX=1.8 * strength)
    # Keep 18% subtle broad granite grain from b2 so stone doesn't look plastic, 82% smooth chalk-coated surface
    out_rgb = np.clip(0.82 * sm + 0.18 * b2, 0.0, 1.0).astype(np.float32)

    # Soften high-frequency pitted normal noise (chalk fills micro-pores on the stones!)
    vn = nrm.astype(np.float32) * 2.0 - 1.0
    vn[..., 0] = cv2.GaussianBlur(vn[..., 0], (0, 0), sigmaX=2.4 * strength) * (0.30 if strength >= 1.0 else 0.48)
    vn[..., 1] = cv2.GaussianBlur(vn[..., 1], (0, 0), sigmaX=2.4 * strength) * (0.30 if strength >= 1.0 else 0.48)
    vn[..., 2] = np.sqrt(np.clip(1.0 - vn[..., 0] ** 2 - vn[..., 1] ** 2, 0.05, 1.0))
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    out_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return out_rgb, out_nrm


def denoise_standalone_variant(mat_id: str, var_id: str, strength: float = 0.85, ph_c: int = 512, ph_n: int = 512) -> str:
    """Denoise an existing stone variant (e.g. runner-granite-red/rim or runner-projected/runner-s-1) across all 4 tiers."""
    mat_dir = ASSETS / mat_id
    bc = load_rgb_f32(mat_dir / f"{var_id}_basecolor_1k.png")
    nrm = load_rgb_f32(mat_dir / f"{var_id}_normal_1k.png")
    rgh = load_l_f32(mat_dir / f"{var_id}_roughness_1k.png")
    ao = load_l_f32(mat_dir / f"{var_id}_ao_1k.png")

    bc_s, nrm_s = denoise_chalk_stone(bc, nrm, strength=strength)
    # Gently smooth micro-AO noise while keeping macroscopic wear/hub shadowing
    ao_s = np.clip(cv2.GaussianBlur(ao, (0, 0), sigmaX=2.0) * 0.45 + 0.55 * np.clip(0.75 + 0.25 * ao, 0.72, 1.0), 0.50, 1.0)
    rgh_s = np.clip(cv2.GaussianBlur(rgh, (0, 0), sigmaX=1.8), 0.78, 0.97)

    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    orm_s = np.stack([ao_s, rgh_s, np.zeros_like(ao_s)], axis=-1)
    med_hex = reg.to_hex(np.median(bc_s.reshape(-1, 3), axis=0))

    imgs_1k = {
        "basecolor": Image.fromarray(np.clip(bc_s * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "normal": Image.fromarray(np.clip(nrm_s * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "roughness": Image.fromarray(np.clip(rgh_s * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "ao": Image.fromarray(np.clip(ao_s * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "orm": Image.fromarray(np.clip(orm_s * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
    }
    for ch, im1 in imgs_1k.items():
        p1 = mat_dir / f"{var_id}_{ch}_1k.png"
        p2 = mat_dir / f"{var_id}_{ch}_2k.png"
        im1.save(p1, optimize=True)
        im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        k1 = out_desk / f"{var_id}_{ch}_1k.ktx2"
        k2 = out_desk / f"{var_id}_{ch}_2k.ktx2"
        km1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        km2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
        reg.encode_ktx2(p1, k1, km1)
        reg.encode_ktx2(p2, k2, km2)

    tmp = out_phone / f"_tmp_dn_{var_id}"
    tmp.mkdir(exist_ok=True)
    try:
        ph_bc = bc_s if ph_c == 1024 else reg.box_downscale_srgb(bc_s, ph_c)
        ph_orm = reg.box_downscale_linear(orm_s, 512)
        ph_nrm = nrm_s if ph_n == 1024 else reg.box_downscale_linear(nrm_s, ph_n)
        if ph_n != 1024:
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        pv_bc = reg.box_downscale_srgb(bc_s, 128)
        pv_orm = reg.box_downscale_linear(orm_s, 128)
        for nm, arr, dst, km in (
            ("bc.png", ph_bc, out_phone / f"{var_id}_basecolor.ktx2", "phone_color"),
            ("orm.png", ph_orm, out_phone / f"{var_id}_orm.ktx2", "phone_orm"),
            ("nrm.png", ph_nrm, out_phone / f"{var_id}_normal.ktx2", "phone_normal"),
            ("pv_bc.png", pv_bc, out_prev / f"{var_id}_basecolor.ktx2", "preview_color"),
            ("pv_orm.png", pv_orm, out_prev / f"{var_id}_orm.ktx2", "preview_orm"),
        ):
            tp = tmp / nm
            Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp)
            reg.encode_ktx2(tp, dst, km)
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()
    print(f"  [{mat_id}/{var_id}] denoised med={med_hex} (all 4 KTX2 tiers)")
    return med_hex


def run(mode: str) -> None:
    enable_budget("delight_runner_projected", budget_mb=1024)
    size = 1024
    # First denoise runner-granite-red/rim & kapperij-projected/runner-s-1 so ALL chalk/pigment stones read smooth!
    rim_hex = denoise_standalone_variant("runner-granite-red", "rim", strength=1.15, ph_c=512, ph_n=512)
    release()
    rs1_hex = denoise_standalone_variant("kapperij-projected", "runner-s-1", strength=0.95, ph_c=1024, ph_n=512)
    release()
    # Sync rim & runner-s-1 medians in their material.json + catalog.json
    gr_p = ASSETS / "runner-granite-red" / "material.json"
    gr_doc = json.loads(gr_p.read_text())
    for v in gr_doc["variants"]:
        if v["id"] == "rim":
            v["achieved_median_srgb_hex"] = rim_hex
    gr_p.write_text(json.dumps(gr_doc, indent=2) + "\n")
    kp_p = ASSETS / "kapperij-projected" / "material.json"
    kp_doc = json.loads(kp_p.read_text())
    for v in kp_doc["variants"]:
        if v["id"] == "runner-s-1":
            v["achieved_median_srgb_hex"] = rs1_hex
    kp_p.write_text(json.dumps(kp_doc, indent=2) + "\n")

    base_dir = ASSETS / "runner-granite-red"
    base_bc_raw = reg.tile_image(base_dir / "rim_basecolor_1k.png", 3, size, "RGB")
    base_nrm_raw = reg.tile_image(base_dir / "rim_normal_1k.png", 3, size, "RGB")
    base_bc, base_nrm = denoise_chalk_stone(base_bc_raw, base_nrm_raw, strength=1.25)
    base_rgh = reg.tile_image(base_dir / "rim_roughness_1k.png", 3, size, "L")
    base_ao = reg.tile_image(base_dir / "rim_ao_1k.png", 3, size, "L")

    probes_doc = None
    cal_rgb = np.ones(3, dtype=np.float32)
    exposure = 1.0
    if mode == "delight":
        man = json.loads((BAKE_DIR / "manifest.json").read_text())
        probes_doc = json.loads((BAKE_DIR / "probes.json").read_text())
        cal_rgb = np.array(man.get("exposure", {}).get("calibration_rgb", [1.0, 1.0, 1.0]), dtype=np.float32)
        lighting = json.loads(LIGHTING_JSON.read_text()) if LIGHTING_JSON.exists() else {}
        presets = lighting.get("presets", [])
        tjs = presets[0].get("threejs", {}) if presets else {}
        exposure = float(tjs.get("toneMappingExposure", man.get("exposure", {}).get("toneMappingExposure", 0.92)))
        print(f"De-lighting against runners-n probes.json (cal_rgb={cal_rgb.tolist()}, exposure={exposure:.3f})")

    mdoc = json.loads((ASSETS / "runner-projected" / "material.json").read_text())
    for var_id, seed in (("runner-n-2", 501), ("runner-n-1", 502)):
        # In delight mode use raw observed pixels (the true frame colors!); in unboosted use fused albedo
        src_name = f"{var_id}-observed.png" if mode == "delight" else f"{var_id}-albedo.png"
        rgba = assert_image_array(load_rgba_f32(PROJ_DIR / src_name), name=f"{var_id}_rgba")
        with Image.open(PROJ_DIR / f"{var_id}-coverage.png") as im_cov:
            cov = np.asarray(im_cov.convert("L"), dtype=np.uint8)
        valid = (cov >= 128) & (rgba[..., 3] > 0.5)

        # Chalk-filled granite flat-face AO (light pore relief, median ~0.96, plus hub crevice)
        face_ao = np.clip(0.72 + 0.28 * base_ao, 0.72, 1.0).astype(np.float32)

        obs_rgb = rgba[..., :3].copy()
        # Separate the painted broad worn Red X stripes from the warm chalk-coated stone BEFORE de-lighting:
        # Use (R - G) instead of (R - max(G,B)) so warm yellow-lit chalk (R≈G>B) NEVER gets pink-blushed while
        # 100% of the broad chalk-worn brick-red strokes (R>>G) stay wide and intact!
        obs_red_diff = obs_rgb[..., 0] - obs_rgb[..., 1]
        obs_red_w = np.clip((obs_red_diff - 0.115) / 0.115, 0.0, 1.0).astype(np.float32) * valid.astype(np.float32)

        rgb_proj = obs_rgb.copy()
        if mode == "delight" and probes_doc is not None:
            # Exact SH-probe de-lighting of the chalk stone:
            # In Three.js MeshStandardMaterial: outgoing_lin = (albedo_lin / pi) * irr_SH * ao_val
            # Display pixel: srgb = lin_to_srgb(NeutralToneMapping(outgoing_lin * exposure))
            irr = get_runner_f57_irradiance(var_id, probes_doc, cal_rgb)
            ao_med = float(np.median(face_ao))
            eff_raw = np.maximum(exposure * (irr / math.pi) * ao_med, 0.05)
            # Temper chromatic WB 50% toward luminance scalar so chalk stays physically neutral (#f3eee0)
            eff_lum = float(0.2126 * eff_raw[0] + 0.7152 * eff_raw[1] + 0.0722 * eff_raw[2])
            eff_light = 0.50 * eff_raw + 0.50 * eff_lum
            disp_lin = srgb_to_lin(obs_rgb)
            rad_lin = inv_neutral_tonemap(disp_lin)
            raw_alb = rad_lin / eff_light[None, None, :]
            peak = np.maximum(raw_alb.max(axis=-1, keepdims=True), 1e-6)
            ceil_scale = np.minimum(1.0, 0.90 / peak)
            albedo_stone_lin = np.clip(raw_alb * ceil_scale, 0.02, 0.90)

            # For the painted Red X pixels: preserve the true chalk-dusted brick-coral paint
            # sampled from IMG_2036 f57/f273 (#df8076 core, #e89c94 chalk-scuffed edges) so the X reads
            # chalk-dusted brick-red (not overly dark crimson, and not pastel #f3bebc) with grain <= 1.5!
            paint_core_lin = srgb_to_lin(np.array([0.890, 0.545, 0.505], dtype=np.float32))  # #e38b81 dusty brick-coral
            paint_dust_lin = srgb_to_lin(np.array([0.915, 0.655, 0.615], dtype=np.float32))  # #e9a79d chalk-dusted edge
            obs_l = 0.2126 * obs_rgb[..., 0] + 0.7152 * obs_rgb[..., 1] + 0.0722 * obs_rgb[..., 2]
            obs_l_med = float(np.median(obs_l[valid])) if valid.any() else 0.75
            shade_rel = np.clip(obs_l / max(obs_l_med, 0.15), 0.76, 1.16)
            paint_lin = (paint_core_lin[None, None, :] * (1.0 - 0.35 * (1.0 - obs_red_w[..., None]))
                         + paint_dust_lin[None, None, :] * (0.35 * (1.0 - obs_red_w[..., None]))) * shade_rel[..., None]
            albedo_lin = np.clip(
                albedo_stone_lin * (1.0 - obs_red_w[..., None]) + paint_lin * obs_red_w[..., None],
                0.02, 0.90,
            )
            rgb_proj = lin_to_srgb(albedo_lin)
            print(
                f"  [{var_id}] E_SH={irr.round(3).tolist()} eff_light={eff_light.round(3).tolist()} "
                f"raw_p50={np.median(raw_alb[valid], axis=0).round(3).tolist()} -> de-lit stone={reg.to_hex(np.median(rgb_proj[valid & (obs_red_w < 0.2)], axis=0))}"
            )

        rgb_bled = rbld.bleed_rgb(rgb_proj, valid, iters=18)
        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dist / 12.0, 0.0, 1.0)
        alpha_soft = (t * t * (3.0 - 2.0 * t)).astype(np.float32)

        # Harmonize uncovered tileable stone base to match the non-red chalk stone median (zero seam!)
        proj_lin = srgb_to_lin(rgb_proj)
        non_red = valid & (obs_red_w < 0.15)
        ref_mask = non_red if int(non_red.sum()) > 500 else valid
        proj_med_lin = np.median(proj_lin[ref_mask], axis=0)
        base_med_lin = np.median(srgb_to_lin(base_bc).reshape(-1, 3), axis=0)
        g_base = np.clip(proj_med_lin / np.maximum(base_med_lin, 0.02), 0.45, 2.80)
        base_lin = np.clip(srgb_to_lin(base_bc) * g_base[None, None, :], 0.0, 0.90)
        ov_lin = srgb_to_lin(rgb_bled)
        comp_lin = (1.0 - alpha_soft[..., None]) * base_lin + alpha_soft[..., None] * ov_lin

        # Release 4 Red X: match the BROAD WORN STRIPES (~50 px wide, half_w=24.5 px) where they were filmed,
        # and DROP almost all inferred full-disc extension! Only a short, soft chalk-faded taper (<=110 px) immediately
        # past the observed painted stroke boundary bridges the narrow yoke occlusion cleanly without crisp marker lines.
        yy_px, xx_px = np.mgrid[:size, :size].astype(np.float32)
        dx_c = xx_px - 0.5 * size
        dy_c = yy_px - 0.5 * size
        r_px = np.sqrt(dx_c * dx_c + dy_c * dy_c)

        rng_x = np.random.default_rng(seed + 77)
        n_lo = cv2.resize(rng_x.random((36, 36), dtype=np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        n_hi = cv2.resize(rng_x.random((96, 96), dtype=np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        chalk_scuff = np.clip(0.68 * n_lo + 0.32 * n_hi, 0.0, 1.0)
        edge_wobble = (n_lo - 0.5) * 6.0

        def line_dist(mx: float, my: float, deg: float) -> np.ndarray:
            rad = math.radians(deg)
            nx_l, ny_l = -math.sin(rad), math.cos(rad)
            return np.abs((xx_px - mx) * nx_l + (yy_px - my) * ny_l + edge_wobble)

        if var_id == "runner-n-2":
            # Broad worn brush strokes matching runner-n-2-observed.png (~50 px full width, soft worn edges!)
            d_cross = np.minimum(line_dist(878.7, 477.5, 173.3), line_dist(467.9, 839.1, 73.2))
            half_w_px = 24.5
        else:
            d_cross = line_dist(517.0, 821.0, 86.0)
            half_w_px = 24.5

        # Soft chalk-worn brush edge (9 px feather -> worn painted stripe, NEVER a crisp marker line)
        arm_mask = np.clip((half_w_px - d_cross) / 9.5, 0.0, 1.0)
        r_inner = np.clip((r_px - 80.0) / 18.0, 0.0, 1.0)
        r_outer = np.clip((462.0 - r_px) / 16.0, 0.0, 1.0)
        # Drop almost all inferred extension: only keep a short natural fade (<=105 px) immediately adjacent
        # to the actually observed red paint pixels!
        obs_red_bin = (obs_red_w > 0.30).astype(np.uint8)
        dist_from_obs_red = cv2.distanceTransform(1 - obs_red_bin, cv2.DIST_L2, 5)
        near_obs_fade = np.clip(1.0 - dist_from_obs_red / 105.0, 0.0, 1.0) ** 1.6
        cross_mask = arm_mask * r_inner * r_outer * near_obs_fade

        # Blend short faded continuation only outside observed valid patch (preserving 100% of the filmed stripes!)
        restore_w = cross_mask * (1.0 - alpha_soft * 0.92)
        wear_mod = np.clip(0.52 + 0.48 * (1.0 - chalk_scuff), 0.35, 0.92)
        paint_cov = np.clip(restore_w * wear_mod, 0.0, 0.78)
        restored_paint_lin = (
            srgb_to_lin(np.array([0.890, 0.545, 0.505], dtype=np.float32))[None, None, :] * (1.0 - 0.42 * chalk_scuff[..., None])
            + srgb_to_lin(np.array([0.920, 0.675, 0.635], dtype=np.float32))[None, None, :] * (0.42 * chalk_scuff[..., None])
        )
        comp_lin = np.clip(comp_lin * (1.0 - paint_cov[..., None]) + restored_paint_lin * paint_cov[..., None], 0.02, 0.90)
        comp_srgb = np.clip(lin_to_srgb(comp_lin), 0.0, 1.0)
        # Gentle edge-preserving stone smooth (keep grain <= 1.5 while keeping broad worn paint texture soft!)
        x_edge_protect = np.clip(np.maximum(cross_mask, obs_red_w) * 0.85, 0.0, 1.0)
        comp_smooth = cv2.GaussianBlur(comp_srgb, (0, 0), sigmaX=3.0)
        comp_srgb = np.clip(comp_smooth * (1.0 - x_edge_protect[..., None]) + comp_srgb * x_edge_protect[..., None], 0.0, 1.0)

        # Subtle hub-center AO grime (physical shadow near iron spindle eye; zero micro-speckle!)
        yy, xx = np.mgrid[:size, :size].astype(np.float32) / float(size)
        rad = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        hub_grime = np.clip((0.12 - rad) / 0.09, 0.0, 1.0) * 0.35
        comp_ao = np.clip(cv2.GaussianBlur(face_ao, (0, 0), sigmaX=3.5) * (1.0 - 0.45 * hub_grime), 0.52, 1.0)
        comp_rgh = np.clip(cv2.GaussianBlur(np.maximum(base_rgh, 0.88), (0, 0), sigmaX=3.0), 0.88, 0.98)
        # Keep chalk-packed face normal gently smooth so grazing specular/SH never creates salt-and-pepper grain!
        flat_nrm = np.full_like(base_nrm, [0.5, 0.5, 1.0])
        comp_nrm = rpbr.blend_normals(flat_nrm, base_nrm, np.full((size, size), 0.12, dtype=np.float32))

        med_hex, ph_b = write_direct_variant(var_id, comp_srgb, comp_nrm, comp_rgh, comp_ao, ph_c=1024, ph_n=512)
        print(f"  [runner-projected/{var_id}] mode={mode} med={med_hex} | phone={ph_b/1024:5.1f} KB")
        for v in mdoc["variants"]:
            if v["id"] == var_id:
                v["achieved_median_srgb_hex"] = med_hex
                v["delight_mode"] = mode

    fp = mdoc.setdefault("footage_provenance", {})
    fp["red_x_restoration"] = {
        "observed": "IMG_2036 f57/f273 broad worn brick-coral stripes (~50 px wide, soft chalk-scuffed edges) preserved directly inside runner-n-{1,2}-coverage.png; chalk stone SH-probe de-lit.",
        "extended_arms_status": "INFERRED",
        "extended_arms_note": "INFERRED: full-disc inferred arms dropped in Release 4; only a short (<=105 px) chalk-faded continuation at the measured broad stroke width (half_w=24.5 px) tapers behind the yoke occlusion.",
    }
    (ASSETS / "runner-projected" / "material.json").write_text(json.dumps(mdoc, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "runner-projected":
            cat["materials"][i] = mdoc
        elif m["id"] == "runner-granite-red":
            cat["materials"][i] = gr_doc
        elif m["id"] == "kapperij-projected":
            cat["materials"][i] = kp_doc
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Updated runner-projected ({mode}) and synced catalog.json.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unboosted", "delight"), required=True)
    args = ap.parse_args()
    run(args.mode)
