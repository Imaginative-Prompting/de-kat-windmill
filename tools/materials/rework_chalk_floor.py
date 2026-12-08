#!/usr/bin/env python3
"""Release 3 material rework:
  1. `runner-floor-boards` (default): uneven chalk-dusted ground floor (IMG_2036) with thick creamy
     chalk drifts half-burying plank seams, worn trodden/swept darker walkways & subtle boot scuffs,
     spatially varying matte-chalk vs worn-pine roughness & attenuated normal inside drifts.
  2. `ext-mill-paint/wheel-red`: pull overly bright crimson (#b1363b) to authentic weathered Dutch
     oxide-red (#7c3537) matching the 4K IMG_2058 winding wheel & shutter trim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
import register_projected_catalog as reg  # noqa: E402

ASSETS = ROOT / "assets" / "materials"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def periodic_fbm(seed: int, size: int, freqs_weights: tuple[tuple[int, float], ...]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    for g, w in freqs_weights:
        small = rng.random((g, g), dtype=np.float32)
        tiled = np.tile(small, (3, 3))
        up = cv2.resize(tiled, (size * 3, size * 3), interpolation=cv2.INTER_CUBIC)[size : size * 2, size : size * 2]
        out += w * up
    lo, hi = float(out.min()), float(out.max())
    return ((out - lo) / max(hi - lo, 1e-5)).astype(np.float32)


def write_all_tiers(
    mat_id: str,
    prefix: str,
    bc_2k: np.ndarray,
    nrm_2k: np.ndarray,
    rgh_2k: np.ndarray,
    ao_2k: np.ndarray,
    ph_c: int = 1024,
    ph_n: int = 512,
    ph_o: int = 512,
) -> str:
    mat_dir = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    out_desk.mkdir(parents=True, exist_ok=True)
    out_phone.mkdir(parents=True, exist_ok=True)
    out_prev.mkdir(parents=True, exist_ok=True)

    bc_2k = np.clip(bc_2k, 0.0, 1.0)
    nrm_2k = np.clip(nrm_2k, 0.0, 1.0)
    rgh_2k = np.clip(rgh_2k, 0.0, 1.0)
    ao_2k = np.clip(ao_2k, 0.0, 1.0)
    orm_2k = np.stack([ao_2k, rgh_2k, np.zeros_like(ao_2k)], axis=-1)
    med_hex = reg.to_hex(np.median(bc_2k.reshape(-1, 3), axis=0))

    bc_1k = reg.box_downscale_srgb(bc_2k, 1024)
    nrm_1k = reg.box_downscale_linear(nrm_2k, 1024)
    vn1 = nrm_1k * 2.0 - 1.0
    vn1 /= np.maximum(np.linalg.norm(vn1, axis=-1, keepdims=True), 1e-6)
    nrm_1k = np.clip(vn1 * 0.5 + 0.5, 0.0, 1.0)
    rgh_1k = reg.box_downscale_linear(rgh_2k[..., None], 1024)[..., 0]
    ao_1k = reg.box_downscale_linear(ao_2k[..., None], 1024)[..., 0]
    orm_1k = np.stack([ao_1k, rgh_1k, np.zeros_like(ao_1k)], axis=-1)

    for ch, arr2, arr1, mode in (
        ("basecolor", bc_2k, bc_1k, "RGB"),
        ("normal", nrm_2k, nrm_1k, "RGB"),
        ("roughness", rgh_2k, rgh_1k, "L"),
        ("ao", ao_2k, ao_1k, "L"),
        ("orm", orm_2k, orm_1k, "RGB"),
    ):
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        Image.fromarray(np.clip(arr2 * 255.0 + 0.5, 0, 255).astype(np.uint8), mode).save(p2, optimize=True)
        Image.fromarray(np.clip(arr1 * 255.0 + 0.5, 0, 255).astype(np.uint8), mode).save(p1, optimize=True)
        k2 = out_desk / f"{prefix}{ch}_2k.ktx2"
        k1 = out_desk / f"{prefix}{ch}_1k.ktx2"
        km1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        km2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
        reg.encode_ktx2(p1, k1, km1)
        reg.encode_ktx2(p2, k2, km2)

    tmp = out_phone / f"_tmp_r3_{mat_id}"
    tmp.mkdir(exist_ok=True)
    try:
        ph_bc = bc_1k if ph_c == 1024 else reg.box_downscale_srgb(bc_2k, ph_c)
        ph_orm = reg.box_downscale_linear(orm_2k, ph_o)
        ph_nrm = nrm_1k if ph_n == 1024 else reg.box_downscale_linear(nrm_2k, ph_n)
        vn = ph_nrm * 2.0 - 1.0
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
        ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        pv_bc = reg.box_downscale_srgb(bc_2k, 128)
        pv_orm = reg.box_downscale_linear(orm_2k, 128)
        for nm, arr, dst, km in (
            ("bc.png", ph_bc, out_phone / f"{prefix}basecolor.ktx2", "phone_color"),
            ("orm.png", ph_orm, out_phone / f"{prefix}orm.ktx2", "phone_orm"),
            ("nrm.png", ph_nrm, out_phone / f"{prefix}normal.ktx2", "phone_normal"),
            ("pv_bc.png", pv_bc, out_prev / f"{prefix}basecolor.ktx2", "preview_color"),
            ("pv_orm.png", pv_orm, out_prev / f"{prefix}orm.ktx2", "preview_orm"),
        ):
            tp = tmp / nm
            Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp)
            reg.encode_ktx2(tp, dst, km)
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()
    return med_hex


def rework_chalk_floor() -> tuple[str, dict]:
    print("=== [Release 3 Item 5] Reworking runner-floor-boards (uneven chalk drifts, footprints, half-buried seams) ===")
    size = 2048
    pine_bc = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    pine_nrm = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "normal_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    pine_ao = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "ao_2k.png").convert("L"), dtype=np.float32) / 255.0
    pine_rgh = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "roughness_2k.png").convert("L"), dtype=np.float32) / 255.0

    # 1. Bare weathered dusty pine boards (warm grey-tan #a89d8b, bright enough for uneven chalk drifts!)
    p_lin = srgb_to_lin(pine_bc)
    p_med = np.median(p_lin.reshape(-1, 3), axis=0)
    bare_target = srgb_to_lin(np.array([0.66, 0.615, 0.545], dtype=np.float32))  # #a89d8b worn dusty mill pine
    bare_lin = np.clip(p_lin * (bare_target / np.maximum(p_med, 0.02))[None, None, :], 0.02, 0.78)

    # 2. Multi-scale uneven chalk-drift field (domain-warped FBM -> thick drifts + swept walkways!)
    wx = (periodic_fbm(20361, size, ((3, 0.65), (7, 0.35))) - 0.5) * 180.0
    wy = (periodic_fbm(20362, size, ((3, 0.65), (7, 0.35))) - 0.5) * 180.0
    drift_raw = periodic_fbm(20363, size, ((2, 0.45), (5, 0.32), (12, 0.15), (28, 0.08)))
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    map_x = ((xx + wx) % size).astype(np.float32)
    map_y = ((yy + wy) % size).astype(np.float32)
    drift = cv2.remap(drift_raw, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    # Fine chalk powder scatter & broom-sweep streaks along the planks (horizontal)
    fine_powder = periodic_fbm(20364, size, ((16, 0.45), (42, 0.35), (96, 0.20)))
    sweep = cv2.GaussianBlur(periodic_fbm(20365, size, ((24, 0.6), (64, 0.4))), (0, 0), sigmaX=18.0, sigmaY=2.2)

    # Trodden footprint/boot-scuff ovals breaking up thick drifts (tileable wrapped placement!)
    rng = np.random.default_rng(20369)
    scuff_mask = np.zeros((size, size), dtype=np.float32)
    for _ in range(55):
        cx = float(rng.uniform(0, size))
        cy = float(rng.uniform(0, size))
        ang = float(rng.uniform(0, 180))
        rx = float(rng.uniform(28, 52))   # ~3-5 cm half-width (boot sole)
        ry = float(rng.uniform(62, 105))  # ~6-10 cm half-length
        strength = float(rng.uniform(0.32, 0.68))
        # Draw wrapped on 3x3 periodic offsets so tile edges never clip a footprint!
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                px, py = int(round(cx + ox)), int(round(cy + oy))
                if -140 <= px <= size + 140 and -140 <= py <= size + 140:
                    cv2.ellipse(scuff_mask, (px, py), (int(rx), int(ry)), ang, 0, 360, strength, -1)
    scuff_mask = np.clip(cv2.GaussianBlur(scuff_mask, (0, 0), sigmaX=14.0), 0.0, 0.72)

    # Detect plank seams from pine_ao (deep grooves have low AO < 0.72) — chalk collects in seams FIRST!
    seam_depth = np.clip((0.80 - pine_ao) / 0.38, 0.0, 1.0)
    # Build uneven chalk coverage: thick creamy drifts (0.86..0.97) + dusty midtones (0.50..0.78) + trodden tracks (0.20..0.40)
    drift_shaped = np.clip((drift - 0.14) / 0.64, 0.0, 1.0) ** 1.05
    chalk_cov = np.clip(
        0.24 + 0.72 * drift_shaped + 0.12 * (fine_powder - 0.5) + 0.08 * (sweep - 0.5) + 0.30 * seam_depth * (0.40 + 0.60 * drift_shaped),
        0.16,
        0.97,
    )
    # Visitor footprints & trodden scuffs brush chalk aside to expose darker worn pine underneath
    chalk_cov = np.clip(chalk_cov * (1.0 - 0.52 * scuff_mask), 0.14, 0.96).astype(np.float32)

    # Creamy champagne chalk powder colour (#dcd6c9 thick drifts, #cdc5b6 thin dusty haze)
    chalk_thick = srgb_to_lin(np.array([0.870, 0.845, 0.790], dtype=np.float32))  # #ded7c9
    chalk_thin = srgb_to_lin(np.array([0.795, 0.765, 0.705], dtype=np.float32))   # #cbc3b4
    chalk_col = chalk_thin[None, None, :] * (1.0 - drift_shaped[..., None]) + chalk_thick[None, None, :] * drift_shaped[..., None]
    chalk_col *= (0.94 + 0.12 * fine_powder[..., None])

    comp_lin = np.clip(bare_lin * (1.0 - chalk_cov[..., None]) + chalk_col * chalk_cov[..., None], 0.02, 0.88)
    comp_bc = lin_to_srgb(comp_lin).astype(np.float32)

    # Half-bury plank normal & AO inside thick chalk drifts! Add subtle soft mound relief for chalk piles.
    bury = np.clip((chalk_cov - 0.35) / 0.55, 0.0, 1.0)
    vn = pine_nrm * 2.0 - 1.0
    # Attenuate sharp wood grain/seams under thick chalk powder (keep seams partially visible in thin tracks)
    vn[..., 0] *= (1.0 - 0.78 * bury)
    vn[..., 1] *= (1.0 - 0.78 * bury)
    # Gentle low-frequency chalk-drift mound slope
    drift_sm = cv2.GaussianBlur(chalk_cov, (0, 0), sigmaX=12.0)
    gx = cv2.Sobel(drift_sm, cv2.CV_32F, 1, 0, ksize=3) * 1.6
    gy = cv2.Sobel(drift_sm, cv2.CV_32F, 0, 1, ksize=3) * 1.6
    vn[..., 0] = np.clip(vn[..., 0] - gx, -0.8, 0.8)
    vn[..., 1] = np.clip(vn[..., 1] - gy, -0.8, 0.8)
    vn[..., 2] = np.sqrt(np.clip(1.0 - vn[..., 0] ** 2 - vn[..., 1] ** 2, 0.15, 1.0))
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    comp_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

    # Chalk fills plank crevices -> AO rises inside drifts while bare tracks keep plank shadow
    comp_ao = np.clip(pine_ao * (1.0 - 0.65 * bury) + 0.96 * (0.65 * bury), 0.55, 1.0).astype(np.float32)
    # Matte chalk powder (0.95..0.98) vs slightly burnished worn pine in trodden paths (0.78..0.86)
    comp_rgh = np.clip(pine_rgh * (1.0 - chalk_cov) + 0.96 * chalk_cov, 0.78, 0.98).astype(np.float32)

    med_hex = write_all_tiers("runner-floor-boards", "", comp_bc, comp_nrm, comp_rgh, comp_ao, ph_c=1024, ph_n=512, ph_o=512)
    print(f"  runner-floor-boards reworked: med={med_hex} (chalk cov p10={np.percentile(chalk_cov,10):.2f} p50={np.median(chalk_cov):.2f} p90={np.percentile(chalk_cov,90):.2f})")

    mp = ASSETS / "runner-floor-boards" / "material.json"
    mdoc = json.loads(mp.read_text())
    mdoc["variants"][0]["achieved_median_srgb_hex"] = med_hex
    mdoc["footage_provenance"]["release3_chalk_drifts"] = (
        f"Uneven chalk-dusted ground floor ({med_hex}): weathered bare pine (#968a78) with domain-warped "
        "thick creamy chalk drifts (#ded7c9) half-burying plank seams and darker trodden boot-scuff tracks."
    )
    mp.write_text(json.dumps(mdoc, indent=2) + "\n")
    return med_hex, mdoc


def rework_wheel_red() -> tuple[str, dict]:
    print("=== [Release 3 Item 6] Calibrating ext-mill-paint/wheel-red to weathered Dutch oxide-red (IMG_2058 4K) ===")
    mat_dir = ASSETS / "ext-mill-paint"
    bc = np.asarray(Image.open(mat_dir / "wheel-red_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    nrm = np.asarray(Image.open(mat_dir / "wheel-red_normal_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    rgh = np.asarray(Image.open(mat_dir / "wheel-red_roughness_2k.png").convert("L"), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(mat_dir / "wheel-red_ao_2k.png").convert("L"), dtype=np.float32) / 255.0

    # Pull overly bright neon crimson (#b1363b) down to weathered dark Dutch oxide-red (#7c3638),
    # matching the 4K IMG_2058 wheel rim (#573a3e..#5f4146) while keeping shutter accents rich Dutch red!
    bc_lin = srgb_to_lin(bc)
    med_lin = np.median(bc_lin.reshape(-1, 3), axis=0)
    target_lin = srgb_to_lin(np.array([0.485, 0.212, 0.220], dtype=np.float32))  # #7c3638 weathered oxide-red
    out_lin = np.clip(bc_lin * (target_lin / np.maximum(med_lin, 0.005))[None, None, :], 0.01, 0.70)
    out_bc = lin_to_srgb(out_lin).astype(np.float32)

    med_hex = write_all_tiers("ext-mill-paint", "wheel-red_", out_bc, nrm, rgh, ao, ph_c=512, ph_n=512, ph_o=512)
    print(f"  ext-mill-paint/wheel-red calibrated: med={med_hex} (all 4 KTX2 tiers)")

    mp = mat_dir / "material.json"
    mdoc = json.loads(mp.read_text())
    for v in mdoc["variants"]:
        if v["id"] == "wheel-red":
            v["achieved_median_srgb_hex"] = med_hex
            v["frame_swatch_hex"] = med_hex
            v["frame_swatch_note"] = "IMG_2058 4K weathered dark Dutch oxide-red winding wheel rim & shutter paint"
    mp.write_text(json.dumps(mdoc, indent=2) + "\n")
    return med_hex, mdoc


def main() -> None:
    _, floor_doc = rework_chalk_floor()
    _, paint_doc = rework_wheel_red()
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "runner-floor-boards":
            cat["materials"][i] = floor_doc
        elif m["id"] == "ext-mill-paint":
            cat["materials"][i] = paint_doc
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Synced catalog.json for runner-floor-boards & ext-mill-paint.")


if __name__ == "__main__":
    main()
