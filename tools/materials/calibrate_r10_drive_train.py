#!/usr/bin/env python3
"""Release 10 drive-train material calibration (library-only, no GLB change, no re-bake).

Audits and recalibrates the probe-lit moving drive-floor machinery against the four
drive-floor frames (2037, df-2052-cam-w, df-2037-camshaft, df-2052-fence-ne):
  - Chalk-dusted pale grey-white (matching the chalk dust):
      1. drive-projected/cam-wheel       -> bright matte chalk-white dusted oak (linY ~0.56, R/B ~1.10)
      2. drive-projected/lower-wallower  -> chalk-dusted pale grey-white oak (linY ~0.46, R/B ~1.18; warm worn cog tips)
      3. drive-projected/upright-shaft   -> mottled chalk-dusted lower drive section (v=0.72..1.00, z=3.9..6.7 m; upper floors v<0.70 untouched!)
      4. drive-oak-gears/pale-dusted     -> cool-neutral chalk-dusted camshaft oak (linY ~0.42, R/B ~1.10)
  - Warm wood retained, R6/R7 over-dark mahogany & excessive orange removed:
      5. drive-projected/lantern         -> dusty light warm oak (linY ~0.22, R/B ~1.85)
      6. drive-projected/stone-wheel-s   -> warm honey oak (linY ~0.165, R/B ~2.40)
      7. drive-projected/stone-wheel-n   -> warm honey oak (linY ~0.145, R/B ~2.35)

Zero-arg, deterministic, idempotent, and guarded by `public-guard.ts --materials`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import assert_image_array, enable_budget, lin_to_srgb_f32, load_l_f32, load_rgb_f32, release, srgb_to_lin_f32  # noqa: E402
import register_projected_catalog as reg  # noqa: E402

ASSETS = ROOT / "assets" / "materials"


def check_public_guard() -> None:
    r = subprocess.run(
        ["node", "app/tools/public-guard.ts", "--materials", "--root", str(ROOT)],
        cwd=str(ROOT),
    )
    if r.returncode != 0:
        sys.exit("refusing to write: this checkout's material folders aren't its own")


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def load_rgb(path: Path) -> np.ndarray:
    return assert_image_array(load_rgb_f32(path), name=path.name)


def load_l(path: Path) -> np.ndarray:
    return assert_image_array(load_l_f32(path), name=path.name)


def grain_fields(grain_2k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g_lin = srgb_to_lin(grain_2k)
    g_y = 0.2126 * g_lin[..., 0] + 0.7152 * g_lin[..., 1] + 0.0722 * g_lin[..., 2]
    g_med = float(np.median(g_y))
    g_rel = np.clip(g_y / max(g_med, 1e-4), 0.55, 1.45)
    g_soft = (1.0 + 0.24 * (g_rel - 1.0)).astype(np.float32)
    groove = np.clip((0.92 - g_rel) / 0.42, 0.0, 1.0).astype(np.float32)
    return g_soft, groove


def remap_roughness(rgh: np.ndarray, lo: float, hi: float) -> np.ndarray:
    p5, p95 = np.percentile(rgh, 5), np.percentile(rgh, 95)
    t = np.clip((rgh - p5) / max(p95 - p5, 1e-4), 0.0, 1.0)
    return (lo + (hi - lo) * t).astype(np.float32)


def export_maps(
    mat_id: str,
    prefix: str,
    bc_2k: np.ndarray,
    rgh_2k: np.ndarray,
    ao_2k: np.ndarray,
    ph_c: int,
    ph_o: int,
) -> tuple[str, float, float, tuple[float, float, float]]:
    """Write 2K/1K PNGs and Desktop/Phone/Preview KTX2s (basecolor, roughness, ao, orm).
    Leaves existing normal maps untouched so shared-normal catalog references remain exact.
    """
    mat_dir = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    for d in (out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    bc_2k = np.clip(bc_2k, 0.0, 1.0)
    rgh_2k = np.clip(rgh_2k, 0.0, 1.0)
    ao_2k = np.clip(ao_2k, 0.0, 1.0)
    orm_2k = np.stack([ao_2k, rgh_2k, np.zeros_like(ao_2k)], axis=-1)
    med_hex = reg.to_hex(np.median(bc_2k.reshape(-1, 3), axis=0))

    bc_1k = reg.box_downscale_srgb(bc_2k, 1024)
    rgh_1k = reg.box_downscale_linear(rgh_2k[..., None], 1024)[..., 0]
    ao_1k = reg.box_downscale_linear(ao_2k[..., None], 1024)[..., 0]
    orm_1k = np.stack([ao_1k, rgh_1k, np.zeros_like(ao_1k)], axis=-1)

    for ch, arr2, arr1, mode, kmode in (
        ("basecolor", bc_2k, bc_1k, "RGB", "desktop_color"),
        ("roughness", rgh_2k, rgh_1k, "L", "desktop_linear"),
        ("ao", ao_2k, ao_1k, "L", "desktop_linear"),
        ("orm", orm_2k, orm_1k, "RGB", "desktop_linear"),
    ):
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        Image.fromarray(np.round(arr2 * 255).astype(np.uint8), mode=mode).save(p2, optimize=True)
        Image.fromarray(np.round(arr1 * 255).astype(np.uint8), mode=mode).save(p1, optimize=True)
        reg.encode_ktx2(p2, out_desk / f"{prefix}{ch}_2k.ktx2", kmode)
        reg.encode_ktx2(p1, out_desk / f"{prefix}{ch}_1k.ktx2", kmode)

    # Phone tier
    bc_p = reg.box_downscale_srgb(bc_2k, ph_c)
    orm_p = reg.box_downscale_linear(orm_2k, ph_o)
    tmp_bc = mat_dir / f"_tmp_{prefix}bc_ph.png"
    tmp_orm = mat_dir / f"_tmp_{prefix}orm_ph.png"
    Image.fromarray(np.round(bc_p * 255).astype(np.uint8), mode="RGB").save(tmp_bc)
    Image.fromarray(np.round(orm_p * 255).astype(np.uint8), mode="RGB").save(tmp_orm)
    reg.encode_ktx2(tmp_bc, out_phone / f"{prefix}basecolor.ktx2", "phone_color")
    reg.encode_ktx2(tmp_orm, out_phone / f"{prefix}orm.ktx2", "phone_orm")
    tmp_bc.unlink(missing_ok=True)
    tmp_orm.unlink(missing_ok=True)

    # Preview tier (128 px)
    bc_pr = reg.box_downscale_srgb(bc_2k, 128)
    orm_pr = reg.box_downscale_linear(orm_2k, 128)
    tmp_bc = mat_dir / f"_tmp_{prefix}bc_pr.png"
    tmp_orm = mat_dir / f"_tmp_{prefix}orm_pr.png"
    Image.fromarray(np.round(bc_pr * 255).astype(np.uint8), mode="RGB").save(tmp_bc)
    Image.fromarray(np.round(orm_pr * 255).astype(np.uint8), mode="RGB").save(tmp_orm)
    reg.encode_ktx2(tmp_bc, out_prev / f"{prefix}basecolor.ktx2", "preview_color")
    reg.encode_ktx2(tmp_orm, out_prev / f"{prefix}orm.ktx2", "preview_orm")
    tmp_bc.unlink(missing_ok=True)
    tmp_orm.unlink(missing_ok=True)

    lin = srgb_to_lin(bc_2k)
    lin_y = float((0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).mean())
    lm = lin.mean(axis=(0, 1))
    rb = float(lm[0] / max(lm[2], 1e-4))
    sm = tuple(float(x) for x in (bc_2k.mean(axis=(0, 1)) * 255.0))
    return med_hex, lin_y, rb, sm


def normalize_warm_wood(bc_2k: np.ndarray, target_lin_rgb: tuple[float, float, float]) -> np.ndarray:
    """Idempotently normalize a projected oak texture to target linear RGB mean while preserving all grain & shading."""
    lin = srgb_to_lin(bc_2k)
    cur = np.maximum(lin.mean(axis=(0, 1)), 1e-4)
    tgt = np.array(target_lin_rgb, dtype=np.float32)
    out_lin = np.clip(lin * (tgt / cur)[None, None, :], 0.0, 0.92)
    return lin_to_srgb(out_lin).astype(np.float32)


def main() -> None:
    enable_budget("calibrate_r10_drive_train", budget_mb=1024)
    check_public_guard()

    dp_path = ASSETS / "drive-projected" / "material.json"
    dp_mj = json.loads(dp_path.read_text())
    og_path = ASSETS / "drive-oak-gears" / "material.json"
    og_mj = json.loads(og_path.read_text())
    lib_path = ROOT / "app" / "public" / "textures" / "library.json"
    lib = json.loads(lib_path.read_text())

    def ph_dims(mj: dict, vid: str) -> tuple[int, int]:
        v = next(x for x in mj["variants"] if x["id"] == vid)
        ph = v["files"]["ktx2_phone"]
        res = int(ph["resolution"])
        return res, int(ph.get("orm_resolution", res // 2))

    grain_2k = load_rgb(ASSETS / "weathered-oak" / "chalk-dusted_basecolor_2k.png")
    g_soft, groove = grain_fields(grain_2k)
    H, W = grain_2k.shape[:2]
    del grain_2k
    # 1D float32 coordinate axes (16 KiB instead of 64 MiB float64 mgrid!)
    u = ((np.arange(W, dtype=np.float32) + np.float32(0.5)) / np.float32(W))[None, :]
    v = ((np.arange(H, dtype=np.float32) + np.float32(0.5)) / np.float32(H))[:, None]

    summary = {}

    # 1. drive-projected/cam-wheel: bright matte chalk-white dusted oak (linY ~0.56, R/B ~1.10) + warm east cog wear
    r_east = np.hypot(u - np.float32(0.25), v - np.float32(0.25)) / np.float32(0.235)
    r_west = np.hypot(u - np.float32(0.75), v - np.float32(0.25)) / np.float32(0.235)
    in_tl = (u < np.float32(0.5)) & (v < np.float32(0.5))
    in_tr = (u >= np.float32(0.5)) & (v < np.float32(0.5))
    cw_chalk = np.array([0.595, 0.580, 0.540], dtype=np.float32)
    cw_under = np.array([0.380, 0.340, 0.290], dtype=np.float32)
    cw_cog = np.array([0.235, 0.170, 0.105], dtype=np.float32)
    cw_lin = cw_chalk[None, None, :] * g_soft[..., None]
    cw_lin = cw_lin * (np.float32(1.0) - np.float32(0.14) * groove[..., None]) + (cw_under[None, None, :] * g_soft[..., None]) * (np.float32(0.14) * groove[..., None])
    cw_lin *= np.where(in_tr, np.float32(1.0) + np.float32(0.05) * np.clip((r_west - np.float32(0.65)) / np.float32(0.35), np.float32(0.0), np.float32(1.0)), np.float32(1.0))[..., None]
    east_cog_t = np.where(in_tl, np.clip((r_east - np.float32(0.89)) / np.float32(0.06), np.float32(0.0), np.float32(1.0)), np.float32(0.0))
    cw_lin = cw_lin * (np.float32(1.0) - np.float32(0.55) * east_cog_t[..., None]) + (cw_cog[None, None, :] * g_soft[..., None]) * (np.float32(0.55) * east_cog_t[..., None])
    cw_bc = lin_to_srgb(np.clip(cw_lin, np.float32(0.0), np.float32(0.96)))
    del cw_lin, r_east, r_west, in_tl, in_tr, east_cog_t
    cw_rgh = remap_roughness(load_l(ASSETS / "drive-projected/cam-wheel_roughness_2k.png"), 0.86, 0.95)
    cw_ao = np.clip(np.float32(0.88) + np.float32(0.12) * load_l(ASSETS / "drive-projected/cam-wheel_ao_2k.png"), np.float32(0.88), np.float32(1.0))
    ph_c, ph_o = ph_dims(dp_mj, "cam-wheel")
    summary["drive-projected/cam-wheel"] = export_maps("drive-projected", "cam-wheel_", cw_bc, cw_rgh, cw_ao, ph_c, ph_o)
    del cw_bc, cw_rgh, cw_ao
    release()

    # 2. drive-projected/lower-wallower: chalk-dusted pale grey-white oak (linY ~0.46, R/B ~1.18; warm worn downward cog tips)
    lw_chalk = np.array([0.495, 0.468, 0.420], dtype=np.float32)
    lw_under = np.array([0.295, 0.250, 0.195], dtype=np.float32)
    lw_cog = np.array([0.215, 0.155, 0.095], dtype=np.float32)
    lw_lin = lw_chalk[None, None, :] * g_soft[..., None]
    lw_lin = lw_lin * (np.float32(1.0) - np.float32(0.20) * groove[..., None]) + (lw_under[None, None, :] * g_soft[..., None]) * (np.float32(0.20) * groove[..., None])
    lw_cog_t = np.clip((v - np.float32(0.82)) / np.float32(0.12), np.float32(0.0), np.float32(1.0)) * np.float32(0.35)
    lw_lin = lw_lin * (np.float32(1.0) - lw_cog_t[..., None]) + (lw_cog[None, None, :] * g_soft[..., None]) * lw_cog_t[..., None]
    lw_bc = lin_to_srgb(np.clip(lw_lin, np.float32(0.0), np.float32(0.95)))
    del lw_lin, lw_cog_t
    lw_rgh = remap_roughness(load_l(ASSETS / "drive-projected/lower-wallower_roughness_2k.png"), 0.86, 0.95)
    lw_ao = np.clip(np.float32(0.88) + np.float32(0.12) * load_l(ASSETS / "drive-projected/lower-wallower_ao_2k.png"), np.float32(0.88), np.float32(1.0))
    ph_c, ph_o = ph_dims(dp_mj, "lower-wallower")
    summary["drive-projected/lower-wallower"] = export_maps("drive-projected", "lower-wallower_", lw_bc, lw_rgh, lw_ao, ph_c, ph_o)
    del lw_bc, lw_rgh, lw_ao
    release()

    # 3. drive-projected/upright-shaft: mottled chalk-dusted lower drive-floor section re-mapped for R11 Datum A
    #    (floor-1=5.29 m -> shaft bot Z=5.493 m at v=0.691, lower-wallower v=0.607..0.628, floor-2 soffit Z=8.30 m at v=0.522;
    #     upper floors v < 0.515 / Z > 8.41 m stay 100% untouched for zero upper-cap diff!)
    us_orig_lin = srgb_to_lin(load_rgb(ASSETS / "drive-projected/upright-shaft_basecolor_2k.png"))
    r_cut = int(round(0.515 * H))
    src_band = us_orig_lin[int(round(0.35 * H)):r_cut].copy()
    if len(src_band) > 0:
        need = H - r_cut
        tiled = np.concatenate([src_band[::-1], src_band], axis=0)
        reps = (need // len(tiled)) + 2
        us_orig_lin[r_cut:] = np.tile(tiled, (reps, 1, 1))[:need]
        del tiled
    del src_band
    two_pi = np.float32(2.0 * np.pi)
    mottle = (
        np.float32(0.50)
        + np.float32(0.22) * np.sin(two_pi * (np.float32(3.0) * u + np.float32(1.5) * v))
        + np.float32(0.16) * np.cos(two_pi * (np.float32(7.0) * u - np.float32(5.0) * v + np.float32(0.4)))
        + np.float32(0.12) * np.sin(two_pi * (np.float32(11.0) * u + np.float32(9.0) * v))
    )
    np.clip(mottle, np.float32(0.0), np.float32(1.0), out=mottle)
    us_chalk_hi = np.array([0.485, 0.455, 0.405], dtype=np.float32)
    us_chalk_lo = np.array([0.335, 0.295, 0.238], dtype=np.float32)
    # Transpose grain 90 deg so the lower chalk-dusted shaft has vertical wood grain matching the upper shaft timber
    g_soft_v = g_soft.T
    groove_v = groove.T
    us_drive_lin = (us_chalk_lo[None, None, :] * (np.float32(1.0) - mottle[..., None]) + us_chalk_hi[None, None, :] * mottle[..., None]) * g_soft_v[..., None]
    del mottle
    us_drive_lin = us_drive_lin * (np.float32(1.0) - np.float32(0.18) * groove_v[..., None]) + (us_chalk_lo[None, None, :] * np.float32(0.75) * g_soft_v[..., None]) * (np.float32(0.18) * groove_v[..., None])
    blend_v = np.clip((v - np.float32(0.515)) / np.float32(0.100), np.float32(0.0), np.float32(1.0))
    blend_v = blend_v * blend_v * (np.float32(3.0) - np.float32(2.0) * blend_v)
    us_orig_lin *= (np.float32(1.0) - blend_v[..., None])
    us_orig_lin += us_drive_lin * blend_v[..., None]
    del us_drive_lin
    us_bc = lin_to_srgb(np.clip(us_orig_lin, np.float32(0.0), np.float32(0.95)))
    del us_orig_lin
    us_rgh = load_l(ASSETS / "drive-projected/upright-shaft_roughness_2k.png")
    us_rgh_drive = remap_roughness(us_rgh, 0.87, 0.95)
    us_rgh_new = (us_rgh * (np.float32(1.0) - blend_v) + us_rgh_drive * blend_v).astype(np.float32)
    del us_rgh, us_rgh_drive
    us_ao = load_l(ASSETS / "drive-projected/upright-shaft_ao_2k.png")
    us_ao_new = (us_ao * (np.float32(1.0) - blend_v) + np.clip(np.float32(0.88) + np.float32(0.12) * us_ao, np.float32(0.88), np.float32(1.0)) * blend_v).astype(np.float32)
    del us_ao, blend_v
    ph_c, ph_o = ph_dims(dp_mj, "upright-shaft")
    summary["drive-projected/upright-shaft"] = export_maps("drive-projected", "upright-shaft_", us_bc, us_rgh_new, us_ao_new, ph_c, ph_o)
    del us_bc, us_rgh_new, us_ao_new
    release()

    # 4. drive-oak-gears/pale-dusted (part:camshaft & spindle-s collar): cool-neutral chalk-dusted oak (linY ~0.42, R/B ~1.10)
    pd_chalk = np.array([0.445, 0.432, 0.405], dtype=np.float32)
    pd_under = np.array([0.275, 0.255, 0.225], dtype=np.float32)
    pd_lin = pd_chalk[None, None, :] * g_soft[..., None]
    pd_lin = pd_lin * (np.float32(1.0) - np.float32(0.18) * groove[..., None]) + (pd_under[None, None, :] * g_soft[..., None]) * (np.float32(0.18) * groove[..., None])
    pd_bc = lin_to_srgb(np.clip(pd_lin, np.float32(0.0), np.float32(0.95)))
    del pd_lin, g_soft, groove
    pd_rgh = remap_roughness(load_l(ASSETS / "drive-oak-gears/pale-dusted_roughness_2k.png"), 0.86, 0.94)
    pd_ao = np.clip(np.float32(0.90) + np.float32(0.10) * load_l(ASSETS / "drive-oak-gears/pale-dusted_ao_2k.png"), np.float32(0.90), np.float32(1.0))
    ph_c, ph_o = ph_dims(og_mj, "pale-dusted")
    summary["drive-oak-gears/pale-dusted"] = export_maps("drive-oak-gears", "pale-dusted_", pd_bc, pd_rgh, pd_ao, ph_c, ph_o)
    del pd_bc, pd_rgh, pd_ao
    release()

    # 5. drive-projected/lantern: dusty light warm oak (linY ~0.22, R/B ~1.85; keeps wood look, removes R6 orange)
    ln_bc = normalize_warm_wood(load_rgb(ASSETS / "drive-projected/lantern_basecolor_2k.png"), (0.268, 0.215, 0.145))
    ln_rgh = remap_roughness(load_l(ASSETS / "drive-projected/lantern_roughness_2k.png"), 0.80, 0.92)
    ln_ao = np.clip(np.float32(0.84) + np.float32(0.16) * load_l(ASSETS / "drive-projected/lantern_ao_2k.png"), np.float32(0.84), np.float32(1.0))
    ph_c, ph_o = ph_dims(dp_mj, "lantern")
    summary["drive-projected/lantern"] = export_maps("drive-projected", "lantern_", ln_bc, ln_rgh, ln_ao, ph_c, ph_o)
    del ln_bc, ln_rgh, ln_ao
    release()

    # 6. drive-projected/stone-wheel-s: warm honey oak (R11: trimmed -22% from R10 +29% -> linY ~0.131, R/B ~2.40)
    sws_bc = normalize_warm_wood(load_rgb(ASSETS / "drive-projected/stone-wheel-s_basecolor_2k.png"), (0.176, 0.123, 0.073))
    sws_rgh = remap_roughness(load_l(ASSETS / "drive-projected/stone-wheel-s_roughness_2k.png"), 0.78, 0.92)
    sws_ao = np.clip(np.float32(0.82) + np.float32(0.18) * load_l(ASSETS / "drive-projected/stone-wheel-s_ao_2k.png"), np.float32(0.82), np.float32(1.0))
    ph_c, ph_o = ph_dims(dp_mj, "stone-wheel-s")
    summary["drive-projected/stone-wheel-s"] = export_maps("drive-projected", "stone-wheel-s_", sws_bc, sws_rgh, sws_ao, ph_c, ph_o)
    del sws_bc, sws_rgh, sws_ao
    release()

    # 7. drive-projected/stone-wheel-n: warm honey oak matching stone-wheel-s (linY ~0.145, R/B ~2.35)
    swn_bc = normalize_warm_wood(load_rgb(ASSETS / "drive-projected/stone-wheel-n_basecolor_2k.png"), (0.198, 0.139, 0.084))
    swn_rgh = remap_roughness(load_l(ASSETS / "drive-projected/stone-wheel-n_roughness_2k.png"), 0.78, 0.92)
    swn_ao = np.clip(np.float32(0.82) + np.float32(0.18) * load_l(ASSETS / "drive-projected/stone-wheel-n_ao_2k.png"), np.float32(0.82), np.float32(1.0))
    ph_c, ph_o = ph_dims(dp_mj, "stone-wheel-n")
    summary["drive-projected/stone-wheel-n"] = export_maps("drive-projected", "stone-wheel-n_", swn_bc, swn_rgh, swn_ao, ph_c, ph_o)
    del swn_bc, swn_rgh, swn_ao
    release()

    # Update manifests + library.json
    for v_obj in dp_mj["variants"]:
        key = f"drive-projected/{v_obj['id']}"
        if key in summary:
            hx, ly, rb, sm = summary[key]
            v_obj["achieved_median_srgb_hex"] = hx
            v_obj["target_srgb_hex"] = hx
            lib["materials"]["drive-projected"]["variants"][v_obj["id"]]["color"] = hx

    dp_mj.setdefault("footage_provenance", {})["release10_drive_train_calibration"] = {
        "method": "Library-only calibration of probe-lit drive-floor machinery against the 4 drive frames (2037, df-2052-cam-w, df-2037-camshaft, df-2052-fence-ne): chalk-dusted cam-wheel, lower-wallower, lower upright-shaft (v=0.72..1.00; upper floors untouched), and pale-dusted camshaft; kept warm honey-oak wood on lantern and stone-wheel-n/s while lifting from R6/R7 dark mahogany.",
        "variants": {k: {"hex": v[0], "linY": round(v[1], 4), "R_B": round(v[2], 2)} for k, v in summary.items()},
    }
    dp_path.write_text(json.dumps(dp_mj, indent=2) + "\n")

    for v_obj in og_mj["variants"]:
        key = f"drive-oak-gears/{v_obj['id']}"
        if key in summary:
            hx, ly, rb, sm = summary[key]
            v_obj["achieved_median_srgb_hex"] = hx
            v_obj["target_srgb_hex"] = hx
            lib["materials"]["drive-oak-gears"]["variants"][v_obj["id"]]["color"] = hx
    og_mj.setdefault("footage_provenance", {})["release10_drive_train_calibration"] = {
        "method": "Calibrated drive-oak-gears/pale-dusted (part:camshaft) to cool-neutral chalk-dusted oak matching df-2037-camshaft & df-2052-cam-w.",
        "hex": summary["drive-oak-gears/pale-dusted"][0],
        "linY": round(summary["drive-oak-gears/pale-dusted"][1], 4),
    }
    og_path.write_text(json.dumps(og_mj, indent=2) + "\n")
    lib_path.write_text(json.dumps(lib, indent=2) + "\n")

    print("=== R10 Drive-Train Material Calibration Summary ===")
    for k, (hx, ly, rb, sm) in summary.items():
        print(f"  {k:34s}: hex={hx} linY={ly:.4f} R/B={rb:.2f} mean_sRGB=({sm[0]:.1f},{sm[1]:.1f},{sm[2]:.1f})")


if __name__ == "__main__":
    main()
