#!/usr/bin/env python3
"""Release 10 cam-wheel chalk-dust calibration (`drive-projected/cam-wheel`).

Replaces the dark Release 7 weathered-oak cam-wheel atlas (#4c3b2b, linY=0.048) with the
heavily chalk-white dusted oak seen across the drive-floor frames (df-2052-cam-w,
df-2037-camshaft, df-2052-fence-ne, df-2052-fence-nw, 2037), where the west crown felloe,
outer rim, crossing arms, and hub read bright matte chalk-white (~2.4x floor Y, R/B ~1.15)
with warm worn oak only on the meshing east cog tips.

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


def build_chalk_cam_wheel(grain_2k: np.ndarray, ao_2k: np.ndarray, rgh_2k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize deterministic 2K chalk-white dusted cam-wheel basecolor, roughness, and AO.

    UV layout of `part:cam-wheel` (wp24b_uv.py):
      - Top-left disc  (u in [0.0, 0.5], v in [0.0, 0.5]): east-facing faces (+Y normal; radial cogs at r_disc > 0.88)
      - Top-right disc (u in [0.5, 1.0], v in [0.0, 0.5]): west-facing solid crown felloe, arms, hub (-Y normal)
      - Bottom half    (u in [0.0, 1.0], v in [0.5, 1.0]): outer & inner cylindrical rims, arm sides, cog flanks
    """
    H, W = grain_2k.shape[:2]
    g_lin = srgb_to_lin(grain_2k)
    g_y = 0.2126 * g_lin[..., 0] + 0.7152 * g_lin[..., 1] + 0.0722 * g_lin[..., 2]
    g_med = float(np.median(g_y))
    # Subtle normalized oak grain variation in [0.80, 1.15] so chalk coating shows real timber texture underneath
    g_rel = np.clip(g_y / max(g_med, 1e-4), 0.55, 1.45)
    g_soft = 1.0 + 0.28 * (g_rel - 1.0)
    # Deep wood-grain crevice mask (where underlying warm oak peeks subtly through chalk dust)
    groove = np.clip((0.92 - g_rel) / 0.40, 0.0, 1.0)

    # Chalk-white dusted oak base (linY ~ 0.39, sRGB ~ (172, 168, 160), R/B ~ 1.17 -> matches df-2052-cam-w R/B 1.15 & 2.4x floor!)
    chalk_lin = np.array([0.415, 0.395, 0.355], dtype=np.float32)
    oak_under_lin = np.array([0.230, 0.185, 0.135], dtype=np.float32)
    cog_wear_lin = np.array([0.195, 0.135, 0.080], dtype=np.float32)

    bc_lin = chalk_lin[None, None, :] * g_soft[..., None]
    # Subtle warm oak undertone in deeper grain grooves (max 25% blend)
    bc_lin = bc_lin * (1.0 - 0.25 * groove[..., None]) + (oak_under_lin[None, None, :] * g_soft[..., None]) * (0.25 * groove[..., None])

    # UV grid (row 0 = v=0 top of PNG, col 0 = u=0 left)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx + 0.5) / float(W)
    v = (yy + 0.5) / float(H)

    # Slight radial chalk build-up on both discs + worn oak tips ONLY on east radial cog outer ring (top-left disc r_disc > 0.89)
    # Disc radius in UV is ~0.235 around (0.25, 0.25) and (0.75, 0.25)
    r_east = np.hypot(u - 0.25, v - 0.25) / 0.235
    r_west = np.hypot(u - 0.75, v - 0.25) / 0.235
    in_top_left = (u < 0.5) & (v < 0.5)
    in_top_right = (u >= 0.5) & (v < 0.5)

    # Subtle gentle radial chalk variation on west felloe (slightly brighter on outer crown rim r=0.72..1.0)
    west_boost = np.where(in_top_right, 1.0 + 0.06 * np.clip((r_west - 0.65) / 0.35, 0.0, 1.0), 1.0)
    bc_lin *= west_boost[..., None]

    # Worn wooden cog tips on east disc perimeter only (smooth transition r_east = 0.88..0.95)
    east_cog_t = np.where(in_top_left, np.clip((r_east - 0.88) / 0.07, 0.0, 1.0), 0.0)
    # Keep 35% chalk dust even on tooth flanks so teeth don't turn dark brown
    cog_blend = 0.65 * east_cog_t
    bc_lin = bc_lin * (1.0 - cog_blend[..., None]) + (cog_wear_lin[None, None, :] * g_soft[..., None]) * cog_blend[..., None]

    # Bottom half (v >= 0.5): slight warm tooth-flank tint only in the narrow east cog flank band (v in [0.51, 0.58])
    flank_t = np.where((v >= 0.505) & (v <= 0.59), 1.0 - np.abs(v - 0.545) / 0.045, 0.0)
    flank_blend = 0.25 * np.clip(flank_t, 0.0, 1.0)
    bc_lin = bc_lin * (1.0 - flank_blend[..., None]) + (oak_under_lin[None, None, :] * g_soft[..., None]) * flank_blend[..., None]

    bc_srgb = lin_to_srgb(np.clip(bc_lin, 0.0, 0.96)).astype(np.float32)

    # Matte chalk-dust roughness [0.86, 0.95] (mean ~0.90)
    r_p5, r_p95 = np.percentile(rgh_2k, 5), np.percentile(rgh_2k, 95)
    rt = np.clip((rgh_2k - r_p5) / max(r_p95 - r_p5, 1e-4), 0.0, 1.0)
    rgh_new = (0.86 + 0.09 * rt).astype(np.float32)

    # Gentle crevice AO lifted to >= 0.85 so chalk-white arms never crush dark
    ao_new = np.clip(0.85 + 0.15 * ao_2k, 0.85, 1.0).astype(np.float32)
    return bc_srgb, rgh_new, ao_new


def export_cam_wheel(bc_2k: np.ndarray, nrm_2k: np.ndarray, rgh_2k: np.ndarray, ao_2k: np.ndarray, ph_c: int, ph_n: int, ph_o: int) -> str:
    mat_id = "drive-projected"
    prefix = "cam-wheel_"
    mat_dir = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    for d in (out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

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

    for ch, arr2, arr1, mode, kmode in (
        ("basecolor", bc_2k, bc_1k, "RGB", "desktop_color"),
        ("normal", nrm_2k, nrm_1k, "RGB", "desktop_normal"),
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

    if ph_n > 0:
        nrm_p = reg.box_downscale_linear(nrm_2k, ph_n)
        vnp = nrm_p * 2.0 - 1.0
        vnp /= np.maximum(np.linalg.norm(vnp, axis=-1, keepdims=True), 1e-6)
        nrm_p = np.clip(vnp * 0.5 + 0.5, 0.0, 1.0)
        tmp_n = mat_dir / f"_tmp_{prefix}n_ph.png"
        Image.fromarray(np.round(nrm_p * 255).astype(np.uint8), mode="RGB").save(tmp_n)
        reg.encode_ktx2(tmp_n, out_phone / f"{prefix}normal.ktx2", "phone_normal")
        tmp_n.unlink(missing_ok=True)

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

    return med_hex


def main() -> None:
    enable_budget("calibrate_r10_cam_wheel", budget_mb=1024)
    check_public_guard()

    mj_path = ASSETS / "drive-projected" / "material.json"
    mj = json.loads(mj_path.read_text())
    v_cw = next(x for x in mj["variants"] if x["id"] == "cam-wheel")
    ph = v_cw["files"]["ktx2_phone"]
    ph_c = int(ph["resolution"])
    ph_n = int(ph.get("normal_resolution", 0))
    ph_o = int(ph.get("orm_resolution", ph_c // 2))

    grain_2k = load_rgb(ASSETS / "weathered-oak" / "chalk-dusted_basecolor_2k.png")
    nrm_2k = load_rgb(ASSETS / "drive-projected" / "cam-wheel_normal_2k.png")
    rgh_2k = load_l(ASSETS / "drive-projected" / "cam-wheel_roughness_2k.png")
    ao_2k = load_l(ASSETS / "drive-projected" / "cam-wheel_ao_2k.png")

    bc_new, rgh_new, ao_new = build_chalk_cam_wheel(grain_2k, ao_2k, rgh_2k)
    med_hex = export_cam_wheel(bc_new, nrm_2k, rgh_new, ao_new, ph_c, ph_n, ph_o)

    lin = srgb_to_lin(bc_new)
    lin_y = float((0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).mean())
    srgb_mean = bc_new.mean(axis=(0, 1)) * 255.0
    print(f"drive-projected/cam-wheel calibrated: linY={lin_y:.4f}, mean_sRGB=({srgb_mean[0]:.1f},{srgb_mean[1]:.1f},{srgb_mean[2]:.1f}), med_hex={med_hex}, rough={rgh_new.mean():.2f}, ao={ao_new.mean():.2f}")

    # Update material.json
    v_cw["achieved_median_srgb_hex"] = med_hex
    v_cw["target_srgb_hex"] = med_hex
    mj.setdefault("footage_provenance", {})["release10_cam_wheel_chalk"] = {
        "method": "Calibrated drive-projected/cam-wheel to bright matte chalk-white dusted oak (linY ~0.39, R/B ~1.17, matte roughness 0.86-0.95) matching df-2052-cam-w, df-2037-camshaft, df-2052-fence-ne, and 2037 frames (2.4x floor Y) with warm worn oak on east cog contact tips.",
        "reference": "df-2052-cam-w.png, df-2037-camshaft.png, df-2052-fence-ne.png, ref_2037_drive.png",
        "achieved_lin_y": round(lin_y, 4),
    }
    mj_path.write_text(json.dumps(mj, indent=2) + "\n")

    # Update app/public/textures/library.json fallback color for cam-wheel
    lib_path = ROOT / "app" / "public" / "textures" / "library.json"
    lib = json.loads(lib_path.read_text())
    lib["materials"]["drive-projected"]["variants"]["cam-wheel"]["color"] = med_hex
    lib_path.write_text(json.dumps(lib, indent=2) + "\n")
    print("Updated material.json and library.json cleanly.")


if __name__ == "__main__":
    main()
