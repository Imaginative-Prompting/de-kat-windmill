#!/usr/bin/env python3
"""Release 10 pantile roof calibration (`exterior-projected/shed-roof`, `exterior-projected/drying-shed`
top pantile band, and `ext-shed-cladding/red-pantiles`).

Fits the overly bright salmon-pink pantile roofs to the darker, browner terracotta measured via
`app/tools/surface-pair.py` on `2065`, `ext-2068`, and `2058` under `stage-exterior` light.
Leaves `drying-shed` bottom half (y=1024..2047: white chalk racks & black tarred walls) untouched.
"""
from __future__ import annotations

import argparse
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


def remap_roughness(r: np.ndarray, lo: float = 0.85, hi: float = 0.95) -> np.ndarray:
    """Pull damp weathered clay pantile roughness into matte [lo, hi] to prevent grazing sky-sheen washout."""
    p5, p95 = np.percentile(r, 5), np.percentile(r, 95)
    t = np.clip((r - p5) / max(p95 - p5, 1e-4), 0.0, 1.0)
    return (lo + t * (hi - lo)).astype(np.float32)


def export_variant(
    mat_id: str,
    prefix: str,
    bc_2k: np.ndarray,
    nrm_2k: np.ndarray,
    rgh_2k: np.ndarray,
    ao_2k: np.ndarray,
    ph_c: int,
    ph_n: int,
    ph_o: int,
) -> str:
    mat_dir = ASSETS / mat_id
    out_desk = ROOT / "app" / "public" / "textures" / mat_id
    out_phone = ROOT / "app" / "public" / "textures-phone" / mat_id
    out_prev = ROOT / "app" / "public" / "textures-preview" / mat_id
    for d in (out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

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
    enable_budget("calibrate_r10_pantile_roofs", budget_mb=1024)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=None, help="Directory holding untouched original 2K roof PNGs (defaults to checkout's assets/materials)")
    ap.add_argument("--w-gain", default="0.45,0.54,0.65", help="Linear RGB gain for shed-roof W slope (bottom half)")
    ap.add_argument("--e-gain", default="0.185,0.21,0.235", help="Linear RGB gain for shed-roof E slope (top half)")
    ap.add_argument("--dry-gain", default="0.34,0.48,0.58", help="Linear RGB gain for drying-shed roof (top half) & tileable red-pantiles")
    ap.add_argument("--rough", default="0.92,0.96", help="Matte clay pantile roughness range lo,hi")
    ap.add_argument("--force", action="store_true", help="Run even if source shed-roof W slope already looks calibrated")
    args = ap.parse_args()

    check_public_guard()

    src = Path(args.src) if args.src else ASSETS
    w_gain = np.array([float(x) for x in args.w_gain.split(",")], dtype=np.float32)
    e_gain = np.array([float(x) for x in args.e_gain.split(",")], dtype=np.float32)
    d_gain = np.array([float(x) for x in args.dry_gain.split(",")], dtype=np.float32)
    r_lo, r_hi = [float(x) for x in args.rough.split(",")]

    # Idempotency guard: untouched main shed-roof W slope has mean R ~168; calibrated has mean R ~116.
    sr_bc = load_rgb(src / "exterior-projected/shed-roof_basecolor_2k.png")
    w_mean_r = float(sr_bc[1024:, :, 0].mean() * 255.0)
    if args.src is None and not args.force and w_mean_r < 135.0:
        print(f"calibrate_r10_pantile_roofs: shed-roof W slope already calibrated (mean R={w_mean_r:.1f} < 135); skipping (pass --force to re-apply).")
        return

    # Read phone-tier resolutions from material.json so we preserve exact phone budgets
    ext_mj_path = ASSETS / "exterior-projected" / "material.json"
    ext_mj = json.loads(ext_mj_path.read_text())
    cl_mj_path = ASSETS / "ext-shed-cladding" / "material.json"
    cl_mj = json.loads(cl_mj_path.read_text())

    def phone_dims(mj: dict, vid: str) -> tuple[int, int, int]:
        v = next(x for x in mj["variants"] if x["id"] == vid)
        ph = v["files"]["ktx2_phone"]
        res = int(ph["resolution"])
        return res, int(ph.get("normal_resolution", 0)), int(ph.get("orm_resolution", res // 2))

    # 1. exterior-projected/shed-roof (top half y=0..1024 = East slope 2058, bottom half y=1024..2048 = West slope 2065/2068)
    sr_n = load_rgb(src / "exterior-projected/shed-roof_normal_2k.png")
    sr_r = load_l(src / "exterior-projected/shed-roof_roughness_2k.png")
    sr_ao = load_l(src / "exterior-projected/shed-roof_ao_2k.png")

    sr_lin = srgb_to_lin(sr_bc)
    sr_lin[:1024] *= e_gain[None, None, :]
    sr_lin[1024:] *= w_gain[None, None, :]
    sr_bc_new = lin_to_srgb(sr_lin)
    sr_r_new = remap_roughness(sr_r, r_lo, r_hi)

    ph_c, ph_n, ph_o = phone_dims(ext_mj, "shed-roof")
    sr_hex = export_variant("exterior-projected", "shed-roof_", sr_bc_new, sr_n, sr_r_new, sr_ao, ph_c, ph_n, ph_o)
    print(f"shed-roof: E mean={sr_bc_new[:1024].mean((0,1))*255}, W mean={sr_bc_new[1024:].mean((0,1))*255}, hex={sr_hex}, rough={sr_r_new.mean():.2f}")

    # 2. exterior-projected/drying-shed (ONLY top half y=0..1024 = pantile roof; bottom half untouched!)
    ds_bc = load_rgb(src / "exterior-projected/drying-shed_basecolor_2k.png")
    ds_n = load_rgb(src / "exterior-projected/drying-shed_normal_2k.png")
    ds_r = load_l(src / "exterior-projected/drying-shed_roughness_2k.png")
    ds_ao = load_l(src / "exterior-projected/drying-shed_ao_2k.png")

    ds_bc_new = ds_bc.copy()
    ds_bc_new[:1024] = lin_to_srgb(srgb_to_lin(ds_bc[:1024]) * d_gain[None, None, :])
    ds_r_new = ds_r.copy()
    ds_r_new[:1024] = remap_roughness(ds_r[:1024], r_lo, r_hi)

    ph_c, ph_n, ph_o = phone_dims(ext_mj, "drying-shed")
    ds_hex = export_variant("exterior-projected", "drying-shed_", ds_bc_new, ds_n, ds_r_new, ds_ao, ph_c, ph_n, ph_o)
    print(f"drying-shed: roof mean={ds_bc_new[:1024].mean((0,1))*255}, bottom unchanged, hex={ds_hex}, roof_rough={ds_r_new[:1024].mean():.2f}")

    # 3. ext-shed-cladding/red-pantiles (harmonized tileable fallback)
    rp_bc = load_rgb(src / "ext-shed-cladding/red-pantiles_basecolor_2k.png")
    rp_n = load_rgb(src / "ext-shed-cladding/red-pantiles_normal_2k.png")
    rp_r = load_l(src / "ext-shed-cladding/red-pantiles_roughness_2k.png")
    rp_ao = load_l(src / "ext-shed-cladding/red-pantiles_ao_2k.png")

    rp_bc_new = lin_to_srgb(srgb_to_lin(rp_bc) * d_gain[None, None, :])
    rp_r_new = remap_roughness(rp_r, r_lo, r_hi)
    ph_c, ph_n, ph_o = phone_dims(cl_mj, "red-pantiles")
    rp_hex = export_variant("ext-shed-cladding", "red-pantiles_", rp_bc_new, rp_n, rp_r_new, rp_ao, ph_c, ph_n, ph_o)
    print(f"ext-shed-cladding/red-pantiles: mean={rp_bc_new.mean((0,1))*255}, hex={rp_hex}, rough={rp_r_new.mean():.2f}")

    # Update material.json metadata (raise roughness_range upper cap to 0.98 so matte clay tiles stay specular-free)
    if ext_mj.get("pbr", {}).get("roughness_range", [0.35, 0.94])[1] < r_hi:
        ext_mj["pbr"]["roughness_range"][1] = round(float(r_hi), 2)
    for v in ext_mj["variants"]:
        if v["id"] == "shed-roof":
            v["achieved_median_srgb_hex"] = sr_hex
        elif v["id"] == "drying-shed":
            v["achieved_median_srgb_hex"] = ds_hex
    ext_mj.setdefault("footage_provenance", {})["release10_pantile_roof_fit"] = {
        "method": "Calibrated shed-roof (W & E slopes) and drying-shed top pantile band to the dark brown terracotta via app/tools/surface-pair.py on 2065, ext-2068, and 2058 under stage-exterior light; raised matte clay roughness to suppress grazing sky-sheen washout.",
        "w_gain_lin": [round(float(x), 4) for x in w_gain],
        "e_gain_lin": [round(float(x), 4) for x in e_gain],
        "dry_gain_lin": [round(float(x), 4) for x in d_gain],
        "roughness_range": [r_lo, r_hi],
    }
    ext_mj_path.write_text(json.dumps(ext_mj, indent=2) + "\n")

    for v in cl_mj["variants"]:
        if v["id"] == "red-pantiles":
            v["achieved_median_srgb_hex"] = rp_hex
    cl_mj_path.write_text(json.dumps(cl_mj, indent=2) + "\n")
    print("Updated material.json manifests cleanly.")


if __name__ == "__main__":
    main()
