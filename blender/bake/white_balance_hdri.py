"""White-balance overcast_30nov_2k.exr and overcast_30nov_1k.hdr to the neutral overcast sky.

Applies a single luminance-preserving per-channel RGB scale derived from the overcast 30 Nov
stage footage (2042-f93 & 2051-f195 neutral sky lin/Y = [0.9784, 1.0037, 1.0274], B/R_lin = 1.050)
directly to BOTH the 2K Blender EXR and the 1K Three.js Radiance HDR so Cycles baking and runtime
specular IBL share the exact same white-balanced sky asset.

R13 (docs/release-13-c-light.md, decision 2, approved 5 Dec): `--physical-zaan --sky-chroma 1.106 1.277` keeps R12's
physical model but gives the sky the source measured colour (linear G/R, B/R of the four unclipped frames) instead of a
neutral one: no white-balancing gain afterwards, luminance and clouds kept.

Every mode starts from the untouched 30 Nov originals (checked by hash): --orig-dir holds them (default: the backup
under /tmp, made from the repo's files only if those still are the originals).

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background \
        --python lanes/model/blender/bake/white_balance_hdri.py -- --physical-zaan --sky-chroma 1.106 1.277
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXR_PATH = REPO / "assets" / "env" / "hdri" / "overcast_30nov_2k.exr"
HDR_PATH = REPO / "app" / "public" / "env" / "hdri" / "overcast_30nov_1k.hdr"
BACKUP_DIR = Path("/tmp/r12-hdri-orig")
# The untouched 30 Nov files every mode works from; converting an already converted sky would be silently wrong.
ORIGINAL_SHA256 = {
    "overcast_30nov_2k.exr": "f7e352a7ec674c106681c77646055caf26cece8acdfea31dd06c30ca05ad52dc",
    "overcast_30nov_1k.hdr": "3d5b95033feb1fbbe3881ecbbda5e3732dc0476201b0f16c3d430ad69659cc08",
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Luminance-preserving RGB white-balance for overcast_30nov EXR + HDR")
    p.add_argument("--target-lin", nargs=3, type=float, default=None, help="Target sky linear chromaticity [R G B] (relative to white paint)")
    p.add_argument("--scale", nargs=3, type=float, default=None, help="Explicit per-channel RGB scale [sR sG sB]")
    p.add_argument("--physical-zaan", action="store_true", help="Apply R12 (a)+(b) physical Zaanse Schans HDR fix: uniform overcast sky over elevation + West Zaan Fresnel water + East IMG_2058 land + neutral paint WB")
    p.add_argument("--sky-chroma", nargs=2, type=float, default=None, metavar=("G_OVER_R", "B_OVER_R"),
                   help="With --physical-zaan: the sky's own linear colour (R13: 1.106 1.277), with no white-balancing gain")
    p.add_argument("--orig-dir", default=None, help="Folder holding the untouched 30 Nov overcast_30nov_2k.exr and _1k.hdr")
    p.add_argument("--receipt", default=None, help="Where to write the JSON receipt (default: in the originals' folder)")
    p.add_argument("--restore", action="store_true", help="Restore original unmodified EXR + HDR")
    args = p.parse_args(argv)
    if args.sky_chroma and not args.physical_zaan:
        p.error("--sky-chroma goes with --physical-zaan")
    return args


def lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def write_radiance_hdr(path: Path, rgb: np.ndarray) -> None:
    """Write top-down float32 (H, W, 3) linear RGB array to Radiance RGBE .hdr (uncompressed scanlines)."""
    h, w, _ = rgb.shape
    v = np.maximum(rgb[..., 0], np.maximum(rgb[..., 1], rgb[..., 2]))
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = v > 1e-32
    mant, exp = np.frexp(v[nz])
    scale = (mant * 256.0) / v[nz]
    rgbe[nz, 0] = np.clip(rgb[nz, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 1] = np.clip(rgb[nz, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 2] = np.clip(rgb[nz, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    with path.open("wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode("ascii"))
        f.write(rgbe.tobytes())


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measure_sky(arr_topdown: np.ndarray, label: str) -> dict:
    h = arr_topdown.shape[0]
    sky = arr_topdown[: h // 2]
    m = sky.mean(axis=(0, 1)).astype(np.float64)
    y = float(0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2])
    mn = m / max(y, 1e-9)
    srgb = np.round(lin_to_srgb(mn * 0.71) * 255.0, 1)
    print(f"[wb] {label:28s}: lin={m.round(4).tolist()} lin/Y={mn.round(4).tolist()} B/R_lin={m[2]/m[0]:.3f} sRGB@Y0.71={srgb.tolist()}")
    return {"lin": m.round(5).tolist(), "lin_norm": mn.round(4).tolist(), "b_over_r_lin": round(float(m[2] / m[0]), 4), "srgb_at_y071": srgb.tolist()}


def apply_physical_zaan_topdown(
    rgb: np.ndarray, rot_y_rad: float = 0.436, sky_chroma: tuple[float, float] | None = None
) -> tuple[np.ndarray, dict]:
    """Apply director-approved R12 physical (a)+(b) HDR fix to top-down float32 (H, W, 3) linear equirectangular:
    (a) Equalize upper sky (0..90 deg) chromaticity per row to uniform overcast canopy (preserving exact per-row
        luminance Y(theta) and all cloud structure);
    (b) Replace synthetic bright-blue lower hemisphere with real De Kat surroundings:
        - West (Zaan river): Schlick Fresnel reflection of mirrored uniform sky (IOR 1.333, F0=0.02)
          + measured IMG_2065 murky Zaan peat-water scattering (rho_peat = [0.072, 0.064, 0.046]);
        - East (Zaanse Schans land): measured IMG_2058 autumn reeds/grass/dyke/shed reflectance
          (rho_land = [0.145, 0.130, 0.098], B/R = 0.676) with 5-deg horizon mist transition;
    Then apply ONE luminance-preserving global WB gain so mean lit paint irradiance = neutral D65 (Target A).
    With `sky_chroma` (G/R, B/R) the sky gets exactly that colour instead and there is no gain (R13: the source sky)."""
    h, w, _ = rgb.shape
    theta = (np.arange(h) + 0.5) / h * math.pi
    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]
    d_omega = (math.pi / h) * (2.0 * math.pi / w) * sin_t

    sky_norm = np.array([0.892, 1.008, 1.196], dtype=np.float32)  # uniform zenith overcast chromaticity, Y=1.0
    if sky_chroma is not None:
        g_r, b_r = sky_chroma
        y1 = 0.2126 + 0.7152 * g_r + 0.0722 * b_r
        sky_norm = np.array([1.0 / y1, g_r / y1, b_r / y1], dtype=np.float32)
    out = rgb.astype(np.float32, copy=True)
    for y in range(h // 2):
        row = out[y]
        rm = row.mean(axis=0)
        ry = float(0.2126 * rm[0] + 0.7152 * rm[1] + 0.0722 * rm[2])
        if ry < 1e-6:
            continue
        out[y] = row * (sky_norm / np.maximum(rm / ry, 1e-6))[None, :]

    w_up = np.maximum(0.0, cos_t) * d_omega
    e_sky = (out * w_up[..., None]).sum(axis=(0, 1)) / math.pi

    u = (np.arange(w) + 0.5) / w
    lx = -np.cos(2.0 * math.pi * u)
    lz = -np.sin(2.0 * math.pi * u)
    wx = lx * math.cos(rot_y_rad) + lz * math.sin(rot_y_rad)
    wz = -lx * math.sin(rot_y_rad) + lz * math.cos(rot_y_rad)
    w_water = np.clip(0.5 - wx / 0.35, 0.0, 1.0)
    w_water = (w_water * w_water * (3.0 - 2.0 * w_water)).astype(np.float32)

    rho_land = np.array([0.145, 0.130, 0.098], dtype=np.float32)
    rho_peat = np.array([0.072, 0.064, 0.046], dtype=np.float32)
    l_land_c = e_sky * rho_land
    l_peat_c = e_sky * rho_peat

    for y in range(h // 2, h):
        y_mir = max(0, min(h // 2 - 1, h - 1 - y))
        alpha = theta[y] - 0.5 * math.pi
        fresnel = 0.02 + 0.98 * ((1.0 - math.sin(alpha)) ** 5)
        l_water = fresnel * out[y_mir] + (1.0 - fresnel) * l_peat_c[None, :]
        t_mist = min(1.0, alpha / math.radians(5.0))
        t_mist = t_mist * t_mist * (3.0 - 2.0 * t_mist)
        l_land = (1.0 - t_mist) * (out[y_mir] * 0.65) + t_mist * l_land_c[None, :]
        out[y] = w_water[:, None] * l_water + (1.0 - w_water[:, None]) * l_land

    def eval_vert(arr_in: np.ndarray, nx: float, nz: float) -> dict:
        c_inc = np.maximum(0.0, sin_t * (wx[None, :] * nx + wz[None, :] * nz))
        es = (arr_in * (c_inc * d_omega * (cos_t >= 0))[..., None]).sum(axis=(0, 1)) / math.pi
        eg = (arr_in * (c_inc * d_omega * (cos_t < 0))[..., None]).sum(axis=(0, 1)) / math.pi
        et = es + eg
        return {
            "e_tot": et.round(4).tolist(),
            "gnd_share_pct": round(float(eg.mean() / max(et.mean(), 1e-9) * 100.0), 1),
            "e_gnd_br": round(float(eg[2] / max(eg[0], 1e-9)), 4),
            "e_tot_br": round(float(et[2] / max(et[0], 1e-9)), 4),
        }

    v_north = eval_vert(out, 0.0, -1.0)
    e_ref = 0.5 * (e_sky + np.array(v_north["e_tot"], dtype=np.float64))
    y_ref = float(0.2126 * e_ref[0] + 0.7152 * e_ref[1] + 0.0722 * e_ref[2])
    wb_gain = (y_ref / np.maximum(e_ref, 1e-9)).astype(np.float32)
    if sky_chroma is not None:
        wb_gain = np.ones(3, dtype=np.float32)
    out *= wb_gain[None, None, :]

    stats = {
        "wb_gain_rgb": wb_gain.round(4).tolist(),
        "west_zaan": eval_vert(out, -1.0, 0.0),
        "east_land": eval_vert(out, 1.0, 0.0),
        "north_shore": eval_vert(out, 0.0, -1.0),
    }
    return out, stats


def main() -> None:
    args = parse_args()
    orig_dir = Path(args.orig_dir) if args.orig_dir else BACKUP_DIR
    orig_dir.mkdir(parents=True, exist_ok=True)
    orig_exr = orig_dir / EXR_PATH.name
    orig_hdr = orig_dir / HDR_PATH.name
    for current, orig in ((EXR_PATH, orig_exr), (HDR_PATH, orig_hdr)):
        if not orig.exists() and sha256(current) == ORIGINAL_SHA256[current.name]:
            shutil.copy2(current, orig)
        if not orig.exists() or sha256(orig) != ORIGINAL_SHA256[orig.name]:
            raise SystemExit(f"[wb] {orig} is not the untouched 30 Nov {orig.name}; pass --orig-dir with the originals")
    if args.restore:
        shutil.copy2(orig_exr, EXR_PATH)
        shutil.copy2(orig_hdr, HDR_PATH)
        print(f"[wb] Restored originals: EXR={sha256(EXR_PATH)[:8]} HDR={sha256(HDR_PATH)[:8]}")
        return

    # 1. Load 2K EXR from immutable original backup
    img_exr = bpy.data.images.load(str(orig_exr), check_existing=False)
    w, h = img_exr.size[0], img_exr.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img_exr.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, 4)
    before_exr = measure_sky(arr[::-1, :, :3], "2K EXR BEFORE")

    phys_stats = None
    scale_rgb = None
    if args.physical_zaan:
        td_exr, phys_stats = apply_physical_zaan_topdown(arr[::-1, :, :3], sky_chroma=args.sky_chroma)
        arr[..., :3] = td_exr[::-1]
        scale_rgb = np.array(phys_stats["wb_gain_rgb"], dtype=np.float64)
        print(f"[wb] Applied physical Zaan (a)+(b) to 2K EXR: {phys_stats}")
    else:
        if args.scale is not None:
            scale_rgb = np.array(args.scale, dtype=np.float64)
        elif args.target_lin is not None:
            targ = np.array(args.target_lin, dtype=np.float64)
            targ = targ / max(0.2126 * targ[0] + 0.7152 * targ[1] + 0.0722 * targ[2], 1e-9)
            cur = np.array(before_exr["lin_norm"], dtype=np.float64)
            raw = targ / np.maximum(cur, 1e-9)
            luma = 0.2126 * cur[0] * raw[0] + 0.7152 * cur[1] * raw[1] + 0.0722 * cur[2] * raw[2]
            scale_rgb = raw / max(luma, 1e-9)
        else:
            raise SystemExit("Pass --physical-zaan, --target-lin R G B, --scale sR sG sB, or --restore")
        scale_f32 = scale_rgb.astype(np.float32)
        print(f"[wb] Applying luminance-preserving scale RGB = {scale_rgb.round(4).tolist()}")
        arr[..., :3] *= scale_f32[None, None, :]

    after_exr = measure_sky(arr[::-1, :, :3], "2K EXR AFTER")
    img_exr.pixels.foreach_set(arr.ravel())
    img_exr.filepath_raw = str(EXR_PATH)
    img_exr.file_format = "OPEN_EXR"
    img_exr.save()
    bpy.data.images.remove(img_exr)

    # 2. Process 1K HDR from immutable original backup
    img_hdr = bpy.data.images.load(str(orig_hdr), check_existing=False)
    wh, hh = img_hdr.size[0], img_hdr.size[1]
    buf_h = np.empty(wh * hh * 4, dtype=np.float32)
    img_hdr.pixels.foreach_get(buf_h)
    arr_h = buf_h.reshape(hh, wh, 4)
    before_hdr = measure_sky(arr_h[::-1, :, :3], "1K HDR BEFORE")
    if args.physical_zaan:
        td_hdr, phys_stats_1k = apply_physical_zaan_topdown(arr_h[::-1, :, :3], sky_chroma=args.sky_chroma)
        arr_h[..., :3] = td_hdr[::-1]
        print(f"[wb] Applied physical Zaan (a)+(b) to 1K HDR: {phys_stats_1k}")
    else:
        arr_h[..., :3] *= scale_rgb.astype(np.float32)[None, None, :]
    after_hdr = measure_sky(arr_h[::-1, :, :3], "1K HDR AFTER")
    img_hdr.pixels.foreach_set(arr_h.ravel())
    img_hdr.filepath_raw = str(HDR_PATH)
    img_hdr.file_format = "HDR"
    img_hdr.save()
    bpy.data.images.remove(img_hdr)

    receipt = {
        "mode": "physical_zaan" if args.physical_zaan else "uniform_scale",
        "scale_rgb": scale_rgb.round(4).tolist(),
        "sky_chroma_gr_br": args.sky_chroma,
        "target_lin": args.target_lin,
        "physical_zaan_stats": phys_stats,
        "exr_path": str(EXR_PATH),
        "exr_sha256_before": sha256(orig_exr),
        "exr_sha256_after": sha256(EXR_PATH),
        "exr_bytes_after": EXR_PATH.stat().st_size,
        "hdr_path": str(HDR_PATH),
        "hdr_sha256_before": sha256(orig_hdr),
        "hdr_sha256_after": sha256(HDR_PATH),
        "hdr_bytes_after": HDR_PATH.stat().st_size,
        "before_exr": before_exr,
        "after_exr": after_exr,
        "before_hdr": before_hdr,
        "after_hdr": after_hdr,
    }
    receipt_path = Path(args.receipt) if args.receipt else orig_dir / "wb_receipt.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[wb] Done! 1K HDR={HDR_PATH.stat().st_size:,} B ({receipt['hdr_sha256_after'][:8]}), 2K EXR={EXR_PATH.stat().st_size:,} B ({receipt['exr_sha256_after'][:8]})")


if __name__ == "__main__":
    main()
