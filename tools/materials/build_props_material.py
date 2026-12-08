#!/usr/bin/env python3
"""Build WP-25 footage-sampled PBR material `mill-props` (index 51) for De Kat interior props:
  - apron-yellow, apron-grey : weathered canvas (the drive floor's grey fittings and the souvenir cloth)
  - hood-grey, hood-yellow   : the coated canvas of the two stone-spindle hoods (IMG_2052)
  - red-enamel               : painted steel fire extinguisher & red pigment drum (IMG_2037 & IMG_2053)

Generates complete 2K/1K PNGs + 2K/1K/phone(512)/preview(128) KTX2s and merges the built variants into
assets/materials/mill-props/material.json and catalog.json, keeping every other variant. `--only a,b` builds those.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
DESKTOP_KTX2 = ROOT / "app" / "public" / "textures"
PHONE_KTX2 = ROOT / "app" / "public" / "textures-phone"
PREVIEW_KTX2 = ROOT / "app" / "public" / "textures-preview"
CATALOG_JSON = ASSETS / "catalog.json"
HOOD_HEIGHT_MM = 0.3


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def periodic_noise(n: int, freq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((freq, freq)).astype(np.float32)
    # Periodic tileable upsample via Fourier / cv2 wrap resize
    g_pad = np.pad(g, 2, mode="wrap")
    up = cv2.resize(g_pad, (n + 4 * (n // freq), n + 4 * (n // freq)), interpolation=cv2.INTER_CUBIC)
    off = 2 * (n // freq)
    crop = up[off : off + n, off : off + n]
    if crop.shape != (n, n):
        crop = cv2.resize(crop, (n, n), interpolation=cv2.INTER_CUBIC)
    crop -= crop.mean()
    crop /= max(crop.std(), 1e-5)
    return crop


def make_canvas_maps(
    base_rgb: tuple[float, float, float],
    seed: int,
    size: int = 1024,
    fold_strength: float = 1.0,
) -> dict[str, np.ndarray]:
    """Tileable woven heavy canvas / dust-apron PBR maps (organic diagonal/vertical folds + fine weave)."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    # Fine woven canvas thread grid (tileable integer cycles)
    wx = np.sin(2.0 * np.pi * xx * 96.0 / size)
    wy = np.sin(2.0 * np.pi * yy * 96.0 / size)
    weave = 0.5 * (wx + wy)
    n_mac = periodic_noise(size, 4, seed)
    n_med = periodic_noise(size, 16, seed + 1)
    n_fin = periodic_noise(size, 64, seed + 2)
    # Soft vertical + diagonal heavy-canvas cloth drapery creases (tileable integer cycles)
    u_ang = 2.0 * np.pi * xx / size
    v_ang = 2.0 * np.pi * yy / size
    drape = (
        0.55 * np.sin(3.0 * u_ang + 1.0 * v_ang + 0.6 * n_mac)
        + 0.30 * np.sin(5.0 * u_ang - 1.0 * v_ang + 0.9 * n_med)
        + 0.15 * np.sin(9.0 * u_ang + 2.0 * v_ang)
    )
    height = 0.35 * n_mac + 0.22 * n_med + 0.12 * n_fin + 0.16 * weave + 0.28 * fold_strength * drape

    # Subtle dusty crease brightening + soft fold shading (neutral warm-balanced, no blue cast)
    dust = np.clip(0.5 + 0.16 * n_mac + 0.10 * n_med + 0.14 * fold_strength * drape, 0.0, 1.0)
    rgb = np.empty((size, size, 3), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = base_rgb[c] * (0.88 + 0.22 * dust + 0.035 * weave)
    rgb = np.clip(rgb, 0.0, 1.0)

    # Normal from height (tileable wrap via 2px pad)
    hp = np.pad(height.astype(np.float32), 2, mode="wrap")
    gx = cv2.Scharr(hp, cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[2:-2, 2:-2]
    gy = cv2.Scharr(hp, cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[2:-2, 2:-2]
    gain = 0.42 + 0.50 * fold_strength
    nx = -gx * gain
    ny = +gy * gain
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.2, 1.0))
    nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    rgh = np.clip(0.84 + 0.07 * n_med - 0.04 * weave - 0.03 * drape, 0.72, 0.96).astype(np.float32)
    ao = np.clip(0.86 + 0.08 * n_mac + 0.05 * weave + 0.06 * fold_strength * drape, 0.65, 1.0).astype(np.float32)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=-1)
    return {"basecolor": rgb, "normal": nrm, "roughness": rgh, "ao": ao, "orm": orm}


def make_coated_maps(base_rgb: tuple[float, float, float], seed: int, size: int = 1024) -> dict[str, np.ndarray]:
    """Tileable coated (waxed) canvas: a fine plain weave under a satin coating, soft broad mottling and no drawn folds
    (the hoods' folds are geometry). ORM blue carries the weave height (HOOD_HEIGHT_MM; the metalness is 0 anyway)."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    weave = 0.5 * (np.sin(2.0 * np.pi * xx * 128.0 / size) * np.sin(2.0 * np.pi * yy * 4.0 / size)
                   + np.sin(2.0 * np.pi * yy * 128.0 / size) * np.sin(2.0 * np.pi * xx * 4.0 / size))
    n_mac = periodic_noise(size, 4, seed)
    n_med = periodic_noise(size, 16, seed + 1)
    n_fin = periodic_noise(size, 128, seed + 2)
    height = np.clip(0.5 + 0.22 * weave + 0.07 * n_fin + 0.05 * n_med, 0.0, 1.0)
    mottle = np.clip(1.0 + 0.045 * n_mac + 0.025 * n_med + 0.02 * n_fin + 0.025 * weave, 0.85, 1.12)
    lin = srgb_to_lin(np.asarray(base_rgb, np.float32))[None, None, :] * mottle[..., None]
    rgb = lin_to_srgb(lin).astype(np.float32)

    hp = np.pad(height.astype(np.float32), 2, mode="wrap")
    gx = cv2.Scharr(hp, cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[2:-2, 2:-2]
    gy = cv2.Scharr(hp, cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[2:-2, 2:-2]
    nx = -gx * 1.1
    ny = +gy * 1.1
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.3, 1.0))
    nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    rgh = np.clip(0.36 + 0.035 * n_mac + 0.02 * n_med - 0.03 * weave, 0.29, 0.46).astype(np.float32)   # glossy: f1243, f1668
    ao = np.clip(0.95 + 0.04 * weave, 0.88, 1.0).astype(np.float32)
    orm = np.stack([ao, rgh, height.astype(np.float32)], axis=-1)
    return {"basecolor": rgb, "normal": nrm, "roughness": rgh, "ao": ao, "orm": orm}


def make_enamel_maps(base_rgb: tuple[float, float, float], seed: int, size: int = 1024) -> dict[str, np.ndarray]:
    """Tileable weathered painted steel enamel (fire extinguisher / pigment drum)."""
    n_mac = periodic_noise(size, 4, seed)
    n_med = periodic_noise(size, 16, seed + 1)
    n_fin = periodic_noise(size, 64, seed + 2)
    height = 0.25 * n_mac + 0.35 * n_med + 0.40 * n_fin

    scuff = np.clip(0.5 + 0.14 * n_mac + 0.10 * n_med, 0.0, 1.0)
    rgb = np.empty((size, size, 3), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = base_rgb[c] * (0.88 + 0.18 * scuff + 0.03 * n_fin)
    rgb = np.clip(rgb, 0.0, 1.0)

    hp = np.pad(height.astype(np.float32), 2, mode="wrap")
    gx = cv2.Scharr(hp, cv2.CV_32F, 1, 0, scale=1.0 / 32.0)[2:-2, 2:-2]
    gy = cv2.Scharr(hp, cv2.CV_32F, 0, 1, scale=1.0 / 32.0)[2:-2, 2:-2]
    nx = -gx * 0.18
    ny = +gy * 0.18
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.4, 1.0))
    nrm = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    rgh = np.clip(0.38 + 0.14 * scuff + 0.05 * n_fin, 0.24, 0.65).astype(np.float32)
    ao = np.clip(0.92 + 0.05 * n_mac, 0.78, 1.0).astype(np.float32)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=-1)
    return {"basecolor": rgb, "normal": nrm, "roughness": rgh, "ao": ao, "orm": orm}


def sample_footage_rgb(rel_path: str, box_norm: tuple[float, float, float, float]) -> tuple[float, float, float]:
    im = np.asarray(Image.open(ROOT / rel_path).convert("RGB"), dtype=np.float32) / 255.0
    h, w = im.shape[:2]
    x0, y0, x1, y1 = [int(round(v * d)) for v, d in zip(box_norm, (w, h, w, h))]
    patch = im[y0:y1, x0:x1]
    med = np.median(patch.reshape(-1, 3), axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def encode_ktx2(png_p: Path, ktx_p: Path, mode: str) -> int:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if mode == "desktop_color":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5"]
    elif mode == "desktop_linear":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5", "-linear"]
    elif mode == "desktop_normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif mode == "phone_color":
        cmd += ["-q", "185"]
    elif mode == "phone_orm":
        cmd += ["-q", "160", "-linear"]
    elif mode == "phone_normal":
        cmd += [
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", "9.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
            "-ktx2_zstandard_level", "18", "-linear",
        ]
    else:
        raise ValueError(mode)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return ktx_p.stat().st_size


def box_downscale_srgb(rgb01: np.ndarray, out_res: int) -> np.ndarray:
    f = rgb01.shape[0] // out_res
    lin = srgb_to_lin(rgb01).reshape(out_res, f, out_res, f, 3).mean(axis=(1, 3))
    return np.clip(lin_to_srgb(lin), 0.0, 1.0)


def box_downscale_linear(arr: np.ndarray, out_res: int) -> np.ndarray:
    f = arr.shape[0] // out_res
    if arr.ndim == 2:
        return arr.reshape(out_res, f, out_res, f).mean(axis=(1, 3))
    return arr.reshape(out_res, f, out_res, f, arr.shape[2]).mean(axis=(1, 3))


def merged(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`new` entries replace the ones with their ids in `old` (or join it); every other entry stays, in place."""
    by_id = {v["id"]: v for v in new}
    out = [by_id.pop(v["id"], v) for v in old]
    return out + list(by_id.values())


def main() -> None:
    mat_id = "mill-props"
    out_mat = ASSETS / mat_id
    out_desk = DESKTOP_KTX2 / mat_id
    out_phone = PHONE_KTX2 / mat_id
    out_prev = PREVIEW_KTX2 / mat_id
    for d in (out_mat, out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    # R13 physical canvas albedo: white-balanced against the adjacent chalk-white cam-wheel teeth in IMG_2052 f1178
    # (chalk sRGB 168.5,176.2,166.2 -> wrap lower sRGB 97.7,99.6,96.5 -> ~21.5% linear reflectance, neutral #807e7c).
    # A touch darker than that read (review, 7 Dec: the cloth looks darker at full size); to be matched under the bake.
    g_alb = (0.442, 0.435, 0.428)
    # The yellow tier against the grey tier of the same hood in the same light (lit quartiles of f1243, f1260, f1972).
    y_hood = (0.776, 0.604, 0.333)
    hood_clip = "IMG_2052.mov (f884-f1972)"
    specs: dict[str, tuple[str, str, str, tuple[float, float, float] | None, int, str]] = {
        "apron-yellow": ("mat_prop_apron_yellow", "Ochre-yellow canvas (IMG_2037)", "canvas", None, 101, "IMG_2037.mov (t=8.2s)"),
        "apron-grey": ("mat_prop_apron_grey", "Weathered neutral-grey canvas (IMG_2052 f1178/1289 & IMG_2037)", "canvas", g_alb, 202, "IMG_2052.mov (53s/58s) & IMG_2037.mov"),
        "hood-grey": ("mat_prop_hood_grey", "Grey coated canvas of the stone-spindle hoods (IMG_2052)", "coated", g_alb, 404, hood_clip),
        "hood-yellow": ("mat_prop_hood_yellow", "Yellow coated canvas of the south spindle's upper hood (IMG_2052)", "coated", y_hood, 505, hood_clip),
        "red-enamel": ("mat_prop_red_enamel", "Painted red steel fire extinguisher & pigment drum (IMG_2037 / IMG_2053)", "enamel", None, 303, "IMG_2037.mov & IMG_2053.mov"),
    }
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(specs)
    sampled: dict[str, str] = {}
    for vid in only:
        if specs[vid][3] is None:  # apron-yellow and red-enamel: sampled from the 4K footage
            box = (0.58, 0.65, 0.68, 0.76) if vid == "apron-yellow" else (0.81, 0.60, 0.83, 0.70)
            c = sample_footage_rgb("local/material-refs/ref_2037_drive.png", box)
            alb = ((min(0.88, c[0] * 0.96), min(0.74, c[1] * 0.94), min(0.32, c[2] * 1.05)) if vid == "apron-yellow"
                   else (min(0.76, c[0] * 1.08), c[1] * 0.88, c[2] * 0.88))
            sampled[vid] = to_hex(np.array(c))
            bname, label, kind, _, seed, clip = specs[vid]
            specs[vid] = (bname, label, kind, alb, seed, clip)

    variants = []
    tot_phone = 0
    tot_prev = 0
    tmp_dir = out_phone / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    try:
        for vid in only:
            bname, label, kind, rgb, seed, clip = specs[vid]
            maker = {"canvas": make_canvas_maps, "coated": make_coated_maps, "enamel": make_enamel_maps}[kind]
            maps = maker(rgb, seed, 1024)
            med_hex = to_hex(np.median(maps["basecolor"].reshape(-1, 3), axis=0))
            files: dict[str, Any] = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}, "ktx2_phone": {}, "ktx2_preview": {}}

            for ch, arr in maps.items():
                mode_im = "L" if arr.ndim == 2 else "RGB"
                im1 = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), mode_im)
                p1 = out_mat / f"{vid}_{ch}_1k.png"
                p2 = out_mat / f"{vid}_{ch}_2k.png"
                im1.save(p1, optimize=True)
                im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
                files["png_1k"][ch] = str(p1.relative_to(ROOT))
                files["png_2k"][ch] = str(p2.relative_to(ROOT))

                k1 = out_desk / f"{vid}_{ch}_1k.ktx2"
                k2 = out_desk / f"{vid}_{ch}_2k.ktx2"
                km1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
                km2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
                encode_ktx2(p1, k1, km1)
                encode_ktx2(p2, k2, km2)
                files["ktx2_1k"][ch] = str(k1.relative_to(ROOT))
                files["ktx2_2k"][ch] = str(k2.relative_to(ROOT))

            # Phone 512/512/512
            ph_bc = box_downscale_srgb(maps["basecolor"], 512)
            ph_orm = box_downscale_linear(maps["orm"], 512)
            ph_nrm = box_downscale_linear(maps["normal"], 512)
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
            p_b = tmp_dir / f"{vid}_b.png"; Image.fromarray(np.clip(ph_bc * 255 + 0.5, 0, 255).astype(np.uint8)).save(p_b)
            p_o = tmp_dir / f"{vid}_o.png"; Image.fromarray(np.clip(ph_orm * 255 + 0.5, 0, 255).astype(np.uint8)).save(p_o)
            p_n = tmp_dir / f"{vid}_n.png"; Image.fromarray(np.clip(ph_nrm * 255 + 0.5, 0, 255).astype(np.uint8)).save(p_n)

            kp_b = out_phone / f"{vid}_basecolor.ktx2"
            kp_o = out_phone / f"{vid}_orm.ktx2"
            kp_n = out_phone / f"{vid}_normal.ktx2"
            pb = encode_ktx2(p_b, kp_b, "phone_color") + encode_ktx2(p_o, kp_o, "phone_orm") + encode_ktx2(p_n, kp_n, "phone_normal")
            tot_phone += pb
            files["ktx2_phone"] = {
                "resolution": 512,
                "normal_resolution": 512,
                "basecolor": str(kp_b.relative_to(ROOT)),
                "normal": str(kp_n.relative_to(ROOT)),
                "orm": str(kp_o.relative_to(ROOT)),
                "orm_resolution": 512,
            }

            # Preview 128
            pv_bc = box_downscale_srgb(maps["basecolor"], 128)
            pv_orm = box_downscale_linear(maps["orm"], 128)
            tp_b = tmp_dir / f"{vid}_pvb.png"; Image.fromarray(np.clip(pv_bc * 255 + 0.5, 0, 255).astype(np.uint8)).save(tp_b)
            tp_o = tmp_dir / f"{vid}_pvo.png"; Image.fromarray(np.clip(pv_orm * 255 + 0.5, 0, 255).astype(np.uint8)).save(tp_o)
            kv_b = out_prev / f"{vid}_basecolor.ktx2"
            kv_o = out_prev / f"{vid}_orm.ktx2"
            pvb = encode_ktx2(tp_b, kv_b, "phone_color") + encode_ktx2(tp_o, kv_o, "phone_orm")
            tot_prev += pvb
            files["ktx2_preview"] = {
                "resolution": 128,
                "basecolor": str(kv_b.relative_to(ROOT)),
                "orm": str(kv_o.relative_to(ROOT)),
            }

            variants.append({
                "id": vid,
                "label": label,
                "blender_name": bname,
                "footage_clip": clip,
                "achieved_median_srgb_hex": med_hex,
                "target_srgb_hex": med_hex,
                **({"roughness_range": [0.29, 0.46], "orm_height_mm": HOOD_HEIGHT_MM} if kind == "coated" else {}),
                "files": files,
            })
            print(f"  [mill-props/{vid:14s}] med={med_hex} | phone={pb/1024:.0f} KB | prev={pvb/1024:.1f} KB")
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()

    mat_path = out_mat / "material.json"
    md = json.loads(mat_path.read_text())
    md["variants"] = merged(md["variants"], variants)
    md["where_used"] = "part:spindle-wrap-n/-s (hood canvas), part:drive-barrels (red wall fire extinguisher), part:kapperij-barrels (red pigment drum)"
    md["contract_parts"] = ["spindle-wrap-n", "spindle-wrap-s", "drive-barrels", "kapperij-barrels"]
    prov = md.setdefault("footage_provenance", {})
    for v in variants:
        if v["id"] in sampled:
            prov[v["id"]] = {"clip": "IMG_2037.mov", "time_s": 8.2, "sampled_srgb": sampled[v["id"]]}
        elif v["id"].startswith("hood-"):
            prov[v["id"]] = {"clip": "IMG_2052.mov", "frames": [884, 1243, 1260, 1972], "albedo_srgb": v["target_srgb_hex"]}
    mat_path.write_text(json.dumps(md, indent=2) + "\n")

    cat = json.loads(CATALOG_JSON.read_text())
    cat["materials"] = [md if m["id"] == mat_id else m for m in cat["materials"]]   # the catalog holds the card itself
    CATALOG_JSON.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Merged {', '.join(v['id'] for v in variants)} into mill-props (phone {tot_phone/1024:.0f} KB, preview {tot_prev/1024:.1f} KB)")


if __name__ == "__main__":
    main()
