#!/usr/bin/env python3
"""Trim the phone-tier KTX2 byte budget to keep every opening track comfortably under
the 12 MB first-view ceiling (target <= 11.5 MB) and 20 MB full-detail ceiling (target <= 19.0 MB)
at 20 Mbit/s:

  1. mill-signage (7 distant boards): 512 ETC1S basecolor, 256 ETC1S ORM, omit flat normal on phone.
  2. Flat signs (runner-info-plaque kept at 1024 basecolor for tour-distance legibility;
     runner-barrier-rope/danger-sign & ext-dekat-sign at 512 basecolor): 256 ETC1S ORM, omit flat normal on phone.
  3. mill-props (3 variants): 512 ETC1S basecolor & ORM; tight 512 UASTC+zstd normal for cloth aprons;
     omit normal for smooth painted red-enamel on phone.
  4. Uniform 512 ETC1S phone ORM for the 22 older WP-21/cap variants that still shipped 1024 phone ORM maps
     (~170-190 KB each -> ~40-48 KB each), leaving all hero 1K basecolor & hero 1K normals untouched.

Updates assets/materials/<id>/material.json and assets/materials/catalog.json in place.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
PHONE_DIR = ROOT / "app" / "public" / "textures-phone"

FLAT_NO_NORMAL_VARIANTS = {
    ("mill-signage", "drive-exit-board"),
    ("mill-signage", "drive-exit-light"),
    ("mill-signage", "stage-door-danger"),
    ("mill-signage", "drive-krommenie-board"),
    ("mill-signage", "drive-wall-panorama"),
    ("mill-signage", "drive-wall-notice"),
    ("mill-signage", "ground-verfwaren-board"),
    ("runner-info-plaque", "default"),
    ("runner-barrier-rope", "danger-sign"),
    ("ext-dekat-sign", "default"),
    ("mill-props", "red-enamel"),
}


def box_downscale_linear(arr: np.ndarray, out_res: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if (h, w) == (out_res, out_res):
        return arr
    f = h // out_res
    if h % out_res == 0 and w % out_res == 0:
        if arr.ndim == 3:
            return arr.reshape(out_res, f, out_res, f, arr.shape[2]).mean(axis=(1, 3))
        return arr.reshape(out_res, f, out_res, f).mean(axis=(1, 3))
    im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return np.asarray(im.resize((out_res, out_res), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def box_downscale_srgb(arr: np.ndarray, out_res: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if (h, w) == (out_res, out_res):
        return arr
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    lin_d = box_downscale_linear(lin, out_res)
    lin_d = np.clip(lin_d, 0.0, 1.0)
    return np.where(lin_d <= 0.0031308, lin_d * 12.92, 1.055 * (lin_d ** (1.0 / 2.4)) - 0.055)


def encode_etc1s(src_png: Path, dst_ktx2: Path, res: int, quality: int, is_linear: bool) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src_png)
    has_alpha = im.mode == "RGBA"
    mode = "RGBA" if has_alpha else "RGB"
    arr = np.asarray(im.convert(mode), dtype=np.float32) / 255.0
    if arr.shape[0] != res or arr.shape[1] != res:
        if is_linear:
            arr = box_downscale_linear(arr, res)
        elif has_alpha:
            rgb = box_downscale_srgb(arr[..., :3], res)
            a = box_downscale_linear(arr[..., 3], res)
            arr = np.dstack([rgb, a])
        else:
            arr = box_downscale_srgb(arr, res)
    tmp = dst_ktx2.with_suffix(".tmp.png")
    Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), mode).save(tmp)
    try:
        cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(tmp), "-output_file", str(dst_ktx2), "-q", str(quality)]
        if is_linear:
            cmd.append("-linear")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dst_ktx2.stat().st_size


def encode_tight_normal(src_png: Path, dst_ktx2: Path, res: int, rdo_l: float = 12.0) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(Image.open(src_png).convert("RGB"), dtype=np.float32) / 255.0
    if arr.shape[0] != res or arr.shape[1] != res:
        arr = box_downscale_linear(arr, res)
        vn = arr * 2.0 - 1.0
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
        arr = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
    tmp = dst_ktx2.with_suffix(".tmp.png")
    Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp)
    try:
        cmd = [
            "basisu", "-ktx2", "-mipmap", "-file", str(tmp), "-output_file", str(dst_ktx2),
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", str(rdo_l), "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
            "-ktx2_zstandard_level", "18", "-linear",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dst_ktx2.stat().st_size


def main() -> None:
    cat_path = ASSETS / "catalog.json"
    cat = json.loads(cat_path.read_text())

    saved_bytes = 0
    touched_mats = 0

    for entry in cat["materials"]:
        mp = ROOT / entry["manifest"]
        m = json.loads(mp.read_text())
        mid = m["id"]
        changed = False

        for v in m["variants"]:
            vid = v["id"]
            kp = v["files"].get("ktx2_phone")
            if not kp:
                continue
            p1k = v["files"]["png_1k"]

            # 1. Flat boards & smooth painted red-enamel: drop normal on phone, compact 256 ORM
            if (mid, vid) in FLAT_NO_NORMAL_VARIANTS:
                old_sz = sum((ROOT / kp[c]).stat().st_size for c in ("basecolor", "orm", "normal") if c in kp and (ROOT / kp[c]).exists())
                # Keep runner-info-plaque at 1024 basecolor for tour-distance legibility; distant boards at 512
                bc_res = 1024 if mid == "runner-info-plaque" else 512
                bc_q = 190 if mid == "runner-info-plaque" else 155
                orm_res = 256 if mid != "mill-props" else 512
                encode_etc1s(ROOT / p1k["basecolor"], ROOT / kp["basecolor"], bc_res, bc_q, is_linear=False)
                encode_etc1s(ROOT / p1k["orm"], ROOT / kp["orm"], orm_res, 128, is_linear=True)
                if "normal" in kp:
                    nrm_p = ROOT / kp["normal"]
                    if nrm_p.exists():
                        nrm_p.unlink()
                    del kp["normal"]
                kp["resolution"] = bc_res
                kp["orm_resolution"] = orm_res
                kp["normal_resolution"] = 0
                new_sz = sum((ROOT / kp[c]).stat().st_size for c in ("basecolor", "orm") if c in kp and (ROOT / kp[c]).exists())
                saved_bytes += old_sz - new_sz
                changed = True
                print(f"  [flat ] {mid}/{vid:24s}: {old_sz/1024:6.1f} KB -> {new_sz/1024:5.1f} KB  (bc:{bc_res} orm:{orm_res} nrm:none)")
                continue

            # 2. mill-props cloth aprons: 512 ETC1S color/ORM + tight 512 UASTC+zstd normal
            if mid == "mill-props":
                old_sz = sum((ROOT / kp[c]).stat().st_size for c in ("basecolor", "orm", "normal") if c in kp and (ROOT / kp[c]).exists())
                encode_etc1s(ROOT / p1k["basecolor"], ROOT / kp["basecolor"], 512, 155, is_linear=False)
                encode_etc1s(ROOT / p1k["orm"], ROOT / kp["orm"], 512, 130, is_linear=True)
                encode_tight_normal(ROOT / p1k["normal"], ROOT / kp["normal"], 512, rdo_l=12.0)
                kp["resolution"] = 512
                kp["orm_resolution"] = 512
                kp["normal_resolution"] = 512
                new_sz = sum((ROOT / kp[c]).stat().st_size for c in ("basecolor", "orm", "normal") if c in kp and (ROOT / kp[c]).exists())
                saved_bytes += old_sz - new_sz
                changed = True
                print(f"  [prop ] {mid}/{vid:24s}: {old_sz/1024:6.1f} KB -> {new_sz/1024:5.1f} KB  (512/512/512)")
                continue

            # 3. Older WP-21 / cap variants that still shipped 1024 phone ORM (> 65 KB): downscale ORM to 512 ETC1S
            if "orm" in kp and (ROOT / kp["orm"]).exists():
                orm_p = ROOT / kp["orm"]
                old_orm = orm_p.stat().st_size
                if old_orm > 65000:
                    new_orm = encode_etc1s(ROOT / p1k["orm"], orm_p, 512, 145, is_linear=True)
                    kp["orm_resolution"] = 512
                    saved_bytes += old_orm - new_orm
                    changed = True
                    print(f"  [orm  ] {mid}/{vid:24s}: ORM {old_orm/1024:6.1f} KB -> {new_orm/1024:5.1f} KB  (1024 -> 512)")

        if changed:
            mp.write_text(json.dumps(m, indent=2) + "\n")
            # Sync catalog.json mirror if ktx2_phone is duplicated there
            for cv in entry.get("variants", []):
                mv = next((x for x in m["variants"] if x["id"] == cv["id"]), None)
                if mv and "ktx2_phone" in cv:
                    cv["ktx2_phone"] = mv["files"]["ktx2_phone"]
            touched_mats += 1

    cat_path.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"\nTrimmed phone tier across {touched_mats} materials: saved {saved_bytes / 1024 / 1024:.2f} MB ({saved_bytes / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
