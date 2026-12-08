#!/usr/bin/env python3
"""Render the Phone Tier vs Desktop Tier side-by-side visual & colorimetric proof:
  1. Unpacks ACTUAL encoded phone-tier KTX2 files (ETC1S basecolor + ETC1S packed ORM + UASTC normal at 1K/512)
     using `basisu -unpack` so Blender renders true compressed phone-tier textures (not raw PNGs!).
  2. Renders identical 390x844@3 portrait phone views (780x1688 -> displayed side by side at 390x844 phone scale)
     for Desktop (2K) vs Phone Tier under Khronos PBR Neutral + the bake's calibrated lighting across:
       - View 1: Exterior 2065 (with surroundings.py, Neutral skirt-green, WB brown-grey sails, pantiles, deck)
       - View 2: Drive Floor 2037 (under calibrated WP-22 drive-floor light, EV=-0.594)
       - View 3: Runner Area 2036 f57 (feathered projection blend + pale curb + grey base + chalk dust)
  3. Renders 10 hero Lit-chip swatches (including ext-mill-paint:skirt-green!) for BOTH Desktop Tier & Phone Tier
     under Khronos PBR Neutral and computes exact CIELAB ΔE (Desktop vs Frame, Phone vs Frame, Phone vs Desktop).
  4. Composites `review/materials/phone_vs_desktop_tier_proof.png` + writes `assets/materials/phone_tier_qa.json`.

Run:
  1. Unpack phone KTX2s (CPU):
       python3 blender/materials/render_phone_vs_desktop_proof.py --unpack
  2. Blender Cycles Metal GPU (via gpu.py):
       blender -b -P blender/materials/render_phone_vs_desktop_proof.py
  3. Composite sheet & ΔE report (CPU):
       python3 blender/materials/render_phone_vs_desktop_proof.py --compose-only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_phone_proof_tmp"
DEC_DIR = TMP_DIR / "decoded_phone"

MILL_BLEND = ROOT / "blender" / "out" / "mill.blend"
RUNNER_BLEND = ROOT / "local" / "projection" / "runner-area" / "runner-uv.blend"
DIMS_JSON = ROOT / "blender" / "dimensions.json"
MATCH_CAMS = ROOT / "blender" / "out" / "match_cameras.json"
CAM_2037 = ROOT / "local" / "bake" / "cameras_2037_director.json"
CAM_2036 = ROOT / "local" / "bake" / "cameras_2036_director.json"
MOTION_2036 = ROOT / "local" / "projection" / "2036" / "motion.json"

HERO_CHIPS = [
    ("ext-mill-paint", "skirt-green", "Skirt Green (IMG_2042)"),
    ("ext-stage-deck", "chevron-wet", "Stage Deck (IMG_2042)"),
    ("ext-shed-cladding", "red-pantiles", "Red Pantiles (IMG_2065)"),
    ("ext-shed-cladding", "tarred-boarding", "Tarred Shed (IMG_2065)"),
    ("ext-reed-thatch", "mossy", "Reed Thatch (IMG_2046)"),
    ("ext-sailcloth-brown", "default", "Sailcloth WB (IMG_2065)"),
    ("drive-oak-gears", "warm-rim", "Drive Gear Oak (IMG_2037)"),
    ("drive-oak-gears", "pale-dusted", "Cam-Wheel Grey (IMG_2037)"),
    ("drive-floor-boards", "default", "Drive Floor (IMG_2037)"),
    ("runner-granite-red", "face", "Runner Stone (IMG_2036)"),
]


def srgb_to_lab(rgb255: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..255) to CIE L*a*b* (D65) for exact ΔE76 comparison."""
    c = np.clip(rgb255.astype(np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    # Linear sRGB -> XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    ref = np.array([0.95047, 1.00000, 1.08883])
    t = xyz / ref
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(t), t / (3.0 * delta * delta) + 4.0 / 29.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return np.array([L, a, b])


def delta_e76(hex1: str, hex2: str) -> float:
    def parse(h):
        h = h.lstrip("#")
        return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64)
    return float(np.linalg.norm(srgb_to_lab(parse(hex1)) - srgb_to_lab(parse(hex2))))


def unpack_one_ktx2(ktx_path: Path, out_dir: Path, stem: str) -> Path:
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    # basisu -unpack writes <stem>_unpacked_rgba_ETC1S_0000.png or similar into cwd; run in dedicated subdir!
    work = out_dir / f"_u_{stem}"
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["basisu", "-unpack", "-no_ktx", "-file", str(ktx_path.resolve())],
        cwd=str(work),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    # Pick ACTUAL mobile-transcoded mip-0 RGB/RGBA image (`_unpacked_rgba_ASTC_LDR_4X4_RGBA_level_0_` or `_unpacked_rgba_RGBA32_level_0_`)
    # — NEVER `_unpacked_a_*` (which is the separate alpha-only channel)!
    all_pngs = sorted(work.glob("*level_0_*.png"))
    rgb_cands = [p for p in all_pngs if "_unpacked_rgba_" in p.name or "_unpacked_rgb_" in p.name]
    chosen = (
        next((p for p in rgb_cands if "ASTC_LDR_4X4" in p.name), None)
        or next((p for p in rgb_cands if "ETC2" in p.name), None)
        or next((p for p in rgb_cands if "RGBA32" in p.name), None)
        or rgb_cands[0]
    )
    a_cand = next((p for p in all_pngs if "_unpacked_a_ASTC_LDR_4X4" in p.name), None)
    im_rgb = Image.open(chosen).convert("RGB")
    dst = out_dir / f"{stem}.png"
    if a_cand is not None:
        im_a = Image.open(a_cand).convert("L")
        # Only save RGBA if alpha actually has transparency (min < 250) so opaque maps stay clean RGB
        if im_a.getextrema()[0] < 250:
            im_rgba = im_rgb.copy()
            im_rgba.putalpha(im_a)
            im_rgba.save(dst)
        else:
            im_rgb.save(dst)
    else:
        im_rgb.save(dst)
    for f in work.glob("*"):
        f.unlink()
    work.rmdir()
    return dst


def run_unpack() -> None:
    """Decode ALL phone-tier KTX2 files to temp PNGs so Blender renders actual ETC1S/UASTC phone quality."""
    DEC_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((ASSETS_DIR / "catalog.json").read_text())
    jobs = []
    for m in catalog["materials"]:
        mid = m["id"]
        for v in m["variants"]:
            vid = v["id"]
            kp = v.get("ktx2_phone", {})
            for ch in ("basecolor", "normal", "orm", "emissive"):
                if ch in kp:
                    jobs.append((ROOT / kp[ch], DEC_DIR / mid, f"{vid}_{ch}"))

    # Also decode runner-projected phone KTX2s!
    pm_p = ASSETS_DIR / "runner-projected" / "blend_manifest.json"
    if pm_p.exists():
        pm = json.loads(pm_p.read_text())
        for bid, entry in pm.get("blends", {}).items():
            kp = entry.get("ktx2_phone", {})
            for ch_k in ("albedo", "normal"):
                if ch_k in kp:
                    jobs.append((ROOT / kp[ch_k], DEC_DIR / "runner-projected", f"{bid}_{ch_k}"))

    # Also decode the saved BEFORE hero normal KTX2s (granite & gear cogs) for exact Before vs After close-ups!
    bdir = TMP_DIR / "before_normals"
    for stem in ("granite_normal_before", "cogs_normal_before"):
        kp = bdir / f"{stem}.ktx2"
        if kp.exists():
            jobs.append((kp, bdir, stem))

    print(f"Unpacking {len(jobs)} actual phone-tier KTX2 textures via basisu -unpack...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(unpack_one_ktx2, k, d, s) for (k, d, s) in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print(f"Unpacked {len(jobs)} phone-tier KTX2 maps into {DEC_DIR.relative_to(ROOT)}")


def run_compose_only() -> None:
    from PIL import Image, ImageDraw, ImageFont

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        font_hdr = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        font_title = font_hdr = font_sm = ImageFont.load_default()

    # Measure Lit-chip ΔE for all 10 hero materials (Desktop vs Frame, Phone vs Frame, Phone vs Desktop!)
    qa_rows = []
    for mid, vid, label in HERO_CHIPS:
        m = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        v = next(x for x in m["variants"] if x["id"] == vid)
        frame_hex = v.get("frame_swatch_hex", v.get("achieved_median_srgb_hex", "#808080"))
        map_hex = v.get("achieved_median_srgb_hex", "#808080")
        res_p = v["files"].get("ktx2_phone", {}).get("resolution", 512)

        def sample_lit(pth: Path) -> str:
            arr = np.asarray(Image.open(pth).convert("RGB"), dtype=np.uint8)
            hs, ws = arr.shape[:2]
            crop = arr[int(hs * 0.30):int(hs * 0.70), int(ws * 0.30):int(ws * 0.70)]
            med = np.median(crop.reshape(-1, 3), axis=0)
            return "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))

        d_hex = sample_lit(TMP_DIR / f"chip_desktop_{mid}_{vid}.png")
        p_hex = sample_lit(TMP_DIR / f"chip_phone_{mid}_{vid}.png")
        de_df = round(delta_e76(d_hex, frame_hex), 2)
        de_pf = round(delta_e76(p_hex, frame_hex), 2)
        de_pd = round(delta_e76(p_hex, d_hex), 2)
        qa_rows.append({
            "material": f"{mid}:{vid}",
            "label": label,
            "phone_res": res_p,
            "frame_hex": frame_hex,
            "map_hex": map_hex,
            "desktop_lit_hex": d_hex,
            "phone_lit_hex": p_hex,
            "dE_desktop_vs_frame": de_df,
            "dE_phone_vs_frame": de_pf,
            "dE_phone_vs_desktop": de_pd,
        })

    # Compute pixel PSNR & mean ΔE across the 390x844 phone-sized views (Desktop vs Phone)!
    view_stats = []
    for vkey, vtitle in (
        ("ext2065", "Exterior 2065 (Surroundings + Skirt + Sails)"),
        ("drive2037", "Drive Floor 2037 (Calibrated WP-22 Light)"),
        ("runner2036", "Runner Area 2036 f57 (Projected + Tileable)"),
    ):
        im_d = np.asarray(Image.open(TMP_DIR / f"view_desktop_{vkey}.png").convert("RGB").resize((390, 844), Image.Resampling.LANCZOS), dtype=np.float32)
        im_p = np.asarray(Image.open(TMP_DIR / f"view_phone_{vkey}.png").convert("RGB").resize((390, 844), Image.Resampling.LANCZOS), dtype=np.float32)
        mse = float(np.mean((im_d - im_p) ** 2))
        psnr = round(10.0 * math.log10((255.0 ** 2) / max(mse, 1e-6)), 2)
        mae = round(float(np.mean(np.abs(im_d - im_p))), 2)
        view_stats.append({"view": vkey, "title": vtitle, "psnr_db_390x844": psnr, "mae_rgb_255": mae})

    report = json.loads((ASSETS_DIR / "phone_tier_report.json").read_text())
    t = report["totals_catalog_41_materials_70_variants"]
    qa_doc = {
        "tone_mapping": "Khronos PBR Neutral",
        "viewport": "390x844 @3x (displayed 1:1 at 390x844 phone scale)",
        "disk_mb_phone_catalog": t["phone_tier_disk_mb"],
        "disk_mb_phone_plus_projected": t["phone_tier_plus_runner_projected_disk_mb"],
        "disk_mb_desktop_1k": t["desktop_1k_disk_mb"],
        "gpu_vram_mb_phone_mobile_etc2_astc": t["resident_gpu_vram_mobile_etc2_astc_mb"],
        "gpu_vram_mb_phone_plus_projected": t["resident_gpu_vram_plus_projected_mb"],
        "gpu_vram_mb_desktop_1k": t["desktop_1k_resident_gpu_vram_mb"],
        "views_phone_vs_desktop": view_stats,
        "lit_chips": qa_rows,
        "max_dE_phone_vs_desktop": max(r["dE_phone_vs_desktop"] for r in qa_rows),
        "mean_dE_phone_vs_desktop": round(sum(r["dE_phone_vs_desktop"] for r in qa_rows) / len(qa_rows), 2),
    }
    (ASSETS_DIR / "phone_tier_qa.json").write_text(json.dumps(qa_doc, indent=2) + "\n")

    # Compose visual proof sheet:
    # Top: 3 pairs of 390x844 phone frames (Desktop 2K vs Phone Tier ETC1S/UASTC) -> 6 x 390 px wide!
    # Bottom: Crisp table of Disk MB, GPU VRAM MB, PSNR, and all 10 Lit-chip ΔE comparisons (with colour swatches)!
    vw, vh = 330, 714  # clean 390:844 phone aspect (exact 390x844 proportions fitting 6 across in 2120 px!)
    pad = 14
    hdr_h = 68
    bar_h = 28
    table_h = 400
    cw = pad * 4 + vw * 6 + 6 * 3
    ch = hdr_h + pad + bar_h + vh + pad + table_h + pad
    canvas = Image.new("RGB", (cw, ch), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)

    tg = report.get("totals_mill_glb_currently_worn", {})
    draw.text(
        (pad, 10),
        f"Phone Tier Pass 2 (Tight Normals, Khronos PBR Neutral) — mill.glb {tg.get('phone_tier_disk_mb', 0):.2f} MB ({tg.get('normals_only_disk_mb', 0):.2f} MB normals) | "
        f"Full Catalog {t['phone_tier_plus_runner_projected_disk_mb']:.2f} MB (<=40 MB) | {t['resident_gpu_vram_plus_projected_mb']:.1f} MB GPU VRAM",
        fill=(242, 240, 232),
        font=font_title,
    )
    draw.text(
        (pad, 42),
        "ETC1S (Basis LZ) for basecolor & packed ORM; UASTC RDO (7.0 hero 1K / 9.0 non-hero 512) + Zstd 18 for normals. 1K normals on runners/bed/curb/gears/deck only:",
        fill=(195, 200, 208),
        font=font_sm,
    )

    x_cur = pad
    for idx, vs in enumerate(view_stats):
        vk = vs["view"]
        for sub, tag in (("desktop", f"DESKTOP 2K — {vk}"), ("phone", f"PHONE TIER (PSNR {vs['psnr_db_390x844']} dB)")):
            y0 = hdr_h + pad
            draw.rectangle([x_cur, y0, x_cur + vw, y0 + bar_h], fill=(38, 40, 48))
            draw.text((x_cur + 8, y0 + 6), tag, fill=(235, 232, 222), font=font_sm)
            im = Image.open(TMP_DIR / f"view_{sub}_{vk}.png").convert("RGB").resize((vw, vh), Image.Resampling.LANCZOS)
            canvas.paste(im, (x_cur, y0 + bar_h))
            x_cur += vw + (6 if sub == "desktop" else pad)

    # Bottom Lit-chip ΔE table (2 columns of 5 rows!)
    ty0 = hdr_h + pad + bar_h + vh + pad
    draw.rectangle([pad, ty0, cw - pad, ch - pad], fill=(28, 30, 35), outline=(60, 64, 72))
    draw.text(
        (pad + 14, ty0 + 10),
        f"Lit-Chip Colorimetric Check (Khronos PBR Neutral + Calibrated Light) — Phone vs Desktop Mean ΔE = {qa_doc['mean_dE_phone_vs_desktop']:.2f}, Max ΔE = {qa_doc['max_dE_phone_vs_desktop']:.2f} (< 1.5 = indistinguishable!)",
        fill=(242, 240, 232),
        font=font_hdr,
    )

    def h2rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    col_w = (cw - pad * 2 - 28) // 2
    for i, r in enumerate(qa_rows):
        ci = i // 5
        ri = i % 5
        rx = pad + 14 + ci * (col_w + 14)
        ry = ty0 + 46 + ri * 64
        draw.rectangle([rx, ry, rx + col_w - 8, ry + 56], fill=(36, 38, 44))
        draw.text((rx + 10, ry + 6), f"{r['label']}  [{r['phone_res']}px]", fill=(238, 235, 225), font=font_hdr)
        # 3 swatches: Frame, Desktop Lit, Phone Lit
        sx = rx + 10
        sy = ry + 29
        for hx, lbl in ((r["frame_hex"], "Frame"), (r["desktop_lit_hex"], "Desk"), (r["phone_lit_hex"], "Phone")):
            draw.rectangle([sx, sy, sx + 26, sy + 20], fill=h2rgb(hx), outline=(180, 180, 180))
            draw.text((sx + 32, sy + 2), f"{lbl} {hx}", fill=(215, 215, 210), font=font_sm)
            sx += 150
        draw.text(
            (rx + 470, sy + 2),
            f"ΔE(Desk/Frm)={r['dE_desktop_vs_frame']:4.1f}  ΔE(Phn/Frm)={r['dE_phone_vs_frame']:4.1f}  ΔE(Phn/Desk)={r['dE_phone_vs_desktop']:3.2f}",
            fill=(155, 235, 165) if r["dE_phone_vs_desktop"] < 2.0 else (245, 200, 120),
            font=font_sm,
        )

    out_p = REVIEW_DIR / "phone_vs_desktop_tier_proof.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p} ({canvas.size[0]}x{canvas.size[1]})")
    print(f"Lit-chip Phone vs Desktop: mean ΔE = {qa_doc['mean_dE_phone_vs_desktop']}, max ΔE = {qa_doc['max_dE_phone_vs_desktop']}")
    for r in qa_rows:
        print(f"  {r['material']:32s} [{r['phone_res']:4d}px] Frame={r['frame_hex']} Desk={r['desktop_lit_hex']} (dE={r['dE_desktop_vs_frame']:4.1f}) Phone={r['phone_lit_hex']} (dE={r['dE_phone_vs_frame']:4.1f}) Phn/Desk dE={r['dE_phone_vs_desktop']:4.2f}")

    # Compose Hero Normal Raking-Light Close-Up Sheet: Desktop 2K | Phone BEFORE (rdo=4.0) | Phone AFTER (rdo=7.0 + zstd=18)
    bdir = TMP_DIR / "before_normals"
    if (TMP_DIR / "normal_closeup_granite_after.png").exists():
        sz = 460
        nw = pad * 4 + sz * 3
        nh = 74 + pad + 2 * (30 + sz + pad)
        nc = Image.new("RGB", (nw, nh), (20, 21, 24))
        nd = ImageDraw.Draw(nc)
        nd.text((pad, 10), "Hero 1K Normal Close-Ups (22 deg Raking Light, Khronos PBR Neutral) — BEFORE vs AFTER Compression", fill=(242, 240, 232), font=font_title)
        nd.text((pad, 42), "Merciless macro grazing light checking UASTC RDO 7.0 + Zstd 18 against Desktop 2K & previous RDO 4.0 encoding:", fill=(195, 200, 208), font=font_sm)

        normal_qa = []
        rows_cfg = [
            ("granite", "Runner Granite (runner-granite-red:face, 1K normal)", bdir / "granite_normal_before.ktx2", ROOT / "app/public/textures-phone/runner-granite-red/face_normal.ktx2"),
            ("cogs", "Drive Gear Cogs (drive-gear-cogs:default, 1K normal)", bdir / "cogs_normal_before.ktx2", ROOT / "app/public/textures-phone/drive-gear-cogs/normal.ktx2"),
        ]
        for ri, (tag, title, bef_k, aft_k) in enumerate(rows_cfg):
            im_d = np.asarray(Image.open(TMP_DIR / f"normal_closeup_{tag}_desktop.png").convert("RGB"), dtype=np.float32)
            im_b = np.asarray(Image.open(TMP_DIR / f"normal_closeup_{tag}_before.png").convert("RGB"), dtype=np.float32)
            im_a = np.asarray(Image.open(TMP_DIR / f"normal_closeup_{tag}_after.png").convert("RGB"), dtype=np.float32)
            psnr_ba = round(10.0 * math.log10((255.0 ** 2) / max(float(np.mean((im_b - im_a) ** 2)), 1e-6)), 2)
            psnr_da = round(10.0 * math.log10((255.0 ** 2) / max(float(np.mean((im_d - im_a) ** 2)), 1e-6)), 2)
            kb_b = round(bef_k.stat().st_size / 1024.0, 1) if bef_k.exists() else 0.0
            kb_a = round(aft_k.stat().st_size / 1024.0, 1) if aft_k.exists() else 0.0
            normal_qa.append({"tag": tag, "before_kb": kb_b, "after_kb": kb_a, "psnr_after_vs_before_db": psnr_ba, "psnr_after_vs_desktop_db": psnr_da})
            y0 = 74 + pad + ri * (30 + sz + pad)
            panels = [
                (TMP_DIR / f"normal_closeup_{tag}_desktop.png", f"DESKTOP 2K — {title}"),
                (TMP_DIR / f"normal_closeup_{tag}_before.png", f"PHONE BEFORE (rdo=4.0, {kb_b:.0f} KB)"),
                (TMP_DIR / f"normal_closeup_{tag}_after.png", f"PHONE AFTER (rdo=7.0 zstd=18, {kb_a:.0f} KB | PSNR {psnr_ba} dB vs Before)"),
            ]
            for ci, (pp, lbl) in enumerate(panels):
                x0 = pad + ci * (sz + pad)
                nd.rectangle([x0, y0, x0 + sz, y0 + 28], fill=(38, 40, 48))
                nd.text((x0 + 8, y0 + 6), lbl[:62], fill=(236, 234, 224), font=font_sm)
                nc.paste(Image.open(pp).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS), (x0, y0 + 28))

        out_n = REVIEW_DIR / "phone_hero_normals_before_after.png"
        nc.save(out_n, optimize=True)
        qa_doc["hero_normal_closeups"] = normal_qa
        (ASSETS_DIR / "phone_tier_qa.json").write_text(json.dumps(qa_doc, indent=2) + "\n")
        print(f"Wrote {out_n} ({nc.size[0]}x{nc.size[1]})")
        for nq in normal_qa:
            print(f"  Hero normal {nq['tag']:8s}: {nq['before_kb']:.1f} KB -> {nq['after_kb']:.1f} KB | PSNR(After vs Before)={nq['psnr_after_vs_before_db']} dB, PSNR(After vs Desk2K)={nq['psnr_after_vs_desktop_db']} dB")


def run_blender_renders() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from build_materials import build_all_materials, build_single_material, _load_image
    from bake_area import setup_world_hdri, setup_area_lights
    from apply_drivefloor_materials import apply_drivefloor_materials
    from apply_runner_projection import apply_runner_projection_materials
    from surroundings.surroundings import build_surroundings

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 48, exposure: float = -0.12) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transparent_max_bounces = 16
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "Khronos PBR Neutral"
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
        scene.view_settings.exposure = exposure
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            used = False
            for d in prefs.devices:
                if d.type == "METAL":
                    d.use = True
                    used = True
                else:
                    d.use = False
            scene.cycles.device = "GPU" if used else "CPU"
        except Exception:
            scene.cycles.device = "CPU"

    def rewire_material_to_phone_orm(mat, dec_orm: Path) -> None:
        """Replace separate AO/Roughness/Metallic texture reads with a SINGLE packed ETC1S ORM image + SeparateColor."""
        if not dec_orm.exists() or not mat.use_nodes or mat.node_tree is None:
            return
        nt = mat.node_tree
        mp = next((n for n in nt.nodes if n.type == "MAPPING"), None)
        orm_node = nt.nodes.new("ShaderNodeTexImage")
        orm_node.label = "PhoneORM"
        orm_node.image = _load_image(dec_orm, "Non-Color")
        if mp is not None:
            nt.links.new(mp.outputs["Vector"], orm_node.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(orm_node.outputs["Color"], sep.inputs["Color"])

        # Rewire every link originating from separate AO / Roughness / Metallic image nodes
        # directly to SeparateColor Red (AO), Green (Roughness), Blue (Metallic)!
        chan_map = {"AO": "Red", "Roughness": "Green", "Metallic": "Blue"}
        to_rewire = []
        for lk in list(nt.links):
            fn = lk.from_node
            if fn.type == "TEX_IMAGE" and fn.label in chan_map:
                to_rewire.append((lk, chan_map[fn.label], lk.to_socket))
        for lk, chan, to_sock in to_rewire:
            nt.links.remove(lk)
            nt.links.new(sep.outputs[chan], to_sock)

    def swap_scene_to_decoded_phone_textures() -> int:
        """Swap every loaded catalog/runner-projected image in bpy.data.images to its ACTUAL decoded phone-tier KTX2 PNG!"""
        catalog = json.loads((ASSETS_DIR / "catalog.json").read_text())
        # Map any desktop PNG filename -> decoded phone PNG path!
        remap: dict[Path, Path] = {}
        for m in catalog["materials"]:
            mid = m["id"]
            manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
            for v in manifest["variants"]:
                vid = v["id"]
                dec_bc = DEC_DIR / mid / f"{vid}_basecolor.png"
                dec_n = DEC_DIR / mid / f"{vid}_normal.png"
                dec_orm = DEC_DIR / mid / f"{vid}_orm.png"
                dec_em = DEC_DIR / mid / f"{vid}_emissive.png"
                for res_k in ("png_2k", "png_1k"):
                    fs = v["files"][res_k]
                    if dec_bc.exists() and "basecolor" in fs:
                        remap[(ROOT / fs["basecolor"]).resolve()] = dec_bc
                    if dec_n.exists() and "normal" in fs:
                        remap[(ROOT / fs["normal"]).resolve()] = dec_n
                    if dec_orm.exists() and "orm" in fs:
                        remap[(ROOT / fs["orm"]).resolve()] = dec_orm
                    if dec_em.exists() and "emissive" in fs:
                        remap[(ROOT / fs["emissive"]).resolve()] = dec_em

        pm_p = ASSETS_DIR / "runner-projected" / "blend_manifest.json"
        if pm_p.exists():
            pm = json.loads(pm_p.read_text())
            for bid, entry in pm.get("blends", {}).items():
                da = DEC_DIR / "runner-projected" / f"{bid}_albedo.png"
                dn = DEC_DIR / "runner-projected" / f"{bid}_normal.png"
                if da.exists():
                    remap[(ROOT / entry["albedo_png"]).resolve()] = da
                if dn.exists():
                    remap[(ROOT / entry["normal_png"]).resolve()] = dn

        swapped = 0
        for im in bpy.data.images:
            if not im.filepath:
                continue
            p = Path(bpy.path.abspath(im.filepath)).resolve()
            if p in remap:
                im.filepath = str(remap[p].resolve())
                im.reload()
                swapped += 1

        # Rewire AO (R), Roughness (G), and Metallic (B) on every catalog material to read from the SINGLE decoded ETC1S ORM map!
        for mat in bpy.data.materials:
            mid = mat.get("windmill_material_id")
            vid = mat.get("windmill_variant_id")
            if not mid or not vid:
                continue
            rewire_material_to_phone_orm(mat, DEC_DIR / str(mid) / f"{vid}_orm.png")

        print(f"Swapped {swapped} images to ACTUAL decoded phone-tier KTX2s (ETC1S basecolor/ORM + UASTC normal).")
        return swapped

    # =========================================================================
    # PHASE A: 10 Hero Lit-Chip Swatches (Desktop 2K vs Decoded Phone KTX2) under Khronos PBR Neutral!
    # =========================================================================
    print("=== Phase A: Rendering 10 Hero Lit-Chips (Desktop vs Phone Tier, Khronos PBR Neutral) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 240, 240, samples=36, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")

    mesh = bpy.data.meshes.new("ChipCard")
    mesh.from_pydata([(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)], [], [(0, 1, 2, 3)])
    uvl = mesh.uv_layers.new(name="UVMap")
    for i, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uvl.data[i].uv = uv
    mesh.update()
    card = bpy.data.objects.new("ChipCard", mesh)
    bpy.context.collection.objects.link(card)

    cam_o = bpy.data.objects.new("ChipCam", bpy.data.cameras.new("ChipCam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_o.location = Vector((0.0, -1.55, 0.0))
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_o.data.lens = 50.0

    for mid, vid, _ in HERO_CHIPS:
        manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        var = next(v for v in manifest["variants"] if v["id"] == vid)
        # Desktop 2K render
        mat_d = build_single_material(manifest, var, resolution="2k")
        card.data.materials.clear()
        card.data.materials.append(mat_d)
        scene.render.filepath = str(TMP_DIR / f"chip_desktop_{mid}_{vid}.png")
        bpy.ops.render.render(write_still=True)

        # Phone Tier (actual decoded ETC1S basecolor + ETC1S packed ORM + UASTC normal!)
        mat_p = mat_d.copy()
        mat_p.name = f"{mat_d.name}_phone"
        card.data.materials.clear()
        card.data.materials.append(mat_p)
        nt = mat_p.node_tree
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                if n.label == "BaseColor":
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_basecolor.png", "sRGB")
                elif n.label == "NormalGL":
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_normal.png", "Non-Color")
                elif n.label == "Emissive" and (DEC_DIR / mid / f"{vid}_emissive.png").exists():
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_emissive.png", "sRGB")
        # Wire ORM channels cleanly via SeparateColor (R=AO, G=Roughness, B=Metallic)
        rewire_material_to_phone_orm(mat_p, DEC_DIR / mid / f"{vid}_orm.png")

        scene.render.filepath = str(TMP_DIR / f"chip_phone_{mid}_{vid}.png")
        bpy.ops.render.render(write_still=True)

    # Portrait 390:844 phone aspect ratio (rendered at 2x = 780x1688 -> crisp downscale to 390x844)
    pw, ph = 780, 1688

    # =========================================================================
    # PHASE B1: Portrait 390x844 Exterior 2065 View (Desktop 2K vs Phone Tier)
    # =========================================================================
    print("\n=== Phase B1: Exterior 2065 Portrait Phone View (Desktop vs Phone Tier) ===")
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    configure_cycles(scene, pw, ph, samples=56, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)

    lib = build_all_materials(resolution="2k")
    name_remap = {
        "mat_black_tarred_boarding": "mat_ext_tarred_boarding",
        "mat_red_pantiles": "mat_ext_red_pantiles",
        "mat_reed_thatch": "mat_ext_thatch_mossy",
        "mat_reed_thatch_netted": "mat_ext_thatch_netted",
        "mat_mill_green_dark": "mat_ext_zaans_green",
        "mat_mill_green_light": "mat_ext_skirt_green",
        "mat_mill_white_trim": "mat_ext_rail_white",
        "mat_mill_red_accent": "mat_ext_wheel_red",
        "mat_cotton_sailcloth_brown": "mat_ext_sailcloth_brown",
    }
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            for sl in ob.material_slots:
                if sl.material:
                    bk = sl.material.name.split(".")[0]
                    if name_remap.get(bk, bk) in lib:
                        sl.material = lib[name_remap.get(bk, bk)]

    V = {k: v["value"] for k, v in json.loads(DIMS_JSON.read_text())["dims"].items()}
    build_surroundings(V, replace_existing=True, include_skyline=True, resolution="2k", lod=0)

    cd = json.loads(MATCH_CAMS.read_text())["2065"]
    cap_o = bpy.data.objects.get("part:cap")
    if cap_o:
        cap_o.matrix_basis = cap_o.matrix_basis @ Matrix.Rotation(math.radians(float(cd["cap_yaw_deg"])), 4, "Z")
    sails_o = bpy.data.objects.get("part:sails") or bpy.data.objects.get("part:windshaft")
    if sails_o and "sail_roll_deg" in cd:
        sails_o.matrix_basis = sails_o.matrix_basis @ Matrix.Rotation(math.radians(float(cd["sail_roll_deg"])), 4, "Z")

    cam_d = bpy.data.cameras.new("PhoneCam2065")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24.0
    cam_d.lens = 28.0  # Portrait phone framing capturing full mill, sails, quay, water & reeds!
    cam_d.clip_end = 600.0
    cam_o = bpy.data.objects.new("PhoneCam2065", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_o.location = Vector((10.5, -52.0, 2.2))
    cam_o.rotation_euler = (Vector((0.0, -3.0, 8.0)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()

    bpy.context.view_layer.update()
    scene.render.filepath = str(TMP_DIR / "view_desktop_ext2065.png")
    bpy.ops.render.render(write_still=True)

    swap_scene_to_decoded_phone_textures()
    scene.render.filepath = str(TMP_DIR / "view_phone_ext2065.png")
    bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B2: Portrait 390x844 Drive Floor 2037 (Calibrated WP-22 Light)
    # =========================================================================
    print("\n=== Phase B2: Drive Floor 2037 Portrait Phone View (Desktop vs Phone Tier) ===")
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    areas_doc = json.loads((ROOT / "blender" / "bake" / "areas.json").read_text())
    area_cfg = areas_doc["areas"]["drive-floor"]
    cal_ev = float(area_cfg["reference_camera"].get("agx_exposure", -0.12)) + math.log2(float(area_cfg["bake"]["exposure_scale"]))
    configure_cycles(scene, pw, ph, samples=56, exposure=cal_ev)
    apply_drivefloor_materials(apply_dust=True)
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")
    setup_area_lights(scene, area_cfg)

    c2037 = json.loads(CAM_2037.read_text())
    f1 = c2037["frames"][0]
    cam_d = bpy.data.cameras.new("PhoneCam2037")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24.0
    cam_d.lens = 16.0
    cam_d.clip_start = 0.02
    cam_o = bpy.data.objects.new("PhoneCam2037", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    rv, tv = Vector(f1["rvec"]), Vector(f1["tvec"])
    cvm = Matrix.Rotation(rv.length, 3, rv.normalized())
    bm = (Matrix.Diagonal(Vector((1.0, -1.0, -1.0))) @ cvm).transposed().to_4x4()
    bm.translation = -(cvm.transposed() @ tv)
    cam_o.matrix_world = bm

    bpy.context.view_layer.update()
    scene.render.filepath = str(TMP_DIR / "view_desktop_drive2037.png")
    bpy.ops.render.render(write_still=True)

    swap_scene_to_decoded_phone_textures()
    scene.render.filepath = str(TMP_DIR / "view_phone_drive2037.png")
    bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B3: Portrait 390x844 Runner Area 2036 f57 (Calibrated WP-22 Light)
    # =========================================================================
    print("\n=== Phase B3: Runner Area 2036 Portrait Phone View (Desktop vs Phone Tier) ===")
    bpy.ops.wm.open_mainfile(filepath=str(RUNNER_BLEND))
    scene = bpy.context.scene
    area_rn = areas_doc["areas"]["runners-n"]
    cal_ev_rn = float(area_rn["reference_camera"].get("agx_exposure", -0.12)) + math.log2(float(area_rn["bake"].get("exposure_scale", 1.0)))
    configure_cycles(scene, pw, ph, samples=56, exposure=cal_ev_rn)
    apply_runner_projection_materials()
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")
    setup_area_lights(scene, area_rn)

    cams36 = json.loads(CAM_2036.read_text())
    poses36 = {p["frame"]: p for p in json.loads(MOTION_2036.read_text())}
    f57 = cams36["by_key"]["57"]
    pose57 = poses36[57]
    spindle = bpy.data.objects["part:spindle-n"]
    wheels = [bpy.data.objects[f"part:runner-n-{i}"] for i in (1, 2)]
    offset = wheels[1].matrix_world.translation - spindle.matrix_world.translation
    rest_b = math.degrees(math.atan2(offset.x, offset.y))
    spindle.matrix_basis = spindle.matrix_basis @ Matrix.Rotation(math.radians(pose57["runner_n2_bearing_deg"] - rest_b), 4, "Z")
    wheels[1].matrix_basis = wheels[1].matrix_basis @ Matrix.Rotation(math.radians(pose57["rollDeg"]), 4, "Z")

    cam_d = bpy.data.cameras.new("PhoneCam2036")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24.0
    cam_d.lens = 15.0
    cam_d.clip_start = 0.02
    cam_o = bpy.data.objects.new("PhoneCam2036", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    rv, tv = Vector(f57["rvec"]), Vector(f57["tvec"])
    cvm = Matrix.Rotation(rv.length, 3, rv.normalized())
    bm = (Matrix.Diagonal(Vector((1.0, -1.0, -1.0))) @ cvm).transposed().to_4x4()
    bm.translation = -(cvm.transposed() @ tv)
    cam_o.matrix_world = bm

    bpy.context.view_layer.update()
    scene.render.filepath = str(TMP_DIR / "view_desktop_runner2036.png")
    bpy.ops.render.render(write_still=True)

    swap_scene_to_decoded_phone_textures()
    scene.render.filepath = str(TMP_DIR / "view_phone_runner2036.png")
    bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE C: Raking-Light Lit Close-Ups of Hero Normals (Granite & Gear Cogs) BEFORE vs AFTER!
    # =========================================================================
    print("\n=== Phase C: Raking-Light Hero Normal Close-Ups (Granite & Gear Cogs: BEFORE vs AFTER) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 512, 512, samples=64, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")

    # Strong raking side light (22 deg grazing angle) to mercilessly expose ANY normal compression artifacts!
    ld = bpy.data.lights.new("RakingKey", "AREA")
    ld.energy = 140.0
    ld.size = 0.55
    ld.color = (1.0, 0.94, 0.86)
    lo = bpy.data.objects.new("RakingKey", ld)
    scene.collection.objects.link(lo)
    lo.location = Vector((-1.45, -0.58, 0.35))
    lo.rotation_euler = (Vector((0.0, 0.0, 0.0)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    mesh = bpy.data.meshes.new("NormalCard")
    mesh.from_pydata([(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)], [], [(0, 1, 2, 3)])
    uvl = mesh.uv_layers.new(name="UVMap")
    for i, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uvl.data[i].uv = uv
    mesh.update()
    card = bpy.data.objects.new("NormalCard", mesh)
    scene.collection.objects.link(card)

    cam_d = bpy.data.cameras.new("NormalCam")
    cam_d.lens = 85.0  # tight macro close-up!
    cam_o = bpy.data.objects.new("NormalCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_o.location = Vector((0.0, -1.12, 0.0))
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()

    bdir = TMP_DIR / "before_normals"
    hero_pairs = [
        ("granite", "runner-granite-red", "face", bdir / "granite_normal_before.png"),
        ("cogs", "drive-gear-cogs", "default", bdir / "cogs_normal_before.png"),
    ]
    for tag, mid, vid, before_png in hero_pairs:
        manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        var = next(v for v in manifest["variants"] if v["id"] == vid)
        # Desktop 2K reference
        mat_ref = build_single_material(manifest, var, resolution="2k")
        card.data.materials.clear()
        card.data.materials.append(mat_ref)
        scene.render.filepath = str(TMP_DIR / f"normal_closeup_{tag}_desktop.png")
        bpy.ops.render.render(write_still=True)

        # BEFORE phone normal (old rdo=4.0) + current phone basecolor & ORM
        mat_bef = mat_ref.copy()
        mat_bef.name = f"{tag}_before"
        card.data.materials.clear()
        card.data.materials.append(mat_bef)
        for n in mat_bef.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                if n.label == "BaseColor":
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_basecolor.png", "sRGB")
                elif n.label == "NormalGL" and before_png.exists():
                    n.image = _load_image(before_png, "Non-Color")
        rewire_material_to_phone_orm(mat_bef, DEC_DIR / mid / f"{vid}_orm.png")
        scene.render.filepath = str(TMP_DIR / f"normal_closeup_{tag}_before.png")
        bpy.ops.render.render(write_still=True)

        # AFTER phone normal (new rdo=7.0 zstd=18) + current phone basecolor & ORM
        mat_aft = mat_ref.copy()
        mat_aft.name = f"{tag}_after"
        card.data.materials.clear()
        card.data.materials.append(mat_aft)
        for n in mat_aft.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                if n.label == "BaseColor":
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_basecolor.png", "sRGB")
                elif n.label == "NormalGL":
                    n.image = _load_image(DEC_DIR / mid / f"{vid}_normal.png", "Non-Color")
        rewire_material_to_phone_orm(mat_aft, DEC_DIR / mid / f"{vid}_orm.png")
        scene.render.filepath = str(TMP_DIR / f"normal_closeup_{tag}_after.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unpack", action="store_true")
    ap.add_argument("--compose-only", action="store_true")
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    elif "blender" in Path(sys.argv[0]).name.lower():
        argv = []
    else:
        argv = sys.argv[1:]
    args = ap.parse_args(argv)
    if args.unpack:
        run_unpack()
    elif args.compose_only:
        run_compose_only()
    else:
        run_blender_renders()


if __name__ == "__main__":
    main()
