#!/usr/bin/env python3
"""Compose side-by-side comparison stills (footage (30 Nov) vs Blender gallery still + metadata).

Outputs:
  - review/materials/<id>_side_by_side.png
  - review/materials/batch_<N>_sheet.png   (overview contact sheet per batch for director QA)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
REVIEW_DIR = ROOT / "review" / "materials"


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def compose_material_comparison(manifest: dict) -> Path:
    mid = manifest["id"]
    variants = manifest["variants"]
    swatch_m = 1.0 if max(manifest["scale_m"]) <= 1.2 else 1.5

    # Panel dimensions
    W_LEFT = 720   # the footage reference (full frame + zoomed crop)
    W_RIGHT = 960  # Blender gallery still (lit sphere + true-scale flat swatch)
    HDR_H = 82
    FTR_H = 64

    # Load primary gallery still (+ extra variant row if multiple variants)
    prim_still = Image.open(REVIEW_DIR / f"{mid}.png").convert("RGB")
    prim_still = prim_still.resize((W_RIGHT, 540), Image.Resampling.LANCZOS)

    extra_variants = []
    if len(variants) > 1:
        for var in variants:
            vp = REVIEW_DIR / f"{mid}_{var['id']}.png"
            if vp.exists():
                extra_variants.append((var, Image.open(vp).convert("RGB")))

    EXTRA_H = 220 if len(extra_variants) > 1 else 0
    TOTAL_W = W_LEFT + W_RIGHT + 36
    TOTAL_H = HDR_H + 540 + EXTRA_H + FTR_H + 24

    canvas = Image.new("RGB", (TOTAL_W, TOTAL_H), (18, 20, 22))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(26)
    f_sub = load_font(16)
    f_small = load_font(14)

    # Header bar
    src_txt = " + ".join(f"{s['provider']} '{s['asset_id']}' ({s['license']})" for s in manifest["sources"])
    draw.text(
        (16, 12),
        f"#{manifest['index']:02d}  {manifest['name']}  [{mid}]",
        fill=(242, 244, 246),
        font=f_title,
    )
    draw.text(
        (16, 46),
        f"Scale: {manifest['scale_m'][0]:.2f} x {manifest['scale_m'][1]:.2f} m tile  |  Swatch: {swatch_m:.1f} m (10 cm ruler ticks)  |  CC0: {src_txt}",
        fill=(185, 195, 205),
        font=f_sub,
    )

    # Left panel: footage (30 Nov) + zoomed reference crop
    ref_img_path = ROOT / manifest["footage_ref_image"]
    ref_img = ImageOps.exif_transpose(Image.open(ref_img_path)).convert("RGB")
    rw, rh = ref_img.size
    x0, y0, x1, y1 = manifest["footage_ref_box"]
    crop_px = (int(x0 * rw), int(y0 * rh), int(x1 * rw), int(y1 * rh))
    ref_crop = ref_img.crop(crop_px)

    # Top half left: full frame with highlight rectangle
    ctx = ref_img.copy()
    cd = ImageDraw.Draw(ctx)
    cd.rectangle(crop_px, outline=(255, 210, 40), width=max(5, rw // 250))
    ctx.thumbnail((W_LEFT, 255), Image.Resampling.LANCZOS)
    canvas.paste(ctx, (12 + (W_LEFT - ctx.width) // 2, HDR_H))

    # Bottom half left: zoomed footage crop
    zoom = ref_crop.copy()
    zoom.thumbnail((W_LEFT, 255), Image.Resampling.LANCZOS)
    canvas.paste(zoom, (12 + (W_LEFT - zoom.width) // 2, HDR_H + 280))

    ref_name = Path(manifest["footage_ref_image"]).name
    draw.text((16, HDR_H + 258), f"Footage (30 Nov): {ref_name}  —  zoomed crop below", fill=(230, 210, 120), font=f_small)

    # Right panel: Blender gallery still
    canvas.paste(prim_still, (W_LEFT + 24, HDR_H))
    draw.text(
        (W_LEFT + 32, HDR_H + 8),
        f"Blender Cycles (AgX overcast): lit sphere + {swatch_m:.1f}x{swatch_m:.1f} m true-scale swatch",
        fill=(235, 238, 240),
        font=f_small,
    )

    # Extra variants strip (if material has >1 variant)
    if EXTRA_H > 0:
        y_ex = HDR_H + 550
        draw.text((16, y_ex), "All variants in Blender library & KTX2:", fill=(210, 220, 230), font=f_sub)
        n = len(extra_variants)
        cell_w = min(400, (TOTAL_W - 24 - 12 * (n - 1)) // n)
        cell_h = int(cell_w * 9 / 16)
        cell_h = min(cell_h, 175)
        for idx, (var, vim) in enumerate(extra_variants):
            thumb = vim.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            cx = 12 + idx * (cell_w + 12)
            canvas.paste(thumb, (cx, y_ex + 24))
            draw.rectangle((cx, y_ex + 24, cx + cell_w - 1, y_ex + 24 + cell_h - 1), outline=(90, 95, 100))
            sw_c = hex_to_rgb(var["target_srgb_hex"])
            draw.rectangle((cx + 6, y_ex + 28, cx + 24, y_ex + 46), fill=sw_c, outline=(240, 240, 240))
            draw.text((cx + 30, y_ex + 30), f"{var['id']} ({var['achieved_median_srgb_hex']})", fill=(245, 245, 245), font=f_small)

    # Footer: colour swatches + PBR summary + KTX2 status
    y_f = TOTAL_H - FTR_H - 6
    draw.line((12, y_f - 6, TOTAL_W - 12, y_f - 6), fill=(60, 64, 70), width=1)
    pbr = manifest["pbr"]
    r0, r1 = pbr["roughness_range"]
    draw.text(
        (16, y_f),
        f"Where: {manifest['where_used']}",
        fill=(210, 215, 220),
        font=f_small,
    )
    draw.text(
        (16, y_f + 20),
        f"PBR: rough [{r0:.2f}-{r1:.2f}], metallic {pbr['metallic']:.2f}, alpha {pbr['alpha_mode']}  |  {manifest['scale_notes']}",
        fill=(165, 175, 185),
        font=f_small,
    )
    # Sampled vs achieved colour chips on bottom right
    chips_x = TOTAL_W - 420
    for j, ref in enumerate(manifest["colour_references"][:2]):
        c = hex_to_rgb(ref["sampled_srgb_hex"])
        draw.rectangle((chips_x + j * 200, y_f + 4, chips_x + j * 200 + 26, y_f + 30), fill=c, outline=(220, 220, 220))
        draw.text((chips_x + j * 200 + 32, y_f + 8), f"Ref {ref['sampled_srgb_hex']}", fill=(210, 210, 210), font=f_small)

    out_path = REVIEW_DIR / f"{mid}_side_by_side.png"
    canvas.save(out_path, optimize=True)
    print(f"Wrote comparison: {out_path}")
    return out_path


def make_batch_sheet(batch_num: int, paths: list[Path]) -> Path:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    tw = 960
    thumbs = []
    for im in imgs:
        th = int(im.height * tw / im.width)
        thumbs.append(im.resize((tw, th), Image.Resampling.LANCZOS))
    cols = 2
    rows = (len(thumbs) + cols - 1) // cols
    row_h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * tw + 24, rows * row_h + 24), (12, 14, 16))
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(t, (8 + c * (tw + 8), 8 + r * (row_h + 8)))
    out = REVIEW_DIR / f"batch_{batch_num}_sheet.png"
    sheet.save(out, optimize=True)
    print(f"Wrote batch sheet: {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4])
    ap.add_argument("--materials", nargs="+")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    manifests = []
    for mp in sorted(ASSETS_DIR.glob("*/material.json")):
        d = json.loads(mp.read_text())
        if args.materials and d["id"] not in args.materials:
            continue
        if args.batch and d["batch"] != args.batch:
            continue
        manifests.append(d)
    manifests.sort(key=lambda x: x["index"])

    out_paths = [compose_material_comparison(m) for m in manifests]
    if args.batch and out_paths:
        make_batch_sheet(args.batch, out_paths)


if __name__ == "__main__":
    main()
