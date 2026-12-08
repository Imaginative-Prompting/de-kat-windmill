#!/usr/bin/env python3
"""Sample real De Kat colours directly from the 30 Nov footage & photos.

Writes:
  - local/material-refs/colour_samples.json
  - review/materials/colour_samples_sheet.png  (visual QA of every crop box + swatch)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "capture-2026-11-30"
REFS = ROOT / "local" / "material-refs"
REVIEW = ROOT / "review" / "materials"

# Normalized crop boxes (x0, y0, x1, y1) in [0, 1] on each reference image.
# Carefully placed on clean, well-lit, un-occluded surfaces in the 30 Nov media.
SAMPLES = [
    {
        "key": "weathered_oak_interior",
        "material": "weathered-oak",
        "image": REFS / "ref_2037_drive.png",
        "source_label": "IMG_2037.mov @ 8.0s",
        "box": (0.48, 0.08, 0.66, 0.16),
        "note": "Weathered oak stone-wheel rim on drive floor (warm aged oak timber)",
    },
    {
        "key": "weathered_oak_aged",
        "material": "weathered-oak",
        "image": DATA / "IMG_2056.jpeg",
        "source_label": "IMG_2056.jpeg",
        "box": (0.37, 0.55, 0.44, 0.61),
        "note": "Old oak cog-wheel cross-arm (silvery-taupe weathered oak)",
    },
    {
        "key": "worn_pine_floor",
        "material": "worn-pine-floor",
        "image": DATA / "IMG_2056.jpeg",
        "source_label": "IMG_2056.jpeg",
        "box": (0.14, 0.88, 0.42, 0.96),
        "note": "Worn interior pine floor boards below the displayed cog wheel",
    },
    {
        "key": "reed_thatch_body",
        "material": "reed-thatch",
        "image": REFS / "ref_2046_thatch_upper.png",
        "source_label": "IMG_2046.mov @ 3.0s",
        "box": (0.48, 0.48, 0.64, 0.64),
        "note": "Weathered olive-brown reed thatch on the octagon body",
    },
    {
        "key": "reed_thatch_netted",
        "material": "reed-thatch",
        "image": REFS / "ref_2046_thatch_net.png",
        "source_label": "IMG_2046.mov @ 0.5s",
        "box": (0.44, 0.22, 0.78, 0.48),
        "note": "Green protective netting band stretched over reed thatch at stage level",
    },
    {
        "key": "cotton_sailcloth_brown",
        "material": "cotton-sailcloth",
        "image": DATA / "IMG_2065.jpeg",
        "source_label": "IMG_2065.jpeg",
        "box": (0.42, 0.44, 0.46, 0.52),
        "note": "Front-lit walnut-brown cotton sailcloth set full on 30 Nov",
    },
    {
        "key": "sail_lattice_wood",
        "material": "sail-lattice-wood",
        "image": REFS / "ref_2051_sails_close.png",
        "source_label": "IMG_2051.mov @ 1.0s",
        "box": (0.56, 0.81, 0.71, 0.87),
        "note": "Painted dark charcoal-green/black Oud-Hollands sail leading board & stock",
    },
    {
        "key": "wrought_iron_staves",
        "material": "wrought-iron",
        "image": REFS / "ref_2037_drive.png",
        "source_label": "IMG_2037.mov @ 8.0s",
        "box": (0.265, 0.305, 0.305, 0.365),
        "note": "Wrought-iron staves in the stone lantern (steenschijfloop)",
    },
    {
        "key": "granite_runner",
        "material": "granite",
        "image": REFS / "ref_2036_runners.png",
        "source_label": "IMG_2036.mov @ 1.0s",
        "box": (0.425, 0.365, 0.475, 0.455),
        "note": "Dressed granite edge runner face (open chalk pair, lightly chalk-dusted)",
    },
    {
        "key": "hardstone_bluestone_bed",
        "material": "hardstone-bluestone",
        "image": REFS / "ref_2036_runners.png",
        "source_label": "IMG_2036.mov @ 1.0s",
        "box": (0.275, 0.545, 0.325, 0.580),
        "note": "Belgian bluestone bed surface showing through swept chalk track",
    },
    {
        "key": "rope_winding",
        "material": "rope",
        "image": REFS / "ref_2042_stage_rope.png",
        "source_label": "IMG_2042.mov @ 1.5s",
        "box": (0.395, 0.335, 0.440, 0.395),
        "note": "Twisted natural hemp winding rope knotted on tail-beam cleat",
    },
    {
        "key": "rope_indoor",
        "material": "rope",
        "image": REFS / "ref_2053_kapperij.png",
        "source_label": "IMG_2053.mov @ 95.0s",
        "box": (0.64, 0.44, 0.72, 0.48),
        "note": "Pale flax/hemp chopping-chisel hoist ropes (schorttouwen)",
    },
    {
        "key": "mill_green_dark",
        "material": "mill-paint-greens",
        "image": REFS / "ref_2045_winding_wheel.png",
        "source_label": "IMG_2045.mov @ 1.0s",
        "box": (0.405, 0.675, 0.455, 0.760),
        "note": "Zaans dark emerald green (winding wheel hub, spokes, tail beam, trim)",
    },
    {
        "key": "mill_green_light",
        "material": "mill-paint-greens",
        "image": REFS / "ref_2046_thatch_net.png",
        "source_label": "IMG_2046.mov @ 0.5s",
        "box": (0.50, 0.64, 0.78, 0.78),
        "note": "Zaans light mint green (octagon base skirt, stage rail inner bars, shutters)",
    },
    {
        "key": "mill_red_accent",
        "material": "mill-paint-greens",
        "image": REFS / "ref_2045_winding_wheel.png",
        "source_label": "IMG_2045.mov @ 1.0s",
        "box": (0.875, 0.495, 0.905, 0.545),
        "note": "Zaans vermilion red accent (winding wheel rim, shutter interiors)",
    },
    {
        "key": "mill_white_trim",
        "material": "mill-paint-greens",
        "image": REFS / "ref_2045_winding_wheel.png",
        "source_label": "IMG_2045.mov @ 1.0s",
        "box": (0.905, 0.405, 0.945, 0.435),
        "note": "Crisp white top handrail, winding wheel handles & trim",
    },
    {
        "key": "black_tarred_boarding",
        "material": "black-tarred-boarding",
        "image": DATA / "IMG_2065.jpeg",
        "source_label": "IMG_2065.jpeg",
        "box": (0.52, 0.62, 0.64, 0.70),
        "note": "Black-tarred horizontal overlapping shed boarding (potdeksel)",
    },
    {
        "key": "red_pantiles",
        "material": "red-pantiles",
        "image": DATA / "IMG_2065.jpeg",
        "source_label": "IMG_2065.jpeg",
        "box": (0.37, 0.625, 0.43, 0.665),
        "note": "Weathered Dutch red clay pantiles on the south shed roof",
    },
    {
        "key": "chalk_dust",
        "material": "chalk-dust-overlay",
        "image": REFS / "ref_2036_runners.png",
        "source_label": "IMG_2036.mov @ 1.0s",
        "box": (0.20, 0.86, 0.42, 0.96),
        "note": "Champagne chalk dust covering the ground floor around the open runners",
    },
    {
        "key": "pigment_stain_red",
        "material": "pigment-stain-overlay",
        "image": REFS / "ref_2053_kapperij.png",
        "source_label": "IMG_2053.mov @ 95.0s",
        "box": (0.90, 0.78, 0.955, 0.84),
        "note": "Deep brick-red brazilwood/terracotta dyewood stain inside the chopping tub",
    },
    {
        "key": "pigment_stain_ochre",
        "material": "pigment-stain-overlay",
        "image": REFS / "ref_2053_redroom.png",
        "source_label": "IMG_2053.mov @ 11.5s",
        "box": (0.37, 0.58, 0.44, 0.72),
        "note": "Golden-ochre earth pigment stain inside the closed Red Room",
    },
]


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main() -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    results = {}
    tiles = []

    for s in SAMPLES:
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        x0, y0, x1, y1 = s["box"]
        px = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        crop = img.crop(px)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        # Use median to reject specular spikes / stray flecks
        med = np.median(arr.reshape(-1, 3), axis=0)
        mean = np.mean(arr.reshape(-1, 3), axis=0)
        std = np.std(arr.reshape(-1, 3), axis=0)
        lin = srgb_to_linear(med)
        rgb255 = [int(round(float(v) * 255)) for v in med]
        hex_str = "#{:02x}{:02x}{:02x}".format(*rgb255)

        results[s["key"]] = {
            "material": s["material"],
            "source_file": s["source_label"],
            "crop_norm": list(s["box"]),
            "crop_px": list(px),
            "srgb_hex": hex_str,
            "srgb_255": rgb255,
            "srgb_01": [round(float(v), 4) for v in med],
            "linear_rgb": [round(float(v), 4) for v in lin],
            "mean_srgb_01": [round(float(v), 4) for v in mean],
            "std_srgb_01": [round(float(v), 4) for v in std],
            "note": s["note"],
        }
        print(f"{s['key']:26s} {hex_str}  sRGB={rgb255}  ({s['source_label']})")

        # Build QA tile: context thumbnail with crop box + zoomed crop + colour swatch
        tile = Image.new("RGB", (480, 170), (24, 24, 26))
        draw = ImageDraw.Draw(tile)
        ctx = img.copy()
        cd = ImageDraw.Draw(ctx)
        lw = max(4, w // 300)
        cd.rectangle(px, outline=(255, 220, 40), width=lw)
        ctx.thumbnail((220, 130))
        tile.paste(ctx, (8, 30))

        zoom = crop.resize((110, 110), Image.Resampling.LANCZOS)
        tile.paste(zoom, (238, 35))

        sw = Image.new("RGB", (110, 110), tuple(rgb255))
        tile.paste(sw, (358, 35))
        draw.rectangle((358, 35, 467, 144), outline=(220, 220, 220), width=1)
        draw.text((8, 6), f"{s['key']}  {hex_str}  [{s['source_label']}]", fill=(240, 240, 240))
        tiles.append(tile)

    (REFS / "colour_samples.json").write_text(json.dumps(results, indent=2) + "\n")

    # Compose contact sheet
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 488 + 8, rows * 178 + 8), (16, 16, 18))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (8 + c * 488, 8 + r * 178))
    out_sheet = REVIEW / "colour_samples_sheet.png"
    sheet.save(out_sheet)
    print(f"Saved colour_samples.json and {out_sheet}")


if __name__ == "__main__":
    main()
