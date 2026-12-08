#!/usr/bin/env python3
"""The printed A4 under the KROMMENIE board (obj:drive-wall-a4-1), written into mill-signage/drive-wall-notice.

The words, their places and the typeface are read off the video: IMG_2052 61.4-62.1 s, six frames of the sheet aligned
and averaged. Times New Roman fits the eight line widths to within 1 % of the page; the four key words are underlined;
under the text are two ladders, a green climber on the left one and a red on the right; two tacks hold it. The film's
how-3 shot holds on this sheet.

The variant keeps its files' names and sizes (material.json is not touched), square and stretched to the A4's shape, so
nothing else in the library moves. mill-signage/signs-atlas holds an older drawing of the same notice and is not rebuilt.

  python3 tools/materials/build_r14_a4_notice.py        (needs basisu and macOS's fonts)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext  # noqa: E402
from build_r10_atlases import guard_checkout  # noqa: E402

FONT = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
PAPER, INK = (226, 224, 217), (34, 33, 36)  # the variant's median stays #e2e0d8
LADDER, RIGHT_WAY, WRONG_WAY = (136, 136, 144), (140, 170, 154), (188, 134, 134)  # pale, as printed
EM = 0.0444  # of the page's width
# (centre of the line down the page, its words; a word in [brackets] is underlined)
LINES = [
    (0.1086, "Wij adviseren u dringend de trappen"),
    (0.1518, "[ACHTERUIT] af te gaan!"),
    (0.2287, "We strongly advise you to walk down"),
    (0.2716, "the stairs [backwards]!"),
    (0.3468, "Es wird dringend empfohlen die"),
    (0.3886, "Treppen [rückwärts] hinunter zu gehen!"),
    (0.4641, "Nous vous prions de descendre les"),
    (0.5065, "escaliers [en arrière]!"),
]
# each ladder's foot and head on the page (x, y as shares of width and height), and its climber's head, hips and feet
LADDERS = [
    ((0.405, 0.898), (0.222, 0.602), RIGHT_WAY, [(0.352, 0.668), (0.372, 0.752), (0.352, 0.835)]),
    ((0.678, 0.908), (0.470, 0.604), WRONG_WAY, [(0.606, 0.682), (0.640, 0.770), (0.648, 0.868)]),
]
TACKS = [(0.075, 0.062), (0.930, 0.322)]


def draw(width: int = 2896, height: int = 4096) -> Image.Image:
    """The sheet at A4's shape, twice the size it is saved at."""
    if not FONT.exists():
        sys.exit(f"missing {FONT}")
    im = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(FONT), round(EM * width))
    for y, text in LINES:
        runs = []  # (words, underlined)
        for i, piece in enumerate(text.replace("]", "[").split("[")):
            if piece:
                runs.append((piece, i % 2 == 1))
        x = (width - sum(font.getlength(w) for w, _ in runs)) / 2
        base = y * height + 0.33 * font.size  # the line's middle is a third of an em over its baseline
        for words, under in runs:
            d.text((x, base), words, font=font, fill=INK, anchor="ls")
            w = font.getlength(words)
            if under:
                d.rectangle((x, base + 0.12 * font.size, x + w, base + 0.185 * font.size), fill=INK)
            x += w

    at = lambda p: np.array((p[0] * width, p[1] * height))
    for foot, head, colour, body in LADDERS:
        a, b = at(foot), at(head)
        along = (b - a) / np.linalg.norm(b - a)
        side = np.array((-along[1], along[0])) * 0.027 * width
        for s in (-1, 1):
            d.line([tuple(a + s * side), tuple(b + s * side)], fill=LADDER, width=round(0.010 * width))
        for k in range(1, 9):
            c = a + (b - a) * (k / 9)
            d.line([tuple(c - side), tuple(c + side)], fill=LADDER, width=round(0.007 * width))
        # the climber: head, back, legs and the arm to the ladder
        h, hips, feet = (at(p) for p in body)
        r = 0.024 * width
        d.ellipse((h[0] - r, h[1] - r, h[0] + r, h[1] + r), fill=colour)
        neck = h + (hips - h) * 0.28
        thick = round(0.030 * width)
        d.line([tuple(neck), tuple(hips)], fill=colour, width=thick, joint="curve")
        d.line([tuple(hips), tuple(feet)], fill=colour, width=round(0.020 * width))
        on_ladder = lambda p: a + along * float(np.dot(p - a, along))
        d.line([tuple(neck), tuple(on_ladder(neck + (hips - h) * 0.10))], fill=colour, width=round(0.016 * width))
        d.line([tuple(hips), tuple(on_ladder(hips + (hips - h) * 0.35))], fill=colour, width=round(0.016 * width))

    r = 0.015 * width
    for p in TACKS:
        c = at(p)
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=(106, 104, 100))
        d.ellipse((c[0] - r / 2, c[1] - r * 0.7, c[0] + r / 4, c[1]), fill=(168, 166, 160))
    return im


def main() -> None:
    guard_checkout()
    manifest = json.loads((ROOT / "assets/materials/mill-signage/material.json").read_text())
    files = next(v for v in manifest["variants"] if v["id"] == "drive-wall-notice")["files"]

    sheet = np.asarray(draw().resize((2048, 2048), Image.Resampling.LANCZOS), np.float32) / 255.0
    sheet = np.clip(sheet + np.random.default_rng(29).normal(0.0, 0.0045, sheet.shape[:2])[..., None], 0.0, 1.0)
    flat = lambda *v: np.broadcast_to(np.float32(v), (2048, 2048, len(v))).copy()
    maps = {
        "basecolor": sheet,
        "normal": flat(0.5, 0.5, 1.0),
        "roughness": flat(0.92)[..., 0],  # matte paper
        "ao": flat(1.0)[..., 0],
        "orm": flat(1.0, 0.92, 0.0),
    }
    for channel, data in maps.items():
        mode = "L" if data.ndim == 2 else "RGB"
        two, one = ROOT / files["png_2k"][channel], ROOT / files["png_1k"][channel]
        reg_ext.save_png(data, two, mode)
        Image.open(two).resize((1024, 1024), Image.Resampling.LANCZOS).save(one, optimize=True)
        kind = "desktop_normal" if channel == "normal" else ("desktop_color" if channel == "basecolor" else "desktop_linear")
        reg_ext.encode_ktx2(two, ROOT / files["ktx2_2k"][channel], kind)
        reg_ext.encode_ktx2(one, ROOT / files["ktx2_1k"][channel], kind)
    phone, preview = files["ktx2_phone"], files["ktx2_preview"]
    with tempfile.TemporaryDirectory() as tmp:
        for name, data, out, kind in (
            ("bc", reg_ext.box_downscale_srgb(maps["basecolor"], phone["resolution"]), phone["basecolor"], "phone_color"),
            ("orm", reg_ext.box_downscale_linear(maps["orm"], phone["orm_resolution"]), phone["orm"], "phone_orm"),
            ("pbc", reg_ext.box_downscale_srgb(maps["basecolor"], preview["resolution"]), preview["basecolor"], "preview_color"),
            ("porm", reg_ext.box_downscale_linear(maps["orm"], preview["resolution"]), preview["orm"], "preview_orm"),
        ):
            png = Path(tmp) / f"{name}.png"
            reg_ext.save_png(data, png, "RGB")
            size = reg_ext.encode_ktx2(png, ROOT / out, kind)
            print(f"  {out}: {size} bytes")
    print(f"  {files['ktx2_2k']['basecolor']}: {(ROOT / files['ktx2_2k']['basecolor']).stat().st_size} bytes")
    print("drive-wall-notice: the A4 written")


if __name__ == "__main__":
    main()
