#!/usr/bin/env python3
"""The pick sheet: every placement pick drawn on the source frame alone, for a person to look at before a label is committed.

  python3 tools/placement/pick-sheet.py --labels <spec/placement> --sheets <review/placement> --out <dir> [--camera id ...]

Release 11 (the review, 2 Dec): several labels had been picked on the model's projected dots instead of the frame
(2058's window-shed-north-2 contacts sat ~40 px below the real window; ext-2068's shutter contacts were clicked across a
white window and a visitor's chin), so they read as passes that were really 37-74 cm off. No pixel test separates a
traced pick from a real one (measured: the traced shutter picks sat on strong edges, good controls in shadow on weak
ones), but a person looking at the picks on the frame does. So, per camera with labels:
  <camera>-picks.jpg   the frame (from <sheets>/<camera>/objects.json "frame"), NO model overlay, every control, contact
                       and feature drawn as a numbered ring (the pixel itself left visible);
  <camera>-crops.png   for each pick, a CROP px square at the frame's full resolution, enlarged, centred on the pick with a
                       ring round it, titled "#n object kind" (PNG: lossless, so a pick's own pixel is as the frame has it);
  <camera>-picks.json  the numbered list (number, kind, object, pixel), the key to both images.
Colours (Okabe-Ito, colour-blind safe): controls bluish green, contacts orange, features sky blue. It writes only under
--out (no default). Picks outside the frame are listed as such and drawn at the border.
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLOURS = {"control": (0, 158, 115), "contact": (230, 159, 0), "feature": (86, 180, 233)}
CROP, ZOOM, OVERVIEW_W = 96, 2, 2400


def picks_of(label):
    """Every pick in a label, numbered: (kind, object, [x, y])."""
    out = []
    for k, c in enumerate(label.get("controls") or []):
        out.append(("control", f"control {k + 1} on {c.get('on', '?')}", c["his"]))
    for o in label.get("objects") or []:
        for p in o.get("contacts") or []:
            out.append(("contact", o["id"], p))
        for f in o.get("features") or []:
            out.append(("feature", o["id"], f["his"]))
        if o.get("front"):
            for p in o["front"]:
                out.append(("contact", f"{o['id']} (front)", p))
    return [{"n": i + 1, "kind": k, "object": obj, "his": [float(p[0]), float(p[1])]} for i, (k, obj, p) in enumerate(out)]


def ring(draw, x, y, r, colour, width):
    draw.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=width)


def sheet(camera, frame_path, picks, out):
    his = Image.open(frame_path).convert("RGB")
    W, H = his.size
    for p in picks:
        x, y = p["his"]
        p["inside"] = 0 <= x < W and 0 <= y < H
    # The overview: the frame alone, scaled down, each pick a numbered ring.
    s = min(1.0, OVERVIEW_W / W)
    ov = his.resize((round(W * s), round(H * s)), Image.LANCZOS)
    d = ImageDraw.Draw(ov)
    font = ImageFont.load_default()
    for p in picks:
        x, y = (min(max(p["his"][0], 0), W - 1) * s, min(max(p["his"][1], 0), H - 1) * s)
        c = COLOURS[p["kind"]]
        ring(d, x, y, 9, (0, 0, 0), 4)
        ring(d, x, y, 9, c, 2)
        d.text((x + 11, y - 7), str(p["n"]), fill=c, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((8, 8), f"{camera}: {len(picks)} picks on the frame (no model overlay)", fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    ov.save(out / f"{camera}-picks.jpg", quality=88)
    # The crops: full resolution round each pick, enlarged; the ring leaves the pick's own pixel showing.
    tile, title = CROP * ZOOM, 16
    cols = max(1, min(8, len(picks)))
    rows = (len(picks) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, max(1, rows) * (tile + title)), (24, 24, 24))
    g = ImageDraw.Draw(grid)
    for i, p in enumerate(picks):
        cx, cy = round(p["his"][0]), round(p["his"][1])
        crop = Image.new("RGB", (CROP, CROP), (0, 0, 0))
        crop.paste(his.crop((cx - CROP // 2, cy - CROP // 2, cx + CROP // 2, cy + CROP // 2)), (0, 0))
        crop = crop.resize((tile, tile), Image.NEAREST)
        cd = ImageDraw.Draw(crop)
        ring(cd, tile // 2, tile // 2, 3 * ZOOM + 4, (0, 0, 0), 3)
        ring(cd, tile // 2, tile // 2, 3 * ZOOM + 4, COLOURS[p["kind"]], 1)
        X, Y = (i % cols) * tile, (i // cols) * (tile + title)
        grid.paste(crop, (X, Y + title))
        g.text((X + 3, Y + 2), f"#{p['n']} {p['kind']}: {p['object']}"[: tile // 6] + ("" if p["inside"] else " (OUTSIDE)"), fill=COLOURS[p["kind"]], font=font)
    grid.save(out / f"{camera}-crops.png")
    (out / f"{camera}-picks.json").write_text(json.dumps({"camera": camera, "frame": str(frame_path), "size": [W, H], "crop_px": CROP, "zoom": ZOOM, "picks": picks}, indent=1) + "\n")
    return len(picks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", nargs="*", default=None)
    a = ap.parse_args()
    labels, sheets, out = Path(a.labels), Path(a.sheets), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in labels.glob("*.json") if f.name not in ("excluded.json", "not-placed.json") and not f.name.startswith("known-"))
    done, problems = 0, []
    for f in files:
        L = json.loads(f.read_text())
        cam = L.get("camera")
        if not cam or (a.camera and cam not in a.camera):
            continue
        meta_file = sheets / cam / "objects.json"
        if not meta_file.exists():
            problems.append(f"{cam}: no outline pass ({meta_file})")
            continue
        frame = Path(json.loads(meta_file.read_text())["frame"])
        if not frame.exists():
            problems.append(f"{cam}: the frame is missing ({frame})")
            continue
        n = sheet(cam, frame, picks_of(L), out)
        print(f"{cam}: {n} picks -> {out / (cam + '-picks.jpg')}, {out / (cam + '-crops.png')}")
        done += 1
    for p in problems:
        print(f"pick-sheet: {p}", file=sys.stderr)
    print(f"pick-sheet: {done} cameras")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
