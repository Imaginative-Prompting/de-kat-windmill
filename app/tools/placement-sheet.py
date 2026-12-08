#!/usr/bin/env python3
"""python3 tools/placement-sheet.py <dir>   (the placement gate's first step, 1 Dec)

For each camera in <dir> (written by `node tools/proof.mjs <dist> <dir> --outlines`): the frame with the model's placed
objects outlined over it as the solved camera sees them (depth-tested: what the model has in front hides them), each
named by its node (or "part #n" for one of a merged prop's objects), and the census beside it: every object in view by
its share of the frame, and every object the model has that this view doesn't show. Writes <dir>/<camera>/outlines.png
and census.md. Colours: the Okabe-Ito set (colour-blind safe), cycled; the label names each one.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OKABE_ITO = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167), (255, 255, 255)]


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def project(camera, xyz, W, H):
    """A Blender world point to the frame's pixels through the solved camera (the app's held camera: cam_R_from_ypr,
    36 mm horizontal fit), or None behind it."""
    yaw, pitch, roll = (math.radians(v) for v in camera["ypr"])
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    r0 = np.cross(fwd, [0, 0, 1.0]); r0 /= np.linalg.norm(r0); u0 = np.cross(r0, fwd)
    right = r0 * math.cos(roll) + u0 * math.sin(roll); up = u0 * math.cos(roll) - r0 * math.sin(roll)
    d = np.asarray(xyz, float) - np.asarray(camera["pos"], float); z = d @ fwd
    if z <= 0.05: return None
    fpx = camera["f_mm"] / 36.0 * W
    return (W / 2 + fpx * (d @ right) / z, H / 2 - fpx * (d @ up) / z)


def piece_of(o):
    """A placed object recorded piece by piece (proof.mjs: pieces more than 0.5 m apart): which piece, of how many."""
    return {"piece": o["piece"], "pieces": o["pieces"]} if o.get("piece") else {}


def sheet(cam: Path):
    meta = json.loads((cam / "objects.json").read_text())
    w, h, objects = meta["w"], meta["h"], meta["objects"]
    ids = np.fromfile(cam / "ids.u16", dtype=np.uint16).reshape(h, w)
    his = Image.open(meta["frame"]).convert("RGB").resize((w, h), Image.LANCZOS)
    base = np.asarray(his).astype(float) * 0.82  # a little darker, so the outlines read
    # Outline: a pixel of an object whose right or lower neighbour is another id; drawn 2 px wide.
    edge = np.zeros((h, w), bool)
    edge[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    edge[:-1, :] |= ids[:-1, :] != ids[1:, :]
    edge &= ids > 0
    edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    out = base.copy()
    colour = np.array([OKABE_ITO[(k - 1) % len(OKABE_ITO)] for k in range(1, len(objects) + 1)] or [[0, 0, 0]], float)
    sel = edge & (ids > 0)
    out[sel] = colour[ids[sel] - 1]
    img = Image.fromarray(out.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    f = font(max(14, h // 60))
    rows = []
    total = float(w * h)
    for k, o in enumerate(objects, start=1):
        m = ids == k
        n = int(m.sum())
        if n == 0:
            rows.append((o, 0, None))
            continue
        ys, xs = np.nonzero(m)
        # The label at the object's own pixel nearest its pixels' mean (a hollow shape's mean can fall outside it).
        cy, cx = ys.mean(), xs.mean()
        j = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        at = (int(xs[j]), int(ys[j]))
        rows.append((o, n, at))
        text = o["name"] + (f" ({o['piece']}/{o['pieces']})" if o.get("piece") else "")
        tw, th = d.textbbox((0, 0), text, font=f)[2:]
        x, y = min(max(0, at[0] - tw // 2), w - tw - 6), min(max(0, at[1] - th - 8), h - th - 6)
        d.rectangle((x - 3, y - 2, x + tw + 3, y + th + 3), fill=(0, 0, 0))
        d.text((x, y), text, fill=tuple(int(c) for c in colour[k - 1]), font=f)
        d.line((at[0], at[1], x + tw // 2, y + th + 3), fill=tuple(int(c) for c in colour[k - 1]), width=1)
    # Title strip.
    title = f"{meta['frameLabel']} - the model's placed objects ({meta['id']}; {sum(1 for _, n, _ in rows if n)} in view of {len(objects)})"
    strip = Image.new("RGB", (w, 40), (20, 20, 20))
    ImageDraw.Draw(strip).text((10, 10), title, fill=(255, 255, 255), font=font(18))
    sheet_img = Image.new("RGB", (w, h + 40), (20, 20, 20))
    sheet_img.paste(strip, (0, 0))
    sheet_img.paste(img, (0, 40))
    sheet_img.save(cam / "outlines.png")
    # Census.
    seen = sorted([r for r in rows if r[1] > 0], key=lambda r: -r[1])
    unseen = [r for r in rows if r[1] == 0]
    md = [f"# Placed objects at {meta['id']}", "", f"{meta['frameLabel']}; {len(seen)} of the model's {len(objects)} placed objects in view (depth-tested).", ""]
    if meta.get("note"):
        md += [f"Camera: {meta['note']}", ""]
    md += ["| object | part | share of the frame | label at (px) |", "|---|---|---|---|"]
    md += [f"| {o['name']}{(' piece ' + str(o['piece']) + ' of ' + str(o['pieces'])) if o.get('piece') else ''} | {o['part']} | {100 * n / total:.2f}% | {at[0]}, {at[1]} |" for o, n, at in seen]
    md += ["", f"Not in this view ({len(unseen)}): " + (", ".join(o["name"] for o, _, _ in unseen) or "none"), "",
           f"Not counted as placed objects (machinery and structure): `{meta['notObjects']}`", ""]
    (cam / "census.md").write_text("\n".join(md))
    # For the placement check: each object's share of the frame and its pixels' box (in the frame's own pixels).
    sx, sy = Image.open(meta["frame"]).size[0] / w, Image.open(meta["frame"]).size[1] / h
    census = []
    for k, (o, n, at) in enumerate(rows, start=1):
        if n:
            ys, xs = np.nonzero(ids == k)
            census.append({"name": o["name"], "part": o["part"], "share": n / total, "box_px": [int(xs.min() * sx), int(ys.min() * sy), int(xs.max() * sx), int(ys.max() * sy)], **piece_of(o)})
        else:
            census.append({"name": o["name"], "part": o["part"], "share": 0.0, **piece_of(o)})
    # The GLB the outline pass rendered: the gate refuses a census made from another model.
    (cam / "census.json").write_text(json.dumps({"glb_sha256": meta.get("glbSha256"), "objects": census}, indent=1) + "\n")
    # The labels as written (spec/placement/<camera>.json), drawn on the frame and on the app's render: each object's
    # contacts (circles) and front (a line) in its colour, named; controls as squares. A contact that isn't where its
    # object meets its surface shows here at a glance (1 Dec: a fence's contacts on its top rail).
    spec = Path(__file__).resolve().parents[2] / "spec" / "placement" / f"{meta['id']}.json"
    if spec.exists():
        lab = json.loads(spec.read_text())
        his_full = Image.open(meta["frame"]).convert("RGB")
        app_full = Image.open(cam / "app-render.png").convert("RGB").resize(his_full.size, Image.LANCZOS) if (cam / "app-render.png").exists() else None
        r = max(8, his_full.size[0] // 300)
        lf = font(max(18, his_full.size[1] // 70))
        for im, side in ((his_full, "his"), (app_full, "model")):
            if im is None:
                continue
            d = ImageDraw.Draw(im)
            for i, o in enumerate(lab.get("objects", [])):
                col = OKABE_ITO[i % len(OKABE_ITO)]
                for x, y in o.get("contacts", []):
                    d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=max(2, r // 3))
                if o.get("front"):
                    (x1, y1), (x2, y2) = o["front"]
                    d.line((x1, y1, x2, y2), fill=col, width=max(2, r // 3))
                if o.get("contacts"):
                    x, y = o["contacts"][0]
                    d.text((x + r + 4, y - r - 4), f"{o['id']} on {o.get('on', '?')}", fill=col, font=lf, stroke_width=2, stroke_fill=(0, 0, 0))
            for k in lab.get("controls", []):
                # The frame side: the pixel. The model side: its world point (model_xyz) through the camera as solved now
                # (or, before 4441065, the pixel read off app.png).
                if side == "his": at = k["his"]
                elif "model_xyz" in k: at = project(meta["camera"], k["model_xyz"], *im.size)
                else: at = k.get("model")
                if at is None: continue
                x, y = at
                d.rectangle((x - r, y - r, x + r, y + r), outline=(0, 158, 115), width=max(2, r // 3))
                d.text((x + r + 4, y + r), f"control on {k['on']}", fill=(0, 158, 115), font=lf, stroke_width=2, stroke_fill=(0, 0, 0))
        W2 = 1920
        tiles = [im.resize((W2, W2 * im.size[1] // im.size[0])) for im in (his_full, app_full) if im is not None]
        out = Image.new("RGB", (W2, sum(t.size[1] for t in tiles)), (20, 20, 20))
        y = 0
        for t in tiles:
            out.paste(t, (0, y)); y += t.size[1]
        out.save(cam / "labels.png")
    # The app's render at the frame's own size (the labels' control points: the same pixel space as the frame's).
    if (cam / "app-render.png").exists():
        Image.open(cam / "app-render.png").convert("RGB").resize(Image.open(meta["frame"]).size, Image.LANCZOS).save(cam / "app.png")
    return len(seen), len(objects)


def main():
    root = Path(sys.argv[1])
    for cam in sorted(p for p in root.iterdir() if (p / "objects.json").exists()):
        seen, total = sheet(cam)
        print(f"{cam.name}: {seen} of {total} placed objects in view -> {cam / 'outlines.png'}")


if __name__ == "__main__":
    main()
