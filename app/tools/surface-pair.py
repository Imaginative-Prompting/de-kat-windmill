#!/usr/bin/env python3
"""The masked pair: a surface in the app against the same surface in the frame, on the model's own masks.

  python3 tools/surface-pair.py <proof-dir> [<proof-dir> …] --id <proof id> [--regions curb,floor] [--erode 9]
                                [--y 0.15] [--rb 0.1] [--out <dir>]

Each <proof-dir> is a `node tools/proof.mjs <dist> <proof-dir> --only <id>` run (one per variant: the candidate first,
then whatever it is compared with, e.g. a build with the switch off). proof.mjs renders the app at the solved pose and,
per region of that proof (REGIONS_OF / the proof's regions: material name patterns), a mask of the pixels where that
material is the visible surface (depth-tested; dust and shafts hidden). The same mask, shrunk by --erode px (edges,
registration and blur), selects the same surface in the frame (proof.json's "frame", resized to the app still) and in
each variant's still. Per region and variant: the mask's pixel count, the mean sRGB, Y (linear Rec.709 luminance, the
mean over pixels) and R/B (of the mean sRGB), each against the footage's, and PASS when Y is within ±--y (relative) of the footage's and
R/B within ±--rb (absolute) of the footage's: the review's acceptance (2 Dec: ±15% Y, ±0.1 R/B).

Why masks: on 2 Dec hand-placed boxes compared different surfaces (the frame's "floor" box lay on the curb's shadowed base,
the frame's "curb" box on the blurred runner) and made the near-neutral surfaces (R/B ~1.0) read warm (1.27 / 1.29). Look at
<out>/<id>-masks-on-his-frame.jpg before using any number: a mask over something the frame doesn't show at that
place (a runner turned elsewhere, a person, motion blur) makes that region's target wrong.

A camera named in spec/surface-regions.json (the drive cameras, the review 2 Dec) brings its own regions (one per
octagon flat for byFlat ones, by the flat's outward bearing), its people (boxes in the frame, taken out of every
region) and its turning sweep (proof.mjs: wherever anything the drive turns could be, taken out of every region that
doesn't keep it: the drive was at its own phase in the frame), all recorded in proof.json; and the blown-out pixels
(any channel at 250 or more: a window, a lamp) carry no colour, so they're out of every region of such a camera.

A region that comes out EMPTY (under 500 px after erosion and exclusions) FAILS: it measures nothing.

Writes <out>/<id>-pair.json, <id>-pair.md, <id>-masks-on-his-frame.jpg and <id>-side-by-side.jpg (footage | each
variant). Exit 1 when any region of the FIRST variant fails, 2 on bad input. The masks must agree across variants (the
same pose and model); it says so and stops when they don't.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[2]
COLOURS = [(0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167), (86, 180, 233), (213, 94, 0)]  # Okabe-Ito


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def stats(img, mask):
    a = np.asarray(img, dtype=np.float64)[mask] / 255.0
    rgb = a.mean(0)
    y = float((lin(a) @ np.array([0.2126, 0.7152, 0.0722])).mean())
    return {"srgb": [int(round(v)) for v in rgb * 255], "Y": round(y, 4), "RB": round(float(rgb[0] / max(rgb[2], 1e-6)), 3)}


def entry(proof_dir, pid):
    p = Path(proof_dir) / "proof.json"
    if not p.exists():
        print(f"surface-pair: no proof.json in {proof_dir} (run proof.mjs --only {pid} into it)", file=sys.stderr)
        sys.exit(2)
    rows = [r for r in json.loads(p.read_text()) if r.get("id") == pid]
    if not rows:
        print(f"surface-pair: {proof_dir}/proof.json has no entry {pid}", file=sys.stderr)
        sys.exit(2)
    return rows[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--id", required=True)
    ap.add_argument("--regions", default=None, help="comma list (default: every region except @outdoors)")
    ap.add_argument("--erode", type=int, default=9)
    ap.add_argument("--y", type=float, default=0.15)
    ap.add_argument("--rb", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # A camera the spec excludes (with its reason) isn't paired: reported EXCLUDED, not FAIL (release 11: the Commons cap
    # cameras, whose poses are invalid on the re-stacked model; the review, 2 Dec).
    spec_file = REPO / "spec/surface-regions.json"
    cam_spec = json.loads(spec_file.read_text()).get("cameras", {}).get(a.id, {}) if spec_file.exists() else {}
    if cam_spec.get("excluded"):
        out = Path(a.out or a.dirs[0])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{a.id}-pair.md").write_text(f"# The masked pair: {a.id}\n\nEXCLUDED: {cam_spec['excluded']}\n")
        (out / f"{a.id}-pair.json").write_text(json.dumps({"id": a.id, "excluded": cam_spec["excluded"]}, indent=1) + "\n")
        print(f"surface-pair: {a.id} EXCLUDED: {cam_spec['excluded']}")
        return 0
    entries = [entry(d, a.id) for d in a.dirs]
    first = entries[0]
    regions = a.regions.split(",") if a.regions else [k for k in first.get("regions", {}) if k != "outdoors"]
    if not regions:
        print(f"surface-pair: {a.id} has no regions (give the proof regions in proof.mjs's REGIONS_OF)", file=sys.stderr)
        return 2
    frame_path = Path(first["frame"])
    frame_path = frame_path if frame_path.is_absolute() else REPO / frame_path
    stills = [Image.open(e["app"]).convert("RGB") for e in entries]
    W, H = stills[0].size
    his = Image.open(frame_path).convert("RGB").resize((W, H), Image.LANCZOS)
    out = Path(a.out or a.dirs[0])
    out.mkdir(parents=True, exist_ok=True)
    report = {"id": a.id, "frame": str(frame_path), "erodePx": a.erode, "tolerance": {"Y": a.y, "RB": a.rb},
              "variants": [str(Path(d).resolve()) for d in a.dirs], "regions": {}}
    overlay = np.asarray(his, dtype=np.float64).copy()
    failed_first = False
    for i, name in enumerate(regions):
        masks = []
        for e in entries:
            mp = e.get("regions", {}).get(name)
            if not mp:
                print(f"surface-pair: {e['app']}: no mask for region {name}", file=sys.stderr)
                return 2
            m = Image.open(mp).convert("L").resize((W, H), Image.NEAREST)
            if a.erode > 0:
                m = m.filter(ImageFilter.MinFilter(2 * (a.erode // 2) + 1))
            m = np.asarray(m) > 200
            # The named camera's exclusions: the people, and (unless the region keeps it) the turning sweep, grown by
            # the erosion so its edge is out too.
            # The blown-out pixels (a window, a lamp: any channel at 250+) carry no colour: out of every named region.
            if "people" in e:
                m = m & ~(np.asarray(his).max(axis=2) >= 250)
            for x0, y0, x1, y1 in e.get("people", []):
                m[int(y0 * H / 1080):int(y1 * H / 1080), int(x0 * W / 1920):int(x1 * W / 1920)] = False
            if e.get("turning") and (e.get("regionOpts", {}).get(name, {}).get("turning") != "keep"):
                t = Image.open(e["turning"]).convert("L").resize((W, H), Image.NEAREST)
                if a.erode > 0:
                    t = t.filter(ImageFilter.MaxFilter(2 * (a.erode // 2) + 1))
                m = m & ~(np.asarray(t) > 128)
            masks.append(m)
        for k, m in enumerate(masks[1:], 1):
            diff = float((m ^ masks[0]).mean())
            if diff > 0.002:
                print(f"surface-pair: region {name}: variant {k}'s mask differs from the first's on {diff * 100:.2f}% of "
                      f"the frame (another pose or model): not a pair", file=sys.stderr)
                return 2
        m = masks[0]
        px = int(m.sum())
        row = {"pixels": px, "share": round(px / (W * H), 4), **({"flatBearingDeg": first["regionOpts"][name]["flatBearingDeg"]} if "flatBearingDeg" in first.get("regionOpts", {}).get(name, {}) else {})}
        if px < 500:
            # An empty region fails (the review, 2 Dec): it measures nothing, and reporting "no target" let three cap
            # regions measure nothing from release 6 on without anyone noticing.
            row["note"] = "EMPTY: under 500 px after erosion, so it measures nothing here: FAIL"
            row["pass"] = False
            failed_first = True
            report["regions"][name] = row
            continue
        h = stats(his, m)
        row["his"] = h
        row["variants"] = []
        for k, img in enumerate(stills):
            s = stats(img, m)
            dy, drb = s["Y"] / h["Y"] - 1 if h["Y"] > 0 else float("inf"), s["RB"] - h["RB"]
            ok = abs(dy) <= a.y and abs(drb) <= a.rb
            s.update({"dY": round(dy, 3), "dRB": round(drb, 3), "pass": ok})
            row["variants"].append(s)
            if k == 0 and not ok:
                failed_first = True
        report["regions"][name] = row
        c = np.array(COLOURS[i % len(COLOURS)], dtype=np.float64)
        overlay[m] = overlay[m] * 0.45 + c * 0.55
    # The people boxes, outlined (what was taken out).
    for x0, y0, x1, y1 in first.get("people", []):
        X0, Y0, X1, Y1 = int(x0 * W / 1920), int(y0 * H / 1080), int(x1 * W / 1920), int(y1 * H / 1080)
        for y in range(Y0, Y1):
            for x in (X0, X1 - 1):
                if 0 <= x < W and 0 <= y < H: overlay[y, x] = (255, 255, 255)
        for x in range(X0, X1):
            for y in (Y0, Y1 - 1):
                if 0 <= x < W and 0 <= y < H: overlay[y, x] = (255, 255, 255)
    (out / f"{a.id}-pair.json").write_text(json.dumps(report, indent=1) + "\n")
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).resize((1280, 1280 * H // W)).save(out / f"{a.id}-masks-on-his-frame.jpg", quality=85)
    w = 640
    h_ = w * H // W
    sheet = Image.new("RGB", ((len(stills) + 1) * (w + 8) - 8, h_), (213, 94, 0))
    for k, im in enumerate([his] + stills):
        sheet.paste(im.resize((w, h_)), (k * (w + 8), 0))
    sheet.save(out / f"{a.id}-side-by-side.jpg", quality=85)
    lines = [f"# The masked pair: {a.id}", "", f"The frame: {frame_path}; masks shrunk by {a.erode} px; PASS = Y within "
             f"±{a.y * 100:.0f}% and R/B within ±{a.rb} of the footage's.", "",
             "| region | px | footage sRGB | footage Y | footage R/B | variant | sRGB | Y (vs footage) | R/B (vs footage) | |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in report["regions"].items():
        if "his" not in row:
            lines.append(f"| {name} | {row['pixels']} | – | – | – | – | – | – | – | {row.get('note', '')} |")
            continue
        h = row["his"]
        for k, s in enumerate(row["variants"]):
            lines.append(f"| {name if k == 0 else ''} | {row['pixels'] if k == 0 else ''} | {tuple(h['srgb']) if k == 0 else ''} | "
                         f"{h['Y'] if k == 0 else ''} | {h['RB'] if k == 0 else ''} | {k} | {tuple(s['srgb'])} | {s['Y']} ({s['dY'] * 100:+.0f}%) | "
                         f"{s['RB']} ({s['dRB']:+.2f}) | {'PASS' if s['pass'] else 'FAIL'} |")
    lines += ["", "Variants: " + "; ".join(f"{k} = {v}" for k, v in enumerate(report["variants"])), ""]
    (out / f"{a.id}-pair.md").write_text("\n".join(lines))
    print("\n".join(lines[6:-2]))
    print(f"masks on the frame: {out / (a.id + '-masks-on-his-frame.jpg')}")
    return 1 if failed_first else 0


if __name__ == "__main__":
    sys.exit(main())
