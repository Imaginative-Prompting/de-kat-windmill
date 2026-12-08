"""Top-down and side views of an annotated world cloud, coloured by height (Okabe-Ito-safe sequential: cividis-like ramp),
with the model's triangles of chosen groups outlined and camera centres marked.

  local/venv/bin/python tools/recon/plan.py <points.ply> --out <png> [--z a,b] [--box x0,x1,y0,y1] [--px 0.01]
      [--glb <glb> --parts part:a,obj:b] [--cams <world cameras.json> --frames a-b]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plyio import read_ply

RAMP = np.array([[0, 32, 76], [64, 77, 108], [124, 123, 120], [188, 175, 111], [253, 231, 55]], float)  # cividis stops


def ramp(t):
    t = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2); f = (t - i)[:, None]
    return (RAMP[i] * (1 - f) + RAMP[i + 1] * f).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("--out", required=True)
    ap.add_argument("--z", default=None); ap.add_argument("--box"); ap.add_argument("--px", type=float, default=0.01)
    ap.add_argument("--glb"); ap.add_argument("--parts", default="")
    ap.add_argument("--cams"); ap.add_argument("--frames")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--view", choices=["top", "east", "north"], default="top")
    a = ap.parse_args()
    d = read_ply(a.ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    if "confidence" in d:
        P = P[d["confidence"] >= a.min_conf]
    if a.z:
        z0, z1 = (float(x) for x in a.z.split(",")); P = P[(P[:, 2] >= z0) & (P[:, 2] <= z1)]
    else:
        z0, z1 = np.percentile(P[:, 2], [1, 99])
    ax = {"top": (0, 1, 2), "east": (1, 2, 0), "north": (0, 2, 1)}[a.view]
    if a.box:
        b = [float(x) for x in a.box.split(",")]
    else:
        lo, hi = np.percentile(P[:, ax[0]], [0.5, 99.5]), np.percentile(P[:, ax[1]], [0.5, 99.5])
        b = [lo[0], hi[1] if False else lo[1], hi[0], hi[1]]
        b = [np.percentile(P[:, ax[0]], 0.5), np.percentile(P[:, ax[0]], 99.5),
             np.percentile(P[:, ax[1]], 0.5), np.percentile(P[:, ax[1]], 99.5)]
    W = int((b[1] - b[0]) / a.px) + 1; H = int((b[3] - b[2]) / a.px) + 1
    u = ((P[:, ax[0]] - b[0]) / a.px).astype(int); v = (H - 1 - (P[:, ax[1]] - b[2]) / a.px).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth_key = P[:, ax[2]] if a.view == "top" else -P[:, ax[2]]
    order = np.argsort(depth_key[ok])  # draw low first, high (nearest the viewer) last
    img = np.full((H, W, 3), 255, np.uint8)
    col = ramp((P[ok][:, 2] - z0) / max(z1 - z0, 1e-6))
    img[v[ok][order], u[ok][order]] = col[order]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    if a.glb and a.parts:
        import glb as glbio
        T = glbio.load(a.glb)
        for name in a.parts.split(","):
            for tri in T.get(name, []):
                pts = [((p[ax[0]] - b[0]) / a.px, H - 1 - (p[ax[1]] - b[2]) / a.px) for p in tri]
                dr.polygon(pts, outline=(213, 94, 0))  # Okabe-Ito vermillion
    if a.cams:
        man = json.loads(Path(a.cams).read_text())["frames"]
        f0, f1 = (int(x) for x in a.frames.split("-")) if a.frames else (0, 10 ** 9)
        for r in man:
            if r.get("pos") and f0 <= r["frame"] <= f1:
                p = r["pos"]; x = (p[ax[0]] - b[0]) / a.px; y = H - 1 - (p[ax[1]] - b[2]) / a.px
                dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 114, 178))  # Okabe-Ito blue
    dr.text((8, 8), f"{Path(a.ply).name} {a.view}  z {z0:.2f}..{z1:.2f} m (dark..yellow)  {a.px*100:.0f} cm/px  "
                    f"box {[round(x, 2) for x in b]}", fill=(0, 0, 0))
    im.save(a.out)
    print(a.out, im.size)


if __name__ == "__main__":
    main()
