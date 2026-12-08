"""Two world clouds in one section image (A Okabe-Ito blue, B vermillion, both where they coincide = black), to judge a
registration by eye before and after.

  local/venv/bin/python tools/recon/overlay.py <a.ply> <b.ply> --out <png> --view top|north|east --box u0,u1,v0,v1 --slab w0,w1
      [--b-transform <register.json> --b-world <B world.json> --a-world <A world.json>] [--px 0.01]
--slab limits the third axis (depth) so a section, not a projection, is drawn.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plyio import read_ply


def pts(path, conf=0.3):
    d = read_ply(path)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    return P[d["confidence"] >= conf] if "confidence" in d else P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="north", choices=["top", "north", "east"])
    ap.add_argument("--box", required=True); ap.add_argument("--slab", required=True)
    ap.add_argument("--b-transform"); ap.add_argument("--b-world"); ap.add_argument("--a-world")
    ap.add_argument("--px", type=float, default=0.01)
    a = ap.parse_args()
    A, B = pts(a.a), pts(a.b)
    if a.b_transform:
        # B world (its own fit) -> B sfm -> A sfm (registration) -> A world
        wb, wa, T = (json.loads(Path(p).read_text()) for p in (a.b_world, a.a_world, a.b_transform))
        sb, Rb, tb = wb["scale"], np.array(wb["R"]), np.array(wb["t"])
        sa, Ra, ta = wa["scale"], np.array(wa["R"]), np.array(wa["t"])
        s, R, t = T["scale"], np.array(T["R"]), np.array(T["t"])
        Bs = (Rb.T @ (B - tb).T).T / sb
        Bs = (s * (R @ Bs.T)).T + t
        B = (sa * (Ra @ Bs.T)).T + ta
    ax = {"top": (0, 1, 2), "north": (0, 2, 1), "east": (1, 2, 0)}[a.view]
    u0, u1, v0, v1 = (float(x) for x in a.box.split(",")); w0, w1 = (float(x) for x in a.slab.split(","))
    W, H = int((u1 - u0) / a.px) + 1, int((v1 - v0) / a.px) + 1
    img = np.full((H, W, 3), 255, np.uint8)
    hit = np.zeros((H, W, 2), bool)
    for k, P in enumerate((A, B)):
        m = (P[:, ax[2]] >= w0) & (P[:, ax[2]] <= w1)
        u = ((P[m, ax[0]] - u0) / a.px).astype(int); v = (H - 1 - (P[m, ax[1]] - v0) / a.px).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hit[v[ok], u[ok], k] = True
    img[hit[..., 0]] = (0, 114, 178); img[hit[..., 1]] = (213, 94, 0); img[hit[..., 0] & hit[..., 1]] = (0, 0, 0)
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    for zz in np.arange(np.ceil(v0 * 2) / 2, v1, 0.5) if a.view != "top" else []:
        y = H - 1 - (zz - v0) / a.px; dr.line([(0, y), (6, y)], fill=(0, 0, 0)); dr.text((8, y - 6), f"{zz:.1f}", fill=(0, 0, 0))
    dr.text((8, 4), f"{a.view} section {a.slab}; A blue, B orange, both black; {a.px*100:g} cm/px"
                    + (" (B registered)" if a.b_transform else " (world fits)"), fill=(0, 0, 0))
    im.save(a.out); print(a.out, im.size)


if __name__ == "__main__":
    main()
