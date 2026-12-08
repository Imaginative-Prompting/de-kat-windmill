"""Coloured error maps of a model against the footage (the review's 3b check 2): where is ours wrong, and what is missing.

  local/venv/bin/python tools/recon/error_map.py --points <splat-points.ply | points.ply> --glb <model.glb>
      --workspace <ws> --world <world.json> [...] --box xmin,xmax,ymin,ymax,zmin,zmax --out <dir> [--source "splat"]

Writes <out>/map-ours.png (our surfaces, coloured by their signed distance to the real surface, judged only where the
cameras could see them: fit.py's rules) and <out>/map-real.png (the surfaces, coloured by the distance to anything of ours:
what is missing), each as a plan (looking down, floor-1 and what stands on it) and the eight walls unrolled as seen from
the axis, 1 cm a pixel, plus map.json with the share of each band. Colours are Okabe-Ito.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import glb as glbio
from fit import FRONT, MARGIN, OWN_SLACK, Surface, cams_world, depth_map, near_box, position_normals, project, visibility
from plyio import read_ply

PX = 100                                    # pixels a metre
PLAN_Z = (5.0, 7.6)                          # floor-1 and what stands on it (the ceiling would hide everything)
FLATS = (20.4, 65.4, 110.4, 155.4, 200.4, 245.4, 290.4, 335.4)
NAMES = ("NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW", "NNW")
GREY, SKY, BLUE, YELLOW, VERM, PURPLE, UNSEEN = ((190, 190, 190), (233, 180, 86), (178, 114, 0), (66, 228, 240),
                                                (0, 94, 213), (167, 121, 204), (60, 60, 60))       # BGR
OURS_BANDS = [("within 3 cm", GREY), ("ours stands out 3-10 cm", SKY), ("ours stands out over 10 cm", BLUE),
              ("ours sunk 3-10 cm", YELLOW), ("ours sunk over 10 cm", VERM), ("nothing there (seen through)", PURPLE),
              ("not judged", UNSEEN)]
REAL_BANDS = [("ours within 3 cm", GREY), ("ours 3-10 cm away", YELLOW), ("nothing of ours within 10 cm", VERM)]


def paint(points, colours, order, ax, ay, w, h):
    """Splat points into a canvas at (ax, ay) pixel coordinates, later in `order` on top; 3 x 3 px each (samples are
    2 cm apart and a pixel is 1 cm)."""
    img = np.zeros((h, w, 3), np.uint8)
    x, y = ax[order].astype(int), ay[order].astype(int)
    c = colours[order]
    n = len(x)
    X = np.concatenate([x + dx for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    Y = np.concatenate([y + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    rank = np.tile(np.arange(n), 9)                         # the later point wins a pixel
    ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    pix, rank = (Y[ok] * w + X[ok]), rank[ok]
    last = np.full(w * h, -1)
    np.maximum.at(last, pix, rank)
    img.reshape(-1, 3)[last >= 0] = c[last[last >= 0]]
    return img


def views(P, colours, box, top=None):
    """The plan and the eight unrolled walls of coloured points; points marked `top` are drawn over the others."""
    top = np.zeros(len(P), bool) if top is None else top
    (x0, x1), (y0, y1) = box[0], box[1]
    w, h = int((x1 - x0) * PX), int((y1 - y0) * PX)
    m = (P[:, 2] >= PLAN_Z[0]) & (P[:, 2] <= PLAN_Z[1])
    Q, C = P[m], colours[m]
    plan = paint(Q, C, np.lexsort((Q[:, 2], top[m])), (Q[:, 0] - x0) * PX, (y1 - Q[:, 1]) * PX, w, h)
    cv2.drawMarker(plan, (int(-x0 * PX), int(y1 * PX)), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
    cv2.putText(plan, "plan, north up (z 5.0-7.6); + = the mill's axis", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    panels = []
    half, zlo, zhi = 1.75, box[2, 0], 8.6
    for az, name in zip(FLATS, NAMES):
        a = np.radians(az)
        n = np.array([np.sin(a), np.cos(a)])
        t = np.array([n[1], -n[0]])                      # to the right when looking out along n
        r, s = P[:, :2] @ n, P[:, :2] @ t
        m = (np.abs(s) < half) & (r > 2.6) & (r < 4.7) & (P[:, 2] >= zlo) & (P[:, 2] < zhi)
        Q, C = P[m], colours[m]
        pw, ph = int(2 * half * PX), int((zhi - zlo) * PX)
        img = paint(Q, C, np.lexsort((-r[m], top[m])), (s[m] + half) * PX, (zhi - Q[:, 2]) * PX, pw, ph)
        cv2.putText(img, f"{name} wall, from the axis", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (pw - 1, ph - 1), (90, 90, 90), 1)
        panels.append(img)
    walls = np.concatenate([np.concatenate(panels[i:i + 4], 1) for i in (0, 4)], 0)
    H = max(plan.shape[0], walls.shape[0])
    pad = lambda im: np.concatenate([im, np.zeros((H - im.shape[0], im.shape[1], 3), np.uint8)], 0)
    return np.concatenate([pad(plan), np.zeros((H, 12, 3), np.uint8), pad(walls)], 1)


def seen_in_ours(cams, S, NS, model):
    """Samples of ours that at least one camera would see: facing it and not behind our own nearer surface."""
    vis = np.zeros(len(S), bool)
    for c in cams:
        u, v, z, ok, _, _ = project(c, S)
        view = c["C"] - S
        ok &= np.einsum("ij,ij->i", view, NS) > FRONT * np.linalg.norm(view, axis=1)
        i = np.flatnonzero(ok & ~vis)
        if len(i):
            vis[i[z[i] <= depth_map(c, model)[v[i], u[i]] + OWN_SLACK]] = True
    return vis


def legend(img, bands, shares, title):
    bar = np.zeros((70, img.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    x = 10
    for (label, colour), share in zip(bands, shares):
        cv2.rectangle(bar, (x, 42), (x + 22, 60), colour, -1)
        text = f"{label} {share:.0%}" if share is not None else label
        cv2.putText(bar, text, (x + 28, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        x += 48 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    return np.concatenate([bar, img], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("points", "glb", "box", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workspace", action="append", required=True)
    ap.add_argument("--world", action="append", required=True)
    ap.add_argument("--source", default="splat")
    ap.add_argument("--min-conf", type=float, default=0.3)
    a = ap.parse_args()
    box = np.array([float(x) for x in a.box.split(",")]).reshape(3, 2)
    inb = lambda X, pad=0.0: np.all((X >= box[:, 0] - pad) & (X <= box[:, 1] + pad), axis=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    conf = d["confidence"] if "confidence" in d else np.ones(len(P))
    piece = d["piece"] if "piece" in d else np.zeros(len(P), "u1")
    wide = (conf >= a.min_conf) & inb(P, MARGIN)
    good = (conf >= a.min_conf) & inb(P, 0.3)
    PG, which = P[good], piece[good]
    NG = np.zeros_like(PG)
    for k in np.unique(which):
        NG[which == k] = position_normals(PG[which == k])
    surf = Surface(PG, NG)
    cams = [dict(c, walk=k) for k, (ws, w) in enumerate(zip(a.workspace, a.world)) for c in cams_world(ws, w)]

    tris = glbio.load(a.glb)
    samples, normals, around = [], [], []
    for name, T in sorted(tris.items()):
        near = near_box(T, box[:, 0] - MARGIN, box[:, 1] + MARGIN)
        if not len(near):
            continue
        S, NS, _ = glbio.sample(near, 0.02)
        around.append(S[inb(S, MARGIN)].astype(np.float32))
        m = inb(S)
        samples.append(S[m])
        normals.append(NS[m])
    model = np.concatenate(around)
    S, NS = np.concatenate(samples), np.concatenate(normals)
    by_walk, through, _ = visibility(cams, S, NS, P[wide], model, 0.15, np.zeros(len(S), np.int64), 1)
    sup = by_walk.any(0)
    empty = ~sup & (through >= 3)
    j, sd = surf.match(S[sup], NS[sup])
    band = np.full(len(S), 6)                               # not judged
    band[empty] = 5
    s = np.full(len(S), np.nan)
    s[np.flatnonzero(sup)[j >= 0]] = sd[j >= 0]
    got = np.isfinite(s)
    band[got] = np.select([np.abs(s[got]) <= 0.03, (s[got] > 0.03) & (s[got] <= 0.10), s[got] > 0.10,
                           (s[got] < -0.03) & (s[got] >= -0.10)], [0, 1, 2, 3], default=4)
    judged = band != 6
    shares = [float(np.mean(band[judged] == k)) for k in range(6)] + [None]
    colours = np.array([c for _, c in OURS_BANDS], np.uint8)[band]
    img = views(S, colours, box, top=judged)
    cv2.imwrite(str(out / "map-ours.png"), legend(img, OURS_BANDS, shares, f"OUR model against the footage ({a.source} surfaces); shares of the judged surface"))

    # what is real and not in ours: confident points, 1 cm thinned, by distance to the surfaces of ours that the cameras
    # would see (a face buried behind another one is not in the footage)
    shown = S[seen_in_ours(cams, S, NS, model)].astype(np.float32)
    R = P[(conf >= 0.5) & inb(P)]
    _, first = np.unique(np.floor(R / 0.01).astype(np.int64), axis=0, return_index=True)
    R = R[first]
    dist, _ = cKDTree(shown).query(R, distance_upper_bound=0.10, workers=1)
    rband = np.where(dist <= 0.03, 0, np.where(np.isfinite(dist), 1, 2))
    rshares = [float(np.mean(rband == k)) for k in range(3)]
    rcol = np.array([c for _, c in REAL_BANDS], np.uint8)[rband]
    img = views(R, rcol, box)
    cv2.imwrite(str(out / "map-real.png"), legend(img, REAL_BANDS, rshares, f"FOOTAGE surfaces ({a.source}): is anything of ours there?"))
    res = dict(points=a.points, glb=a.glb, box=box.tolist(), samples=int(len(S)), judged_share=float(judged.mean()),
               ours={label: share for (label, _), share in zip(OURS_BANDS, shares) if share is not None},
               ours_median_abs_cm=float(100 * np.median(np.abs(s[got]))), ours_p90_abs_cm=float(100 * np.percentile(np.abs(s[got]), 90)),
               real={label: share for (label, _), share in zip(REAL_BANDS, rshares)})
    (out / "map.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
