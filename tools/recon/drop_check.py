"""Stage deck down to the drive floor, checked without the join of the two walks, and drawn (true metres).

  local/venv/bin/python tools/recon/drop_check.py --out review/recon/drop      (queue it: --class cpu --mem-gb 6)

The stage walk (IMG_2052, frames 468-973) sees one patch of the drive floor between the spur wheel and the posts. Its
height there comes from that walk's own cameras and pictures alone: a level plane is swept between frame pairs and the
height where the pictures correlate best is kept. Nothing of the drive walk, the A-to-B transform or the dense clouds
enters the number (the clouds only appear in the picture). The deck height is the same walk's.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from fit import cams_world
from plyio import read_ply
from truemetres import K, OUT, ROOT

A_WS = ROOT / "local/recon/2052-door-drive/A/ws"
SPOT = ((-1.18, -0.92), (-0.08, 0.18))                  # true metres: x, y of the floor patch the stage walk sees
MODEL_DECK, MODEL_FLOOR = 7.10, 5.29
Z = np.arange(5.00, 5.4501, 0.004)
WIN = 25
SKY, ORANGE, GREEN, VERM, YELLOW = (233, 180, 86), (0, 159, 230), (115, 158, 0), (0, 94, 213), (66, 228, 240)


def homography(a, b, z):
    """Pixel of camera a -> pixel of camera b, for a point on the level plane at height z."""
    def g(c):
        fx, fy, cx, cy = c["K"]
        R, t = c["R"], -c["R"] @ c["C"]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]) @ np.stack([R[:, 0], R[:, 1], R[:, 2] * z + t], 1)
    return g(b) @ np.linalg.inv(g(a))


def project(c, X):
    Xc = (X - c["C"]) @ c["R"].T
    fx, fy, cx, cy = c["K"]
    return np.stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy], 1), Xc[:, 2]


def sweep_spot():
    cams = {int(c["name"][1:7]): c for c in cams_world(A_WS, OUT / "world-A.json")}
    gray = {}

    def img(f):
        if f not in gray:
            g = cv2.imread(str(A_WS / f"images/f{f:06d}.jpg"), 0).astype(np.float32)
            gray[f] = g - cv2.GaussianBlur(g, (0, 0), 12)           # shading out, seams and grain stay
        return gray[f]

    xs, ys = np.meshgrid(np.linspace(*SPOT[0], 6), np.linspace(*SPOT[1], 6))
    grid = np.stack([xs.ravel(), ys.ravel(), np.full(36, 5.20)], 1)
    # line of sight: a frame counts a patch point only if the stage walk's OWN cloud has nothing on the way to it
    d = read_ply(OUT / "points.ply")
    cloud = np.stack([d["x"], d["y"], d["z"]], 1)[d["piece"] == 0].astype(np.float32)
    seen = {}
    for f, c in cams.items():
        uv, depth = project(c, grid)
        ok = (depth > 0.5) & (uv[:, 0] > 30) & (uv[:, 0] < 1888) & (uv[:, 1] > 30) & (uv[:, 1] < 1048)
        if ok.sum() < 18:
            continue
        cuv, cz = project(c, cloud)
        front = (cz > 0.3) & (cz < depth[ok].min() - 0.25) & (cuv[:, 0] > 0) & (cuv[:, 0] < 1919) & (cuv[:, 1] > 0) & (cuv[:, 1] < 1079)
        cover = np.zeros((1079, 1919), np.uint16)
        np.add.at(cover, (cuv[front, 1].astype(int), cuv[front, 0].astype(int)), 1)
        cover = cv2.boxFilter(cover.astype(np.float32), -1, (21, 21), normalize=False)
        ok &= cover[np.clip(uv[:, 1], 0, 1078).astype(int), np.clip(uv[:, 0], 0, 1918).astype(int)] < 4
        if ok.sum() >= 12:
            seen[f] = uv[ok]
    print("frames with a clear view of the patch:", sorted(seen))
    rows = []
    for a, uv in seen.items():
        for b in seen:
            base = float(np.linalg.norm(cams[a]["C"] - cams[b]["C"]))
            if a >= b or base < 0.8:
                continue
            ia, ib = img(a), img(b)
            H = [homography(cams[a], cams[b], z) for z in Z]
            curves = []
            for (u, v) in uv:
                wa = cv2.getRectSubPix(ia, (WIN, WIN), (float(u), float(v)))
                wa = wa - wa.mean()
                if wa.std() < 3.5:
                    continue
                gx, gy = np.meshgrid(np.arange(WIN) - WIN // 2 + u, np.arange(WIN) - WIN // 2 + v)
                px = np.stack([gx.ravel(), gy.ravel(), np.ones(WIN * WIN)], 1)
                prof = np.empty(len(Z))
                for n, h in enumerate(H):
                    q = px @ h.T
                    wb = cv2.remap(ib, (q[:, 0] / q[:, 2]).reshape(WIN, WIN).astype(np.float32),
                                   (q[:, 1] / q[:, 2]).reshape(WIN, WIN).astype(np.float32), cv2.INTER_LINEAR)
                    wb = wb - wb.mean()
                    prof[n] = float((wa * wb).sum() / np.sqrt(max((wa * wa).sum() * (wb * wb).sum(), 1e-6)))
                k = int(prof.argmax())
                if prof[k] > 0.8 and 2 < k < len(Z) - 3 and prof[k] - prof[np.abs(Z - Z[k]) > 0.07].max() > 0.08:
                    curves.append(prof)
            if len(curves) >= 6:
                prof = np.median(curves, 0)
                k = int(prof.argmax())
                l, c_, r = prof[k - 1], prof[k], prof[k + 1]
                z = Z[k] + 0.5 * (l - r) / (l - 2 * c_ + r) * (Z[1] - Z[0])
                rows.append(dict(frames=[a, b], baseline_m=round(base, 2), windows=len(curves), z=float(z), ncc=float(prof[k])))
    return rows, cams


def section(out, rows, z_spot):
    d = read_ply(OUT / "points.ply")
    X = np.stack([d["x"], d["y"], d["z"]], 1)
    level = np.abs(d["nz"]) > 0.95
    slab = np.abs(X[:, 1]) < 1.6
    deck = slab & level & (d["piece"] == 0) & (X[:, 0] < -4.2) & (np.abs(X[:, 2] - 7.10) < 0.12)
    floor = slab & level & (d["piece"] == 1) & (X[:, 0] > -1.6) & (X[:, 0] < 1.4) & (np.abs(X[:, 2] - 5.22) < 0.12)
    z_floor = float(np.median(X[floor, 2]))
    z_deck = float(np.median(X[deck, 2]))
    W, H, x0, x1, z0, z1 = 1920, 780, -5.9, 1.7, 4.95, 7.35
    img = np.full((H, W, 3), 24, np.uint8)

    def px(x, z):
        return int(90 + (x - x0) / (x1 - x0) * (W - 120)), int(H - 60 - (z - z0) / (z1 - z0) * (H - 110))

    def text(s, at, colour=(225, 225, 225), scale=0.6, thick=1):
        cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)

    for z in np.arange(5.0, 7.31, 0.2):
        cv2.line(img, px(x0, z), px(x1, z), (52, 52, 52), 1)
        text(f"{z:.1f}", (36, px(x0, z)[1] + 5), (170, 170, 170), 0.5)
    for x in range(-5, 2):
        text(f"{x}", (px(x, z0)[0] - 8, H - 32), (170, 170, 170), 0.5)
    text("x, metres east of the mill axis (true metres; section 3.2 m wide about the axis line)", (90, H - 10), (190, 190, 190), 0.5)
    rng = np.random.default_rng(1)
    for sel, colour in ((deck, SKY), (floor, ORANGE)):
        idx = np.where(sel)[0]
        for i in rng.choice(idx, min(4000, len(idx)), replace=False):
            cv2.circle(img, px(X[i, 0], X[i, 2]), 1, colour, -1)
    for z, label in ((MODEL_DECK, f"model deck {MODEL_DECK:.2f}"), (MODEL_FLOOR, f"model floor-1 {MODEL_FLOOR:.2f} (drop 1.81)")):
        for xa in np.arange(x0, x1, 0.16):
            cv2.line(img, px(xa, z), px(min(xa + 0.08, x1), z), VERM, 2, cv2.LINE_AA)
        text(label, (px(-3.9, z)[0], px(0, z)[1] - 10), VERM)
    cv2.line(img, px(SPOT[0][0], z_spot), px(SPOT[0][1], z_spot), GREEN, 5, cv2.LINE_AA)
    text(f"stage walk alone: floor {z_spot:.3f}  ->  drop {z_deck - z_spot:.3f}", (px(-3.9, 5.12)[0], px(0, 5.12)[1]), GREEN, 0.65, 2)
    text(f"drive floor, drive walk joined (v4 x {K}): {z_floor:.3f}  ->  drop {z_deck - z_floor:.3f}", (px(-3.9, 5.04)[0], px(0, 5.04)[1]), ORANGE, 0.65, 2)
    text(f"stage deck, stage walk: {z_deck:.3f}", (px(-5.8, 7.28)[0], px(0, 7.28)[1]), SKY, 0.65, 2)
    xm = -2.4
    for a, b, colour, label in ((z_deck, z_floor, ORANGE, f"{z_deck - z_floor:.2f} m"),):
        cv2.arrowedLine(img, px(xm, a), px(xm, b), colour, 2, cv2.LINE_AA, tipLength=0.02)
        cv2.arrowedLine(img, px(xm, b), px(xm, a), colour, 2, cv2.LINE_AA, tipLength=0.02)
        text(label, (px(xm, (a + b) / 2)[0] + 12, px(xm, (a + b) / 2)[1]), colour, 1.0, 2)
    return img, z_deck, z_floor


def thumbs(cams, rows):
    """Where the three surfaces are in the frames."""
    d = read_ply(OUT / "points.ply")
    X = np.stack([d["x"], d["y"], d["z"]], 1)
    level = np.abs(d["nz"]) > 0.95
    sets = [("deck patch (stage walk)", A_WS, OUT / "world-A.json",
             X[level & (d["piece"] == 0) & (np.hypot(X[:, 0] + 4.88, X[:, 1]) < 0.6) & (np.abs(X[:, 2] - 7.1) < 0.05)], SKY, None),
            ("drive floor (drive walk)", ROOT / "local/recon/2052-door-drive/B/ws", OUT / "world-B.json",
             X[level & (d["piece"] == 1) & (np.hypot(X[:, 0], X[:, 1]) < 2.0) & (np.abs(X[:, 2] - 5.222) < 0.03)], ORANGE, None),
            ("floor patch the stage walk sees", A_WS, OUT / "world-A.json",
             np.array([[x, y, 5.20] for x in np.linspace(*SPOT[0], 12) for y in np.linspace(*SPOT[1], 12)]), GREEN,
             Counter(f for r in rows for f in r["frames"]).most_common(1)[0][0] if rows else None)]
    tiles = []
    for label, ws, world, P, colour, frame in sets:
        P = P[:: max(1, len(P) // 1500)]
        cs = cams_world(ws, world)
        if frame is None:
            def score(c):
                uv, depth = project(c, P)
                return int(((depth > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < 1919) & (uv[:, 1] > 0) & (uv[:, 1] < 1079)).sum()) * max(0.1, -c["R"][2][2])
            c = max(cs, key=score)
        else:
            c = next(c for c in cs if int(c["name"][1:7]) == frame)
        im = cv2.imread(str(Path(ws) / "images" / c["name"]))
        uv, depth = project(c, P)
        for (u, v), z in zip(uv, depth):
            if z > 0.5 and 0 <= u < im.shape[1] and 0 <= v < im.shape[0]:
                cv2.circle(im, (int(u), int(v)), 3, colour, -1)
        t = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(t, f"{label}: f{int(c['name'][1:7])}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA)
        tiles.append(t)
    return np.concatenate(tiles, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, cams = sweep_spot()
    z = np.array([r["z"] for r in rows])
    z_spot = float(np.median(z))
    rows.sort(key=lambda r: -r["ncc"])
    img, z_deck, z_floor = section(a.out, rows, z_spot)
    sheet = np.concatenate([img, thumbs(cams, rows)], 0)
    cv2.imwrite(str(a.out / "floor1-true.png"), sheet)
    result = dict(metres=f"true (v4 x {K})", deck_z=z_deck, drive_floor_z=z_floor, drop_joined=z_deck - z_floor,
                  stage_walk_alone=dict(floor_z=z_spot, drop=z_deck - z_spot, pairs=len(rows),
                                        pair_z_p10_p90=[float(np.percentile(z, 10)), float(np.percentile(z, 90))]),
                  model=dict(deck=MODEL_DECK, floor_1=MODEL_FLOOR), pairs=rows)
    (a.out / "floor1-true.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=1))


if __name__ == "__main__":
    main()
