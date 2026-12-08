"""Where is one of our objects in the frames? Moves it rigidly (dx, dy in plan, yaw about its own vertical centre line, optional
dz) and scores its silhouette outline, drawn from the solved cameras, against the frames' edges (chamfer: mean distance, truncated
at 25 px at 960 px wide, from our outline pixels to the nearest Canny edge, averaged over the frames). Coarse grid, then fine.
The shape stays ours, so the fit is of placement only; a margin (best score among poses >= 15 cm or 8 deg away, minus the best)
says how well the frames pin it. Writes <out>.json and <out>.jpg (the frame | ours as is in cyan, fitted in magenta).
usage: pose_fit.py <model.npz> <object> <frames a,b,c> <out-stem> [--range 0.40] [--yaw 10] [--dz] [--roi x0,y0,x1,y1 (4K px, per all)]"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("obj"); ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--range", type=float, default=0.40); ap.add_argument("--yaw", type=float, default=10.0)
ap.add_argument("--dz", action="store_true"); ap.add_argument("--w", type=int, default=960)
a = ap.parse_args()
M = np.load(a.model)
T0 = M[a.obj].reshape(-1, 3).astype(float)
lo, hi = T0.min(0), T0.max(0)
PIV = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
rows = C.load()
s = a.w / 3840.0; W, H = a.w, int(round(2160 * s))
FR = []
for f in [int(v) for v in a.frames.split(",")]:
    cam = C.Cam(rows[f]); K = cam.K.copy(); K[:2] *= s
    img = cv2.resize(cv2.imread(str(C.FR / f"f{f:06d}.jpg")), (W, H), interpolation=cv2.INTER_AREA)
    ed = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0), 40, 110)
    FR.append(dict(f=f, cam=cam, K=K, img=img, dt=cv2.distanceTransform(255 - ed, cv2.DIST_L2, 3)))


def place(dx, dy, dz, yaw):
    th = np.radians(yaw); R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    return (T0 - PIV) @ R.T + PIV + [dx, dy, dz]


def outline(P, fr):
    cam, K = fr["cam"], fr["K"]
    Pc = (P @ cam.R.T + cam.t).reshape(-1, 3, 3)
    Pc = Pc[(Pc[:, :, 2] > 0.05).all(1)]
    if not len(Pc):
        return None
    uv = Pc[:, :, :2] / Pc[:, :, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    uv = uv[np.abs(uv).max((1, 2)) < 2e4]
    m = np.zeros((H, W), np.uint8)
    for t in np.round(uv * 4).astype(np.int32):
        cv2.fillConvexPoly(m, t, 255, shift=2)
    bd = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    bd[:2] = bd[-2:] = False; bd[:, :2] = bd[:, -2:] = False
    return bd


def score(p):
    P = place(*p); v = []
    for fr in FR:
        bd = outline(P, fr)
        if bd is None or bd.sum() < 100:
            v.append(25.0); continue
        v.append(float(np.mean(np.minimum(fr["dt"][bd], 25))))
    return float(np.mean(v)), v


def grid(c, r, st, yr, ys, zr, zs):
    out = []
    for dx in np.arange(c[0] - r, c[0] + r + 1e-9, st):
        for dy in np.arange(c[1] - r, c[1] + r + 1e-9, st):
            for dz in (np.arange(c[2] - zr, c[2] + zr + 1e-9, zs) if a.dz else [0.0]):
                for yw in np.arange(c[3] - yr, c[3] + yr + 1e-9, ys):
                    out.append((round(dx, 3), round(dy, 3), round(dz, 3), round(yw, 2)))
    return out


res = {}
for p in grid((0, 0, 0, 0), a.range, 0.05, a.yaw, max(a.yaw / 2, 1), 0.10, 0.05):
    res[p] = score(p)[0]
b = min(res, key=res.get)
for p in grid(b, 0.06, 0.02, 4, 1, 0.04, 0.02):
    if p not in res:
        res[p] = score(p)[0]
b = min(res, key=res.get)
far = [v for p, v in res.items() if np.hypot(p[0] - b[0], p[1] - b[1]) >= 0.15 or abs(p[3] - b[3]) >= 8]
s0, v0 = score((0, 0, 0, 0)); sb, vb = score(b)
out = dict(object=a.obj, frames=[fr["f"] for fr in FR], pivot=PIV.round(3).tolist(),
           best=dict(dx_cm=round(b[0] * 100, 1), dy_cm=round(b[1] * 100, 1), dz_cm=round(b[2] * 100, 1), yaw_deg=b[3]),
           chamfer_as_is_px=round(s0, 2), chamfer_best_px=round(sb, 2), margin_px=round(min(far) - sb, 2) if far else None,
           per_frame_as_is=[round(x, 2) for x in v0], per_frame_best=[round(x, 2) for x in vb], poses=len(res))
json.dump(out, open(a.out + ".json", "w"), indent=1)
print(json.dumps(out))
tiles = []
for fr in FR:
    t = fr["img"].copy()
    b0 = outline(place(0, 0, 0, 0), fr); b1 = outline(place(*b), fr)
    if b0 is not None:
        t[b0] = (255, 255, 0)
    if b1 is not None:
        t[b1] = (255, 0, 255)
    cv2.putText(t, f"the f{fr['f']}: ours cyan, fitted magenta", (8, 24), 0, 0.7, (0, 255, 255), 2)
    tiles.append(np.hstack([fr["img"], t]))
cv2.imwrite(a.out + ".jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])
