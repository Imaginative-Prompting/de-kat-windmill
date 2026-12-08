"""Fit an upright oriented box (centre x y z, yaw, length, width, height) to an object's SILHOUETTE in the frames: a colour mask
of the object (HSV rules given on the command line), its connected component(s) under the box's projection, and the box's projected
hull; the fit minimises the mean (1 - IoU) over the frames, from a start box (e.g. a PCA of the dense points), Nelder-Mead.
Held-out frames (--hold) are scored but not fitted: the guard. Writes <out>.json (fit, per-frame IoU, dense-point distances) and
<out>.jpg (the crop | mask in grey with the start box in cyan and the fitted box in magenta, per frame).
usage: box_fit.py <out> --start cx,cy,cz,yaw,L,W,H --frames f1,f2,... [--hold f,..] --mask "hsv rule; rule" [--dense pkl]
  a rule is h0-h1,s0-s1,v0-v1 (OpenCV HSV, h 0-180); a pixel is the object if any rule holds. yaw: degrees, length axis az
  (clockwise from north)."""
import argparse
import json
import pickle
from pathlib import Path
import cv2
import numpy as np
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--start", required=True); ap.add_argument("--frames", required=True)
ap.add_argument("--hold", default=""); ap.add_argument("--mask", required=True); ap.add_argument("--dense", default="")
ap.add_argument("--shape", default="box", choices=("box", "cyl"), help="cyl: an upright cylinder, diameter L (W follows L)")
ap.add_argument("--w", type=int, default=960); ap.add_argument("--pad", type=float, default=0.6, help="crop margin, x box size")
a = ap.parse_args()
S = a.w / 3840.0
rows = C.load()
rules = [[tuple(int(v) for v in part.split("-")) for part in r.strip().split(",")] for r in a.mask.split(";")]


def corners(p):
    cx, cy, cz, yaw, L, W, H = p
    if a.shape == "cyl":
        ang = np.radians(np.arange(0, 360, 15))
        ring = np.c_[np.cos(ang), np.sin(ang), np.zeros_like(ang)] * L / 2
        return np.vstack([np.array([cx, cy, cz + sh * H]) + ring for sh in (-0.5, 0.5)])
    t = np.radians(yaw); u = np.array([np.sin(t), np.cos(t), 0.0]); v = np.array([np.cos(t), -np.sin(t), 0.0])
    out = []
    for sl in (-0.5, 0.5):
        for sw in (-0.5, 0.5):
            for sh in (-0.5, 0.5):
                out.append(np.array([cx, cy, cz]) + sl * L * u + sw * W * v + np.array([0, 0, sh * H]))
    return np.array(out)


def hull_mask(cam, p, shape, K):
    uv, d = cam_proj(cam, corners(p), K)
    m = np.zeros(shape, np.uint8)
    if (d < 0.05).any():
        return m, False
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m, True


def cam_proj(cam, X, K):
    uv, _ = cv2.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(cam.R)[0], cam.t, K, cam.dist)
    return uv.reshape(-1, 2), (X @ cam.R.T + cam.t)[:, 2]


def obj_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = np.zeros(img.shape[:2], np.uint8)
    for (h0, h1), (s0, s1), (v0, v1) in rules:
        m |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1)) // 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m


start = np.array([float(v) for v in a.start.split(",")])
fr_fit = [int(v) for v in a.frames.split(",")]; fr_hold = [int(v) for v in a.hold.split(",") if v]
data = {}
for f in fr_fit + fr_hold:
    ip = C.FR / f"f{f:06d}.jpg"
    if f not in rows or not ip.exists():
        print("skip", f); continue
    cam = C.Cam(rows[f]); K = cam.K.copy(); K[:2] *= S
    W_, H_ = a.w, int(round(2160 * S))
    img = cv2.resize(cv2.imread(str(ip)), (W_, H_), interpolation=cv2.INTER_AREA)
    om = obj_mask(img)
    # keep the components that touch the start box's (dilated) projection
    sm, ok = hull_mask(cam, start * np.r_[1, 1, 1, 1, 1 + a.pad, 1 + a.pad, 1 + a.pad], om.shape, K)
    n, lab = cv2.connectedComponents(om)
    keep = np.zeros_like(om)
    for i in range(1, n):
        c = lab == i
        if (c & (sm > 0)).sum() > 0.5 * c.sum():
            keep[c] = 1
    data[f] = dict(cam=cam, K=K, img=img, mask=keep, roi=cv2.dilate(sm, np.ones((41, 41), np.uint8)))


def score(p, frames):
    if a.shape == "cyl":
        p = np.array(p, float); p[5] = p[4]
    if min(p[4:]) < 0.03:
        return 1.0, {}
    per = {}
    for f in frames:
        if f not in data:
            continue
        D = data[f]
        hm, ok = hull_mask(D["cam"], p, D["mask"].shape, D["K"])
        r = D["roi"] > 0
        inter = ((hm > 0) & (D["mask"] > 0) & r).sum(); uni = (((hm > 0) | (D["mask"] > 0)) & r).sum()
        per[f] = float(inter / uni) if uni else 0.0
    return 1.0 - float(np.mean(list(per.values()))), per


def nm(fun, x0, steps, iters=900):
    pts = [x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))]
    vals = [fun(p) for p in pts]
    for _ in range(iters):
        o = np.argsort(vals); pts = [pts[i] for i in o]; vals = [vals[i] for i in o]
        c = np.mean(pts[:-1], 0); xr = c + (c - pts[-1]); fr = fun(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1]); fe = fun(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = fun(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (q - pts[0]) for q in pts[1:]]; vals = [vals[0]] + [fun(q) for q in pts[1:]]
    i = int(np.argmin(vals)); return pts[i], vals[i]


fit_frames = [f for f in fr_fit if f in data]
best, bv = None, 9
for dyaw in ((0,) if a.shape == "cyl" else (0, 45, 90, 135)):  # yaw restarts: a box's silhouette has near-symmetric minima
    x0 = start.copy(); x0[3] += dyaw
    x, v = nm(lambda p: score(p, fit_frames)[0], x0, np.array([0.05, 0.05, 0.05, 10, 0.05, 0.05, 0.05]))
    x, v = nm(lambda p: score(p, fit_frames)[0], x, np.array([0.02, 0.02, 0.02, 4, 0.02, 0.02, 0.02]), 400)
    print(f"restart yaw+{dyaw}: 1-IoU {v:.3f} -> {np.round(x, 3).tolist()}")
    if v < bv:
        best, bv = x, v
best[3] = best[3] % 180
if a.shape == "cyl":
    best[5] = best[4]
_, per_fit = score(best, fit_frames); _, per_hold = score(best, [f for f in fr_hold if f in data])
_, per_start = score(start, list(data))
res = dict(fit=dict(zip(["cx", "cy", "cz", "yaw", "L", "W", "H"], np.round(best, 4).tolist())), iou_fit=per_fit, iou_hold=per_hold,
           iou_start=per_start, frames_used=list(data))
if a.dense:
    P = pickle.load(open(a.dense, "rb")); X = np.array([o["gf"][0] for o in P])
    t = np.radians(best[3]); u = np.array([np.sin(t), np.cos(t)]); v = np.array([np.cos(t), -np.sin(t)])
    d = X - best[:3]; loc = np.c_[d[:, :2] @ u, d[:, :2] @ v, d[:, 2]]; half = best[4:7] / 2
    near = np.all(np.abs(loc) < half + 0.1, 1)
    out = np.maximum(np.abs(loc[near]) - half, 0); inside = np.all(np.abs(loc[near]) < half, 1)
    surf = np.where(inside, np.min(half - np.abs(loc[near]), 1), np.linalg.norm(out, axis=1))
    res["dense"] = dict(n=int(near.sum()), median_to_surface_cm=round(float(np.median(surf)) * 100, 1),
                        p90_cm=round(float(np.percentile(surf, 90)) * 100, 1)) if near.any() else None
Path(a.out + ".json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
tiles = []
for f, D in data.items():
    vis = D["img"].copy(); g = cv2.cvtColor((D["mask"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for im in (vis, g):
        for p, col in ((start, (255, 255, 0)), (best, (255, 0, 255))):
            uv, dd = cam_proj(D["cam"], corners(p), D["K"])
            if (dd > 0.05).all() and a.shape == "cyl":
                n2 = len(uv) // 2
                for ring in (uv[:n2], uv[n2:]):
                    cv2.polylines(im, [np.round(ring).astype(np.int32)], True, col, 1)
            elif (dd > 0.05).all():
                for i in range(8):
                    for j in range(i + 1, 8):
                        if bin(i ^ j).count("1") == 1:
                            cv2.line(im, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[j]).astype(int)), col, 1)
    tag = f"f{f} IoU {res['iou_fit'].get(f, res['iou_hold'].get(f, 0)):.2f}{' HOLD' if f in fr_hold else ''}"
    cv2.putText(vis, tag, (10, 30), 0, 0.8, (0, 255, 255), 2)
    tiles.append(np.hstack([vis, g]))
if tiles:
    cv2.imwrite(a.out + ".jpg", cv2.resize(np.vstack(tiles), None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 80])
