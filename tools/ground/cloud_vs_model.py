"""The measured points vs our model: each point's distance to the nearest model surface (triangles sampled at <= step m),
and the object it lands on. Writes <out>.json (per-object support, far-point clusters = structure the footage has and we don't) and
<out>-plan.jpg (XY, points coloured by distance: Okabe-Ito blue <= tol, orange <= 3 tol, vermillion beyond; model grey).
usage: cloud_vs_model.py <cloud.ply|.npz|dense2 .pkl (seg gf)> <model.npz> <out-stem> x0 x1 y0 y1 z0 z1 [--tol 0.08] [--step 0.025]
       [--skip part:runner,part:sweeps]  (moving parts whose phase differs per frame)"""
import argparse
import json
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("box", nargs=6, type=float)
ap.add_argument("--tol", type=float, default=0.08); ap.add_argument("--step", type=float, default=0.025)
ap.add_argument("--skip", default=""); ap.add_argument("--ppm", type=float, default=90)
ap.add_argument("--cell", type=float, default=0.15, help="cluster grid cell (m) for far points")
a = ap.parse_args()
x0, x1, y0, y1, z0, z1 = a.box
lo = np.array([x0, y0, z0]); hi = np.array([x1, y1, z1])


def load_cloud(p):
    if p.endswith(".ply"):
        b = open(p, "rb").read(); i = b.index(b"end_header\n") + 11
        A = np.frombuffer(b[i:], np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]))
        return np.c_[A["x"], A["y"], A["z"]].astype(float)
    if p.endswith(".pkl"):
        import pickle
        return np.array([o["gf"][0] for o in pickle.load(open(p, "rb")) if o.get("gf") is not None], float)
    return np.load(p)["X"].astype(float)


X = load_cloud(a.cloud)
inbox = np.where(np.all((X > lo) & (X < hi), 1))[0]
X = X[inbox]
M = np.load(a.model)
skip = [s for s in a.skip.split(",") if s]
S, owner, names = [], [], []
pad = 0.3
for name in M.files:
    if any(name.startswith(s) for s in skip):
        continue
    T = M[name].reshape(-1, 3, 3).astype(float)
    c = T.mean(1)
    T = T[np.all((c > lo - pad) & (c < hi + pad), 1)]
    if not len(T):
        continue
    e1 = T[:, 1] - T[:, 0]; e2 = T[:, 2] - T[:, 0]
    L = np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))
    n = np.clip(np.ceil(L / a.step), 1, 400).astype(int)
    k = len(names); names.append(name)
    for t, m in zip(T, n):
        g = np.linspace(0, 1, m + 1)
        u, v = np.meshgrid(g, g); keep = (u + v) <= 1
        P = t[0] + np.outer(u[keep], t[1] - t[0]) + np.outer(v[keep], t[2] - t[0])
        S.append(P); owner.append(np.full(len(P), k))
S = np.vstack(S); owner = np.concatenate(owner)
tree = cKDTree(S)
d, idx = tree.query(X, k=1)
own = owner[idx]
res = dict(cloud=a.cloud, model=a.model, box=a.box, tol=a.tol, n=int(len(X)),
           share_within_tol=round(float((d <= a.tol).mean()), 3), share_within_3tol=round(float((d <= 3 * a.tol).mean()), 3),
           objects={}, far_clusters=[])
for k, name in enumerate(names):
    m = own == k
    if m.sum() == 0:
        continue
    near = m & (d <= 0.4)
    V = X[near] - S[idx[near]]  # point minus its nearest surface sample: a consistent shift shows as a median vector
    res["objects"][name] = dict(points_nearest=int(m.sum()), within_tol=int((d[m] <= a.tol).sum()),
                                median_cm=round(float(np.median(d[m]) * 100), 1),
                                shift_cm=np.round(np.median(V, 0) * 100, 1).tolist() if near.sum() >= 10 else None,
                                n_near=int(near.sum()))
# far points (> 3 tol from any surface): grid-cluster them in 3D
far = X[d > 3 * a.tol]
if len(far):
    ijk = np.floor((far - lo) / a.cell).astype(int)
    shape = ijk.max(0) + 1
    occ = np.zeros(shape, np.int32)
    np.add.at(occ, tuple(ijk.T), 1)
    lab, nl = ndimage.label(occ >= 3, structure=np.ones((3, 3, 3)))
    pl = lab[tuple(ijk.T)]
    for L_ in range(1, nl + 1):
        P = far[pl == L_]
        if len(P) < 25:
            continue
        res["far_clusters"].append(dict(n=int(len(P)), centre=np.round(np.median(P, 0), 2).tolist(),
                                        p5=np.round(np.percentile(P, 5, 0), 2).tolist(), p95=np.round(np.percentile(P, 95, 0), 2).tolist(),
                                        median_dist_cm=round(float(np.median(d[d > 3 * a.tol][pl == L_]) * 100), 1)))
    order = sorted(range(len(res["far_clusters"])), key=lambda k: -res["far_clusters"][k]["n"])
    res["far_clusters"] = [res["far_clusters"][k] for k in order]
    big = [L_ for L_ in range(1, nl + 1) if (pl == L_).sum() >= 25]
    rank = {big[k]: r for r, k in enumerate(order)}
    lab_pt = np.full(len(X), -1)
    farI = np.where(d > 3 * a.tol)[0]
    lab_pt[farI] = [rank.get(L_, -1) for L_ in pl]
    np.savez_compressed(a.out + "-points.npz", index=inbox, d=d, owner=own, cluster=lab_pt, names=np.array(names))
json.dump(res, open(a.out + ".json", "w"), indent=1)
# plan
W = int((x1 - x0) * a.ppm); H = int((y1 - y0) * a.ppm)
img = np.full((H + 30, W + 40, 3), 24, np.uint8)


def px(P):
    P = np.atleast_2d(P)
    return np.c_[(P[:, 0] - x0) * a.ppm + 40, H - (P[:, 1] - y0) * a.ppm].astype(np.int32)


for g in np.arange(np.ceil(x0), x1, 0.5):
    X_ = int((g - x0) * a.ppm) + 40; cv2.line(img, (X_, 0), (X_, H), (60, 60, 60), 1)
    if g == int(g): cv2.putText(img, f"{g:.0f}", (X_ - 6, H + 22), 0, 0.45, (200, 200, 200), 1)
for g in np.arange(np.ceil(y0), y1, 0.5):
    Y = H - int((g - y0) * a.ppm); cv2.line(img, (40, Y), (W + 40, Y), (60, 60, 60), 1)
    if g == int(g): cv2.putText(img, f"{g:.0f}", (4, Y + 4), 0, 0.45, (200, 200, 200), 1)
SS = S[np.all((S > lo) & (S < hi), 1)][::7]
for p in px(SS):
    img[min(max(p[1], 0), H - 1), min(max(p[0], 0), W + 39)] = (110, 110, 110)
cols = {0: (178, 114, 0), 1: (0, 159, 230), 2: (0, 94, 213)}  # BGR: Okabe-Ito blue, orange, vermillion
cls = np.where(d <= a.tol, 0, np.where(d <= 3 * a.tol, 1, 2))
for c_ in (0, 1, 2):
    for p in px(X[cls == c_]):
        cv2.circle(img, tuple(int(v) for v in p), 1, cols[c_], -1)
for i, c in enumerate(res["far_clusters"][:30]):
    p = px(np.array(c["centre"]))[0]
    cv2.putText(img, f"F{i}", (int(p[0]) + 4, int(p[1]) - 4), 0, 0.5, (255, 255, 255), 1)
cv2.putText(img, f"z {z0}..{z1}  n={len(X)}  blue <= {a.tol*100:.0f} cm, orange <= {3*a.tol*100:.0f}, vermillion beyond; F# = far clusters",
            (44, 16), 0, 0.5, (255, 255, 255), 1)
cv2.imwrite(a.out + "-plan.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(json.dumps({k: v for k, v in res.items() if k not in ("objects", "far_clusters")}))
for i, c in enumerate(res["far_clusters"][:30]):
    print(f"F{i}", c)
