"""Plan (XY) or elevation views of measured points against the model's triangles. usage:
plan.py <cloud.pkl> <model.npz> <out.jpg> <view: xy|xz|yz> x0 x1 y0 y1 z0 z1 [--seg stair|stage] [--ppm 200] [--only obj,...]
Model triangles in the box are drawn as grey edges (named objects listed in their own colour), points coloured by the
third axis (turbo). Grid every 0.25 m, labels every 0.5 m."""
import argparse
import pickle
import numpy as np
import cv2
ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("view")
ap.add_argument("box", nargs=6, type=float); ap.add_argument("--seg", default="stair"); ap.add_argument("--ppm", type=float, default=200)
ap.add_argument("--only", default=""); ap.add_argument("--hl", default="")
a = ap.parse_args()
x0, x1, y0, y1, z0, z1 = a.box
ax = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}[a.view]
lo = np.array([x0, y0, z0]); hi = np.array([x1, y1, z1])
W = int((hi[ax[0]] - lo[ax[0]]) * a.ppm); H = int((hi[ax[1]] - lo[ax[1]]) * a.ppm)
img = np.full((H + 30, W + 40, 3), 24, np.uint8)
def px(P):
    P = np.atleast_2d(P)
    return np.c_[(P[:, ax[0]] - lo[ax[0]]) * a.ppm + 40, H - (P[:, ax[1]] - lo[ax[1]]) * a.ppm].astype(np.int32)
for g in np.arange(np.ceil(lo[ax[0]] * 4) / 4, hi[ax[0]], 0.25):
    X = int((g - lo[ax[0]]) * a.ppm) + 40; cv2.line(img, (X, 0), (X, H), (60, 60, 60) if abs(g * 2 - round(g * 2)) > 1e-6 else (95, 95, 95), 1)
    if abs(g * 2 - round(g * 2)) < 1e-6: cv2.putText(img, f"{g:.1f}", (X - 12, H + 22), 0, 0.45, (200, 200, 200), 1)
for g in np.arange(np.ceil(lo[ax[1]] * 4) / 4, hi[ax[1]], 0.25):
    Y = H - int((g - lo[ax[1]]) * a.ppm); cv2.line(img, (40, Y), (W + 40, Y), (60, 60, 60) if abs(g * 2 - round(g * 2)) > 1e-6 else (95, 95, 95), 1)
    if abs(g * 2 - round(g * 2)) < 1e-6: cv2.putText(img, f"{g:.1f}", (2, Y + 4), 0, 0.4, (200, 200, 200), 1)
M = np.load(a.model)
only = [s for s in a.only.split(",") if s]; hl = [s for s in a.hl.split(",") if s]
pal = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167)]
leg = 0
for name in M.files:
    if only and not any(o in name for o in only):
        continue
    T = M[name]
    c = T.mean(1)
    m = np.all((c > lo) & (c < hi), 1)
    if not m.any():
        continue
    col = (110, 110, 110)
    if any(h in name for h in hl):
        col = pal[leg % len(pal)][::-1]; cv2.putText(img, name, (W - 330, 18 + 16 * leg), 0, 0.45, col, 1); leg += 1
    for t in T[m]:
        cv2.polylines(img, [px(t)], True, col, 1)
if a.cloud.endswith(".ply"):
    b = open(a.cloud, "rb").read(); i = b.index(b"end_header\n") + 11
    X = np.frombuffer(b[i:], np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]))
    X = np.c_[X["x"], X["y"], X["z"]].astype(float)
elif a.cloud.endswith(".npz"):
    X = np.load(a.cloud)["X"]
else:
    pts = pickle.load(open(a.cloud, "rb"))
    X = np.array([o[a.seg][0] for o in pts if o[a.seg] is not None])
m = np.all((X > lo) & (X < hi), 1); X = X[m]
c3 = X[:, ax[2]]; t = np.clip((c3 - lo[ax[2]]) / (hi[ax[2]] - lo[ax[2]]), 0, 1)
cols = cv2.applyColorMap((t * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
for p, cc in zip(px(X), cols):
    cv2.circle(img, tuple(int(v) for v in p), 2, tuple(int(v) for v in cc), -1)
cv2.putText(img, f"{a.view} {a.seg} n={len(X)} third-axis {lo[ax[2]]:.2f}..{hi[ax[2]]:.2f} (blue->red)", (44, 16), 0, 0.5, (255, 255, 255), 1)
cv2.imwrite(a.out, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
