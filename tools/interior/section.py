"""Vertical section of measured points (and the model's triangles) in a local frame: origin o=(x,y), horizontal axis at
compass azimuth az (u along it), w = perpendicular (az+90). Shows u (horizontal) vs z for points with w0 <= w <= w1.
usage: section.py <cloud.pkl> <model.npz> <out.jpg> ox oy az u0 u1 w0 w1 z0 z1 [--ppm 250] [--seg stair] [--hl a,b]"""
import argparse
import pickle
import numpy as np
import cv2
ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("model"); ap.add_argument("out")
for k in ("ox", "oy", "az", "u0", "u1", "w0", "w1", "z0", "z1"):
    ap.add_argument(k, type=float)
ap.add_argument("--ppm", type=float, default=250); ap.add_argument("--seg", default="stair"); ap.add_argument("--hl", default="")
ap.add_argument("--xf", default="", help="yaw deg to apply to cloud points about the origin axis (stair->stage)")
a = ap.parse_args()
t = np.radians(a.az); eu = np.array([np.sin(t), np.cos(t)]); ew = np.array([np.cos(t), -np.sin(t)])
def loc(P):
    P = np.atleast_2d(P); d = P[:, :2] - [a.ox, a.oy]
    return np.c_[d @ eu, d @ ew, P[:, 2]]
W = int((a.u1 - a.u0) * a.ppm); H = int((a.z1 - a.z0) * a.ppm)
img = np.full((H + 30, W + 50, 3), 24, np.uint8)
def px(L): return np.c_[(L[:, 0] - a.u0) * a.ppm + 50, H - (L[:, 2] - a.z0) * a.ppm].astype(np.int32)
for g in np.arange(np.ceil(a.u0 * 10) / 10, a.u1, 0.1):
    X = int((g - a.u0) * a.ppm) + 50; maj = abs(g * 2 - round(g * 2)) < 1e-6
    cv2.line(img, (X, 0), (X, H), (95, 95, 95) if maj else (50, 50, 50), 1)
    if maj: cv2.putText(img, f"{g:.1f}", (X - 12, H + 22), 0, 0.45, (200, 200, 200), 1)
for g in np.arange(np.ceil(a.z0 * 10) / 10, a.z1, 0.1):
    Y = H - int((g - a.z0) * a.ppm); maj = abs(g * 2 - round(g * 2)) < 1e-6
    cv2.line(img, (50, Y), (W + 50, Y), (95, 95, 95) if maj else (50, 50, 50), 1)
    if maj: cv2.putText(img, f"{g:.1f}", (2, Y + 4), 0, 0.45, (200, 200, 200), 1)
M = np.load(a.model); hl = [h for h in a.hl.split(",") if h]
pal = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178), (213, 94, 0), (204, 121, 167)]; k = 0
for name in M.files:
    T = M[name]; L = loc(T.reshape(-1, 3)).reshape(-1, 3, 3); c = L.mean(1)
    m = (c[:, 1] >= a.w0) & (c[:, 1] <= a.w1) & (c[:, 0] >= a.u0) & (c[:, 0] <= a.u1) & (c[:, 2] >= a.z0) & (c[:, 2] <= a.z1)
    if not m.any(): continue
    col = (90, 90, 90)
    if any(h in name for h in hl):
        col = pal[k % 7][::-1]; cv2.putText(img, name, (W - 300, 18 + 16 * k), 0, 0.45, col, 1); k += 1
    for tri in L[m]: cv2.polylines(img, [px(tri)], True, col, 1)
pts = pickle.load(open(a.cloud, "rb"))
X = np.array([o[a.seg][0] for o in pts if o[a.seg] is not None])
if a.xf:
    th = np.radians(float(a.xf)); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); X[:, :2] = X[:, :2] @ R.T
L = loc(X); m = (L[:, 1] >= a.w0) & (L[:, 1] <= a.w1) & (L[:, 0] >= a.u0) & (L[:, 0] <= a.u1) & (L[:, 2] >= a.z0) & (L[:, 2] <= a.z1)
L = L[m]; tt = (L[:, 1] - a.w0) / max(1e-6, a.w1 - a.w0)
cols = cv2.applyColorMap((tt * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
for p, cc in zip(px(L), cols): cv2.circle(img, tuple(int(v) for v in p), 2, tuple(int(v) for v in cc), -1)
cv2.putText(img, f"section az {a.az} o=({a.ox},{a.oy}) w {a.w0}..{a.w1} (blue->red) n={len(L)} {a.seg}{' xf ' + a.xf if a.xf else ''}", (54, 16), 0, 0.5, (255, 255, 255), 1)
cv2.imwrite(a.out, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
