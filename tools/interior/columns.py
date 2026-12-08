"""Find vertical members in a cloud: XY cells (cell m) whose points span >= zspan in z with >= nmin points; merges
neighbouring cells; prints centre, xy extent, z range. Also draws them as 3D vertical lines into the frames.
usage: columns.py <cloud.pkl> <x0 x1 y0 y1 z0 z1> [--cell 0.06] [--zspan 0.5] [--draw f1,f2 --out stem]"""
import argparse
import pickle
import sys
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("box", nargs=6, type=float)
ap.add_argument("--cell", type=float, default=0.06); ap.add_argument("--zspan", type=float, default=0.5)
ap.add_argument("--nmin", type=int, default=12); ap.add_argument("--draw", default=""); ap.add_argument("--out", default="cols")
ap.add_argument("--seg", default="stair")
a = ap.parse_args()
x0, x1, y0, y1, z0, z1 = a.box
P = pickle.load(open(a.cloud, "rb"))
X = np.array([o[a.seg][0] for o in P if o[a.seg] is not None])
X = X[(X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 1] > y0) & (X[:, 1] < y1) & (X[:, 2] > z0) & (X[:, 2] < z1)]
nx, ny = int((x1 - x0) / a.cell) + 1, int((y1 - y0) / a.cell) + 1
ix = ((X[:, 0] - x0) / a.cell).astype(int); iy = ((X[:, 1] - y0) / a.cell).astype(int)
good = np.zeros((nx, ny), bool)
for i in range(nx):
    for j in range(ny):
        m = (ix == i) & (iy == j)
        if m.sum() >= a.nmin:
            z = X[m, 2]
            if np.percentile(z, 95) - np.percentile(z, 5) >= a.zspan:
                good[i, j] = True
lab, n = ndimage.label(good, structure=np.ones((3, 3)))
cols = []
for k in range(1, n + 1):
    cells = np.argwhere(lab == k)
    m = np.zeros(len(X), bool)
    for i, j in cells:
        m |= (ix == i) & (iy == j)
    Z = X[m]
    cols.append(dict(c=np.median(Z[:, :2], 0), lo=np.percentile(Z[:, :2], 5, 0), hi=np.percentile(Z[:, :2], 95, 0),
                     z=(np.percentile(Z[:, 2], 3), np.percentile(Z[:, 2], 97)), n=int(m.sum())))
cols.sort(key=lambda c: -c["n"])
for i, c in enumerate(cols):
    print(f"C{i}: centre ({c['c'][0]:.3f}, {c['c'][1]:.3f})  xy {np.round(c['lo'], 2)}..{np.round(c['hi'], 2)}  z {c['z'][0]:.2f}..{c['z'][1]:.2f}  n={c['n']}")
rows = C.load()
for f in [int(s) for s in a.draw.split(",") if s]:
    cam = C.Cam(rows[f]); img = cv2.imread(str(C.MAIN / f"local/entry-r13/f4k/f{f:06d}.jpg"))
    for i, c in enumerate(cols):
        pts = np.array([[c["c"][0], c["c"][1], z] for z in np.linspace(c["z"][0], c["z"][1], 20)])
        uv, d = cam.project(pts)
        if (d > 0.1).all():
            cv2.polylines(img, [uv.astype(np.int32)], False, (255, 0, 255), 5)
            cv2.putText(img, f"C{i}", tuple(uv[-1].astype(int) + [8, 0]), 0, 2.0, (255, 0, 255), 4)
    cv2.imwrite(f"{a.out}-f{f}.jpg", cv2.resize(img, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88])
