"""Points drawn at their own tracked pixel in one of the frames (no reprojection), coloured by triangulated z (turbo
zlo..zhi), polygons optionally drawn. usage: obsview.py <cloud.pkl> <frame> <out.jpg> [--seg stair] [--z 6 9]
[--poly name:x,y,x,y,...] [--grid 100]"""
import argparse
import pickle
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("frame", type=int); ap.add_argument("out")
ap.add_argument("--seg", default="stair"); ap.add_argument("--z", nargs=2, type=float, default=[6.0, 9.0])
ap.add_argument("--poly", action="append", default=[]); ap.add_argument("--grid", type=int, default=0)
ap.add_argument("--w", type=int, default=1920)
a = ap.parse_args()
pts = pickle.load(open(a.cloud, "rb"))
img = cv2.imread(str(C.MAIN / f"local/entry-r13/f4k/f{a.frame:06d}.jpg"))
img = (img * 0.75).astype(np.uint8)
if a.grid:
    for x in range(0, 3840, a.grid):
        cv2.line(img, (x, 0), (x, 2160), (0, 200, 200), 1); cv2.putText(img, str(x), (x + 3, 30), 0, 1.0, (0, 255, 255), 2)
    for y in range(0, 2160, a.grid):
        cv2.line(img, (0, y), (3840, y), (0, 200, 200), 1); cv2.putText(img, str(y), (3, y - 4), 0, 1.0, (0, 255, 255), 2)
zl, zh = a.z
for o in pts:
    s = o[a.seg]
    if s is None or a.frame not in o["obs"]:
        continue
    u, v = o["obs"][a.frame]; z = s[0][2]
    t = np.uint8([[int(np.clip((z - zl) / (zh - zl), 0, 1) * 255)]])
    col = tuple(int(c) for c in cv2.applyColorMap(t, cv2.COLORMAP_TURBO)[0, 0])
    cv2.circle(img, (int(u), int(v)), 8, (0, 0, 0), -1); cv2.circle(img, (int(u), int(v)), 6, col, -1)
for p in a.poly:
    name, _, cs = p.partition(":"); P = np.array([float(c) for c in cs.split(",")]).reshape(-1, 2).astype(np.int32)
    cv2.polylines(img, [P], True, (255, 255, 255), 4); cv2.putText(img, name, tuple(P[0] + [8, 34]), 0, 1.3, (255, 255, 255), 3)
cv2.putText(img, f"f{a.frame} {a.seg} z {zl}-{zh} blue->red", (20, 2130), 0, 1.4, (255, 255, 255), 3)
cv2.imwrite(a.out, cv2.resize(img, (a.w, a.w * 9 // 16)), [cv2.IMWRITE_JPEG_QUALITY, 88])
