"""Project a dense cloud (npz) into one of the frames, coloured by height z (turbo, zlo..zhi), each point labelled
optionally. usage: overlay.py <cloud.npz> <frame> <out.jpg> [zlo zhi] [--only-seed]"""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
d = np.load(sys.argv[1]); n = int(sys.argv[2]); out = sys.argv[3]
zlo, zhi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (5.0, 9.0)
cam = C.Cam(C.load()[n])
img = cv2.imread(str(C.FR / f"f{n:06d}.jpg"))
uv, dep = cam.project(d["X"])
for (u, v), z, dd in zip(uv, d["X"][:, 2], dep):
    if dd <= 0.1 or not (0 <= u < 3840 and 0 <= v < 2160):
        continue
    t = np.uint8([[int(np.clip((z - zlo) / (zhi - zlo), 0, 1) * 255)]])
    col = tuple(int(c) for c in cv2.applyColorMap(t, cv2.COLORMAP_TURBO)[0, 0])
    cv2.circle(img, (int(u), int(v)), 9, (0, 0, 0), -1); cv2.circle(img, (int(u), int(v)), 7, col, -1)
cv2.imwrite(out, cv2.resize(img, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88])
