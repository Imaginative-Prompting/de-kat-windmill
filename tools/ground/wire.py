"""Draw walk-2 3D wireframes (raw walk coordinates) over the native frames, cropped around them: the check that a reading agrees
with the video from every side.

  wire.py <out.jpg> <shapes.json> <frame> [<frame> ...] [--size 900] [--cols 4]

shapes.json: [{"box": {"centre": [x, y, z], "size": [L, W, H], "yaw_az": deg}, "color": [b, g, r]},
              {"line": [[x, y, z], ...], "color": [b, g, r]}]  (yaw_az = compass azimuth of the length axis)."""
import argparse
import json

import cv2
import numpy as np

from cams import FR, Cam, load


def box_edges(b):
    c = np.array(b["centre"], float)
    L, W, H = b["size"]
    a = np.radians(b.get("yaw_az", 90.0))
    u = np.array([np.sin(a), np.cos(a), 0.0])                  # compass azimuth -> +X east, +Y north
    v = np.array([-u[1], u[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    P = lambda i, j, k: c + u * i * L / 2 + v * j * W / 2 + z * k * H / 2
    E = []
    for j in (-1, 1):
        for k in (-1, 1):
            E.append((P(-1, j, k), P(1, j, k)))
    for i in (-1, 1):
        for k in (-1, 1):
            E.append((P(i, -1, k), P(i, 1, k)))
    for i in (-1, 1):
        for j in (-1, 1):
            E.append((P(i, j, -1), P(i, j, 1)))
    return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("shapes")
    ap.add_argument("frames", type=int, nargs="+")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    shapes = json.loads(open(a.shapes).read())
    cams = load()
    panels = []
    for f in a.frames:
        cam = Cam(cams[f])
        img = cv2.imread(str(FR / f"f{f:06d}.jpg"))
        pts = []
        for s in shapes:
            segs = box_edges(s["box"]) if "box" in s else list(zip(s["line"][:-1], s["line"][1:]))
            for p0, p1 in segs:
                # subdivide so a segment leaving the view is still drawn up to the edge
                t = np.linspace(0, 1, 40)[:, None]
                P = np.array(p0, float) * (1 - t) + np.array(p1, float) * t
                uv, d = cam.project(P)
                for i in range(len(P) - 1):
                    if d[i] > 0.05 and d[i + 1] > 0.05 and np.abs(uv[i]).max() < 20000:
                        cv2.line(img, tuple(int(q) for q in uv[i]), tuple(int(q) for q in uv[i + 1]), s.get("color", [255, 0, 255]), 2, cv2.LINE_AA)
                        pts.append(uv[i])
        pts = np.array(pts)
        inside = pts[(pts[:, 0] >= 0) & (pts[:, 0] < img.shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < img.shape[0])]
        cx, cy = np.median(inside if len(inside) else pts, 0)
        half = a.size // 2
        x0 = int(np.clip(cx - half, 0, img.shape[1] - a.size))
        y0 = int(np.clip(cy - half, 0, img.shape[0] - a.size))
        crop = img[y0:y0 + a.size, x0:x0 + a.size].copy()
        cv2.putText(crop, f"f{f} @({x0},{y0})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        panels.append(crop)
    while len(panels) % a.cols:
        panels.append(np.zeros_like(panels[0]))
    sheet = np.vstack([np.hstack(panels[i:i + a.cols]) for i in range(0, len(panels), a.cols)])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
