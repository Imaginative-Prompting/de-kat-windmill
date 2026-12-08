"""Enlarged crops of the native frames with a labelled pixel grid, for picking corners to the pixel.

  zoom.py <out.png> f:x0:y0:w:h [...] [--width 900] [--grid 25] [--cols 3]   (x0 y0 w h in native 3840x2160 pixels)"""
import argparse

import cv2
import numpy as np

from cams import FR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("crops", nargs="+")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--grid", type=int, default=25)
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()
    panels = []
    for spec in a.crops:
        f, x0, y0, w, h = (int(v) for v in spec.split(":"))
        img = cv2.imread(str(FR / f"f{f:06d}.jpg"))
        c = img[y0:y0 + h, x0:x0 + w]
        s = a.width / w
        big = cv2.resize(c, (a.width, int(h * s)), interpolation=cv2.INTER_CUBIC)
        for gx in range((x0 // a.grid + 1) * a.grid, x0 + w, a.grid):
            X = int((gx - x0) * s)
            cv2.line(big, (X, 0), (X, 8), (0, 255, 255), 1)
            cv2.line(big, (X, big.shape[0] - 8), (X, big.shape[0]), (0, 255, 255), 1)
            if (gx // a.grid) % 2 == 0:
                cv2.putText(big, str(gx), (X - 14, 20), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 255, 255), 1)
        for gy in range((y0 // a.grid + 1) * a.grid, y0 + h, a.grid):
            Y = int((gy - y0) * s)
            cv2.line(big, (0, Y), (8, Y), (0, 255, 255), 1)
            cv2.line(big, (big.shape[1] - 8, Y), (big.shape[1], Y), (0, 255, 255), 1)
            if (gy // a.grid) % 2 == 0:
                cv2.putText(big, str(gy), (10, Y + 4), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 255, 255), 1)
        cv2.putText(big, f"f{f}", (a.width // 2 - 20, big.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        panels.append(big)
    H = max(p.shape[0] for p in panels)
    panels = [np.vstack([p, np.zeros((H - p.shape[0], p.shape[1], 3), np.uint8)]) for p in panels]
    while len(panels) % a.cols:
        panels.append(np.zeros_like(panels[0]))
    sheet = np.vstack([np.hstack(panels[i:i + a.cols]) for i in range(0, len(panels), a.cols)])
    cv2.imwrite(a.out, sheet)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
