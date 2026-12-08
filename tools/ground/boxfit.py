"""Fit an upright box (centre, length x width x height, compass yaw of the length axis) to corners picked in the native frames,
walk-2 release cameras, raw walk coordinates.

  boxfit.py <picks.json> [--start cx,cy,cz,L,W,H,yaw] [--boot 40]

picks.json: [{"frame": 600, "corner": [i, j, k], "uv": [u, v]}, ...] with i, j, k in {-1, 1} along length, width and up.
--boot refits N times with the picks jittered by 4 px and one frame left out at a time, to report the spread (the ±)."""
import argparse
import json

import numpy as np
from scipy.optimize import least_squares

from cams import Cam, load


def corners(p, ijk):
    cx, cy, cz, L, W, H, yaw = p
    a = np.radians(yaw)
    u = np.array([np.sin(a), np.cos(a), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    c = np.array([cx, cy, cz])
    return np.array([c + u * i * L / 2 + v * j * W / 2 + np.array([0, 0, k * H / 2]) for i, j, k in ijk])


def solve(picks, cams, start):
    frames = sorted({q["frame"] for q in picks})
    views = {f: Cam(cams[f]) for f in frames}

    def res(p):
        out = []
        for f in frames:
            sel = [q for q in picks if q["frame"] == f]
            uv, _ = views[f].project(corners(p, [q["corner"] for q in sel]))
            out.extend((uv - np.array([q["uv"] for q in sel])).ravel())
        return np.array(out)

    return least_squares(res, start, loss="soft_l1", f_scale=6.0, x_scale=[0.05, 0.05, 0.05, 0.02, 0.02, 0.05, 3.0]), res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picks")
    ap.add_argument("--start", default="-2.02,-1.71,2.80,0.16,0.18,0.40,61")
    ap.add_argument("--boot", type=int, default=40)
    a = ap.parse_args()
    picks = json.loads(open(a.picks).read())
    cams = load()
    start = np.array([float(v) for v in a.start.split(",")])
    sol, res = solve(picks, cams, start)
    r = res(sol.x).reshape(-1, 2)
    names = ("cx", "cy", "cz", "L", "W", "H", "yaw_az")
    print("fit   ", " ".join(f"{n} {v:.4f}" for n, v in zip(names, sol.x)))
    print(f"residual px: median {np.median(np.linalg.norm(r, axis=1)):.1f}  max {np.linalg.norm(r, axis=1).max():.1f}")
    order = sorted({q["frame"] for q in picks})
    k = 0
    for f in order:
        sel = [q for q in picks if q["frame"] == f]
        e = np.linalg.norm(r[k:k + len(sel)], axis=1)
        k += len(sel)
        print(f"  f{f}: " + " ".join(f"{v:.0f}" for v in e))
    rng = np.random.default_rng(1)
    boots = []
    for n in range(a.boot):
        drop = order[n % len(order)] if len(order) > 2 else None
        pk = [dict(q, uv=(np.array(q["uv"]) + rng.normal(0, 4.0, 2)).tolist()) for q in picks if q["frame"] != drop]
        boots.append(solve(pk, cams, sol.x)[0].x)
    if boots:
        s = np.std(boots, axis=0)
        print("spread", " ".join(f"{n} {v:.4f}" for n, v in zip(names, s)))


if __name__ == "__main__":
    main()
