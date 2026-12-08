"""Questions to walk 2's dense cloud (recon's, raw walk frame). Heights are printed both as walk z and above recon's floor plane.

  column X Y R [Z0 Z1]          z histogram of the points within R of (X, Y)
  box X0 X1 Y0 Y1 Z0 Z1 [--plane] [--png out.png]   count, medians; --plane fits a plane (RANSAC) and reports it;
                                 --png draws the box's points from above and from the south and east (their own colours)

  local/venv/bin/python tools/ground/cloud.py column -2.02 -1.71 0.25 3.0 4.9
Queue anything repeated: --class cpu --cores 1 --mem-gb 3."""
import argparse

import numpy as np

from walk2 import CLOUD, floor_walk, read_ply


def load():
    d = read_ply(CLOUD)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32)
    rgb = np.stack([d["red"], d["green"], d["blue"]], 1) if "red" in d else None
    return X, rgb


def column(a):
    X, _ = load()
    m = (np.hypot(X[:, 0] - a.x, X[:, 1] - a.y) < a.r) & (X[:, 2] >= a.z0) & (X[:, 2] <= a.z1)
    z = X[m, 2]
    fz = floor_walk(a.x, a.y)
    h, e = np.histogram(z, bins=np.arange(a.z0, a.z1 + 0.05, 0.05))
    print(f"{m.sum()} points within {a.r} of ({a.x}, {a.y}); floor there {fz:.3f}")
    for n, lo in zip(h, e):
        if n:
            print(f"  z {lo:5.2f}..{lo + 0.05:5.2f}  (above floor {lo - fz:5.2f})  {n:6d}  {'#' * int(60 * n / h.max())}")


def ransac_plane(P, tol=0.015, it=400, seed=0):
    rng = np.random.default_rng(seed)
    best, bm = 0, None
    S = P if len(P) < 20000 else P[rng.choice(len(P), 20000, replace=False)]
    for _ in range(it):
        s = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = np.abs((S - s[0]) @ n)
        k = int((d < tol).sum())
        if k > best:
            best, bm = k, d < tol
    Q = S[bm]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    d = np.abs((P - c) @ n)
    return c, n, float((d < tol).mean()), float(np.sqrt(np.mean(d[d < tol] ** 2)))


def box(a):
    X, rgb = load()
    lo, hi = np.array([a.x0, a.y0, a.z0]), np.array([a.x1, a.y1, a.z1])
    m = np.all((X >= lo) & (X <= hi), 1)
    P = X[m].astype(float)
    print(f"{len(P)} points in the box; median {np.median(P, 0).round(3).tolist() if len(P) else None}")
    if len(P) > 50 and a.plane:
        c, n, share, rms = ransac_plane(P)
        az = (np.degrees(np.arctan2(n[0], n[1]))) % 360
        el = np.degrees(np.arcsin(np.clip(n[2], -1, 1)))
        print(f"plane through {c.round(3).tolist()} normal {n.round(3).tolist()} (compass {az:.1f}, elevation {el:.1f}); "
              f"{share:.0%} within 1.5 cm, rms {rms * 100:.2f} cm; d = {float(n @ c):.4f}")
    if a.png and len(P):
        import cv2
        C = rgb[m][:, ::-1] if rgb is not None else np.full((len(P), 3), 200, np.uint8)
        px = 400                                             # pixels per metre
        views = []
        for (i, j, flip) in ((0, 1, True), (0, 2, True), (1, 2, True)):
            w, h = int((hi[i] - lo[i]) * px) + 1, int((hi[j] - lo[j]) * px) + 1
            img = np.zeros((h, w, 3), np.uint8)
            u = ((P[:, i] - lo[i]) * px).astype(int)
            v = ((P[:, j] - lo[j]) * px).astype(int)
            v = h - 1 - v if flip else v
            img[v, u] = C
            for t in np.arange(np.ceil(lo[i] * 2) / 2, hi[i], 0.5):
                x = int((t - lo[i]) * px)
                cv2.putText(img, f"{t:.1f}", (x + 2, h - 4), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 200, 255), 1)
                img[:, x] = np.maximum(img[:, x], (40, 40, 40))
            for t in np.arange(np.ceil(lo[j] * 2) / 2, hi[j], 0.5):
                y = h - 1 - int((t - lo[j]) * px)
                cv2.putText(img, f"{t:.1f}", (2, y - 2), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 200, 255), 1)
                img[y] = np.maximum(img[y], (40, 40, 40))
            cv2.putText(img, f"{'xyz'[i]}-{'xyz'[j]}", (4, 14), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 0), 1)
            views.append(img)
        H = max(v.shape[0] for v in views)
        sheet = np.hstack([np.vstack([v, np.zeros((H - v.shape[0], v.shape[1], 3), np.uint8)]) for v in views])
        cv2.imwrite(a.png, sheet)
        print("wrote", a.png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("column")
    c.add_argument("x", type=float), c.add_argument("y", type=float), c.add_argument("r", type=float)
    c.add_argument("z0", type=float, nargs="?", default=0.3), c.add_argument("z1", type=float, nargs="?", default=5.5)
    b = sub.add_parser("box")
    for k in ("x0", "x1", "y0", "y1", "z0", "z1"):
        b.add_argument(k, type=float)
    b.add_argument("--plane", action="store_true")
    b.add_argument("--png")
    a = ap.parse_args()
    {"column": column, "box": box}[a.cmd](a)


if __name__ == "__main__":
    main()
