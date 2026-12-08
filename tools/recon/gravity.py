"""True up in a world frame from the VERTICAL LINES in the frames (posts, fence slats, door jambs), with the solved camera
rotations. No dense cloud, no floor, no MVS normals: independent of all three.

  local/venv/bin/python tools/recon/gravity.py --workspace <ws> --world <world.json> [--frames a-b] [--out up.json]
      [--show <dir>]

Each detected line segment, with the camera centre, spans a plane; its normal m (world) must be perpendicular to up when the
3D line is vertical. Up = the smallest eigenvector of the weighted sum of m m^T over segments consistent with it, with the
consistency bound shrinking (IRLS). Segments are weighted by length. The spread is a bootstrap over frames.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from reproject import world_cameras


def segments(gray, min_len):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    if lines is None:
        return np.zeros((0, 4))
    L = lines.reshape(-1, 4)
    keep = np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) >= min_len
    return L[keep]


def solve(M, w, u0, schedule):
    u = np.array(u0, float)
    for deg in schedule:
        c = M @ u
        m = np.abs(c) < np.sin(np.radians(deg))
        ww = w[m] / (1 + (c[m] / np.sin(np.radians(deg / 2))) ** 2)
        ev, V = np.linalg.eigh((M[m] * ww[:, None]).T @ M[m])
        v = V[:, 0]
        u = v if v @ u0 > 0 else -v
    return u, m, ev / ev[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--min-len", type=float, default=60.0, help="px at 1920x1080")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--show", help="write some frames with the inlier (vertical) segments drawn")
    a = ap.parse_args()
    cams = world_cameras(a.workspace, a.world)
    lo, hi = (int(x) for x in a.frames.split("-")) if a.frames else (0, 10 ** 9)
    frames = [f for f in sorted(cams) if lo <= f <= hi]
    M, w, owner, segs = [], [], [], []
    for k, f in enumerate(frames):
        cam = cams[f]
        gray = cv2.imread(str(Path(a.workspace) / "images" / cam["name"]), cv2.IMREAD_GRAYSCALE)
        L = segments(gray, a.min_len)
        if not len(L):
            continue
        fx, fy, cx, cy = cam["K"]
        p1 = np.stack([(L[:, 0] - cx) / fx, (L[:, 1] - cy) / fy, np.ones(len(L))], 1)
        p2 = np.stack([(L[:, 2] - cx) / fx, (L[:, 3] - cy) / fy, np.ones(len(L))], 1)
        m = np.cross(p1, p2)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        M.append(m @ cam["R"])  # world <- camera: R^T m
        w.append(np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) / 100)
        owner.append(np.full(len(L), k))
        segs.append(L)
    M, w, owner, segs = (np.concatenate(x) for x in (M, w, owner, segs))
    schedule = (15, 10, 7, 5, 3, 2, 1.5, 1.2, 1, 1)
    u, inl, ev = solve(M, w, (0, 0, 1.0), schedule)
    # bootstrap over frames
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(a.boot):
        counts = np.bincount(rng.integers(0, len(frames), len(frames)), minlength=len(frames))
        ub, _, _ = solve(M, w * counts[owner], u, (2, 1.5, 1.2, 1, 1))
        boot.append(ub)
    spread = np.degrees(np.arccos(np.clip(np.array(boot) @ u, -1, 1)))
    res = dict(workspace=a.workspace, world=a.world, frames=len(frames), segments=int(len(M)), vertical_segments=int(inl.sum()),
               up=u.tolist(), tilt_deg=float(np.degrees(np.arccos(min(1, u[2])))),
               leans_toward_deg_ccw_from_east=float(np.degrees(np.arctan2(u[1], u[0]))),
               eigen_ratios=ev.round(4).tolist(), bootstrap_deg_p68=float(np.percentile(spread, 68)),
               bootstrap_deg_p95=float(np.percentile(spread, 95)))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    if a.show:
        Path(a.show).mkdir(parents=True, exist_ok=True)
        counts = np.bincount(owner[inl], minlength=len(frames))
        for k in np.argsort(-counts)[:4]:
            f = frames[k]
            img = cv2.imread(str(Path(a.workspace) / "images" / cams[f]["name"]))
            for L in segs[(owner == k) & inl]:
                cv2.line(img, (int(L[0]), int(L[1])), (int(L[2]), int(L[3])), (0, 159, 230), 3)  # Okabe-Ito orange (BGR)
            for L in segs[(owner == k) & ~inl]:
                cv2.line(img, (int(L[0]), int(L[1])), (int(L[2]), int(L[3])), (178, 114, 0), 1)  # Okabe-Ito blue
            cv2.imwrite(f"{a.show}/vertical-f{f}.jpg", img)


if __name__ == "__main__":
    main()
