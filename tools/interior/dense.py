"""Semi-dense structure from the reliable solved cameras. Seeds Shi-Tomasi corners on several of the frames, tracks each
both ways with forward-backward-checked pyramidal LK (track_points.track), and triangulates every track from RELIABLE
cameras only: least-squares ray midpoint, then views over 3 px reprojection are dropped (twice). Kept: >= 5 views,
parallax >= 5 deg, median reprojection <= 1.5 px (4K). Writes <out>.npz (X, n, ang, med, seed, seed_uv, rgb, obs) and
<out>.ply. usage: dense.py <out-stem> <seed frames comma> [--lo 680 --hi 930 --max 5000]"""
import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
import track_points as T

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("seeds")
ap.add_argument("--lo", type=int, default=680); ap.add_argument("--hi", type=int, default=930)
ap.add_argument("--max", type=int, default=5000); ap.add_argument("--span", type=int, default=140)
a = ap.parse_args()
rows = C.load()
cams = {f: C.Cam(r) for f, r in rows.items() if r.get("reliable") and a.lo <= f <= a.hi}
Xs, info = [], []
for seed in [int(s) for s in a.seeds.split(",")]:
    g = T.gray(seed)
    pts = cv2.goodFeaturesToTrack(g, a.max, 0.004, 7, blockSize=7)
    uv = T.to_big(pts.reshape(-1, 2))
    tracks = T.track(seed, uv, max_frames=a.span, fb_px=0.8)
    big = cv2.imread(str(T.FR / f"f{seed:06d}.jpg"))
    kept = 0
    for i, obs in enumerate(tracks):
        fs = [f for f in obs if f in cams]
        if len(fs) < 5:
            continue
        for _ in range(3):
            Cs = np.array([cams[f].C for f in fs])
            D = np.vstack([cams[f].ray(obs[f]) for f in fs])
            A = np.zeros((3, 3)); b = np.zeros(3)
            for c, d in zip(Cs, D):
                P = np.eye(3) - np.outer(d, d); A += P; b += P @ c
            X = np.linalg.solve(A, b)
            err = np.array([np.linalg.norm(cams[f].project(X)[0][0] - obs[f]) for f in fs])
            keep = err < max(3.0, 0 if _ < 2 else 3.0)
            if keep.all():
                break
            fs = [f for f, k in zip(fs, keep) if k]
            if len(fs) < 5:
                break
        if len(fs) < 5:
            continue
        D = np.vstack([cams[f].ray(obs[f]) for f in fs])
        cosmin = np.clip((D @ D.T).min(), -1, 1)
        ang = float(np.degrees(np.arccos(cosmin)))
        med = float(np.median(err[keep])) if len(err) == len(keep) else float(np.median(err))
        if ang < 5 or med > 1.5:
            continue
        u, v = obs[seed]
        rgb = big[int(round(v)), int(round(u)), ::-1]
        Xs.append(X); kept += 1
        info.append((len(fs), ang, med, seed, u, v, *rgb, min(fs), max(fs)))
    print(f"seed f{seed}: {len(uv)} corners, {kept} points", flush=True)
X = np.array(Xs); I = np.array(info)
np.savez(a.out + ".npz", X=X, n=I[:, 0], ang=I[:, 1], med=I[:, 2], seed=I[:, 3], seed_uv=I[:, 4:6], rgb=I[:, 6:9].astype(np.uint8), span=I[:, 9:11])
with open(a.out + ".ply", "wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.zeros(len(X), dt); arr["x"], arr["y"], arr["z"] = X.T; arr["r"], arr["g"], arr["b"] = I[:, 6:9].T
    f.write(arr.tobytes())
print("total", len(X))
