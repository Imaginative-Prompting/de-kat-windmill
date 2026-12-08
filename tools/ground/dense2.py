"""(the ground-floor work: clip-aware; 2053 has one segment, gf.)
Semi-dense tracks across the whole door stretch, triangulated per certified segment. Seeds Shi-Tomasi corners every
<step> frames, tracks each both ways (forward-backward LK), and triangulates each track SEPARATELY from the reliable
stage cameras (<= 536) and from the reliable stair cameras (680..929); a track with both gives the two alignments'
disagreement at that point. Keeps a triangulation with >= 4 views, parallax >= 4 deg, median <= 1.5 px (4K), views over
3 px dropped. Saves <out>.pkl: list of dict(obs={frame: uv}, seed, stage=(X, n, ang, med) | None, stair=... | None, rgb)."""
import argparse
import pickle
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
import track_points as T

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--seeds", default="480-930:10")
ap.add_argument("--max", type=int, default=4000); ap.add_argument("--span", type=int, default=120)
ap.add_argument("--stair-lo", type=int, default=680)
ap.add_argument("--err", type=float, default=3.0); ap.add_argument("--med", type=float, default=1.5); ap.add_argument("--ang", type=float, default=4.0)
ap.add_argument("--segs", default="gf", help="which segments to triangulate in: stage,stair,drive (drive = reliable 1052..)")
a = ap.parse_args()
rows = C.load()
SEGS = {"2052": {"stage": (0, 536), "stair": (a.stair_lo, 929), "drive": (1052, 2041)},
        "2053": {"gf": (0, 1876)}}[C.CLIP]  # 2053: one ground-floor world (its reliable cameras)
segs = {k: v for k, v in SEGS.items() if k in a.segs.split(",")}
# Doorway frames 610..679 are flagged unreliable in the certified file, but an independent PnP on stair-world points
# (resolve.py, 5 Dec) reproduces their positions within 2.5 cm on 4 image quadrants: --stair-lo 610 admits them.
cams = {f: C.Cam(r) for f, r in rows.items() if (r.get("reliable") or (C.CLIP == "2052" and a.stair_lo <= f < 680))}


def tri(obs, lo, hi):
    fs = [f for f in obs if lo <= f <= hi and f in cams]
    if len(fs) < 4:
        return None
    for _ in range(3):
        Cs = np.array([cams[f].C for f in fs]); D = np.vstack([cams[f].ray(obs[f]) for f in fs])
        A = np.zeros((3, 3)); b = np.zeros(3)
        for c, d in zip(Cs, D):
            P = np.eye(3) - np.outer(d, d); A += P; b += P @ c
        X = np.linalg.solve(A, b)
        err = np.array([np.linalg.norm(cams[f].project(X)[0][0] - obs[f]) for f in fs])
        keep = err < a.err
        if keep.all():
            break
        fs = [f for f, k in zip(fs, keep) if k]
        if len(fs) < 4:
            return None
    if not keep.all():
        return None
    D = np.vstack([cams[f].ray(obs[f]) for f in fs])
    ang = float(np.degrees(np.arccos(np.clip((D @ D.T).min(), -1, 1))))
    med = float(np.median(err))
    if ang < a.ang or med > a.med:
        return None
    if any(cams[f].project(X)[1][0] < 0.15 for f in fs):
        return None
    return (X, len(fs), ang, med)


rng, _, st = a.seeds.partition(":")
lo, hi = map(int, rng.split("-"))
out = []
for seed in range(lo, hi + 1, int(st or 10)):
    if T.gray(seed) is None:
        continue
    pts = cv2.goodFeaturesToTrack(T.gray(seed), a.max, 0.003, 6, blockSize=7)
    if pts is None:
        continue
    uv = T.to_big(pts.reshape(-1, 2))
    big = cv2.imread(str(T.FR / f"f{seed:06d}.jpg"))
    k = 0
    for obs in T.track(seed, uv, max_frames=a.span, fb_px=0.8):
        r = {s: tri(obs, *segs[s]) for s in segs}
        if all(v is None for v in r.values()):
            continue
        u, v = obs[seed]
        out.append(dict(obs={f: (float(p[0]), float(p[1])) for f, p in obs.items()}, seed=seed,
                        rgb=tuple(int(c) for c in big[int(round(v)), int(round(u)), ::-1]), **r))
        k += 1
    print(f"f{seed}: {len(uv)} corners -> {k}", flush=True)
pickle.dump(out, open(a.out + ".pkl", "wb"))
print("total", len(out), {k: sum(o[k] is not None for o in out) for k in segs})
both = [o for o in out if o.get("stage") is not None and o.get("stair") is not None]
if both:
    d = np.array([o["stair"][0] - o["stage"][0] for o in both])
    print("stair - stage (m): median", np.median(d, 0).round(3), "MAD", np.median(np.abs(d - np.median(d, 0)), 0).round(3))
