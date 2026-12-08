"""Re-solve the UNRELIABLE doorway / descent cameras by PnP on points already triangulated from reliable cameras of one
certified segment (dense2 tracks that reach into the frame). Intrinsics and distortion are the clip's measured ones
(not re-fitted). solvePnPRansac (2.5 px) then LM refinement on the inliers; a pose is kept only with >= 25 inliers spread
over >= 3 of 4 image quadrants and median reprojection <= 1.5 px. Writes local/entry-r13/resolve-<seg>.json beside (never
over) the certified cameras.json: {frame: {rvec, tvec, pos, inliers, med_px, quadrants}}.
usage: resolve.py <stretch.pkl> <seg stair|stage> <a-b> [--step 2]"""
import argparse
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
ap = argparse.ArgumentParser()
ap.add_argument("cloud"); ap.add_argument("seg"); ap.add_argument("range")
ap.add_argument("--step", type=int, default=2)
a = ap.parse_args()
pts = pickle.load(open(a.cloud, "rb"))
rows = C.load()
lo, hi = map(int, a.range.split("-"))
out = {}
for f in range(lo, hi + 1, a.step):
    r = rows.get(f)
    if r is None:
        continue
    cam = C.Cam(r)
    P3, P2 = [], []
    for o in pts:
        s = o[a.seg]
        if s is not None and f in o["obs"]:
            P3.append(s[0]); P2.append(o["obs"][f])
    if len(P3) < 25:
        print(f"f{f}: {len(P3)} points, skipped"); continue
    P3 = np.array(P3, np.float64); P2 = np.array(P2, np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(P3, P2, cam.K, cam.dist, reprojectionError=2.5, iterationsCount=2000,
                                         confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 25:
        print(f"f{f}: PnP failed ({len(P3)} points)"); continue
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(P3[inl], P2[inl], cam.K, cam.dist, rv, tv)
    pr = cv2.projectPoints(P3[inl], rv, tv, cam.K, cam.dist)[0].reshape(-1, 2)
    e = np.linalg.norm(pr - P2[inl], axis=1)
    q = len({(int(u > 1920), int(v > 1080)) for u, v in P2[inl]})
    R = cv2.Rodrigues(rv)[0]; pos = (-R.T @ tv.ravel())
    keep = len(inl) >= 25 and q >= 3 and np.median(e) <= 1.5
    print(f"f{f}: {len(inl)}/{len(P3)} inliers, med {np.median(e):.2f} px, quads {q}, pos {np.round(pos, 3)}, "
          f"certified-file pos {np.round(r['pos'], 3)} {'KEEP' if keep else 'drop'}")
    if keep:
        out[f] = dict(rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist(), pos=pos.tolist(), inliers=int(len(inl)),
                      med_px=float(np.median(e)), quadrants=q)
p = C.MAIN / f"local/entry-r13/resolve-{a.seg}.json"
old = json.loads(p.read_text()) if p.exists() else {}
old.update({str(k): v for k, v in out.items()})
p.write_text(json.dumps(old, indent=1))
print("kept", len(out), "->", p)
