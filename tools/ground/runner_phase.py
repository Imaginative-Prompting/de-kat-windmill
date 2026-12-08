"""The edge runners' phase in the frames (the mill was running): for each frame, our runner assembly (runners, frame, sweeps
of the bed) is turned about the measured spindle axis by every candidate angle, its silhouette outline drawn from the solved
camera, and scored against the frame's edges (chamfer: mean distance of our outline pixels to the nearest Canny edge, at
960 px). The best angle per frame, with the score curve's second-best minimum at least 20 deg away as a confidence margin.
Angles are the INNER runner's compass azimuth about the spindle (clockwise from north, seen from above).
usage: runner_phase.py <model.npz> <out.json> <frames a-b:step> [--axis 0.695,-1.678] [--sheet out.jpg] [--img pattern{f}]
Validation picks (contact point on the bed plane z 1.30, by hand, 5 Dec): f840 51.0 deg (r 0.507), f870 108.3 deg (r 0.504)."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("frames")
ap.add_argument("--axis", default="0.695,-1.678"); ap.add_argument("--step", type=float, default=3.0)
ap.add_argument("--sheet", default=""); ap.add_argument("--img", default="", help="image path pattern with {f}, e.g. our renders; default the 4K frames"); ap.add_argument("--w", type=int, default=960)
a = ap.parse_args()
AX = np.array([float(v) for v in a.axis.split(",")])
M = np.load(a.model)
PARTS = ["part:runner-s-1", "part:runner-s-2", "part:runner-frame-s"]
INNER = "part:runner-s-1"
T = {p: M[p].reshape(-1, 3, 3).astype(float) for p in PARTS}
c_in = (T[INNER].reshape(-1, 3).min(0) + T[INNER].reshape(-1, 3).max(0)) / 2
AZ0 = np.degrees(np.arctan2(c_in[0] - AX[0], c_in[1] - AX[1])) % 360  # the inner runner's azimuth as dumped
# the dump's own spindle is at the model's axis; rotate about the MODEL spindle, then shift to the measured axis
MAX = np.array([0.7255, -1.6650])
ALL = np.concatenate([T[p] for p in PARTS])
rows = C.load()
frames = []
for spec in a.frames.split(","):
    r, _, st = spec.partition(":")
    lo, _, hi = r.partition("-")
    frames += list(range(int(lo), int(hi or lo) + 1, int(st or 1)))


def outline(cam, tris, W, H, K):
    Pc = tris.reshape(-1, 3) @ cam.R.T + cam.t
    z = Pc[:, 2]
    if (z <= 0.05).any():
        keep = (Pc.reshape(-1, 3, 3)[:, :, 2] > 0.05).all(1)
        Pc = Pc.reshape(-1, 3, 3)[keep].reshape(-1, 3); z = Pc[:, 2]
    uv = Pc[:, :2] / z[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    mask = np.zeros((H, W), np.uint8)
    pts = np.round(uv.reshape(-1, 3, 2) * 4).astype(np.int32)
    ok = np.abs(uv.reshape(-1, 3, 2)).max((1, 2)) < 2e4
    for t in pts[ok]:
        cv2.fillConvexPoly(mask, t, 255, shift=2)
    return mask


res = {}
sheet_tiles = []
for f in frames:
    ip = Path(a.img.format(f=f)) if a.img else C.FR / f"f{f:06d}.jpg"
    if f not in rows or not ip.exists():
        continue
    cam = C.Cam(rows[f])
    s = a.w / 3840.0; W, H = a.w, int(round(2160 * s))
    K = cam.K.copy(); K[:2] *= s
    img = cv2.resize(cv2.imread(str(ip)), (W, H), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    ed = cv2.Canny(g, 40, 110)
    dt = cv2.distanceTransform(255 - ed, cv2.DIST_L2, 3)
    scores = []
    angs = np.arange(0, 360, a.step)
    for ang in angs:
        th = np.radians(ang - AZ0)  # compass rotation clockwise
        R = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
        P = (ALL.reshape(-1, 3) - [MAX[0], MAX[1], 0]) @ R.T + [AX[0], AX[1], 0]
        m = outline(cam, P, W, H, K)
        if m.sum() < 255 * 400:
            scores.append(np.inf); continue
        bd = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        bd[:2] = bd[-2:] = False; bd[:, :2] = bd[:, -2:] = False
        if bd.sum() < 200:
            scores.append(np.inf); continue
        scores.append(float(np.mean(np.minimum(dt[bd], 25))))
    scores = np.array(scores)
    if not np.isfinite(scores).any():
        continue
    i = int(np.nanargmin(scores)); best = float(angs[i])
    far = np.abs(((angs - best) + 180) % 360 - 180) >= 20
    second = float(np.min(scores[far])) if far.any() else np.inf
    res[f] = dict(frame=f, time_s=rows[f]["time_s"], reliable=bool(rows[f].get("reliable")), inner_az_deg=best,
                  chamfer_px=round(scores[i], 2), margin_px=round(second - scores[i], 2),
                  sharpness=rows[f].get("sharpness"))
    print(f"f{f} {rows[f]['time_s']:.2f}s best {best:.0f} deg chamfer {scores[i]:.2f} margin {second - scores[i]:.2f}", flush=True)
    if a.sheet:
        th = np.radians(best - AZ0)
        R = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]])
        P = (ALL.reshape(-1, 3) - [MAX[0], MAX[1], 0]) @ R.T + [AX[0], AX[1], 0]
        m = outline(cam, P, W, H, K)
        bd = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        t = img.copy(); t[bd] = (255, 0, 255)
        cv2.putText(t, f"f{f} inner {best:.0f} deg ch {scores[i]:.1f} mg {second - scores[i]:.1f}", (8, 24), 0, 0.7, (0, 255, 255), 2)
        sheet_tiles.append(cv2.resize(t, (480, 270)))
json.dump(dict(axis=AX.tolist(), dump_inner_az_deg=round(float(AZ0), 1), step_deg=a.step, frames=list(res.values())),
          open(a.out, "w"), indent=1)
if a.sheet and sheet_tiles:
    while len(sheet_tiles) % 4:
        sheet_tiles.append(np.zeros_like(sheet_tiles[0]))
    rows_ = [np.hstack(sheet_tiles[i:i + 4]) for i in range(0, len(sheet_tiles), 4)]
    cv2.imwrite(a.sheet, np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 85])
