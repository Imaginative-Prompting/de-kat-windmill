"""Pick once, track, triangulate. A point picked at (frame, u, v) in the 4K frame is followed by pyramidal LK
(forward-backward checked, 0.6 px) through the extracted frames on both sides, then triangulated from RELIABLE solved
cameras only (RANSAC on pairs, inliers < 4 px at 4K, refined). Frames step as extracted (every 2nd ordinal here).
API: measure(picks) with picks = {label: (frame, u, v)} -> {label: dict(X, n, med_px, max_px, angle_deg, frames)}"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

FR = C.MAIN / "local/entry-r13/f4k"
SCALE = 0.5  # track at 1920 x 1080
_cache = {}


def gray(n):
    if n not in _cache:
        p = FR / f"f{n:06d}.jpg"
        if not p.exists():
            return None
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        _cache[n] = cv2.resize(im, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        if len(_cache) > 400:
            _cache.pop(next(iter(_cache)))
    return _cache[n]


def to_small(uv):
    return (np.asarray(uv, float) + 0.5) * SCALE - 0.5


def to_big(uv):
    return (np.asarray(uv, float) + 0.5) / SCALE - 0.5


def track(frame, uv, step=2, max_frames=140, fb_px=0.6):
    """Track points (N x 2, 4K px) from frame both ways. Returns {label_index: {frame: uv4k}}."""
    uv = np.atleast_2d(np.asarray(uv, float))
    out = [{frame: uv[i].copy()} for i in range(len(uv))]
    lk = dict(winSize=(31, 31), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    for direction in (+step, -step):
        alive = np.ones(len(uv), bool)
        p = to_small(uv).astype(np.float32).reshape(-1, 1, 2)
        prev, n = gray(frame), frame
        for _ in range(max_frames):
            nxt_n = n + direction
            nxt = gray(nxt_n)
            if nxt is None or not alive.any():
                break
            q, st, _ = cv2.calcOpticalFlowPyrLK(prev, nxt, p, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(nxt, prev, q, None, **lk)
            fb = np.linalg.norm((back - p).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_px) & alive
            h, w = nxt.shape
            qq = q.reshape(-1, 2)
            ok &= (qq[:, 0] > 4) & (qq[:, 0] < w - 5) & (qq[:, 1] > 4) & (qq[:, 1] < h - 5)
            alive = ok
            for i in np.where(ok)[0]:
                out[i][nxt_n] = to_big(qq[i])
            p, prev, n = q, nxt, nxt_n
    return out


def solve(obs, cams_rows, inlier_px=4.0, min_views=3):
    frames = [f for f in obs if f in cams_rows and cams_rows[f].get("reliable")]
    if len(frames) < 2:
        return None
    cs = {f: C.Cam(cams_rows[f]) for f in frames}
    best = None
    # RANSAC over pairs spread in time
    frames.sort()
    cand = [(frames[i], frames[j]) for i in range(len(frames)) for j in range(i + 1, len(frames))]
    rng = np.random.default_rng(0)
    if len(cand) > 300:
        cand = [cand[k] for k in rng.choice(len(cand), 300, replace=False)]
    for a, b in cand:
        X, res, ang = C.triangulate([cs[a], cs[b]], [obs[a], obs[b]])
        if ang < 4:
            continue
        errs = {f: np.linalg.norm(cs[f].project(X)[0][0] - obs[f]) for f in frames if cs[f].project(X)[1][0] > 0.1}
        inl = [f for f, e in errs.items() if e < inlier_px]
        if best is None or len(inl) > len(best):
            best = inl
    if not best or len(best) < min_views:
        return None
    X, res, ang = C.triangulate([cs[f] for f in best], [obs[f] for f in best])
    # covariance-ish: spread from leave-one-out is cheap enough for small n
    return dict(X=[round(float(v), 4) for v in X], n=len(best), med_px=round(float(np.median(res)), 2),
                max_px=round(float(res.max()), 2), angle_deg=round(float(ang), 1), frames=[min(best), max(best)],
                tracked=len(obs))


def measure(picks, cams_rows=None, fb_px=0.8):
    """picks: {label: [f, u, v] or [[f, u, v], [f2, u2, v2], ...]}; several picks of one point merge their tracks
    (a pick's own frame always wins over a tracked estimate)."""
    cams_rows = cams_rows or C.load()
    out = {}
    for label, pk in picks.items():
        pk = [pk] if not isinstance(pk[0], (list, tuple)) else pk
        obs = {}
        for f, u, v in pk:
            for fr, uv in track(f, [(u, v)], fb_px=fb_px)[0].items():
                obs.setdefault(fr, uv)
        for f, u, v in pk:
            obs[f] = np.array([u, v], float)
        r = solve(obs, cams_rows) or dict(X=None, tracked=len(obs), frames=[min(obs), max(obs)])
        r["weak"] = r.get("X") is None or r["angle_deg"] < 6
        r["pick"] = pk
        out[label] = r
    return out


if __name__ == "__main__":
    picks = json.loads(Path(sys.argv[1]).read_text())
    res = measure(picks)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(k, r)
