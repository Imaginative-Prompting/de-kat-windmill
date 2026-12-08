"""Measure an object from the cloud: the points whose OWN tracked pixel in a given frame lies inside a polygon (one or
more (frame, polygon) views; a point must fall inside every view's polygon where it was tracked into that frame, and in
at least one). Prints n, the median, the principal axis (az/elevation), and 2-98 percentile extents along the principal
axes and along world X/Y/Z. API: measure(cloud, views, seg='stair', depth=None) -> dict."""
import json
import pickle
import sys
import numpy as np
import cv2


def inside(poly, uv):
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(uv[0]), float(uv[1])), False) >= 0


def measure(pts, views, seg="stair", zr=None, keep_ids=False):
    sel, ids = [], []
    for i, o in enumerate(pts):
        s = o[seg]
        if s is None:
            continue
        hit = False; ok = True
        for f, poly in views:
            if f in o["obs"]:
                if inside(poly, o["obs"][f]):
                    hit = True
                else:
                    ok = False
        if hit and ok and (zr is None or zr[0] <= s[0][2] <= zr[1]):
            sel.append(s[0]); ids.append(i)
    X = np.array(sel)
    if len(X) < 3:
        return dict(n=len(X))
    med = np.median(X, 0)
    # robust: drop points > 3 MAD (per-axis, at least 3 cm) from the median
    mad = np.maximum(np.median(np.abs(X - med), 0) * 1.4826, 0.03)
    m = np.all(np.abs(X - med) < 4 * mad, 1)
    X = X[m]; ids = [i for i, k in zip(ids, m) if k]
    c = X.mean(0)
    U, S, Vt = np.linalg.svd(X - c, full_matrices=False)
    ax = Vt[0] if Vt[0][np.argmax(np.abs(Vt[0]))] > 0 else -Vt[0]
    proj = (X - c) @ Vt.T
    ext = np.percentile(proj, 98, 0) - np.percentile(proj, 2, 0)
    az = (np.degrees(np.arctan2(ax[0], ax[1])) + 360) % 360
    el = np.degrees(np.arcsin(np.clip(ax[2], -1, 1)))
    r = dict(n=int(len(X)), median=np.round(np.median(X, 0), 3).tolist(), mean=np.round(c, 3).tolist(),
             axis_az_deg=round(float(az), 1), axis_el_deg=round(float(el), 1),
             ext_pca_m=np.round(ext, 3).tolist(),
             p2=np.round(np.percentile(X, 2, 0), 3).tolist(), p98=np.round(np.percentile(X, 98, 0), 3).tolist())
    if keep_ids:
        r["ids"] = ids; r["X"] = X
    return r


if __name__ == "__main__":
    pts = pickle.load(open(sys.argv[1], "rb"))
    spec = json.load(open(sys.argv[2]))
    for name, s in spec.items():
        views = [(v[0], np.array(v[1], float).reshape(-1, 2)) for v in s["views"]]
        r = measure(pts, views, s.get("seg", "stair"), s.get("z"))
        print(name, json.dumps(r))
