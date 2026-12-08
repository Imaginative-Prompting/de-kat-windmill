"""What is each far cluster (the structure with no surface of ours within 3 tol)? For each cluster: the two frames where most of
its points were tracked (at least 3 s apart when possible), the frame cropped around them, the points drawn at their OWN tracked
pixels (magenta), and the nearest of our objects drawn as cyan wireframe from the camera. One sheet per cluster.
usage: far_sheet.py <dense.pkl> <cvm-points.npz> <cvm.json> <model.npz> <out-dir> [--n 17]"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("pkl"); ap.add_argument("pts"); ap.add_argument("cvm"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=17)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
P = pickle.load(open(a.pkl, "rb"))
Z = np.load(a.pts); cv = json.load(open(a.cvm)); M = np.load(a.model)
names = list(Z["names"])
rows = C.load()
for k in range(min(a.n, len(cv["far_clusters"]))):
    sel = Z["index"][Z["cluster"] == k]
    owners = Counter(Z["owner"][Z["cluster"] == k].tolist()).most_common(2)
    cnt = Counter()
    for i in sel:
        for f in P[i]["obs"]:
            if f % 2 == 0 and f in rows:
                cnt[f] += 1
    if not cnt:
        continue
    fr = [cnt.most_common(1)[0][0]]
    for f, _ in cnt.most_common():
        if abs(f - fr[0]) >= 50:
            fr.append(f); break
    tiles = []
    for f in fr:
        img = cv2.imread(str(C.FR / f"f{f:06d}.jpg"))
        if img is None:
            continue
        cam = C.Cam(rows[f]); ov = img.copy()
        for oi, _ in owners:
            T = M[names[oi]].reshape(-1, 3)
            uv, dd = cam.project(T); uv = uv.reshape(-1, 3, 2); dd = dd.reshape(-1, 3)
            for t, d3 in zip(uv, dd):
                if (d3 > 0.05).all() and np.abs(t).max() < 2e4:
                    cv2.polylines(ov, [t.astype(np.int32)], True, (255, 255, 0), 2)
        UV = np.array([P[i]["obs"][f] for i in sel if f in P[i]["obs"]])
        for u, v in UV:
            cv2.circle(ov, (int(u), int(v)), 9, (255, 0, 255), -1)
        x0, y0 = np.clip(UV.min(0) - 500, 0, [3839, 2159]).astype(int); x1, y1 = np.clip(UV.max(0) + 500, 0, [3839, 2159]).astype(int)
        L = img[y0:y1, x0:x1]; R = ov[y0:y1, x0:x1]
        s = 560 / max(L.shape[0], 1)
        L = cv2.resize(L, None, fx=s, fy=s); R = cv2.resize(R, None, fx=s, fy=s)
        t = np.hstack([L, np.full((L.shape[0], 6, 3), 30, np.uint8), R])
        cv2.putText(t, f"the f{f} ({rows[f]['time_s']:.1f}s)  {len(UV)} pts", (8, 28), 0, 0.8, (0, 255, 255), 2)
        tiles.append(t)
    if not tiles:
        continue
    w = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((t.shape[0], w - t.shape[1], 3), np.uint8)]) for t in tiles]
    c = cv["far_clusters"][k]
    head = np.zeros((60, w, 3), np.uint8)
    cv2.putText(head, f"F{k}: n {c['n']} centre {c['centre']} p5 {c['p5']} p95 {c['p95']} median {c['median_dist_cm']} cm", (8, 24), 0, 0.6, (255, 255, 255), 1)
    cv2.putText(head, "nearest of ours (cyan): " + ", ".join(names[o] for o, _ in owners), (8, 50), 0, 0.6, (255, 255, 0), 1)
    cv2.imwrite(str(out / f"F{k:02d}.jpg"), np.vstack([head] + tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"F{k}", fr, [names[o] for o, _ in owners])
