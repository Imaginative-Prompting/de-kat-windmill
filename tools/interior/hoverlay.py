"""All rows of one group drawn together, labelled, on the frames (stair world), with chosen model parts as faint wireframe
(model -> stair world by the inventory's yaw). usage: hoverlay.py <inventory.json> <model.npz> <out-stem> <frames> <ids>
<model ids>"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C
from inventory_geom import box_corners, EDGES
inv_p, npz, stem, frames, ids, mids = sys.argv[1:7]
inv = json.load(open(inv_p)); model = np.load(npz); rows = C.load()
yaw = np.radians(inv["world"]["stair_to_stage_yaw_deg"])
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
want = ids.split(","); R = [r for r in inv["rows"] if r["id"] in want]
cols = [(255, 0, 255), (0, 200, 255), (0, 255, 0), (255, 128, 0), (255, 255, 0), (0, 0, 255), (128, 255, 255), (255, 0, 128), (0, 128, 255), (180, 255, 120)]
for f in map(int, frames.split(",")):
    cam = C.Cam(rows[f]); img = cv2.imread(str(C.MAIN / f"local/entry-r13/f4k/f{f:06d}.jpg"))
    for mid in mids.split(","):
        if mid not in model.files:
            continue
        T = model[mid].reshape(-1, 3) @ Rz
        tu, td = cam.project(T); tu = tu.reshape(-1, 3, 2); td = td.reshape(-1, 3)
        for t, dd in zip(tu, td):
            if (dd > 0.05).all() and np.abs(t).max() < 2e4:
                cv2.polylines(img, [t.astype(np.int32)], True, (200, 200, 200), 1)
    for k, r in enumerate(R):
        uv, d = cam.project(box_corners(r["geom"]))
        if (d <= 0.05).any():
            continue
        c = cols[k % len(cols)]
        for i, j in EDGES:
            cv2.line(img, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), c, 6)
        top = uv[np.argmin(uv[:, 1])].astype(int)
        cv2.putText(img, r["id"], (int(top[0]) - 40, int(top[1]) - 14), 0, 2.4, (0, 0, 0), 14)
        cv2.putText(img, r["id"], (int(top[0]) - 40, int(top[1]) - 14), 0, 2.4, c, 5)
    cv2.putText(img, f"the f{f}  boxes = measured rows; grey = model {mids}", (30, 80), 0, 1.6, (255, 255, 255), 4)
    cv2.imwrite(f"{stem}-f{f}.jpg", cv2.resize(img, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88])
