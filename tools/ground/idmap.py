"""Which of OUR objects covers each pixel of the frame, from the solved camera: the model dump's triangles (dump_region.py npz)
clipped to the near plane, projected and rasterised with a z-buffer (perspective-correct depth) into an object-ID and depth image.
Writes per frame <out>/id-f<NNNNNN>.jpg: the frame | the frame tinted by our object under each pixel, every object labelled at
its visible centroid. Also <out>/id-f<NNNNNN>.npz (id image at 960x540 + names) for later block scoring.
usage: idmap.py <model.npz> <out-dir> <frames: a,b,c | a-b:step> [--w 960] [--skip part:floor-0,part:quay]"""
import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("frames")
ap.add_argument("--w", type=int, default=960); ap.add_argument("--skip", default="")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
M = np.load(a.model)
skip = [s for s in a.skip.split(",") if s]
names = [n for n in M.files if not any(n.startswith(s) for s in skip) and n != "Cube"]
TRI = np.concatenate([M[n].reshape(-1, 3, 3) for n in names]).astype(float)
OWN = np.concatenate([np.full(len(M[n]), i) for i, n in enumerate(names)])
rng = np.random.default_rng(3)
PAL = rng.integers(60, 255, (len(names), 3)).astype(np.uint8)
rows = C.load()
frames = []
for spec in a.frames.split(","):
    r, _, st = spec.partition(":")
    lo, _, hi = r.partition("-")
    frames += list(range(int(lo), int(hi or lo) + 1, int(st or 1)))
NEAR = 0.05


def clip_near(P):
    """Sutherland-Hodgman of a camera-space polygon against z >= NEAR."""
    outp = []
    n = len(P)
    for i in range(n):
        A, B = P[i], P[(i + 1) % n]
        ia, ib = A[2] >= NEAR, B[2] >= NEAR
        if ia:
            outp.append(A)
        if ia != ib:
            t = (NEAR - A[2]) / (B[2] - A[2])
            outp.append(A + t * (B - A))
    return outp


for f in frames:
    if f not in rows:
        continue
    cam = C.Cam(rows[f])
    s = a.w / 3840.0
    W, H = a.w, int(round(2160 * s))
    K = cam.K.copy(); K[:2] *= s
    Pc = TRI.reshape(-1, 3) @ cam.R.T + cam.t
    Pc = Pc.reshape(-1, 3, 3)
    z = Pc[:, :, 2]
    vis = (z.max(1) > NEAR)
    # frustum cull (generous)
    with np.errstate(divide="ignore", invalid="ignore"):
        uvn = Pc[:, :, :2] / np.maximum(z, NEAR)[:, :, None]
    u = uvn[:, :, 0] * K[0, 0] + K[0, 2]; v = uvn[:, :, 1] * K[1, 1] + K[1, 2]
    allin_front = z.min(1) > NEAR
    off = allin_front & ((u.max(1) < 0) | (u.min(1) > W) | (v.max(1) < 0) | (v.min(1) > H))
    keep = np.where(vis & ~off)[0]
    idimg = np.full((H, W), -1, np.int32)
    zbuf = np.full((H, W), np.inf)
    for k in keep:
        P = Pc[k]
        poly = list(P) if P[:, 2].min() >= NEAR else clip_near(list(P))
        if len(poly) < 3:
            continue
        Q = np.array(poly)
        uv = Q[:, :2] / Q[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]] - 0.5
        if np.abs(uv).max() > 1e5:
            continue
        for j in range(1, len(Q) - 1):  # fan-triangulate the clipped polygon; z-buffer with perspective-correct depth
            t = uv[[0, j, j + 1]]; iz = 1.0 / Q[[0, j, j + 1], 2]
            x0_, y0_ = np.floor(t.min(0)).astype(int); x1_, y1_ = np.ceil(t.max(0)).astype(int)
            x0_, y0_ = max(x0_, 0), max(y0_, 0); x1_, y1_ = min(x1_, W - 1), min(y1_, H - 1)
            if x1_ < x0_ or y1_ < y0_:
                continue
            den = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
            if abs(den) < 1e-9:
                continue
            yy, xx = np.mgrid[y0_:y1_ + 1, x0_:x1_ + 1]
            l0 = ((t[1, 1] - t[2, 1]) * (xx - t[2, 0]) + (t[2, 0] - t[1, 0]) * (yy - t[2, 1])) / den
            l1 = ((t[2, 1] - t[0, 1]) * (xx - t[2, 0]) + (t[0, 0] - t[2, 0]) * (yy - t[2, 1])) / den
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            zz = 1.0 / (l0 * iz[0] + l1 * iz[1] + l2 * iz[2])
            sub = zbuf[y0_:y1_ + 1, x0_:x1_ + 1]
            win = inside & (zz < sub)
            sub[win] = zz[win]
            idimg[y0_:y1_ + 1, x0_:x1_ + 1][win] = int(OWN[k])
    his = cv2.imread(str(C.FR / f"f{f:06d}.jpg"))
    if his is None:
        his = cv2.imread(str(C.MAIN / f"local/track/{C.CLIP}/frames/f{f:06d}.jpg"))
    his = cv2.resize(his, (W, H), interpolation=cv2.INTER_AREA)
    tint = his.copy()
    m = idimg >= 0
    tint[m] = (0.45 * his[m] + 0.55 * PAL[idimg[m]]).astype(np.uint8)
    # object borders
    edge = np.zeros_like(m)
    edge[:, 1:] |= idimg[:, 1:] != idimg[:, :-1]; edge[1:] |= idimg[1:] != idimg[:-1]
    tint[edge] = (255, 255, 255)
    ids, cnt = np.unique(idimg[m], return_counts=True)
    for i, c in zip(ids, cnt):
        if c < 0.002 * W * H:
            continue
        yy, xx = np.nonzero(idimg == i)
        p = (int(np.median(xx)) - 30, int(np.median(yy)))
        lab = names[i].replace("obj:", "").replace("part:", "P:")
        cv2.putText(tint, lab, p, 0, 0.42, (0, 0, 0), 3); cv2.putText(tint, lab, p, 0, 0.42, (255, 255, 255), 1)
    head = np.zeros((26, 2 * W + 6, 3), np.uint8)
    r = rows[f]
    cv2.putText(head, f"the f{f} {r['time_s']:.2f}s {'RELIABLE' if r.get('reliable') else 'UNRELIABLE'} pos {np.round(cam.C, 2).tolist()} | ours by object (r12 dump)",
                (6, 18), 0, 0.5, (0, 230, 255), 1)
    sheet = np.vstack([head, np.hstack([his, np.full((H, 6, 3), 30, np.uint8), tint])])
    cv2.imwrite(str(out / f"id-f{f:06d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    np.savez_compressed(out / f"id-f{f:06d}.npz", id=idimg.astype(np.int16), depth=zbuf.astype(np.float32), names=np.array(names))
    print(f"f{f}: {len(ids)} objects in view")
