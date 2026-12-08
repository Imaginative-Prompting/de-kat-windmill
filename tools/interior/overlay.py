"""The built model's own edges drawn on the frames: the check that every piece stands where the video shows it.

usage: overlay.py <dump.npz> <out.jpg> --frames 640,660 --objs obj:landing-stage-door,... [--crop x0,y0,x1,y1]
                  [--scale 0.5] [--stack h|v] [--outline objs] [--spec blender/measured/stage-door.json]
                  [--frames-dir DIR]

The frame is undistorted (so the model projects through a plain pinhole), the model is converted to the measurement
world the camera was solved in (the inverse of the spec's v4_to_model: scale, shift and heading), and a depth buffer of the
whole dump hides the edges that something in the model covers. Edges: borders and creases sharper than 30 degrees. Each
row of the result is the frame alone, then the same frame with the edges (one Okabe-Ito colour per object)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import cams as C

LANE = Path(__file__).resolve().parents[2]
COLOURS = [(0, 159, 230), (233, 180, 86), (66, 228, 240), (167, 121, 204), (0, 94, 213), (115, 158, 0), (178, 114, 0),
           (255, 255, 255)]           # Okabe-Ito, BGR
NEAR = 0.05


def edge_faces(T):
    """A triangle soup's edges, welded at 0.5 mm: {key: [(face, a, b)]}, and the unit face normals."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-12)[:, None]
    keys = np.round(T * 2000).astype(np.int64)
    edges = {}
    for i in range(len(T)):
        if ln[i] < 1e-10:
            continue
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ka, kb = tuple(keys[i, a]), tuple(keys[i, b])
            key = (ka, kb) if ka < kb else (kb, ka)
            edges.setdefault(key, []).append((i, T[i, a], T[i, b]))
    return edges, n


def silhouettes(T, eye):
    """The edges where a smooth surface turns out of sight as seen from eye: [(a, b)]."""
    edges, n = edge_faces(T)
    facing = np.einsum("ij,ij->i", n, eye - T[:, 0]) > 0
    return [(uses[0][1], uses[0][2]) for uses in edges.values()
            if any(facing[u[0]] != facing[uses[0][0]] for u in uses[1:])]


def feature_edges(T, crease_deg=30.0):
    """Borders and creases of a triangle soup: [(a, b)] in model metres."""
    edges, n = edge_faces(T)
    out = []
    cos_c = np.cos(np.radians(crease_deg))
    for uses in edges.values():
        faces = [u[0] for u in uses]
        if len(faces) == 1 or min(abs(n[faces[0]] @ n[f]) for f in faces[1:]) < cos_c:
            out.append((uses[0][1], uses[0][2]))
    return out


def clip_near(tri_cam):
    """A camera-space triangle clipped to z >= NEAR: a list of triangles."""
    inside = [p for p in tri_cam if p[2] >= NEAR]
    if len(inside) == 3:
        return [tri_cam]
    if not inside:
        return []
    poly = []
    for i in range(3):
        p, q = tri_cam[i], tri_cam[(i + 1) % 3]
        if p[2] >= NEAR:
            poly.append(p)
        if (p[2] >= NEAR) != (q[2] >= NEAR):
            t = (NEAR - p[2]) / (q[2] - p[2])
            poly.append(p + (q - p) * t)
    return [np.array([poly[0], poly[i], poly[i + 1]]) for i in range(1, len(poly) - 1)]


def depth_buffer(T_cam, K, w, h):
    """1/z per pixel (0 = nothing) of camera-space triangles."""
    inv = np.zeros((h, w), np.float32)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zs = T_cam[:, :, 2]
    front = zs.max(1) >= NEAR
    for tri in T_cam[front]:
        for t in clip_near(tri):
            z = t[:, 2]
            u = fx * t[:, 0] / z + cx
            v = fy * t[:, 1] / z + cy
            x0, x1 = max(int(np.floor(u.min())), 0), min(int(np.ceil(u.max())), w - 1)
            y0, y1 = max(int(np.floor(v.min())), 0), min(int(np.ceil(v.max())), h - 1)
            if x1 < x0 or y1 < y0:
                continue
            den = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
            if abs(den) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            a = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / den
            b = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / den
            c = 1 - a - b
            m = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            if not m.any():
                continue
            iz = a / z[0] + b / z[1] + c / z[2]
            sub = inv[y0:y1 + 1, x0:x1 + 1]
            np.maximum(sub, np.where(m, iz, 0).astype(np.float32), out=sub)
    return inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("out")
    ap.add_argument("--frames", required=True); ap.add_argument("--objs", required=True)
    ap.add_argument("--crop", default=""); ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--stack", default="v"); ap.add_argument("--spec", default=str(LANE / "blender/measured/stage-door.json"))
    ap.add_argument("--cameras", default=str(C.MAIN / "local/track/2052/world-candidate-r13-v4/cameras.json"))
    ap.add_argument("--frames-dir", default=str(C.MAIN / "local/entry-r13/f4k"))
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--ignore", default="", help="nodes left out of the hiding (another lane's misplaced part)")
    ap.add_argument("--outline", default="", help="objects whose silhouettes are drawn too (rounded surfaces)")
    a = ap.parse_args()
    conv = json.load(open(a.spec))["v4_to_model"]
    scale, v0, m0 = conv["scale"], np.array(conv["v4"]), np.array(conv["model"])
    h = np.radians(conv.get("heading_deg", 0.0))          # model = M + scale (v4 - V) @ turn.T (truemetres.py)
    turn = np.array([[np.cos(h), np.sin(h), 0.0], [-np.sin(h), np.cos(h), 0.0], [0.0, 0.0, 1.0]])
    dump = np.load(a.dump)
    to_v4 = lambda X: v0 + (np.asarray(X, float) - m0) @ turn / scale
    ignore = set(a.ignore.split(","))
    everything = to_v4(np.vstack([dump[k] for k in dump.files if k not in ignore]).reshape(-1, 3, 3))
    names = a.objs.split(",")
    missing = [n for n in names if n not in dump.files]
    if missing:
        raise SystemExit(f"not in the dump: {missing}")
    edges = {n: [(to_v4(p), to_v4(q)) for p, q in feature_edges(dump[n].reshape(-1, 3, 3).astype(float))] for n in names}
    cams = C.load(path=a.cameras)
    rows = []
    for f in (int(s) for s in a.frames.split(",")):
        cam = C.Cam(cams[f])
        img = cv2.imread(str(Path(a.frames_dir) / f"f{f:06d}.jpg"))
        if img is None:
            raise SystemExit(f"no frame {f} in {a.frames_dir}")
        img = cv2.undistort(img, cam.K, cam.dist)
        if a.gamma != 1.0:
            img = (255 * (img / 255.0) ** a.gamma).astype(np.uint8)
        H, W = img.shape[:2]
        half = np.diag([0.5, 0.5, 1.0]) @ cam.K
        inv = depth_buffer(everything @ cam.R.T + cam.t, half, W // 2, H // 2)
        inv = cv2.erode(inv, np.ones((3, 3), np.uint8))       # lenient by a pixel: an edge lies on its own faces
        over = img.copy()
        drawn = []
        for k, n in enumerate(names):
            col = COLOURS[k % len(COLOURS)]
            sil = silhouettes(to_v4(dump[n].reshape(-1, 3, 3).astype(float)), cam.C) if n in a.outline.split(",") else []
            for p, q in edges[n] + sil:
                P, Q = p @ cam.R.T + cam.t, q @ cam.R.T + cam.t
                if max(P[2], Q[2]) < NEAR:
                    continue
                if min(P[2], Q[2]) < NEAR:
                    t = (NEAR - P[2]) / (Q[2] - P[2])
                    if P[2] < NEAR:
                        P = P + (Q - P) * t
                    else:
                        Q = P + (Q - P) * t
                up, uq = cam.K @ P / P[2], cam.K @ Q / Q[2]
                steps = int(min(400, max(2, np.hypot(*(uq - up)[:2]) / 3)))
                s = np.linspace(0, 1, steps + 1)
                X = P + s[:, None] * (Q - P)
                uv = (X @ cam.K.T)[:, :2] / X[:, 2:3]
                ix = (uv[:, 0] / 2).astype(int)
                iy = (uv[:, 1] / 2).astype(int)
                on = (ix >= 0) & (iy >= 0) & (ix < W // 2) & (iy < H // 2)
                vis = np.zeros(len(s), bool)
                vis[on] = 1.0 / X[on, 2] >= inv[iy[on], ix[on]] * 0.99 - 0.001
                for i in range(len(s) - 1):
                    if vis[i] and vis[i + 1]:
                        cv2.line(over, tuple(np.int32(uv[i])), tuple(np.int32(uv[i + 1])), col, 3, cv2.LINE_AA)
                        drawn.append(uv[i])
        if a.crop:
            x0, y0, x1, y1 = map(int, a.crop.split(","))
        elif drawn:
            d = np.array(drawn)
            x0, y0 = np.maximum(d.min(0) - 120, 0).astype(int)
            x1, y1 = np.minimum(d.max(0) + 120, [W, H]).astype(int)
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        tile = [cv2.resize(t[y0:y1, x0:x1], None, fx=a.scale, fy=a.scale) for t in (img, over)]
        pair = np.hstack([tile[0], np.full((tile[0].shape[0], 8, 3), 255, np.uint8), tile[1]])
        cv2.putText(pair, f"f{f}  [{x0},{y0},{x1},{y1}]", (12, 44), 0, 1.1, (0, 0, 0), 6)
        cv2.putText(pair, f"f{f}  [{x0},{y0},{x1},{y1}]", (12, 44), 0, 1.1, (255, 255, 255), 2)
        rows.append(pair)
    if a.stack == "h":
        h = max(r.shape[0] for r in rows)
        out = np.hstack([cv2.copyMakeBorder(r, 0, h - r.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255,) * 3) for r in rows])
    else:
        w = max(r.shape[1] for r in rows)
        out = np.vstack([cv2.copyMakeBorder(r, 0, 10, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3) for r in rows])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(a.out, out.shape, {n: len(edges[n]) for n in names})


if __name__ == "__main__":
    main()
