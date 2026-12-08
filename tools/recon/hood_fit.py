"""Fit the north spindle hood's cloth (blender/props/hood_shape.py) to the dense points: it stood while it was filmed.

    local/venv/bin/python tools/recon/hood_fit.py <points.ply of IMG_2052 in v4> [--check]

Writes blender/props/hood_fit_n.json, the offset (mm) of every grid node from its face's corner chord. Each point on a
face pulls the nodes round it (robust to the stereo's outliers); a smoothness term keeps the cloth soft, and where the
stereo can't say (the bag below 6.13 m, where it saw the clamps under the cloth; the top, under the braces' toes) the
nodes keep hood_shape's own shape. --check only measures the hood as built against the points.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "tools" / "recon")]
from mill import v4                          # noqa: E402
from plyio import read_ply                   # noqa: E402
from props import hood_shape as HS           # noqa: E402

AXIS = np.array([-0.795, 1.765])             # the north spindle (v4), from the square fits
HALF = 0.185 / v4.SCALE
OUT = ROOT / "blender" / "props" / "hood_fit_n.json"
SEEN = {0: (6.13, None), 1: (None, 6.70)}    # the heights the stereo is trusted at, per tier (None: the tier's own)
SMOOTH_U, SMOOTH_Z, KEEP, ROBUST = 1.1, 1.1, 0.02, 0.012


def local_points(path):
    d = read_ply(path)
    p = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= 0.35]
    yaw = math.radians(HS.NORTH["his_face0_deg"])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return np.c_[(p[:, :2] - AXIS) @ rot, p[:, 2]]


def check(points, label):
    verts, faces = HS.build_mesh(HS.NORTH, HALF)[:2]
    v = np.array(verts)
    t = np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(t), 300000, p=area / area.sum())
    u, w = rng.random((2, len(pick)))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    sample = a[pick] + (b[pick] - a[pick]) * u[:, None] + (c[pick] - a[pick]) * w[:, None]
    from scipy.spatial import cKDTree
    r = np.hypot(points[:, 0], points[:, 1])
    band = points[(points[:, 2] > 6.06) & (points[:, 2] < 6.74) & (r < 0.42) & (r > 0.17)]
    dist = cKDTree(sample).query(band)[0] * v4.SCALE
    print(f"{label}: {len(band)} of the points: median {np.median(dist) * 100:.2f} cm, within 1 cm {100 * np.mean(dist <= 0.01):.0f} %, "
          f"2 cm {100 * np.mean(dist <= 0.02):.0f} %, 5 cm {100 * np.mean(dist <= 0.05):.0f} %")


def fit(points):
    hood = dict(HS.NORTH, fit=None)
    face_w = 2 * (HALF + 0.03)
    offsets = {}
    for ti in (0, 1):
        rows = np.array(HS._grid_rows(hood, ti))
        z0, z1 = hood["tiers"][ti][:2]
        lo = SEEN[ti][0] or hood["tiers"][0][1] - 0.008          # above the waist for the upper tier
        hi = SEEN[ti][1] or z1 - 0.062                            # under the tied edge for the lower one
        for k in range(4):
            beta = k * math.pi / 2
            n = np.array([math.cos(beta), math.sin(beta)])
            t = np.array([-math.sin(beta), math.cos(beta)])
            rad, across = points[:, :2] @ n, points[:, :2] @ t
            sel = points[(rad > np.abs(across)) & (rad > HALF) & (rad < 0.42) & (points[:, 2] >= lo) & (points[:, 2] <= hi)]
            u_p = np.empty(len(sel))
            b_p = np.empty(len(sel))
            for m, (x, y, z) in enumerate(sel):
                a = np.array(HS._corner(hood, HALF, ti, (k - 1) % 4, z))
                b = np.array(HS._corner(hood, HALF, ti, k, z))
                u_p[m], b_p[m] = np.linalg.solve(np.c_[b - a, n], np.array([x, y]) - a)
            cols = HS.N_U + 1
            prior = np.array([[HS._prior(hood, ti, k, i / HS.N_U, z, face_w) for i in range(cols)] for z in rows])
            prior[:, 0] = prior[:, -1] = 0.0
            # bilinear weights of each point on the grid, the points within reason of the prior shape
            j0 = np.clip(np.searchsorted(rows, sel[:, 2], side="right") - 1, 0, len(rows) - 2)
            fz = (sel[:, 2] - rows[j0]) / (rows[j0 + 1] - rows[j0])
            i0 = np.clip((u_p * HS.N_U).astype(int), 0, HS.N_U - 1)
            fu = u_p * HS.N_U - i0
            keep = (u_p > 0) & (u_p < 1) & (np.abs(b_p - prior[j0, i0]) < 0.05)
            j0, fz, i0, fu, y = j0[keep], fz[keep], i0[keep], fu[keep], b_p[keep]
            size = len(rows) * cols
            A = np.zeros((len(y), size))
            r = np.arange(len(y))
            for dj, wz in ((0, 1 - fz), (1, fz)):
                for di, wu in ((0, 1 - fu), (1, fu)):
                    A[r, (j0 + dj) * cols + i0 + di] += wz * wu
            # smoothness (second differences across and up), the prior as a weak hold, the corners fixed at 0
            reg = []
            for j in range(len(rows)):
                for i in range(1, cols - 1):
                    row = np.zeros(size)
                    row[j * cols + i - 1], row[j * cols + i], row[j * cols + i + 1] = SMOOTH_U, -2 * SMOOTH_U, SMOOTH_U
                    reg.append(row)
            for j in range(1, len(rows) - 1):
                if any(abs(rows[j] - h) < 1e-9 for h in ([z1 - 0.057] if ti == 0 else [hood["tiers"][0][1] - 0.012, z1 - 0.037])):
                    continue                                    # a hard line: the cloth may break there
                for i in range(cols):
                    row = np.zeros(size)
                    row[(j - 1) * cols + i], row[j * cols + i], row[(j + 1) * cols + i] = SMOOTH_Z, -2 * SMOOTH_Z, SMOOTH_Z
                    reg.append(row)
            reg = np.array(reg)
            seen = np.zeros(size)
            if len(y):
                seen = A.sum(axis=0)
            hold = np.where(seen > 3, KEEP, 1.0)
            fixed = np.zeros(size, bool)
            fixed[0::cols] = fixed[cols - 1::cols] = True
            free = ~fixed
            per_node = max(1.0, len(y) / max(1, free.sum()))
            b = prior.ravel().copy()
            for _ in range(6):                                    # reweighted: stray stereo points count for less
                res = A @ b - y
                w = np.minimum(1.0, ROBUST / np.maximum(np.abs(res), 1e-9)) / per_node
                lhs = (A[:, free] * w[:, None]).T @ A[:, free] + reg[:, free].T @ reg[:, free] + np.diag(hold[free])
                rhs = (A[:, free] * w[:, None]).T @ y + hold[free] * prior.ravel()[free]
                b = np.zeros(size)
                b[free] = np.linalg.solve(lhs, rhs)
            offsets[f"{ti},{k}"] = [[round(float(v) * 1000, 1) for v in row] for row in b.reshape(len(rows), cols)]
            res = np.abs(A @ b - y)
            print(f"tier {ti} face {k}: {len(y):5d} points, median off {np.median(res) * 100 if len(y) else 0:.2f} cm, "
                  f"offsets {b.min() * 1000:+.0f}..{b.max() * 1000:+.0f} mm")
    OUT.write_text(json.dumps({"about": "tools/recon/hood_fit.py: the north hood's cloth fitted to IMG_2052's dense points (v4)",
                               "columns": HS.N_U + 1, "offsets_mm": offsets}) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    pts = local_points(sys.argv[1])
    if "--check" not in sys.argv:
        fit(pts)
        HS.NORTH["fit"] = HS._fit_file(OUT.name)
    check(pts, "north hood as built")
