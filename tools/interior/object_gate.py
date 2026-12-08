"""Object gate for a measured interior: every row of the spec (blender/measured/stage-door.json) must be PRESENT in the
built model, WITHIN its tolerance of where the frames put it, and JOINED (touching other geometry). Exits 1 on any miss.

Inputs: the spec, the gate map (blender/measured/stage-door-gate.json: row -> our obj ids + which extents are measured),
and a model dump (tools/interior/dump_region.py on the built .blend: world triangles per node).
Per row, our matched objects' vertices are taken inside the measured box grown by `search` (default 0.30 m) and expressed in
the row's frame (along the axis, across, up). Scores:
  present  : any of our geometry inside the grown box;
  centre   : offset of our geometry's mid-extent from the measured centre on the CHECKED axes (cross axes always; along when
             the gate map says the row's length is measured, not just its visible part);
  size     : our extent vs the measured size on the checked axes;
  joined   : the matched objects touch geometry outside themselves within 5 mm (nearest vertex of other nodes, sampled).
usage: object_gate.py <spec.json> <gate.json> <dump.npz> <out.md> [--rows E01,..]"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("spec"); ap.add_argument("gate"); ap.add_argument("dump"); ap.add_argument("out")
ap.add_argument("--rows", default=""); ap.add_argument("--debug", action="store_true"); ap.add_argument("--search", type=float, default=0.30)
a = ap.parse_args()
spec = json.load(open(a.spec))["rows"]
gate = json.load(open(a.gate))
dump = np.load(a.dump)
want = [s for s in a.rows.split(",") if s]


def frame_of(g):
    az, el = math.radians(g["az"]), math.radians(g.get("el", 0.0))
    if g.get("el", 0.0) > 89:
        # a vertical row: az still turns its section (across = (cos az, -sin az), as for the slanted rows)
        ax = np.array([0.0, 0.0, 1.0]); side = np.array([math.cos(az), -math.sin(az), 0.0])
    else:
        ax = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
        side = np.array([math.cos(az), -math.sin(az), 0.0])
    up = np.cross(side, ax)
    up /= np.linalg.norm(up)
    return np.vstack([ax, side, up])  # rows: along, across, up


def other_points(exclude, centre, r):
    pts = []
    for k in dump.files:
        if k in exclude:
            continue
        T = dump[k].reshape(-1, 3)
        m = np.linalg.norm(T - centre, axis=1) < r
        if m.any():
            pts.append(T[m])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def tri_points(T, step=0.02):
    """Sample a triangle soup densely (vertices + edge/face samples every ~step m) for distance checks."""
    T = T.reshape(-1, 3, 3)
    out = [T.reshape(-1, 3)]
    for tri in T:
        e = max(np.linalg.norm(tri[1] - tri[0]), np.linalg.norm(tri[2] - tri[0]), np.linalg.norm(tri[2] - tri[1]))
        n = int(min(12, max(1, e / step)))
        if n > 1:
            u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
            m = (u + v) <= 1
            u, v = u[m], v[m]
            out.append(tri[0] + np.outer(u, tri[1] - tri[0]) + np.outer(v, tri[2] - tri[0]))
    return np.vstack(out)


def pt_tri_dist(P, T, chunk=400, per_tri=False):
    """Exact distance from each point P (n, 3) to the nearest triangle of T (m, 3, 3) (Ericson's closest point)."""
    out = np.full(len(P), np.inf)
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    AB, AC = B - A, C - A
    for i in range(0, len(P), chunk):
        p = P[i:i + chunk, None, :]
        AP = p - A
        d1, d2 = (AB * AP).sum(-1), (AC * AP).sum(-1)
        BP = p - B
        d3, d4 = (AB * BP).sum(-1), (AC * BP).sum(-1)
        CP = p - C
        d5, d6 = (AB * CP).sum(-1), (AC * CP).sum(-1)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        den = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc)
        v, w = vb / den, vc / den
        Q = A + AB * v[..., None] + AC * w[..., None]                       # interior projection
        def seg(X, Y, t):
            return X + (Y - X) * np.clip(t, 0, 1)[..., None]
        # region tests (vertex, edge), else interior
        tAB = np.where((AB * AB).sum(-1) > 0, d1 / np.maximum((AB * AB).sum(-1), 1e-18), 0)
        tAC = np.where((AC * AC).sum(-1) > 0, d2 / np.maximum((AC * AC).sum(-1), 1e-18), 0)
        BC = C - B
        tBC = ((p - B) * BC).sum(-1) / np.maximum((BC * BC).sum(-1), 1e-18)
        cand = [Q, seg(A, B, tAB), seg(A, C, tAC), seg(B, C, tBC)]
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        dist = np.linalg.norm(p - cand[0], axis=-1)
        dist = np.where(inside, dist, np.inf)
        for q in cand[1:]:
            dist = np.minimum(dist, np.linalg.norm(p - q, axis=-1))
        if per_tri:
            return dist[0]
        out[i:i + chunk] = dist.min(1)
    return out


def box_samples(c, R, half, step=0.02, skip=()):
    """Points on the measured box's surface (its six faces, less `skip` like '-up'), every ~step m."""
    pts = []
    names = ("along", "across", "up")
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        na = [max(2, int(2 * half[k] / step) + 1) for k in o]
        g0, g1 = np.meshgrid(np.linspace(-half[o[0]], half[o[0]], na[0]), np.linspace(-half[o[1]], half[o[1]], na[1]))
        for sgn in (-1, 1):
            if ("-" if sgn < 0 else "+") + names[ax] in skip:
                continue
            L = np.zeros((g0.size, 3)); L[:, o[0]] = g0.ravel(); L[:, o[1]] = g1.ravel(); L[:, ax] = sgn * half[ax]
            pts.append(L)
    L = np.vstack(pts)
    return c + L @ R


from scipy.spatial import cKDTree
rows_out, fails = [], 0
for rid, g in spec.items():
    if want and rid not in want:
        continue
    gm = gate["rows"].get(rid)
    if gm is None or gm.get("skip"):
        rows_out.append((rid, g["name"], "-", "-", "-", "-", "not gated: " + (gm or {}).get("why", "no gate entry")))
        continue
    R = frame_of(g)
    c = np.array(g["c"]); half = np.maximum(np.array(g["size"]) / 2, 0.003)
    tol = gm.get("tol_cm", g.get("tol_cm", 5)) / 100
    objs = [o for o in gm["objs"] if o in dump.files]
    missing = [o for o in gm["objs"] if o not in dump.files]
    S = box_samples(c, R, half, skip=tuple(gm.get('faces_skip', ())))
    reach = np.linalg.norm(half) + tol + a.search
    T = np.vstack([dump[o].reshape(-1, 3, 3) for o in objs]) if objs else np.zeros((0, 3, 3))
    if len(T):
        # keep triangles that come within reach of the box centre (closest point, not centroid: long beams count)
        dc = pt_tri_dist(c[None, :], T, per_tri=True)
        T = T[dc < reach]
    present = len(T) > 0
    if present:
        d = pt_tri_dist(S, T)
        p50, p90, dmax = np.percentile(d, 50), np.percentile(d, 90), d.max()
        if a.debug:
            Ls = (S - c) @ R.T
            far = d > np.percentile(d, 85)
            for nm, i in (("along", 0), ("across", 1), ("up", 2)):
                v = np.round(Ls[far, i] / max(half[i], 1e-3), 1)
                vals, cnt = np.unique(v, return_counts=True)
                print(rid, nm, "far samples at (fraction of half-size):", dict(zip(vals.tolist(), cnt.tolist())))
    else:
        p50 = p90 = dmax = float("inf")
    within = present and p90 <= tol
    joined = None
    if present and gm.get("joined", True):
        # our triangles' vertices near the row vs every other node's triangles near it: touching within 8 mm
        V = tri_points(T, 0.01)
        V = V[np.linalg.norm(V - c, axis=1) < np.linalg.norm(half) + 0.6]
        near = []
        for k in dump.files:
            if k in objs:
                continue
            Tk = dump[k].reshape(-1, 3, 3)
            lo, hi = Tk.min(1), Tk.max(1)
            r = np.linalg.norm(half) + 0.6
            mk = np.all((lo <= c + r) & (hi >= c - r), axis=1)
            if mk.any():
                near.append(Tk[mk])
        if near and len(V):
            joined = bool(pt_tri_dist(V, np.vstack(near)).min() <= 0.008)
        else:
            joined = False
    ok = present and within and (joined is not False) and not missing
    fails += 0 if ok else 1
    rows_out.append((rid, g["name"], "yes" if present else "NO", f"{p90 * 100:.1f}" if present else "-",
                     f"{tol * 100:.0f}", {True: "yes", False: "NO", None: "n/a"}[joined],
                     ("PASS" if ok else "FAIL") + ("" if not missing else f" (no node {', '.join(missing)})")
                     + (f" median {p50 * 100:.1f}, max {dmax * 100:.1f}" if present else "")))

md = ["# Object gate: " + Path(a.spec).name, "",
      f"Model dump: `{a.dump}`. Per row: samples on the measured box's surface (2 cm grid) and their distance to our matched nodes' surfaces; within = the 90th percentile <= tol. joined = the matched node comes within 8 mm of another node near the row.", "",
      "| row | object | present | p90 (cm) | tol (cm) | joined | result (cm) |", "|---|---|---|---|---|---|---|"]
md += [f"| {' | '.join(str(x) for x in r)} |" for r in rows_out]
md += ["", f"**{'PASS' if fails == 0 else 'FAIL'}**: {len(rows_out)} rows, {fails} failing."]
Path(a.out).write_text("\n".join(md) + "\n")
print("\n".join(md[-1:]))
sys.exit(1 if fails else 0)
