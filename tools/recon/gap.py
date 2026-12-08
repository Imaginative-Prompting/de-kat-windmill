"""Clear width of an opening (a doorway) in the dense cloud, as a scale check.

  local/venv/bin/python tools/recon/gap.py <points.ply> --glb <glb> --part obj:door-flat-2 [--z0 7.10] [--band 0.4,1.6]
      [--depth 0.25] [--out gap.json]

The wall's tangent and normal come from the model part's triangles (horizontal PCA). Dense points within --depth of the
part's plane and between z0+band are projected on the tangent; occupancy in 1 cm bins per 10 cm height slice; the empty run
that contains the part's centre is the opening. Width per slice, median over slices (the jambs are vertical).
"""
import argparse
import json
from pathlib import Path

import numpy as np

import glb as glbio
from plyio import read_ply


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply"); ap.add_argument("--glb", required=True); ap.add_argument("--part", required=True)
    ap.add_argument("--z0", type=float); ap.add_argument("--band", default="0.4,1.6")
    ap.add_argument("--depth", type=float, default=0.25); ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--search", type=float, default=0.8, help="half-width searched each side of the centre (m)")
    ap.add_argument("--out")
    a = ap.parse_args()
    T = glbio.load(a.glb)[a.part].reshape(-1, 3)
    c = T.mean(0)
    xy = T[:, :2] - c[:2]
    w, v = np.linalg.eigh(xy.T @ xy)
    tang = np.r_[v[:, 1], 0]; norm = np.r_[v[:, 0], 0]
    z0 = a.z0 if a.z0 is not None else T[:, 2].min()
    lo, hi = (float(x) for x in a.band.split(","))
    d = read_ply(a.ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    if "confidence" in d:
        P = P[d["confidence"] >= a.min_conf]
    q = P - c
    s, n = q @ tang, q @ norm
    m = (np.abs(n) <= a.depth) & (np.abs(s) <= a.search) & (P[:, 2] >= z0 + lo) & (P[:, 2] <= z0 + hi)
    s, z = s[m], P[m, 2]
    bins = np.arange(-a.search, a.search + 0.01, 0.01)
    rows = []
    for zs in np.arange(z0 + lo, z0 + hi, 0.10):
        k = (z >= zs) & (z < zs + 0.10)
        occ = np.histogram(s[k], bins)[0] > 0
        i0 = np.searchsorted(bins, 0.0) - 1
        if occ[i0]:
            rows.append(dict(z=round(float(zs), 2), points=int(k.sum()), width=None, note="centre occupied"))
            continue
        L = i0
        while L > 0 and not occ[L - 1]:
            L -= 1
        R = i0
        while R < len(occ) - 1 and not occ[R + 1]:
            R += 1
        open_edge = L == 0 or R == len(occ) - 1
        rows.append(dict(z=round(float(zs), 2), points=int(k.sum()), left=float(bins[L]), right=float(bins[R + 1]),
                         width=None if open_edge else float(bins[R + 1] - bins[L])))
    ws = [r["width"] for r in rows if r.get("width")]
    res = dict(ply=a.ply, part=a.part, centre=c.tolist(), tangent=tang.tolist(), z0=z0, points=int(m.sum()),
               width_median_m=float(np.median(ws)) if ws else None, width_spread_m=float(np.ptp(ws)) if ws else None,
               slices=rows, model_part_extent_along_wall_m=float(np.ptp((T - c) @ tang)))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("part", "points", "width_median_m", "width_spread_m",
                                          "model_part_extent_along_wall_m")}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
