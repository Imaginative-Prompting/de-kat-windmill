"""Horizontal levels in a dense cloud: every floor-like plane, its height, normal and extent, measured in one frame and scale.

  local/venv/bin/python tools/recon/levels.py <fused.ply> --world <world.json> [--world-alt <world.json> ...] [--out levels.json]

<world.json> (tools/recon/world.py) maps the SfM frame to approximate world (used to find 'up' and to name places; the
measurement itself is plane to plane in the cloud's own frame). Points whose normal is within --max-tilt of up are binned by
height; each peak with >= --min-pts points becomes a candidate; a RANSAC plane is fitted to it. Heights are reported along the
MEAN NORMAL of the planes themselves (so a tilt in the world fit cannot leak into a level difference), in metres under each
given world fit's scale, plus each plane's tilt from that fit's up.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from plyio import read_ply


def ransac_plane(p, iters=400, tol=0.01, rng=np.random.default_rng(0)):
    best, best_n = None, -1
    for _ in range(iters):
        s = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        inl = np.abs((p - s[0]) @ n) < tol
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    q = p[best]; c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]
    return n, c, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("--world", required=True)
    ap.add_argument("--world-alt", action="append", default=[])
    ap.add_argument("--max-tilt", type=float, default=15.0)
    ap.add_argument("--bin-m", type=float, default=0.03)
    ap.add_argument("--min-pts", type=int, default=3000)
    ap.add_argument("--tol-m", type=float, default=0.015)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = read_ply(a.ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    N = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64)
    W = json.loads(Path(a.world).read_text())
    s, R, t = W["scale"], np.array(W["R"]), np.array(W["t"])
    Pw = (s * (R @ P.T)).T + t
    Nw = (R @ N.T).T
    flat = np.abs(Nw[:, 2]) > np.cos(np.radians(a.max_tilt))
    z = Pw[flat, 2]
    bins = np.arange(z.min(), z.max() + a.bin_m, a.bin_m)
    h, e = np.histogram(z, bins)
    # peaks: local maxima over +-3 bins with enough points in a +-2 bin window
    cand = []
    for i in range(len(h)):
        lo, hi = max(0, i - 3), min(len(h), i + 4)
        win = h[max(0, i - 2):i + 3].sum()
        if h[i] == h[lo:hi].max() and h[i] > 0 and win >= a.min_pts:
            cand.append(((e[i] + e[i + 1]) / 2, int(win)))
    sel = np.where(flat)[0]
    levels = []
    for zc, n_win in cand:
        idx = sel[np.abs(z - zc) < 2 * a.bin_m + a.tol_m]
        n_sfm, c_sfm, inl = ransac_plane(P[idx], tol=a.tol_m / s)
        nw = R @ n_sfm
        if nw[2] < 0:
            n_sfm, nw = -n_sfm, -nw
        q = Pw[idx[inl]]
        levels.append(dict(z_world=float((s * R @ c_sfm + t)[2]), points=int(inl.sum()),
                           tilt_from_fit_up_deg=float(np.degrees(np.arccos(min(1, nw[2])))),
                           normal_world=nw.tolist(), normal_sfm=n_sfm.tolist(), centre_sfm=c_sfm.tolist(),
                           x_range=[float(np.percentile(q[:, 0], 2)), float(np.percentile(q[:, 0], 98))],
                           y_range=[float(np.percentile(q[:, 1], 2)), float(np.percentile(q[:, 1], 98))],
                           rms_mm=float(np.sqrt(np.mean(((P[idx[inl]] - c_sfm) @ n_sfm) ** 2)) * s * 1000)))
    levels.sort(key=lambda L: -L["z_world"])
    # pairwise drops along the planes' own mean normal, in SfM units, then metres under each fit's scale
    fits = [(Path(a.world).name, s)] + [(Path(f).name, json.loads(Path(f).read_text())["scale"]) for f in a.world_alt]
    pairs = []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            Li, Lj = levels[i], levels[j]
            ni, nj = np.array(Li["normal_sfm"]), np.array(Lj["normal_sfm"])
            nm = ni + nj; nm /= np.linalg.norm(nm)
            d_sfm = float((np.array(Li["centre_sfm"]) - np.array(Lj["centre_sfm"])) @ nm)
            pairs.append(dict(upper=round(Li["z_world"], 3), lower=round(Lj["z_world"], 3),
                              planes_angle_deg=float(np.degrees(np.arccos(np.clip(ni @ nj, -1, 1)))),
                              drop_sfm=d_sfm, drop_m={name: d_sfm * sc for name, sc in fits}))
    out = dict(ply=a.ply, world=a.world, n_points=len(P), n_flat=int(flat.sum()), levels=levels, pairs=pairs,
               histogram=dict(z=[float(x) for x in (e[:-1] + e[1:]) / 2], n=h.tolist()))
    Path(a.out or Path(a.ply).with_suffix(".levels.json")).write_text(json.dumps(out, indent=1) + "\n")
    for L in levels:
        print(f"level z={L['z_world']:.3f} pts={L['points']} tilt={L['tilt_from_fit_up_deg']:.2f} rms={L['rms_mm']:.1f}mm "
              f"x={L['x_range'][0]:.2f}..{L['x_range'][1]:.2f} y={L['y_range'][0]:.2f}..{L['y_range'][1]:.2f}")


if __name__ == "__main__":
    main()
