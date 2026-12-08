"""How far apart are the two walk pieces where they see the same surfaces? (v4's join, from the dense points themselves.)

  join_check.py <points.ply with 'piece'> [--out join.json] [--min-conf 0.5]

Sites: flat spots of the drive piece (piece 1; normal from positions) on a 4 cm grid where the stage walk (piece 0) also
has surface. At each site, a 4 cm-radius cylinder along the normal: the median depth of each piece's own points in it; the
offset is stage minus drive. Both sides are medians of what they have there, so neither reads short by offering its
nearest point. Reported as it stands (all sites, per facing axis, per 40 cm cell), as the one shift of the drive piece
that best closes it, and as shift plus turn (Huber, bootstrap over 20 cm cells).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from plyio import read_ply

RADIUS, DEPTH, NEED, COS = 0.04, 0.10, 8, 0.8


def voxel_mean(P, voxel):
    _, inv = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    count = np.bincount(inv)
    return np.stack([np.bincount(inv, P[:, i]) / count for i in range(3)], 1)


def normals(V, k=48):
    """Normal and flatness (smallest / middle spread) of each point's k neighbours; flatness 1 if they are over 8 cm out."""
    tree = cKDTree(V)
    N, flat = np.empty_like(V), np.empty(len(V))
    for a in range(0, len(V), 100000):
        d, j = tree.query(V[a:a + 100000], k=k, workers=1)
        X = V[j] - V[j].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
        N[a:a + 100000] = v[:, :, 0]
        flat[a:a + 100000] = np.where(d[:, -1] < 0.08, w[:, 0] / np.maximum(w[:, 1], 1e-12), 1.0)
    return N, flat


class Piece:
    def __init__(self, V, N):
        self.V, self.N, self.tree = V, N, cKDTree(V)

    def depths(self, sites, n):
        """Median depth along n of this piece's compatible points in each site's cylinder (nan if too few)."""
        out = np.full(len(sites), np.nan)
        near = self.tree.query_ball_point(sites, np.hypot(RADIUS, DEPTH), workers=1)
        for s, idx in enumerate(near):
            if len(idx) < NEED:
                continue
            idx = np.asarray(idx)
            vec = self.V[idx] - sites[s]
            along = vec @ n[s]
            side2 = (vec ** 2).sum(1) - along ** 2
            m = (side2 <= RADIUS ** 2) & (np.abs(along) <= DEPTH) & (np.abs(self.N[idx] @ n[s]) >= COS)
            if m.sum() >= NEED:
                out[s] = np.median(along[m])
        return out


def offsets(stage, drive, sites, n, shift):
    """stage - drive depth at each site, the drive piece moved by shift. (Its points' depths from site - shift are the
    moved points' depths from the site.)"""
    return stage.depths(sites, n) - drive.depths(sites - shift, n)


def huber_shift(r, n, k=0.01):
    w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-9))
    H = (n * w[:, None]).T @ n
    return np.linalg.solve(H, (n * w[:, None]).T @ r), H / w.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("points", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--draws", type=int, default=400)
    a = ap.parse_args()
    d = read_ply(a.points)
    keep = d["confidence"] >= a.min_conf
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)[keep]
    piece = d["piece"][keep]
    A, B = voxel_mean(P[piece == 0], 0.01), voxel_mean(P[piece == 1], 0.01)
    A = A[np.isfinite(cKDTree(B).query(A, k=1, distance_upper_bound=0.20, workers=1)[0])]
    B = B[np.isfinite(cKDTree(A).query(B, k=1, distance_upper_bound=0.20, workers=1)[0])]
    NA, _ = normals(A)
    NB, flat = normals(B)
    stage, drive = Piece(A, NA), Piece(B, NB)
    flat_ok = np.flatnonzero(flat < 0.15)
    _, first = np.unique(np.floor(B[flat_ok] / 0.04).astype(np.int64), axis=0, return_index=True)
    sites, n = B[flat_ok[first]], NB[flat_ok[first]]
    n = n * np.where(n[np.arange(len(n)), np.argmax(np.abs(n), 1)] < 0, -1.0, 1.0)[:, None]   # dominant component positive
    r = offsets(stage, drive, sites, n, np.zeros(3))
    ok = np.isfinite(r)
    sites, n, r = sites[ok], n[ok], r[ok]
    out = dict(sites=int(len(r)), overlap_box=[np.round(sites.min(0), 2).tolist(), np.round(sites.max(0), 2).tolist()],
               as_is=dict(median_abs_cm=round(100 * float(np.median(np.abs(r))), 2),
                          p90_abs_cm=round(100 * float(np.percentile(np.abs(r), 90)), 2),
                          share_over_3cm=round(float((np.abs(r) > 0.03).mean()), 3), facing={}, cells_40cm=[]))
    for ax, name in enumerate("xyz"):
        m = np.abs(n[:, ax]) > COS
        if m.sum() >= 30:
            out["as_is"]["facing"][name] = dict(sites=int(m.sum()), median_cm=round(100 * float(np.median(r[m])), 2),
                                                iqr_cm=[round(100 * float(np.percentile(r[m], q)), 2) for q in (25, 75)])
        cell = np.floor(sites[m] / 0.4).astype(int)
        for c in np.unique(cell, axis=0) if m.any() else []:
            k = (cell == c).all(1)
            if k.sum() >= 12:
                out["as_is"]["cells_40cm"].append(dict(facing=name, centre=np.round((c + 0.5) * 0.4, 1).tolist(),
                                                       sites=int(k.sum()), median_cm=round(100 * float(np.median(r[m][k])), 1)))
    shift = np.zeros(3)
    for _ in range(6):
        rr = offsets(stage, drive, sites, n, shift)
        good = np.isfinite(rr)
        step, H = huber_shift(rr[good], n[good])
        shift = shift + step
        if np.linalg.norm(step) < 1e-4:
            break
    rr = offsets(stage, drive, sites, n, shift)
    good = np.isfinite(rr)
    rng = np.random.default_rng(0)
    cell = np.unique(np.floor(sites[good] / 0.20).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    members = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
    boots = []
    for _ in range(a.draws):
        pick = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        boots.append(shift + huber_shift(rr[good][pick], n[good][pick])[0])
    out["shift"] = dict(drive_by_cm=np.round(100 * shift, 2).tolist(), sd_cm=np.round(100 * np.std(boots, axis=0), 2).tolist(),
                        length_cm=round(100 * float(np.linalg.norm(shift)), 2), cells=len(members),
                        constraint_eigenvalues=np.round(np.linalg.eigvalsh(H), 3).tolist(),
                        median_abs_after_cm=round(100 * float(np.median(np.abs(rr[good]))), 2),
                        p90_abs_after_cm=round(100 * float(np.percentile(np.abs(rr[good]), 90)), 2))
    # shift and turn of the drive piece together: does it also lean against the stage walk?
    centre = sites.mean(0)
    R, t = np.eye(3), np.zeros(3)
    for _ in range(12):
        moved = Piece((B - centre) @ R.T + centre + t, NB @ R.T)
        rr = stage.depths(sites, n) - moved.depths(sites, n)
        good = np.isfinite(rr)
        J = np.concatenate([np.cross(sites[good] - centre, n[good]), n[good]], 1)
        step, H6 = huber_shift(rr[good], J)
        om, dt = step[:3], step[3:]
        th = np.linalg.norm(om)
        if th > 0:
            k = om / th
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R = (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ R
        t = t + dt
        if th < 2e-4 and np.linalg.norm(dt) < 1e-4:
            break
    moved = Piece((B - centre) @ R.T + centre + t, NB @ R.T)
    rr = stage.depths(sites, n) - moved.depths(sites, n)
    good = np.isfinite(rr)
    J = np.concatenate([np.cross(sites[good] - centre, n[good]), n[good]], 1)
    cell = np.unique(np.floor(sites[good] / 0.20).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    members = [np.flatnonzero(cell == c) for c in range(cell.max() + 1)]
    boots = []
    for _ in range(a.draws):
        pick = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        boots.append(huber_shift(rr[good][pick], J[pick])[0])
    rot = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2     # small-angle vector, radians
    out["shift_and_turn"] = dict(about=np.round(centre, 2).tolist(), drive_by_cm=np.round(100 * t, 2).tolist(),
                                 turn_deg_xyz=np.round(np.degrees(rot), 2).tolist(),
                                 turn_sd_deg=np.round(np.degrees(np.std(boots, axis=0)[:3]), 2).tolist(),
                                 shift_sd_cm=np.round(100 * np.std(boots, axis=0)[3:], 2).tolist(),
                                 median_abs_after_cm=round(100 * float(np.median(np.abs(rr[good]))), 2),
                                 p90_abs_after_cm=round(100 * float(np.percentile(np.abs(rr[good]), 90)), 2))
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
