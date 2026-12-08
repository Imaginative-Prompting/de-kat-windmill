#!/usr/bin/env python3
"""Share of the measured points round each drive part that have a surface of ours within 5 cm, before and after.

    local/venv/bin/python lanes/drive-r13/tools/drive/within.py --before <glb> --after <glb> [--json <out>]
    (run from 27-windmill)

Points: recon's dense stereo points in true metres (local/recon/2052-door-drive/v4-true/points.ply), above floor 1.
A part's region is the bounding box of each separate piece of its objects in the AFTER build (that is where the thing
stands), 2 cm wider.  The distance is to any surface of the whole build (sampled every few mm), so a part scores only by
explaining what the camera measured there; wall and floor behind a part count for both builds alike.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'tools/recon')
import glb  # noqa: E402
import plyio  # noqa: E402

POINTS = Path('local/recon/2052-door-drive/v4-true/points.ply')
FLOOR1 = 5.25                       # the drive floor's top, plus 3 cm: floor points are not any part's
NEAR = 0.05
PARTS = {
    'group 1: wall things': ['obj:drive-cabinet-1', 'obj:drive-clog-1', 'obj:drive-dustpan-1', 'obj:drive-broom-1',
                             'obj:drive-wall-label-1', 'obj:drive-wall-a4-1', 'obj:drive-exit-arrow-1', 'obj:sign-drive-notice'],
    'group 1: three kegs': ['obj:drive-barrel-10', 'obj:drive-north-trash-barrel-1', 'obj:drive-south-green-barrel-1'],
    'part 4: down-stair guard and rails': ['obj:guardrail-stair-0-1-down', 'obj:stair-0-1-down-rails'],
    'part 5: flat-4 stair and corner fence': ['obj:stair-1-2-flat-4', 'obj:drive-corner-stair-fence'],
    'part 6: chisel frame above floor 1': ['part:kapperij-frame'],
    'part 8: spoorbalk': ['part:spoorbalk'],
    'NW hanging shelf': ['obj:drive-nw-hanging-shelf-1'],
    'SW ropes and their rail': ['obj:drive-sw-ropes-1'],
    'hose pipe and valve': ['obj:drive-hose-pipe-1'],
    'NW keg under the stair': ['obj:drive-nw-barrel-1'],
}
FAR = 0.25                          # distances are capped here for the median


def pieces(tri: np.ndarray):
    """The connected pieces of a triangle soup (triangles sharing a corner), as boxes (lo, hi)."""
    keys = np.round(tri.reshape(-1, 3), 4)
    _, idx = np.unique(keys, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    parent = np.arange(idx.max() + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in idx:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    root = np.array([find(a) for a, _, _ in idx])
    return [(tri[root == r].reshape(-1, 3).min(0), tri[root == r].reshape(-1, 3).max(0)) for r in np.unique(root)]


def sample(tri: np.ndarray, per_m2: float, rng) -> np.ndarray:
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = np.maximum(1, np.ceil(area * per_m2).astype(int))
    i = np.repeat(np.arange(len(tri)), n)
    r = rng.random((len(i), 2))
    s = np.sqrt(r[:, 0])
    b = r[:, 1]
    return (1 - s)[:, None] * tri[i, 0] + (s * (1 - b))[:, None] * tri[i, 1] + (s * b)[:, None] * tri[i, 2]


def surfaces(build: dict, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    keep = []
    for name, v in build.items():
        if 'skyline' in name or 'water' in name:
            continue
        t = v.reshape(-1, 3, 3)
        m = np.all((t.max(1) >= lo) & (t.min(1) <= hi), axis=1)
        if m.any():
            keep.append(t[m])
    return np.concatenate(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--before', required=True, type=Path)
    ap.add_argument('--after', required=True, type=Path)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    before, after = glb.load(str(a.before)), glb.load(str(a.after))
    d = plyio.read_ply(str(POINTS))
    P = np.c_[d['x'], d['y'], d['z']].astype(np.float32)
    P = P[P[:, 2] > FLOOR1]
    rng = np.random.default_rng(13)
    out = {}
    for label, names in PARTS.items():
        missing = [n for n in names if n not in after]
        if missing:
            print(f'{label}: not in the after build: {missing}')
            continue
        boxes = []
        for name in names:
            tri = after[name].reshape(-1, 3, 3)
            if name == 'part:kapperij-frame':
                tri = tri[tri[:, :, 2].min(1) > FLOOR1]
            boxes += pieces(tri)
        inside = np.zeros(len(P), bool)
        for lo, hi in boxes:
            inside |= np.all((P >= lo - 0.02) & (P <= hi + 0.02), axis=1)
        Q = P[inside]
        if len(Q) > 40000:
            Q = Q[rng.choice(len(Q), 40000, replace=False)]
        if not len(Q):
            print(f'{label}: no measured points there')
            continue
        lo, hi = Q.min(0) - FAR, Q.max(0) + FAR
        shares, medians = [], []
        for build in (before, after):
            tree = cKDTree(sample(surfaces(build, lo, hi), 60000.0, rng))
            dist, _ = tree.query(Q, k=1, distance_upper_bound=FAR)
            dist = np.minimum(dist, FAR)
            shares.append(float((dist <= NEAR).mean()))
            medians.append(float(np.median(dist)))
        out[label] = {'points': int(len(Q)), 'before': shares[0], 'after': shares[1],
                      'median_cm_before': round(medians[0] * 100, 1), 'median_cm_after': round(medians[1] * 100, 1)}
        print(f'{label}: {shares[0]:.0%} -> {shares[1]:.0%} of {len(Q)} measured points within 5 cm '
              f'(median {medians[0] * 100:.1f} -> {medians[1] * 100:.1f} cm)')
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({'before': str(a.before), 'after': str(a.after), 'parts': out}, indent=1) + '\n')


if __name__ == '__main__':
    main()
