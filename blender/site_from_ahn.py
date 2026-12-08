#!/usr/bin/env python3
"""Trace the land outline round De Kat from the AHN DSM and print it for blender/dimensions.json (site.land_polygon).

    python3 blender/site_from_ahn.py local/sources/ahn/dsm_05m_wide.tif --origin 116313.0 498741.5 \
        --x0 116163 --y1 498821 [--write]

The DSM has no returns on water: no-data cells connected to the west edge of the tile are the Zaan. The land is the
largest piece of everything else; its outline is traced (marching squares on the 0.5 m grid), simplified to 0.4 m and
cropped to the model's ground extent. --write puts it into dimensions.json (site.land_polygon), leaving every other
key alone.
"""
import argparse
import json
import math
import os
from collections import deque

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def water_mask(a):
    nod = (a > 1e30) | (a < -1.5)
    H, W = a.shape
    water = np.zeros_like(nod)
    q = deque()
    for r in range(H):
        if nod[r, 0]:
            water[r, 0] = True
            q.append((r, 0))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and nod[rr, cc] and not water[rr, cc]:
                water[rr, cc] = True
                q.append((rr, cc))
    return water


def largest_component(mask):
    H, W = mask.shape
    lab = np.zeros(mask.shape, dtype=np.int32)
    best, best_n, n = 0, 0, 0
    for r in range(H):
        for c in range(W):
            if mask[r, c] and not lab[r, c]:
                n += 1
                cnt = 0
                q = deque([(r, c)])
                lab[r, c] = n
                while q:
                    y, x = q.popleft()
                    cnt += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        yy, xx = y + dy, x + dx
                        if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                            lab[yy, xx] = n
                            q.append((yy, xx))
                if cnt > best_n:
                    best, best_n = n, cnt
    return lab == best


def boundary(mask):
    """Outer boundary of a 4-connected region as a closed list of grid-corner points (row, col), following cell edges."""
    H, W = mask.shape
    m = np.zeros((H + 2, W + 2), dtype=bool)
    m[1:-1, 1:-1] = mask
    # directed edges with the region on the left
    edges = {}
    for r in range(H + 2):
        for c in range(W + 2):
            if not m[r, c]:
                continue
            if not m[r - 1, c]:
                edges[(r, c + 1)] = (r, c)          # top edge, right to left
            if not m[r + 1, c]:
                edges[(r + 1, c)] = (r + 1, c + 1)  # bottom edge, left to right
            if not m[r, c - 1]:
                edges[(r, c)] = (r + 1, c)          # left edge, top to bottom
            if not m[r, c + 1]:
                edges[(r + 1, c + 1)] = (r, c + 1)  # right edge, bottom to top
    # follow the loop with the most points (the outer boundary)
    loops, seen = [], set()
    for start in list(edges):
        if start in seen:
            continue
        loop, p = [], start
        while p not in seen and p in edges:
            seen.add(p)
            loop.append(p)
            p = edges[p]
        loops.append(loop)
    return max(loops, key=len)


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1])
    ab = b - a
    L = np.hypot(*ab) or 1e-9
    d = [abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / L for p in pts[1:-1]]
    i = int(np.argmax(d)) + 1
    if d[i - 1] > eps:
        return rdp(pts[:i + 1], eps)[:-1] + rdp(pts[i:], eps)
    return [pts[0], pts[-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dsm')
    ap.add_argument('--origin', nargs=2, type=float, required=True)
    ap.add_argument('--x0', type=float, required=True, help='RD x of the tile\'s west edge')
    ap.add_argument('--y1', type=float, required=True, help='RD y of the tile\'s north edge')
    ap.add_argument('--extent', type=float, default=60.0)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    dsm = np.array(Image.open(a.dsm), dtype=np.float32)
    land = largest_component(~water_mask(dsm))
    loop = boundary(land)
    cx, cy = a.origin
    pts = [(a.x0 + (c - 1) * 0.5 - cx, a.y1 - (r - 1) * 0.5 - cy) for r, c in loop]  # padded corner -> RD
    # simplify the closed loop as two open halves, split at the point farthest from the first
    k = max(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]))
    pts = rdp(pts[:k + 1], 0.4)[:-1] + rdp(pts[k:] + [pts[0]], 0.4)[:-1]
    # crop to the ground extent (clip the polygon to a square)
    e = a.extent

    def clip(poly, inside, inter):
        out = []
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            if inside(q):
                if not inside(p):
                    out.append(inter(p, q))
                out.append(q)
            elif inside(p):
                out.append(inter(p, q))
        return out

    for axis, sgn in ((0, 1), (0, -1), (1, 1), (1, -1)):
        def inside(p, axis=axis, sgn=sgn):
            return sgn * p[axis] <= e

        def inter(p, q, axis=axis, sgn=sgn):
            t = (sgn * e - p[axis]) / (q[axis] - p[axis])
            return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        pts = clip(pts, inside, inter)
    pts = [(round(x, 2), round(y, 2)) for x, y in pts]
    area = 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    print(f'land polygon: {len(pts)} points, {abs(area):.0f} m2 inside +-{e:.0f} m')
    if a.write:
        p = os.path.join(HERE, 'dimensions.json')
        d = json.load(open(p))
        d['dims']['site.land_polygon'] = {
            'value': [list(q) for q in pts], 'unit': 'm (x, y), the land inside the ground extent', 'source': 'ahn',
            'confidence': 'measured',
            'method': ('AHN DSM 0.5 m (local/sources/ahn/dsm_05m_wide.tif, RD 116163-116373 x 498621-498821): no-data cells '
                       'connected to the tile\'s west edge are the Zaan; the land is the largest remaining piece, traced on '
                       'the grid and simplified to 0.4 m by blender/site_from_ahn.py. The mill and its yard stand on a spit '
                       'into the river: the water reaches the dyke (x ~ +18 m) south and north of it.')}
        with open(p, 'w') as f:
            f.write(json.dumps(d, indent=2, ensure_ascii=False) + '\n')
        print('wrote site.land_polygon')


if __name__ == '__main__':
    main()
