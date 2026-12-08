"""Sample the orientation-conditioned Euclidean distance transform at visible model edges."""

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

TOL_DEG = 15.0


@njit
def contour_angles(ids, ys, xs):
    """Tangent of a local same-object contour. Skip junctions with no single resolved direction."""
    angles = np.full(len(xs), np.nan)
    h, w = ids.shape
    for i in range(len(xs)):
        x, y = xs[i], ys[i]
        sx = sy = sxx = sxy = syy = n = 0.0
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                if dx * dx + dy * dy > 25 or not (0 <= x + dx < w and 0 <= y + dy < h):
                    continue
                if ids[y + dy, x + dx] != ids[y, x]:
                    continue
                sx += dx
                sy += dy
                sxx += dx * dx
                syy += dy * dy
                sxy += dx * dy
                n += 1
        if n < 3:
            continue
        xx = sxx - sx * sx / n
        yy = syy - sy * sy / n
        xy = sxy - sx * sy / n
        spread = np.hypot(xx - yy, 2 * xy)
        if spread > 0.55 * (xx + yy) and spread > 1e-6:
            angles[i] = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) % 180
    return angles


def angle_distance(a, b):
    return np.abs((a - b + 90) % 180 - 90)


def oriented_distances(query, angles, photo, tangents, diagonal):
    """Exact nearest compatible Canny pixel. Bins prune searches; every match tests the actual
    angles. A missing compatible direction is censored at the image diagonal and counted.
    """
    best = np.full(len(query), np.inf)
    bins = (tangents // 5).astype(int)
    groups = []
    for b in np.unique(bins):
        take = bins == b
        t = tangents[take]
        groups.append((b, cKDTree(photo[take]), t))
    partial = []
    for b, tree, ta in groups:
        mid = (float(ta.min()) + float(ta.max())) / 2
        ix = np.flatnonzero(
            angle_distance(angles, mid) <= TOL_DEG + (float(ta.max()) - float(ta.min())) / 2 + 1e-7
        )
        if not len(ix):
            continue
        dist, j = tree.query(query[ix])
        keep = angle_distance(angles[ix], ta[j]) <= TOL_DEG
        best[ix[keep]] = np.minimum(best[ix[keep]], dist[keep])
        if not np.all(keep):
            partial.append((tree, ta, ix[~keep], dist[~keep]))
    # Near each angular bin boundary, the closest spatial point might be just outside tolerance.
    # Search farther only while an admissible neighbour can improve the current upper bound.
    for tree, ta, ix, prev in partial:
        k = 1
        while len(ix) and k < tree.n:
            ix = ix[prev < best[ix]]
            if not len(ix):
                break
            k = min(tree.n, k * 4)
            # Limit working memory even for an image containing a single long, straight edge.
            pending = []
            last = []
            for start in range(0, len(ix), max(1, 32768 // k)):
                batch = ix[start : start + max(1, 32768 // k)]
                ds, js = tree.query(query[batch], k=k)
                eligible = angle_distance(angles[batch, None], ta[js]) <= TOL_DEG
                ds_ok = np.where(eligible, ds, np.inf).min(axis=1)
                best[batch] = np.minimum(best[batch], ds_ok)
                work = ~np.isfinite(ds_ok)
                pending.extend(batch[work])
                last.extend(ds[work, -1])
            ix = np.asarray(pending, dtype=int)
            prev = np.asarray(last)
    missing = ~np.isfinite(best)
    best[missing] = diagonal
    return best, missing
