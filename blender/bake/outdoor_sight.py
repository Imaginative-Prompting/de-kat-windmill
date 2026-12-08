"""Outdoor faces the visibility raycast misses (bake_area.py --outdoor-los).

compute_static_face_visibility spreads 1600 rays from each eye; 16 m off they land more than a metre apart, so the
crane's timbers, the painted sign and many door and window frames took none, were packed as never seen and baked as a
flat 0.06 (8 Dec: "de KAT" near-black from across the water).

This asks the other way round, from each face left in that swatch: is there a clear line to an eye under the open sky?
Those that have one are charted into atlas space nothing else uses, so every island the bake already packed stays where
it was. Indoor eyes are never asked. The bake denoises and spreads the rest of the atlas as if the new charts did not
exist and lays them on top (lay_over), so no other island's texels, or the gutter round them, change.

No bpy here: bake_area.py hands in the geometry and a hit test, and test_outdoor_sight.py runs it on its own.
"""
from __future__ import annotations

import numpy as np

NEAR, STRIDE = 48, 8            # from a face's centre: the 48 nearest eyes in front of it, then every 8th of the rest
CORNER_NEAR, CORNER_STRIDE = 12, 24  # from the points toward its corners: fewer
GRAZE = 0.15                    # cosine of the shallowest view that counts
LIFT = 0.006                    # rays start this far off the face, m
CONE = np.cos(np.radians(40.0))  # faces within 40 degrees of a chart's first face share its plane
CELL = 4                        # the packer's grid, in desktop-atlas texels
KEEP = 6                        # texels kept clear of every island already packed
APART = 4                       # texels between two new charts
GUTTER = 2                      # texels a new chart's colours are spread past its edge (APART / 2)


def under_sky(eyes, hits) -> list:
    """The eyes with nothing straight above them. hits(origin, direction, distance) -> bool."""
    return [e for e in eyes if not hits(e, (0.0, 0.0, 1.0), 300.0)]


def face_points(corners: np.ndarray) -> list[np.ndarray]:
    """A face's centre, then points most of the way to its first four corners."""
    c = corners.mean(axis=0)
    return [c] + [c + (v - c) * 0.8 for v in corners[:4]]


def sees(corners: np.ndarray, normal: np.ndarray, eyes: np.ndarray, hits) -> bool:
    """Whether any eye in front of the face has a clear line to its centre or toward a corner."""
    for k, p in enumerate(face_points(corners)):
        o = p + normal * LIFT
        to = eyes - o
        dist = np.sqrt((to * to).sum(axis=1))
        front = np.nonzero(to @ normal > GRAZE * dist)[0]
        if not front.size:
            continue
        near, stride = (NEAR, STRIDE) if k == 0 else (CORNER_NEAR, CORNER_STRIDE)
        front = front[np.argsort(dist[front], kind="stable")]
        for i in (*front[:near], *front[near::stride]):
            if not hits(o, to[i] / dist[i], float(dist[i]) - LIFT):
                return True
    return False


def charts(faces: list[np.ndarray], normals: list[np.ndarray]) -> list[dict]:
    """Group faces that share an edge and nearly a plane, and lay each group flat.

    faces: corner positions (k, 3) in metres. Returns [{faces: [i], uv: [(k, 2)] from 0, size: (w, h)}], w >= h.
    """
    keys = [[tuple(np.round(v * 2000).astype(int)) for v in f] for f in faces]
    edges: dict = {}
    for i, k in enumerate(keys):
        for a, b in zip(k, k[1:] + k[:1]):
            edges.setdefault((min(a, b), max(a, b)), []).append(i)
    done = [False] * len(faces)
    out = []
    for seed in range(len(faces)):
        if done[seed]:
            continue
        done[seed] = True
        group, stack, n = [seed], [seed], normals[seed]
        while stack:
            i = stack.pop()
            for a, b in zip(keys[i], keys[i][1:] + keys[i][:1]):
                for j in edges[(min(a, b), max(a, b))]:
                    if not done[j] and float(normals[j] @ n) >= CONE:
                        done[j] = True
                        group.append(j)
                        stack.append(j)
        f0 = faces[seed]
        sides = np.roll(f0, -1, axis=0) - f0
        u = sides[int(np.argmax((sides * sides).sum(axis=1)))]
        u = u - n * float(u @ n)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(n, u)
        uv = [np.stack([(faces[i] - f0[0]) @ u, (faces[i] - f0[0]) @ v], axis=1) for i in group]
        lo = np.min([p.min(axis=0) for p in uv], axis=0)
        uv = [p - lo for p in uv]
        w, h = np.max([p.max(axis=0) for p in uv], axis=0)
        if h > w:  # turned a quarter, not mirrored
            uv = [np.stack([p[:, 1], w - p[:, 0]], axis=1) for p in uv]
            w, h = h, w
        out.append({"faces": group, "uv": uv, "size": (float(w), float(h))})
    return out


def free_cells(triangles: np.ndarray, res: int, reserve: float) -> np.ndarray:
    """The packer's grid (row 0 at v = 0), True where a new chart may go: KEEP texels clear of every triangle already
    packed (marked by its bounding box), off the atlas's rim and out of the flat-fill corner [0, reserve]^2.

    triangles: (n, k, 2) UVs of the faces already placed.
    """
    n = res // CELL
    used = np.zeros((n + 1, n + 1), dtype=np.int32)
    if len(triangles):
        lo = np.clip(np.floor((triangles.min(axis=1) * res - KEEP) / CELL).astype(int), 0, n - 1)
        hi = np.clip(np.ceil((triangles.max(axis=1) * res + KEEP) / CELL).astype(int), 1, n)
        # a difference array: each box adds 1 over its cells
        np.add.at(used, (lo[:, 1], lo[:, 0]), 1)
        np.add.at(used, (lo[:, 1], hi[:, 0]), -1)
        np.add.at(used, (hi[:, 1], lo[:, 0]), -1)
        np.add.at(used, (hi[:, 1], hi[:, 0]), 1)
    free = used.cumsum(axis=0).cumsum(axis=1)[:n, :n] == 0
    rim = -(-KEEP // CELL)
    free[:rim, :] = free[-rim:, :] = False
    free[:, :rim] = free[:, -rim:] = False
    corner = int(np.ceil((reserve * res + KEEP) / CELL))
    free[:corner, :corner] = False
    return free


def _first_fit(free: np.ndarray, w: int, h: int) -> tuple[int, int] | None:
    H, W = free.shape
    if w > W or h > H:
        return None
    s = np.zeros((H + 1, W + 1), dtype=np.int32)
    s[1:, 1:] = (~free).cumsum(axis=0).cumsum(axis=1)
    taken = s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]
    ys, xs = np.nonzero(taken == 0)
    return (int(xs[0]), int(ys[0])) if len(xs) else None


def pack(groups: list[dict], free: np.ndarray, density: float) -> tuple[list[tuple[int, int] | None], int]:
    """Place each chart's box at `density` texels per metre; returns the texel origin of each (None if it did not fit)
    and how many did not. Tallest first, each at the first free spot."""
    free = free.copy()
    at: list[tuple[int, int] | None] = [None] * len(groups)
    boxes = []
    for i, g in enumerate(groups):
        w, h = g["size"]
        boxes.append((int(np.ceil((max(h * density, 3.0) + APART) / CELL)), int(np.ceil((max(w * density, 3.0) + APART) / CELL)), i))
    missed = 0
    full: list[tuple[int, int]] = []  # sizes that no longer fit: nothing as large will
    for ch, cw, i in sorted(boxes, key=lambda b: (-b[0], -b[1], b[2])):
        if any(cw >= fw and ch >= fh for fw, fh in full):
            missed += 1
            continue
        spot = _first_fit(free, cw, ch)
        if spot is None:
            full.append((cw, ch))
            missed += 1
            continue
        x, y = spot
        free[y:y + ch, x:x + cw] = False
        at[i] = (x * CELL + APART // 2, y * CELL + APART // 2)
    return at, missed


def fit(groups: list[dict], free: np.ndarray, start: float = 32.0, floor: float = 8.0) -> tuple[float, list, int]:
    """The finest density, from `start` down, at which every chart fits; at `floor`, as many as do."""
    d = start
    while True:
        at, missed = pack(groups, free, d)
        if not missed or d <= floor:
            return d, at, missed
        d = max(floor, d * 0.85)


def chart_uv(group: dict, origin: tuple[int, int], density: float, res: int) -> list[np.ndarray]:
    """The chart's faces in atlas UVs, its box at `origin` texels; a side shorter than 3 texels is stretched to 3."""
    w, h = group["size"]
    sx = density if w * density >= 3.0 else 3.0 / max(w, 1e-9)
    sy = density if h * density >= 3.0 else 3.0 / max(h, 1e-9)
    return [(p * (sx, sy) + origin) / res for p in group["uv"]]


def _grown(mask: np.ndarray, n: int) -> np.ndarray:
    """`mask` and every texel within n of it (square steps)."""
    for _ in range(n):
        tall = mask.copy()
        tall[1:] |= mask[:-1]
        tall[:-1] |= mask[1:]
        mask = tall.copy()
        mask[:, 1:] |= tall[:, :-1]
        mask[:, :-1] |= tall[:, 1:]
    return mask


def lay_over(done: np.ndarray, raw: np.ndarray, new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """`done`, the atlas finished as if the new charts did not exist, with them laid on top: their texels (`new`) from
    `raw`, spread GUTTER texels outward. Nothing within KEEP - 1 texels of a texel in `old` is written.

    done, raw: (h, w, 3). Charts keep off the atlas's rim, so wrapping at the edges moves nothing.
    """
    out = done.copy()
    out[new] = raw[new]
    have = new.copy()
    clear = ~_grown(old, KEEP - 1)
    for _ in range(GUTTER):
        total = np.zeros_like(out)
        count = np.zeros(have.shape, dtype=np.float32)
        for step in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            near = np.roll(have, step, axis=(0, 1))
            total[near] += np.roll(out, step, axis=(0, 1))[near]
            count[near] += 1.0
        fill = (count > 0) & ~have & clear
        out[fill] = total[fill] / count[fill, None]
        have |= fill
    return out
