"""The canvas dust hoods on the two stone spindles, as filmed (IMG_2052, v4 cameras; r13 fix lane). No bpy here.

Hood-local frame: the spindle axis at (0, 0), face 0's outward normal along +X, z = world height (m). Face k's outward
normal points at k*90 deg and u runs counter-clockwise across it, from the corner shared with face k-1 (u = 0) to the
corner shared with face k+1 (u = 1). The build puts face 0 on the spindle's own face, so the square cloth lies on the
square timber whatever the spindle's clocking.

The cloth is a coated canvas pulled over the square: smooth with soft folds, the upper tier square with crisp corners
drawn out into points ("ears"), tied in tight at the waist, the lower tier a rounded bag (f1180, f1243, f1668, f1972).
Each face of each tier is a fine grid on the chord between its two measured corners, pushed out or in; only the upper
tier's corners, its top hem and the two edges at the waist are hard.

North (grey over grey, standing while it was filmed): corner radii and the cloth's offsets fitted to the dense stereo
points (tools/recon/hood_fit.py writes hood_fit_n.json). South (yellow over grey, turning ~4 rpm while it was filmed, so no
stereo): silhouette fits on f884/f1243/f1260/f1972 and the folds traced there. Snap studs, eyelets and the lapped seam
traced on f1668/f1243/f1972.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from mill import v4

SQ = math.sqrt(0.5)

# North corner radii (cm) by height: z, corners k0..k3 (corner k lies between faces k and k+1). Rows from 6.13 up are
# the stereo fit; below it the stereo saw the clamps under the hood as much as the cloth, so the lower bag is drawn from
# its silhouettes (f1464, f1668, f1740) down to the hem.
_NORTH = """
5.985 28.0 27.8 28.5 28.4
6.020 29.4 29.0 30.4 30.2
6.060 30.4 29.8 33.0 32.8
6.100 31.0 30.2 35.6 36.0
6.130 31.5 30.3 38.5 38.1
6.155 32.7 32.3 38.5 37.5
6.180 32.8 33.6 36.3 38.0
6.205 30.8 33.8 34.7 36.9
6.230 30.2 32.6 33.9 34.7
6.255 29.3 31.9 32.6 32.6
6.280 27.4 30.6 32.2 31.6
6.305 27.1 29.4 30.5 30.9
6.330 27.6 28.2 28.4 29.6
6.355 27.2 27.1 26.9 28.4
6.380 26.1 25.8 26.1 27.7
6.405 25.5 25.0 26.4 27.3
6.430 25.7 25.6 26.5 28.0
6.455 26.5 26.2 26.4 28.5
6.480 27.4 26.9 27.2 28.9
6.505 28.0 28.1 28.2 29.6
6.530 28.5 29.1 29.4 30.4
6.555 28.9 29.8 29.9 31.5
6.580 29.7 30.9 30.1 32.2
6.605 30.6 32.2 30.1 33.1
6.630 30.8 32.0 31.2 33.9
6.655 29.9 29.9 30.3 32.9
6.680 28.1 28.5 27.2 30.2
6.705 26.3 26.8 26.4 28.3
6.765 26.0 25.7 25.4 26.4
"""

# South: z, the face's half-width from the silhouettes (m); the same at all four corners.
_SOUTH = ((5.965, 0.200), (6.020, 0.214), (6.090, 0.226), (6.161, 0.230), (6.250, 0.212), (6.310, 0.192),
          (6.337, 0.188), (6.370, 0.190), (6.430, 0.204), (6.522, 0.223), (6.610, 0.205), (6.680, 0.188), (6.721, 0.181))


def _rows(text: str):
    rows = []
    for line in text.strip().splitlines():
        v = [float(x) for x in line.split()]
        rows.append((v[0], [c / 100 for c in v[1:5]]))
    return rows


def _face(m, w):
    """One face: `m`, how far the middle of its upper tier stands out (+) or is drawn in (m); `w`, u of the two waist ties
    the lower bag's pleats start from."""
    return dict(m=m, w=w)


def _fit_file(name):
    """The fitted offsets (m), {(tier, face): rows x columns}, or None before the fit has been run."""
    path = Path(__file__).with_name(name)
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    assert d["columns"] == N_U + 1, "hood fit made for another grid: run tools/recon/hood_fit.py"
    return {tuple(int(v) for v in key.split(",")): [[mm / 1000 for mm in row] for row in rows]
            for key, rows in d["offsets_mm"].items()}


N_U = 16            # grid columns across a face
ROW = 0.018         # about this far (m) between grid rows


NORTH = dict(
    name="n",
    fit=_fit_file("hood_fit_n.json"),
    bag=0.012,                     # how far the lower bag's faces belly out where the stereo can't say (below 6.13)
    dark_edge=True,
    his_face0_deg=11.5,            # the north hood: face-0 normal 11.5 deg from +X (square fits at every height)
    rows=_rows(_NORTH),
    # (z0, z1, material): the lower bag runs up under the upper tier's skirt
    tiers=[(5.985, 6.425, "grey"), (6.385, 6.765, "grey")],
    faces=[_face(0.006, (0.30, 0.66)), _face(-0.012, (0.34, 0.70)), _face(0.004, (0.28, 0.68)), _face(-0.008, (0.32, 0.72))],
    folds=[  # soft folds traced on f1243/f1668: (s = face + u, z) polylines, depth m, half-width m
        ([(0.05, 6.650), (0.02, 6.625), (0.05, 6.534), (0.09, 6.450)], 0.007, 0.016),
        ([(3.47, 6.743), (3.69, 6.688), (4.05, 6.645)], 0.006, 0.016),
        ([(4.11, 6.746), (4.06, 6.695), (4.05, 6.645)], 0.005, 0.015),
        ([(0.15, 6.360), (0.18, 6.259), (0.18, 6.182), (0.16, 6.123)], 0.008, 0.018),
        ([(0.81, 6.364), (0.92, 6.279), (0.88, 6.184)], 0.007, 0.020),
        ([(3.83, 6.364), (3.52, 6.209), (3.42, 6.114)], 0.007, 0.022),
    ],
    # a lapped panel edge, (s = face + u, z): the side with larger s stands proud
    laps=[[(0.76, 6.765), (0.76, 6.742), (0.72, 6.643), (0.73, 6.558), (0.72, 6.481), (0.76, 6.410)]],
    studs=[  # (s, z, kind)
        *[(u, 6.746, "snap") for u in (0.14, 0.27, 0.47, 0.92)], (0.11, 6.738, "snap"), (3.65, 6.746, "snap"),
        *[(k + u, 6.746, "snap") for k in (1, 2) for u in (0.12, 0.38, 0.64, 0.90)], (3.14, 6.746, "snap"), (3.40, 6.746, "snap"),
        (3.90, 6.746, "snap"),
        # down the lapped seam, on the proud flap just past its edge
        *[(s, z, "snap") for s, z in ((0.771, 6.722), (0.738, 6.642), (0.748, 6.563), (0.739, 6.487), (0.778, 6.411))],
        # waist: the upper tier's hem, then the lower tier's, 3 cm apart, the tying cord between them
        *[(u, 6.400, "snap") for u in (0.10, 0.30, 0.47, 0.97)],
        *[(k + u, 6.400, "snap") for k in (1, 2, 3) for u in (0.08, 0.30, 0.52, 0.74, 0.96)],
        *[(u, 6.371, "snap-lower") for u in (0.07, 0.30, 0.46, 0.86)],
        *[(k + u, 6.371, "snap-lower") for k in (1, 2, 3) for u in (0.07, 0.30, 0.55, 0.80)],
    ],
    cord=6.3865,                   # a thin cord ties the waist along the upper hem's edge (f1668, f1243)
)

SOUTH = dict(
    name="s",
    bag=0.026,                     # its lower bag bulges round (f1972)
    his_face0_deg=11.7,            # f1972; the south turned while it was filmed, so any clocking is as filmed
    rows=[(z, [h / SQ] * 4) for z, h in _SOUTH],
    tiers=[(5.965, 6.362, "grey"), (6.337, 6.721, "yellow")],
    # faces 1 and 3 traced on f1972/f1243; faces 0 and 2 are never close in the video: the same kind of folds
    faces=[_face(0.005, (0.31, 0.69)), _face(-0.010, (0.28, 0.66)), _face(0.006, (0.33, 0.70)), _face(-0.012, (0.30, 0.72))],
    folds=[  # face 1 traced on f1972, face 3 on f1243; faces 0 and 2 are never close in the video: the same kind of folds
        ([(1.10, 6.715), (1.23, 6.672), (1.43, 6.620), (1.60, 6.580), (1.78, 6.539), (1.86, 6.536)], 0.006, 0.016),
        ([(1.03, 6.529), (1.12, 6.496), (1.28, 6.473), (1.45, 6.475)], 0.008, 0.018),
        ([(1.48, 6.318), (1.68, 6.251), (1.80, 6.187), (1.93, 6.135)], 0.007, 0.020),
        ([(1.48, 6.324), (1.30, 6.272), (1.15, 6.260)], 0.006, 0.018),
        ([(1.35, 6.084), (1.53, 6.021), (1.80, 6.005)], 0.006, 0.022),
        ([(3.78, 6.525), (3.70, 6.443), (3.58, 6.354)], 0.008, 0.016),
        ([(4.03, 6.502), (4.15, 6.479), (4.30, 6.480)], 0.006, 0.018),
        ([(3.90, 6.334), (3.90, 6.242), (3.88, 6.108)], 0.007, 0.017),
        ([(2.90, 6.712), (2.55, 6.600), (2.20, 6.540)], 0.005, 0.018),
        ([(2.30, 6.324), (2.62, 6.230), (2.85, 6.140)], 0.006, 0.020),
        ([(0.47, 6.560), (0.52, 6.450), (0.50, 6.355)], 0.006, 0.017),
    ],
    laps=[[(1.10, 6.721), (1.10, 6.708), (1.07, 6.632), (1.03, 6.533), (1.05, 6.464), (1.03, 6.340)]],
    studs=[  # dark eyelets along both yellow hems; one white snap on the grey just below (f1972)
        *[(k + u, 6.710, "eyelet") for k in range(4) for u in (0.05, 0.33, 0.62, 0.93)],
        *[(k + u, 6.353, "eyelet") for k in range(4) for u in (0.10, 0.40, 0.70, 0.96)],
        (1.50, 6.333, "snap-lower"),
    ],
)


def face0_deg(hood, spindle_x_deg):
    """The world angle of the square spindle face (spindle local X at `spindle_x_deg`) nearest the face 0."""
    his = v4.angle(hood["his_face0_deg"])
    return his + ((spindle_x_deg - his + 45.0) % 90.0 - 45.0)


def _radius(hood, z, corner):
    rows = hood["rows"]
    if z <= rows[0][0]:
        return rows[0][1][corner]
    for (z0, c0), (z1, c1) in zip(rows, rows[1:]):
        if z <= z1:
            return c0[corner] + (c1[corner] - c0[corner]) * (z - z0) / (z1 - z0)
    return rows[-1][1][corner]


def _grid_rows(hood, ti):
    """The heights of one tier's grid rows, its hard lines among them."""
    z0, z1, _ = hood["tiers"][ti]
    if ti == 0:
        marks = [z0, z1 - 0.057, z1]        # the hem, the lower tier's tied edge, the top (hidden under the upper tier)
    else:
        marks = [z0, hood["tiers"][0][1] - 0.012, z1 - 0.037, z1]      # the skirt, the waist, the top hem, the top
    rows = [marks[0]]
    for a, b in zip(marks, marks[1:]):
        n = max(1, round((b - a) / ROW))
        rows += [a + (b - a) * i / n for i in range(1, n + 1)]
    return rows


def _clearances(hood, ti, z):
    """How far the cloth must stand off the axis, and how proud it lies, at height z of tier ti (the upper tier's skirt and
    waist stand over the lower tier)."""
    over = ti == 1 and z <= hood["tiers"][0][1] + 0.004
    return (0.011, 0.0065) if over else (0.004, 0.0)


def _corner(hood, half, ti, c, z):
    off, proud = _clearances(hood, ti, z)
    r = max(_radius(hood, z, c) + proud / SQ, (half + off) / SQ)
    a = math.radians(45.0 + 90.0 * c)
    return (r * math.cos(a), r * math.sin(a))


def _at(hood, half, ti, k, u, z, bulge):
    """The cloth at (u, z) of face k: on the chord between the face's two corners, `bulge` metres out of the face."""
    beta = k * math.pi / 2
    nx, ny = math.cos(beta), math.sin(beta)
    (ax, ay), (bx, by) = _corner(hood, half, ti, (k - 1) % 4, z), _corner(hood, half, ti, k, z)
    x, y = ax + (bx - ax) * u + nx * bulge, ay + (by - ay) * u + ny * bulge
    short = half + _clearances(hood, ti, z)[0] - (x * nx + y * ny)
    if short > 0:
        x, y = x + nx * short, y + ny * short
    return (x, y, z)


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _groove(line, depth, width, s, z, face_w):
    """A soft fold along a polyline of (s, z): `depth` at its line, fading over `width` (metres on the cloth)."""
    best = 1e9
    for turn in (-4.0, 0.0, 4.0):           # s wraps round the hood
        for (s0, z0), (s1, z1) in zip(line, line[1:]):
            ax, dx, dz = (s0 + turn - s) * face_w, (s1 - s0) * face_w, z1 - z0
            az = z0 - z
            t = min(max(-(ax * dx + az * dz) / ((dx * dx + dz * dz) or 1.0), 0.0), 1.0)
            best = min(best, math.hypot(ax + dx * t, az + dz * t))
    return depth * math.exp(-(best / width) ** 2)


def _prior(hood, ti, k, u, z, face_w):
    """The face's shape where the stereo can't say (m out of the corner chord): the lower bag's round belly with the pleats
    off its waist ties, the upper face's slight draw, and the soft folds traced on the frames."""
    z0, z1, _ = hood["tiers"][ti]
    face = hood["faces"][k]
    across = math.sin(math.pi * min(max(u, 0.0), 1.0))          # nothing at the corners
    if ti == 0:
        tied, peak = z1 - 0.057, z0 + 0.15
        up = 0.35 + 0.65 * _smooth((z - z0) / (peak - z0)) if z < peak else _smooth((tied - z) / (tied - peak))
        out = hood["bag"] * across ** 0.7 * up
        for w in face["w"]:
            pleat = [(k + w, tied), (k + w + (-0.06 if w < 0.5 else 0.06), z0 + 0.10)]
            out -= _groove(pleat, 0.008, 0.022, k + u, z, face_w) * across ** 0.3
    else:
        waist, hem = hood["tiers"][0][1] - 0.012, z1 - 0.037
        out = face["m"] * across * math.sin(math.pi * min(max((z - waist) / (hem - waist), 0.0), 1.0))
    for line, depth, width in hood["folds"]:
        out -= _groove(line, depth, width, k + u, z, face_w) * across ** 0.3
    return out


STUDS = {"snap": (0.0048, 0.0042), "snap-lower": (0.0046, 0.0040), "eyelet": (0.0048, 0.0025)}   # radius, height; f1668/f1972


def _surface(hood, half):
    """Every face of both tiers as small triangles: {(tier index, k): [(((u, z) x3), ((x, y, z) x3))]}, and the hard edges
    (pairs of 3D points, with how many pieces each is split into)."""
    out, creases = {}, []
    face_w = 2 * (half + 0.03)
    for ti, tier in enumerate(hood["tiers"]):
        rows = _grid_rows(hood, ti)
        z0, z1 = tier[0], tier[1]
        hard_rows = [z1 - 0.057] if ti == 0 else [hood["tiers"][0][1] - 0.012, z1 - 0.037]
        for k in range(4):
            fit = (hood.get("fit") or {}).get((ti, k))
            if fit is not None:
                assert len(fit) == len(rows), "hood fit made for another grid: run tools/recon/hood_fit.py"
            grid = []
            for j, z in enumerate(rows):
                line = []
                for i in range(N_U + 1):
                    u = i / N_U
                    bulge = 0.0 if i in (0, N_U) else (fit[j][i] if fit else _prior(hood, ti, k, u, z, face_w))
                    x, y, zz = _at(hood, half, ti, k, u, z, bulge)
                    if ti == 0 and j < 2:           # the bag's bottom corners hang lowest
                        zz -= (0.022 if j == 0 else 0.008) * (2 * u - 1) ** 2
                    line.append(((u, z), (x, y, zz)))
                grid.append(line)
            tris = out[(ti, k)] = []
            for j in range(len(rows) - 1):
                for i in range(N_U):
                    q = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
                    short = math.dist(q[0][1], q[2][1]) <= math.dist(q[1][1], q[3][1])
                    for c in (((0, 1, 2), (0, 2, 3)) if short else ((0, 1, 3), (1, 2, 3))):
                        tris.append((tuple(q[n][0] for n in c), tuple(q[n][1] for n in c)))
            for j, z in enumerate(rows):
                if any(abs(z - h) < 1e-9 for h in hard_rows):
                    creases += [(grid[j][i][1], grid[j][i + 1][1], 1) for i in range(N_U)]
                if ti == 1 and j + 1 < len(rows) and z >= hard_rows[0] - 1e-9:      # the upper tier's square corners
                    creases += [(grid[j][i][1], grid[j + 1][i][1], 1) for i in (0, N_U)]
    return out, creases


def _sub(a, b):
    return tuple(a[i] - b[i] for i in range(len(a)))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _crosses(t1, t2):
    """Whether two triangles cut each other: an edge of either passes through the other."""
    def through(a, b, tri):
        e1, e2, d = _sub(tri[1], tri[0]), _sub(tri[2], tri[0]), _sub(b, a)
        h = _cross(d, e2)
        det = sum(x * y for x, y in zip(e1, h))
        if abs(det) < 1e-15:
            return False
        s = _sub(a, tri[0])
        u = sum(x * y for x, y in zip(s, h)) / det
        q = _cross(s, e1)
        v = sum(x * y for x, y in zip(d, q)) / det
        return u >= 0 and v >= 0 and u + v <= 1 and 0 <= sum(x * y for x, y in zip(e2, q)) / det <= 1

    return any(through(t1[i], t1[(i + 1) % 3], t2) for i in range(3)) or any(through(t2[i], t2[(i + 1) % 3], t1) for i in range(3))


def _triangles(verts, faces):
    return [(verts[f[0]], verts[f[i]], verts[f[i + 1]]) for f in faces for i in range(1, len(f) - 1)]


def _near(tris, points):
    """The triangles whose bounds meet the bounds of `points`."""
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return [t for t in tris if all(min(p[i] for p in t) <= hi[i] and max(p[i] for p in t) >= lo[i] for i in range(3))]


def _sample(tris, u, z):
    """The cloth point and its outward normal at (u, z) of one face: the triangle holding (u, z), or the nearest."""
    best = None
    for (a, b, c), (pa, pb, pc) in tris:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue
        s = ((u - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (z - a[1])) / det
        t = ((b[0] - a[0]) * (z - a[1]) - (u - a[0]) * (b[1] - a[1])) / det
        miss = max(0.0, -s) + max(0.0, -t) + max(0.0, s + t - 1)
        if best is None or miss < best[0]:
            s, t = min(max(s, 0.0), 1.0), min(max(t, 0.0), 1.0)
            if s + t > 1:
                s, t = s / (s + t), t / (s + t)
            p = tuple(pa[i] + (pb[i] - pa[i]) * s + (pc[i] - pa[i]) * t for i in range(3))
            best = (miss, p, _unit(_cross(_sub(pb, pa), _sub(pc, pa))))
        if miss == 0.0:
            break
    return best[1], best[2]


def build_mesh(hood, half):
    """The whole hood in hood-local coordinates: verts, faces, a material key per face, per-corner UVs (None on the
    studs and the seam's dark edge) and the crease edges (marked sharp). `half` is the spindle's half-section."""
    verts, faces, mats, uvs = [], [], [], []
    welded = {}

    def add(p):
        key = tuple(round(c, 5) for c in p)
        if key not in welded:
            welded[key] = len(verts)
            verts.append(p)
        return welded[key]

    surface, creases = _surface(hood, half)
    face_w = 2 * (half + 0.03)          # for the cloth's metric UVs and the studs' footprints

    for (ti, k), tris in surface.items():
        cloth = hood["tiers"][ti][2]
        for uvz, xyz in tris:
            idx = tuple(add(p) for p in xyz)
            if len(set(idx)) < 3:
                continue
            faces.append(idx)
            mats.append(cloth)
            uvs.append(tuple(((k + u) * face_w, z) for u, z in uvz))
    sharp = []
    for a, b, parts in creases:
        steps = [tuple(a[i] + (b[i] - a[i]) * n / parts for i in range(3)) for n in range(parts + 1)]
        sharp += [(add(p), add(q)) for p, q in zip(steps, steps[1:])]

    upper = hood["tiers"][1]

    def on_cloth(s, z, tier_index=None):
        s = s % 4.0
        k = int(s)
        if tier_index is None:
            tier_index = 1 if z >= upper[0] else 0
        return _sample(surface[(tier_index, k)], s - k, z)

    # the lapped seam: a flap 4 mm proud of the cloth, 3 cm wide, its edge along the traced line; on the north that edge
    # reads as a dark line (f1243, f1668), 0.3 mm short of the flap so the two share no corners
    offsets = (0.0, 0.004, 0.0043, 0.03) if hood.get("dark_edge") else (0.0, 0.03)
    tier_tris = _triangles(verts, faces)
    for line in hood["laps"]:
        pts = []
        for (s0, z0), (s1, z1) in zip(line, line[1:]):
            steps = max(1, int(abs(z1 - z0) / 0.02))
            pts += [(s0 + (s1 - s0) * n / steps, z0 + (z1 - z0) * n / steps) for n in range(steps)]
        pts.append(line[-1])
        under = [[on_cloth(s + w / face_w, z, 1) for w in offsets] for s, z in pts]
        lift = [0.004] * len(pts)
        while True:             # a row whose stretch would cut a crease stands half a millimetre higher
            strip = [[tuple(p[i] + n[i] * up for i in range(3)) for p, n in row] for row, up in zip(under, lift)]
            low = set()
            for r, (here, below) in enumerate(zip(strip, strip[1:])):
                for j in range(0, len(offsets), 2):
                    q = (below[j], below[j + 1], here[j + 1], here[j])
                    halves = [(q[a], q[b], q[c]) for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3))]
                    if any(_crosses(a, b) for b in _near(tier_tris, q) for a in halves):
                        low.update((r, r + 1))
            if not low:
                break
            for r in low:
                lift[r] += 0.0005
        for here, below, (s0, z0), (s1, z1) in zip(strip, strip[1:], pts, pts[1:]):
            for j in range(0, len(offsets), 2):
                w0, w1 = offsets[j], offsets[j + 1]
                faces.append((add(below[j]), add(below[j + 1]), add(here[j + 1]), add(here[j])))     # the line runs down
                if j == 0 and hood.get("dark_edge"):
                    mats.append("seam")
                    uvs.append(None)
                else:
                    mats.append(upper[2])
                    uvs.append(((s1 * face_w + w0, z1), (s1 * face_w + w1, z1), (s0 * face_w + w1, z0), (s0 * face_w + w0, z0)))

    # the waist cord: a 6 mm round line just outside the upper hem, sagging a little between the snaps
    if hood.get("cord"):
        rr, n_ring, n_side = 0.003, 96, 5
        centres = []
        for i in range(n_ring):
            s = 4.0 * i / n_ring
            z = hood["cord"] + 0.0016 * math.sin(2 * math.pi * s * 2.75) + 0.0007 * math.sin(2 * math.pi * s * 7.0)
            p, n = on_cloth(s, max(z, upper[0]), 1)
            centres.append(((p[0], p[1], z), _unit((n[0], n[1], 0.0))))

        def ring(i, out):
            c, n = centres[i]
            return [tuple(c[d] + n[d] * out + rr * (n[d] * math.cos(2 * math.pi * q / n_side)
                                                   + (0.0, 0.0, 1.0)[d] * math.sin(2 * math.pi * q / n_side))
                          for d in range(3)) for q in range(n_side)]

        out = [rr + 0.001] * n_ring
        while True:             # as for the flap: where a stretch would cut the cloth, it lies half a millimetre further out
            low = set()
            for i in range(n_ring):
                a, b = ring(i, out[i]), ring((i + 1) % n_ring, out[(i + 1) % n_ring])
                near = _near(tier_tris, a + b)
                if any(_crosses(h, c) for q in range(n_side) for c in near for h in
                       ((a[q], b[q], b[(q + 1) % n_side]), (a[q], b[(q + 1) % n_side], a[(q + 1) % n_side]),
                        (a[q], b[q], a[(q + 1) % n_side]), (b[q], b[(q + 1) % n_side], a[(q + 1) % n_side]))):
                    low.update((i, (i + 1) % n_ring))
            if not low:
                break
            for i in low:
                out[i] += 0.0005
        rings = [[add(p) for p in ring(i, out[i])] for i in range(n_ring)]
        for i in range(n_ring):
            a, b = rings[i], rings[(i + 1) % n_ring]
            for q in range(n_side):
                q1 = (q + 1) % n_side
                faces.append((a[q], b[q], b[q1], a[q1]))
                mats.append(upper[2])
                uvs.append(tuple(((i + di) * 4.0 / n_ring * face_w, hood["cord"] + dq * 0.004)
                                 for di, dq in ((0, q), (1, q), (1, q + 1), (0, q + 1))))

    # snaps and eyelets: small flat-backed domes seated on the cloth under them, then lifted (0.4 mm at a time) until
    # they cut no cloth at all, the lap's flap and the cord included
    cloth = _triangles(verts, faces)
    proud = [(s, z) for line in hood["laps"] for s, z in line]
    for s, z, kind in hood["studs"]:
        ti = 0 if kind == "snap-lower" else None
        centre, n = on_cloth(s, z, ti)
        if any(0 <= s - ls <= 0.03 / face_w and abs(z - lz) < 0.06 for ls, lz in proud):
            centre = tuple(centre[i] + n[i] * 0.004 for i in range(3))          # on the lap's flap
        r, h = STUDS[kind]
        t = _unit((-n[1], n[0], 0.0))
        bt = _cross(n, t)
        height = [0.0]
        for ring, count in ((1.1, 12), (0.6, 8)):
            for q in range(count):
                du, dv = ring * r * math.cos(2 * math.pi * q / count), ring * r * math.sin(2 * math.pi * q / count)
                p, _ = on_cloth(s + du / face_w, z + dv * bt[2], ti)
                height.append(sum((p[i] - centre[i]) * n[i] for i in range(3)))
        seat = max(height) + 0.0007
        near = _near(cloth, [tuple(c + d for c in centre) for d in (-0.02, 0.02)])

        def dome(lift):
            def ring(scale, up):
                return [tuple(centre[i] + (t[i] * r * math.cos(a) + bt[i] * r * math.sin(a)) * scale + n[i] * (lift + up)
                              for i in range(3)) for a in (2 * math.pi * q / 8 for q in range(8))]
            return ring(1.0, 0.0), ring(0.62, h * 0.8), tuple(centre[i] + n[i] * (lift + h) for i in range(3))

        def cuts(lift):
            lo, hi, tip = dome(lift)
            own = [f for q in range(8) for f in ((lo[q], lo[(q + 1) % 8], hi[(q + 1) % 8]), (lo[q], hi[(q + 1) % 8], hi[q]),
                                                 (hi[q], hi[(q + 1) % 8], tip), (lo[0], lo[q], lo[(q + 1) % 8]))]
            return any(_crosses(a, b) for a in own for b in near)

        while cuts(seat - 0.0003):          # clear by 0.3 mm
            seat += 0.0004
        lo, hi, tip = dome(seat)
        base, top, apex = [add(p) for p in lo], [add(p) for p in hi], add(tip)
        for q in range(8):
            q1 = (q + 1) % 8
            for f in ((base[q], base[q1], top[q1], top[q]), (top[q], top[q1], apex)):
                faces.append(f)
                mats.append(kind)
                uvs.append(None)
    return verts, faces, mats, uvs, sharp
