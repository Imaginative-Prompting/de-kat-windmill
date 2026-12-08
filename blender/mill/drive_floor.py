"""Drive-floor things measured on IMG_2052 (drive-floor work, R13): the three kegs and what hangs on the wall.

The measured places are raw v4 in blender/measured/drive-floor.json, converted by mill/v4.py; heights stand on the
model's floors.z['floor-1'].  A wall item keeps its measured place along the wall and its height, and is seated on the
model's OWN wall (part:base and part:weeg): rays find the room-facing timber behind it, and it settles on the deepest of
those surfaces it fits on without cutting a post or brace.  So a new wall shell moves it with a rebuild and no number here
changes.  A keg moves straight towards the axis until it clears the wall.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import v4

DATA = Path(__file__).resolve().parents[1] / 'measured' / 'drive-floor.json'
UP = Vector((0.0, 0.0, 1.0))
# compass names, counter-clockwise from the ENE flat in 22.5 deg steps (flats and the corner posts between them)
NAMES = ('ENE', 'NE', 'NNE', 'N', 'NNW', 'NW', 'WNW', 'W', 'WSW', 'SW', 'SSW', 'S', 'SSE', 'SE', 'ESE', 'E')
GAP = 0.006          # a big back face stands this far off the timber behind it (joined to the mesh check, no clash)


def load() -> dict:
    return json.loads(DATA.read_text())


# ------------------------------------------------------------------------------------------------- the model's wall

class Wall:
    """part:base and part:weeg as a surface to hang things on and to stand kegs against."""

    def __init__(self, V: dict):
        self.rot = float(V['octagon.rotation_deg'])
        floors = dict(V['floors.z'])                      # as props.py reads them
        if 'floors.rel_stage' in V and 'octagon.stage_z' in V:
            floors.update({k: round(float(V['octagon.stage_z']) + float(dz), 4) for k, dz in V['floors.rel_stage'].items()})
        self.z_floor = float(floors['floor-1'])
        face = V.get('octagon.board_face') or {}
        post = V.get('octagon.post_line') or {}
        self.lean = float(face.get('in_per_m', 0.0))          # metres in per metre up (0 on an upright wall)
        self.post_lean = float(post.get('in_per_m', self.lean))
        bpy.context.view_layer.update()
        verts, polys = [], []
        for name in ('part:base', 'part:weeg'):
            ob = bpy.data.objects[name]
            mw, base = ob.matrix_world, len(verts)
            verts += [mw @ v.co for v in ob.data.vertices]
            polys += [[base + i for i in p.vertices] for p in ob.data.polygons]
        self.bvh = BVHTree.FromPolygons(verts, polys)
        self.post_half = float((V.get('octagon.post_section') or [0.36])[0]) / 2

    def normal(self, name: str) -> Vector:
        a = math.radians(self.rot + 22.5 * NAMES.index(name))
        return Vector((math.cos(a), math.sin(a), 0.0))

    @staticmethod
    def right_of(n: Vector) -> Vector:
        """To the right of someone in the room facing the wall."""
        return Vector((n.y, -n.x, 0.0))

    def hit(self, n: Vector, u: float, z: float) -> float | None:
        """Distance from the upright, along n, of the first wall timber met from the room at (u, z), if that timber
        faces the room (the side of a post or brace is not something to hang on)."""
        start = 2.9
        origin = n * start + self.right_of(n) * u + UP * z
        loc, face_n, _, _ = self.bvh.ray_cast(origin, n, 2.2)
        if loc is None or abs(face_n.dot(n)) < 0.8:
            return None
        return start + (loc - origin).dot(n)

    @staticmethod
    def around(pts: list[Vector], margin: float) -> BVHTree | None:
        """Everything else already built near these points (signs, other props), as one surface."""
        lo = [min(p[i] for p in pts) - margin for i in range(3)]
        hi = [max(p[i] for p in pts) + margin for i in range(3)]
        bpy.context.view_layer.update()
        verts, polys = [], []
        for ob in bpy.data.objects:
            if ob.type != 'MESH' or ob.name in ('part:base', 'part:weeg') or not ob.data.polygons:
                continue
            box = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
            if any(max(c[i] for c in box) < lo[i] or min(c[i] for c in box) > hi[i] for i in range(3)):
                continue
            base = len(verts)
            verts += [ob.matrix_world @ v.co for v in ob.data.vertices]
            polys += [[base + i for i in p.vertices] for p in ob.data.polygons]
        return BVHTree.FromPolygons(verts, polys) if polys else None

    def settle(self, bm, face: 'Face', extra: BVHTree | None = None) -> tuple[Vector, float, float]:
        """The move that seats bm clear of all timber and of everything already there: onto the deepest surface behind
        it that it fits on, at its measured place along the wall (up to 3 cm off it if an edge is crowded). Where
        something not yet re-placed stands there, it takes the cheapest clear spot instead, a centimetre out into the
        room costing as much as three along the wall, so it slides along (up to 30 cm) rather than hang in the air.
        Returns (offset, slid, depth)."""
        bm.verts.index_update()
        polys = [[v.index for v in f.verts] for f in bm.faces]
        co = [v.co.copy() for v in bm.verts]
        others = [t for t in (self.bvh, self.around(co, 0.65), extra) if t is not None]

        def clear(off):
            tree = BVHTree.FromPolygons([c + off for c in co], polys)
            return not any(tree.overlap(t) for t in others)

        surfaces = face.surfaces()                                       # deepest first
        near = [0.0] + [0.005 * k * sign for k in range(1, 7) for sign in (1, -1)]
        for r in surfaces:
            for d in near:
                off = face.n * (r - GAP - face.r) + face.right * d
                if clear(off):
                    return off, d, r - GAP
        deepest = surfaces[0]
        depths = sorted(set(surfaces) | {deepest - 0.01 * k for k in range(1, 61)}, reverse=True)
        slides = near + [0.025 * k * sign for k in range(2, 13) for sign in (1, -1)]
        spots = sorted((3 * (deepest - r) + abs(d), deepest - r, i, j, r, d)
                       for i, r in enumerate(depths) for j, d in enumerate(slides))
        for *_, r, d in spots:
            off = face.n * (r - GAP - face.r) + face.right * d
            if clear(off):
                return off, d, r - GAP
        raise SystemExit('drive_floor: an item cannot be cleared of the wall')

    def peg(self, bm, face: 'Face', tip: Vector, radius: float, mat: int):
        """A peg or nail from `tip` (its free end) back into the timber behind, stopping 2 mm short of the nearest timber
        anywhere across its width."""
        across = (Vector((0.0, 0.0, 0.0)), face.right * radius, -face.right * radius, UP * radius, -UP * radius)
        hits = [h[3] for h in (self.bvh.ray_cast(tip + o, face.n, 0.8) for o in across) if h[0] is not None]
        if not hits:
            raise SystemExit(f'drive_floor: no timber behind a peg at {tuple(round(c, 2) for c in tip)}')
        dist = min(hits)
        if dist > 0.004:
            tube(bm, [tip, tip + face.n * (dist - 0.002)], radius, 6, mat)

    def reach(self, bm) -> float:
        """How close the item comes to the wall."""
        return min(self.bvh.find_nearest(v.co)[3] for v in bm.verts)

    def fasten(self, bm, face: 'Face', backs: list[Vector], mat: int) -> bool:
        """Where nothing of the item comes within 8 mm of the wall, a nail from the nearest of its `backs` points."""
        if self.reach(bm) <= 0.008:
            return False
        hits = [(h[3], i) for i, p in enumerate(backs) if (h := self.bvh.ray_cast(p, face.n, 0.8))[0] is not None]
        if not hits:
            raise SystemExit('drive_floor: nothing behind an item to nail it to')
        self.peg(bm, face, backs[min(hits)[1]], 0.004, mat)
        return True


class Face:
    """A hanging place on the wall: (u to the right, z up, d into the room from the timber behind) -> world."""

    def __init__(self, wall: Wall, name: str, us: list[float], zs: list[float], gap: float = GAP):
        post = name.endswith('-post')
        self.n = wall.normal(name[:-5] if post else name)
        self.right = wall.right_of(self.n)
        self.lean = wall.post_lean if post else wall.lean
        self.zc = 0.5 * (min(zs) + max(zs))
        hits = []
        nu = max(2, int((max(us) - min(us)) / 0.025) + 2)
        nz = max(2, int((max(zs) - min(zs)) / 0.025) + 2)
        for i in range(nu):
            u = min(us) + (max(us) - min(us)) * i / (nu - 1)
            for j in range(nz):
                z = min(zs) + (max(zs) - min(zs)) * j / (nz - 1)
                r = wall.hit(self.n, u, z)
                if r is not None:
                    hits.append(r + self.lean * (z - self.zc))
        if not hits:
            raise SystemExit(f'drive_floor: no wall behind {name} u {min(us):.2f}..{max(us):.2f} z {min(zs):.2f}')
        hits.sort()
        self.hits = hits
        self.r = hits[len(hits) // 4] - gap          # built here, then settled (Wall.settle)

    def surfaces(self) -> list[float]:
        """The depths of timber behind the item (each backing a tenth of it or more), deepest first."""
        groups = []
        for r in self.hits:
            if groups and r - groups[-1][-1] < 0.025:
                groups[-1].append(r)
            else:
                groups.append([r])
        return [g[0] for g in reversed(groups) if len(g) >= 0.1 * len(self.hits)]

    def p(self, u: float, z: float, d: float = 0.0) -> Vector:
        return self.n * (self.r - self.lean * (z - self.zc) - d) + self.right * u + UP * z

    @property
    def front(self) -> Vector:
        return -self.n


def stops(wall: BVHTree, a: Vector, u: Vector, across: Vector, up: Vector, full: float, back: float = 0.002) -> float:
    """How long a timber from a along u (cross-section across x up, centred on a) can be, at most `full`, without cutting
    into the wall, `back` held back where it meets it.  The whole box is tried, not rays from its corners: a post's edge
    can meet the middle of a board's square end.  Returns `full` where nothing is in the way."""
    def free(k: float) -> bool:
        pts = [a + u * e + across * i + up * j for e in (0.0, k) for i in (-0.5, 0.5) for j in (-0.5, 0.5)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return not BVHTree.FromPolygons(pts, faces).overlap(wall)

    if free(full):
        return full
    lo, hi = 0.01, full
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if free(mid) else (lo, mid)
    return lo - back


def measured(item: dict, wall: Wall) -> dict[str, tuple[float, float]]:
    """An item's raw v4 points -> (u along its wall, z) in model metres."""
    name = item['wall']
    n = wall.normal(name[:-5] if name.endswith('-post') else name)
    right = wall.right_of(n)
    out = {}
    for label, raw in item['points'].items():
        q = Vector(v4.point(raw, wall.z_floor))
        out[label] = (q.dot(right), q.z)
    return out


def face_for(item: dict, wall: Wall, pts: dict, margin: float = 0.01) -> Face:
    us = [u for u, _ in pts.values()]
    zs = [z for _, z in pts.values()]
    return Face(wall, item['wall'], [min(us) - margin, max(us) + margin], [min(zs) - margin, max(zs) + margin])


# ------------------------------------------------------------------------------------------------- small solids

def _quad(bm, a, b, c, d, mat):
    f = bm.faces.new((a, b, c, d))
    f.material_index = mat
    return f


def block(bm, face: Face, u0, u1, z0, z1, d0, d1, mat):
    """A box lying on the wall face: u0..u1 across, z0..z1 up, d0..d1 off the timber."""
    v = [bm.verts.new(face.p(u, z, d)) for d in (d0, d1) for z in (z0, z1) for u in (u0, u1)]
    for a, b, c, e in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
        _quad(bm, v[a], v[b], v[c], v[e], mat)


def slab(bm, face: Face, outline, d0, d1, mat):
    """A flat shape on the wall: outline [(u, z), ...] anticlockwise as seen from the room, from d0 to d1."""
    back = [bm.verts.new(face.p(u, z, d0)) for u, z in outline]
    front = [bm.verts.new(face.p(u, z, d1)) for u, z in outline]
    n = len(outline)
    f = bm.faces.new(front)
    f.material_index = mat
    f = bm.faces.new(list(reversed(back)))
    f.material_index = mat
    for i in range(n):
        _quad(bm, back[i], back[(i + 1) % n], front[(i + 1) % n], front[i], mat)


def tube(bm, pts: list[Vector], radius, segs, mat, radii=None, smooth=True):
    """A closed tube along pts (a rod, a rope, a hose); radii per point if given."""
    rings = []
    prev_x = None
    for i, p in enumerate(pts):
        a = pts[max(0, i - 1)]
        b = pts[min(len(pts) - 1, i + 1)]
        t = (b - a).normalized()
        x = prev_x - t * prev_x.dot(t) if prev_x is not None else t.orthogonal()
        x.normalize()
        prev_x = x
        y = t.cross(x)
        r = radii[i] if radii else radius
        rings.append([bm.verts.new(p + x * (r * math.cos(2 * math.pi * k / segs)) + y * (r * math.sin(2 * math.pi * k / segs)))
                      for k in range(segs)])
    for i in range(len(rings) - 1):
        for k in range(segs):
            f = _quad(bm, rings[i][k], rings[i][(k + 1) % segs], rings[i + 1][(k + 1) % segs], rings[i + 1][k], mat)
            f.smooth = smooth
    f = bm.faces.new(list(reversed(rings[0])))
    f.material_index = mat
    f = bm.faces.new(rings[-1])
    f.material_index = mat


def lathe(bm, centre: Vector, profile, segs, mats, cap_bottom=None, cap_top=None, phase=0.0, smooth=True, slit=0.001):
    """Rings [(r, z), ...] round an upright axis at centre; mats[i] dresses the band from ring i to i + 1.  Where two
    materials meet, each side gets its own ring, `slit` apart: the app's clash gate fails two primitives that share an
    edge (each material is its own mesh there)."""
    def ring(r, z):
        return [bm.verts.new(centre + Vector((r * math.cos(phase + 2 * math.pi * k / segs),
                                              r * math.sin(phase + 2 * math.pi * k / segs), z))) for k in range(segs)]

    def toward(i, j):
        """profile[i] pulled half a slit towards profile[j]."""
        (r, z), (rj, zj) = profile[i], profile[j]
        t = min(0.4, 0.5 * slit / max(1e-9, math.hypot(rj - r, zj - z)))
        return r + (rj - r) * t, z + (zj - z) * t

    n = len(profile)
    head, tail = [None] * n, [None] * n                     # the rings starting and ending the bands at profile[i]
    for i in range(n):
        below = mats[i - 1] if i else cap_bottom
        above = mats[i] if i < n - 1 else cap_top
        if below is None or above is None or below == above:
            head[i] = tail[i] = ring(*profile[i])
            continue
        tail[i] = ring(*toward(i, i - 1)) if i else ring(profile[0][0] - 0.5 * slit, profile[0][1])
        head[i] = ring(*toward(i, i + 1)) if i < n - 1 else ring(profile[i][0] - 0.5 * slit, profile[i][1])
    for i in range(n - 1):
        for k in range(segs):
            f = _quad(bm, head[i][k], head[i][(k + 1) % segs], tail[i + 1][(k + 1) % segs], tail[i + 1][k], mats[i])
            f.smooth = smooth
    if cap_bottom is not None:
        f = bm.faces.new(list(reversed(tail[0])))
        f.material_index = cap_bottom
    if cap_top is not None:
        f = bm.faces.new(head[n - 1])
        f.material_index = cap_top


# ------------------------------------------------------------------------------------------------- the kegs

def keg_bmesh(spec: dict, k: dict, at: Vector, mats: dict):
    """One of the mill's kegs standing at `at` (on the floor): staves, four grey hoops, the painted band between the two
    upper ones, a recessed pale lid with its wooden bar, or a dark sack folded over the rim (the bin)."""
    r_belly = float(k.get('belly_r', spec['belly_r']))
    h = float(k.get('height', spec['height']))
    segs = 20
    prof = spec['profile']

    def radius(zf):
        for (z0, f0), (z1, f1) in zip(prof, prof[1:]):
            if z0 <= zf <= z1:
                return r_belly * (f0 + (f1 - f0) * (zf - z0) / (z1 - z0))
        return r_belly * prof[-1][1]

    hw = spec['hoop_width'] / h / 2
    hoops = [(0.0 if z - hw < 0.01 else z - hw, 1.0 if z + hw > 0.99 else z + hw) for z in spec['hoop_zf']]
    band = spec['band_zf'] if k.get('band') else None
    cuts = sorted({round(c, 4) for c in [0.0, 1.0] + [z for z, _ in prof] + [z for pair in hoops for z in pair]
                   + (list(band) if band else [])})
    rings, ring_mats = [], []
    for a, b in zip(cuts, cuts[1:]):
        mid = 0.5 * (a + b)
        hoop = any(lo <= mid <= hi for lo, hi in hoops)
        painted = bool(band) and band[0] <= mid <= band[1] and not hoop
        proud = 0.0028 if hoop else 0.0
        start = (radius(a) + proud, a * h)
        if not rings:
            rings.append(start)
        elif abs(rings[-1][0] - start[0]) > 1e-6:                  # the step onto or off a hoop
            rings.append(start)
            ring_mats.append(mats['hoop'])
        rings.append((radius(b) + proud, b * h))
        ring_mats.append(mats['hoop'] if hoop else mats['band_' + k['band']] if painted else mats['stave'])
    bm = bmesh.new()
    top_r = radius(1.0)
    lid_z = h - spec['lid_recess']
    # outside, then the rim down to the recessed lid
    lathe(bm, at, rings + [(top_r - 0.018, h), (top_r - 0.019, lid_z)], segs,
          ring_mats + [mats['stave'], mats['stave']], cap_bottom=mats['stave'], cap_top=mats['lid'])
    if k.get('liner'):
        # the sack: folded down over the rim outside, loosely gathered above it
        fold = [(radius(1 - 0.12 / h) + 0.012, h - 0.12), (radius(1 - 0.06 / h) + 0.020, h - 0.06),
                (top_r + 0.012, h + 0.004), (top_r - 0.004, h + 0.035), (top_r - 0.035, h + 0.030), (top_r - 0.045, h - 0.006)]
        base = len(bm.verts)
        lathe(bm, at, fold, segs, [mats['sack']] * (len(fold) - 1), smooth=True)
        for i, v in enumerate(list(bm.verts)[base:]):
            ang = math.atan2(v.co.y - at.y, v.co.x - at.x)
            ring = i // segs
            wob = 0.010 * math.sin(5 * ang + 1.7 * ring) + 0.006 * math.sin(11 * ang + 0.9 * ring)
            if ring in (0, 1, 3, 4):
                v.co += Vector((math.cos(ang), math.sin(ang), 0.0)) * (wob * 0.6) + UP * (wob * (1.6 if ring else 2.4))
            z, out = v.co.z - at.z, math.hypot(v.co.x - at.x, v.co.y - at.y)
            if ring <= 2 and z < h + 0.003:                          # never into a stave or a hoop
                need = radius(min(1.0, max(0.0, z / h))) + 0.0072
                if out < need:
                    v.co += Vector((math.cos(ang), math.sin(ang), 0.0)) * (need - out)
    elif 'bar_az_v4' in k:
        a = math.radians(v4.angle(90.0 - k['bar_az_v4']))
        along = Vector((math.cos(a), math.sin(a), 0.0))
        across = Vector((-along.y, along.x, 0.0))
        bw, bh = spec['bar_section']
        half = top_r - 0.030
        z0, z1 = lid_z + 0.0015, lid_z + 0.0015 + bh
        v = [bm.verts.new(at + along * s * half + across * t * bw / 2 + UP * z)
             for z in (z0, z1) for t in (-1, 1) for s in (-1, 1)]
        for a_, b_, c_, d_ in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            _quad(bm, v[a_], v[b_], v[c_], v[d_], mats['stave'])
    return bm


def keg(spec: dict, k: dict, wall: Wall, mats: dict):
    """The keg at its measured place, moved straight towards the axis until it clears the wall; (bm, origin)."""
    x, y = v4.point(k['centre'])
    z = wall.z_floor + 0.005
    h = v4.on_floor(k['top_z'], wall.z_floor) - wall.z_floor if 'top_z' in k else spec['height']
    k = dict(k, height=h)
    inward = -Vector((x, y, 0.0)).normalized()
    for step in range(0, 161):
        at = Vector((x, y, z)) + inward * (0.005 * step)
        bm = keg_bmesh(spec, k, at, mats)
        tree = BVHTree.FromBMesh(bm)
        if not tree.overlap(wall.bvh):
            if step:
                at += inward * 0.004
                bm.free()
                bm = keg_bmesh(spec, k, at, mats)
            return bm, at, 0.005 * step
        bm.free()
    raise SystemExit(f'drive_floor: keg at {x:.2f}, {y:.2f} cannot be cleared of the wall')


# ------------------------------------------------------------------------------------------------- the jar case

def cabinet(spec: dict, item: dict, wall: Wall, mats: dict):
    pts = measured(item, wall)
    uc = sum(pts[k][0] for k in ('tl', 'tr', 'br', 'bl')) / 4
    w = (pts['tr'][0] - pts['tl'][0] + pts['br'][0] - pts['bl'][0]) / 2
    zt = (pts['tl'][1] + pts['tr'][1]) / 2
    zb = (pts['bl'][1] + pts['br'][1]) / 2
    h = zt - zb
    u0, u1 = uc - w / 2, uc + w / 2
    face = Face(wall, item['wall'], [u0, u1], [zb, zt])
    bm = bmesh.new()
    depth = spec['depth']
    case, door, brass = mats['case'], mats['door'], mats['brass']
    t = 0.012
    block(bm, face, u0, u1, zb, zt, 0.0, t, case)                                    # back
    block(bm, face, u0, u0 + t, zb, zt, t + 0.0015, depth - 0.015, case)             # sides
    block(bm, face, u1 - t, u1, zb, zt, t + 0.0015, depth - 0.015, case)
    block(bm, face, u0 + t + 0.0015, u1 - t - 0.0015, zt - t, zt, t + 0.0015, depth - 0.015, case)
    block(bm, face, u0 + t + 0.0015, u1 - t - 0.0015, zb, zb + t, t + 0.0015, depth - 0.015, case)
    r, jh = spec['jar_r'], spec['jar_h']
    for row in spec['rows']:
        top = zb + row['shelf_zf'] * h
        if row['shelf_zf'] > 0.1:
            block(bm, face, u0 + t + 0.0015, u1 - t - 0.0015, top - 0.008, top, t + 0.0015, depth - 0.022, case)
        else:
            top = zb + t
        # the places, spread where two would touch
        us = [u0 + f * w for f, _ in row['jars']]
        lo, hi = u0 + t + r + 0.003, u1 - t - r - 0.003
        sp = 2 * r + 0.002
        us[0] = max(us[0], lo)
        for i in range(1, len(us)):
            us[i] = max(us[i], us[i - 1] + sp)
        if us[-1] > hi:
            us[-1] = hi
            for i in range(len(us) - 2, -1, -1):
                us[i] = min(us[i], us[i + 1] - sp)
        room = min(jh, (h * 0.137) - 0.014)
        for u, (_, colour) in zip(us, row['jars']):
            foot = face.p(u, top + 0.0015, depth * 0.52)
            body = room * 0.72
            lathe(bm, foot, [(r * 0.94, 0.0), (r, 0.006), (r, body), (r * 0.55, body + 0.012), (r * 0.55, room)], 7,
                  [mats[colour]] * 4, cap_bottom=mats[colour], cap_top=mats['cream'])
            block(bm, face, u - r * 0.62, u + r * 0.62, top + body * 0.30, top + body * 0.72,
                  depth * 0.52 + r + 0.0015, depth * 0.52 + r + 0.003, mats['cream'])        # its label
    bl, br_, bb = spec['bar']
    d0, d1 = depth - 0.013, depth
    block(bm, face, u0, u0 + bl, zb, zt, d0, d1, door)                               # the glazed door's frame
    block(bm, face, u1 - br_, u1, zb, zt, d0, d1, door)
    block(bm, face, u0 + bl + 0.0015, u1 - br_ - 0.0015, zt - br_, zt, d0, d1, door)
    block(bm, face, u0 + bl + 0.0015, u1 - br_ - 0.0015, zb, zb + bb, d0, d1, door)
    zl = zb + h * 0.47
    block(bm, face, u0 + 0.006, u0 + 0.030, zl - 0.018, zl + 0.012, d1 + 0.0015, d1 + 0.013, brass)   # the padlock
    return bm, face.p(uc, zb, 0.0), face, [], [(uc, zb + 0.05, -0.0015), (uc, zt - 0.05, -0.0015)]


# ------------------------------------------------------------------------------------------------- the clogs

# along a klomp from heel (t 0) to toe (t 1): half width, sole height, top height, as fractions of its length
CLOG = ((0.00, 0.085, 0.060, 0.200), (0.07, 0.170, 0.010, 0.330), (0.24, 0.200, 0.000, 0.370), (0.46, 0.205, 0.000, 0.370),
        (0.64, 0.205, 0.005, 0.315), (0.80, 0.180, 0.025, 0.245), (0.92, 0.115, 0.075, 0.205), (1.00, 0.028, 0.135, 0.180))
HOLE = (2, 3)          # the sections the foot opening spans
HOLE_K = (3, 4, 5)     # the ring points (of 14) that dip into it


def clog_bmesh(heel: Vector, x: Vector, y: Vector, z: Vector, length: float, mats: dict, dip: float = 0.16):
    """A wooden shoe: heel point, width, length and sole-to-top axes; the opening is dished into the top."""
    bm = bmesh.new()
    segs = 14
    rings = []
    for i, (t, hw, lo, hi) in enumerate(CLOG):
        mid, half = (lo + hi) / 2 * length, (hi - lo) / 2 * length
        ring = []
        for k in range(segs):
            a = 2 * math.pi * k / segs
            c, s = math.cos(a), math.sin(a)
            hz = mid + half * (s if s >= 0 else -abs(s) ** 0.6)          # a flatter sole
            if i in HOLE and k in HOLE_K:
                hz -= dip * length
            ring.append(bm.verts.new(heel + y * (t * length) + x * (hw * length * c) + z * hz))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for k in range(segs):
            f = _quad(bm, rings[i][k], rings[i][(k + 1) % segs], rings[i + 1][(k + 1) % segs], rings[i + 1][k], mats['clog'])
            f.smooth = True
    for ring, rev in ((rings[0], True), (rings[-1], False)):
        f = bm.faces.new(list(reversed(ring)) if rev else ring)
        f.material_index = mats['clog']
    # the dark of the opening: a skin 1.5 mm above the floor of the dish
    low, high = ([bm.verts.new(rings[i][k].co + z * 0.0015) for k in HOLE_K] for i in HOLE)
    for j in range(len(HOLE_K) - 1):
        _quad(bm, low[j], low[j + 1], high[j + 1], high[j], mats['hollow'])
    return bm


def _merge(dst, src):
    me = bpy.data.meshes.new('_tmp')
    src.to_mesh(me)
    src.free()
    dst.from_mesh(me)
    bpy.data.meshes.remove(me)


def clogs(item: dict, wall: Wall, mats: dict):
    """The pair on one cord: the left hangs toe down with its opening to the room, the right side-on, toe to the right.
    Returns (the pair with its cords, the card behind them)."""
    pts = measured(item, wall)
    body = {k: v for k, v in pts.items() if not k.startswith('tag')}
    face = face_for(item, wall, body)
    bm = bmesh.new()

    def vec(du, dz):
        return (face.right * du + UP * dz).normalized()

    # left clog
    (hu, hz), (tu, tz) = pts['a_top'], pts['a_bottom']
    ya = vec(tu - hu, tz - hz)
    za = face.front
    xa = ya.cross(za).normalized()
    la = math.hypot(tu - hu, tz - hz) * 1.02
    heel_a = face.p(hu, hz, 0.006)
    a = clog_bmesh(heel_a, xa, ya, za, la, mats)
    # right clog, seen from its side
    h_mid = ((pts['b_heel'][0] + pts['b_heel_low'][0]) / 2, (pts['b_heel'][1] + pts['b_heel_low'][1]) / 2)
    tu, tz = pts['b_toe']
    lb = math.hypot(tu - h_mid[0], tz - h_mid[1]) * 1.04
    yb = vec(tu - h_mid[0], tz - h_mid[1])
    zb = (UP - yb * yb.z).normalized()
    xb = yb.cross(zb).normalized()
    tree_a = BVHTree.FromBMesh(a)
    for step in range(30):
        heel_b = face.p(h_mid[0] + 0.004 * step, h_mid[1], 0.075) - zb * (0.185 * lb)
        b = clog_bmesh(heel_b, xb, yb, zb, lb, mats)
        if not BVHTree.FromBMesh(b).overlap(tree_a):
            break
        b.free()
    else:
        raise SystemExit('drive_floor: the two clogs cannot be parted')
    trees = [BVHTree.FromBMesh(a), BVHTree.FromBMesh(b)]
    _merge(bm, a)
    _merge(bm, b)
    pu, pz = pts['peg']
    # a cord from under the peg to the nearest point of each shoe, stopping 6 mm short of its skin
    for i, (side, tree) in enumerate(zip((-1.0, 1.0), trees)):
        start = face.p(pu + side * 0.005, pz - 0.014, 0.07)
        loc, _, _, dist = tree.find_nearest(start)
        cord = bmesh.new()
        tube(cord, [start, start.lerp(loc, max(0.0, 1.0 - 0.006 / dist))], 0.004, 6, mats['rope'])
        if dist <= 0.012 or BVHTree.FromBMesh(cord).overlap(trees[1 - i]):
            raise SystemExit(f'drive_floor: clog cord {i} has no clear run ({dist * 1000:.0f} mm to its shoe)')
        _merge(bm, cord)
    (u0, z1_), (u1, z0_) = pts['tag_tl'], pts['tag_br']
    tag = Face(wall, item['wall'], [u0, u1], [z0_, z1_])
    card = bmesh.new()                                          # the card tucked behind them, on the timber behind it
    block(card, tag, u0, u1, z0_, z1_, 0.0, 0.002, mats['cream'])
    backs = [(u, z, -0.0015) for u in (pu - 0.05, pu, pu + 0.05) for z in (pz - 0.18, pz - 0.1)]
    return (bm, face.p(pu, pz, 0.0), face, [(pu, pz, 0.085, 0.008, mats['stave'])], backs), (card, tag, (u0 + 0.01, z1_ - 0.01))


# ------------------------------------------------------------------------------------------------- scoop, gun, brush

def scoop(item: dict, wall: Wall, mats: dict):
    """The galvanised scoop hung by its wooden handle."""
    pts = measured(item, wall)
    face = face_for(item, wall, pts)
    bm = bmesh.new()
    tl, tr, br, bl = (pts[k] for k in ('tl', 'tr', 'br', 'bl'))
    slab(bm, face, [bl, br, tr, tl], 0.004, 0.008, mats['grey'])
    for top, bot, side in ((tl, bl, 1.0), (tr, br, -1.0)):                             # its raised sides
        slab(bm, face, [(bot[0], bot[1]), (bot[0] + 0.004 * side, bot[1]), (top[0] + 0.004 * side, top[1]), (top[0], top[1])]
             if side > 0 else
             [(bot[0] + 0.004 * side, bot[1]), (bot[0], bot[1]), (top[0], top[1]), (top[0] + 0.004 * side, top[1])],
             0.0095, 0.040, mats['grey'])
    (cu, cz), (hu, hz) = pts['collar'], pts['handle_top']
    tube(bm, [face.p(cu, cz - 0.02, 0.025), face.p(cu, cz + 0.02, 0.025)], 0.0155, 10, mats['iron'], smooth=True)
    tube(bm, [face.p(cu, cz + 0.022, 0.025), face.p(hu, hz, 0.025)], 0.012, 8, mats['stave'])
    return (bm, face.p(hu, hz, 0.0), face, [(hu, hz - 0.02, 0.0115, 0.005, mats['iron'])],
            [(cu, (tl[1] + bl[1]) / 2, 0.0025)])


def gun_and_brush(item: dict, wall: Wall, mats: dict):
    """On the east corner post: the grease gun over a rope lashing, and the wooden hand brush beside it."""
    pts = measured(item, wall)
    face = face_for(item, wall, pts)
    bm = bmesh.new()
    d = 0.058

    def at(label, dz=0.0, du=0.0, depth=d):
        u, z = pts[label]
        return face.p(u + du, z + dz, depth)

    tube(bm, [at('gun_hook'), at('gun_rod_bottom', 0.002)], 0.0058, 6, mats['grey'])
    tube(bm, [at('gun_rod_bottom'), at('gun_tube_top', 0.0035)], 0.0150, 10, mats['iron'])
    tube(bm, [at('gun_tube_top', 0.0015), at('gun_tube_bottom', 0.001)], 0.0165, 10, mats['white'])
    tube(bm, [at('gun_tube_bottom', -0.0008), at('gun_tube_bottom', -0.016)], 0.0235, 10, mats['grey'])
    n0, n1 = pts['gun_nozzle_start'], pts['gun_nozzle_end']
    mid = ((n0[0] + n1[0]) / 2, (n0[1] + n1[1]) / 2 + 0.018)
    tube(bm, [face.p(n0[0], n0[1], d), face.p(mid[0], mid[1], d), face.p(n1[0], n1[1], d)], 0.009, 8, mats['brass'])
    (tu, tz), (bu, bz) = pts['gun_tag_top'], pts['gun_tag_bottom']
    slab(bm, face, [(bu - 0.008, bz), (bu + 0.008, bz), (tu + 0.008, tz), (tu - 0.008, tz)], d - 0.004, d + 0.004, mats['brass'])
    if pts['gun_tube_bottom'][1] - 0.018 > n0[1] + 0.0125:                     # the neck down to the nozzle's elbow
        tube(bm, [at('gun_tube_bottom', -0.018), face.p(n0[0], n0[1] + 0.0108, d)], 0.007, 6, mats['iron'])
    tube(bm, [face.p(n0[0], n0[1] - 0.0108, d), face.p(tu, tz + 0.0015, d)], 0.003, 5, mats['iron'])   # the tag's link
    # the lashing round the post, behind the gun
    (lu, lz), (ru, rz) = pts['lash_left'], pts['lash_right']
    lu = max(lu, -wall.post_half + 0.018)
    uz = [(lu + (ru - lu) * s, lz + (rz - lz) * s - 0.016 * math.sin(math.pi * s)) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    tube(bm, [face.p(u, z, 0.019) for u, z in uz], 0.0165, 8, mats['sack'])
    over = []                                                    # the rope lies on it, square to its run
    for i, (u, z) in enumerate(uz):
        (au, az), (bu_, bz_) = uz[max(0, i - 1)], uz[min(len(uz) - 1, i + 1)]
        ln = math.hypot(bu_ - au, bz_ - az)
        du, dz = (bu_ - au) / ln, (bz_ - az) / ln
        up_side = 1.0 if du > 0 else -1.0
        over.append(face.p(u - dz * up_side * 0.031, z + du * up_side * 0.031, 0.019))
    tube(bm, over, 0.011, 8, mats['rope'])
    # the brush
    (ou, oz) = pts['brush_loop']
    loop = [face.p(ou + 0.011 * math.sin(2 * math.pi * k / 10), oz - 0.0165 + 0.011 * math.cos(2 * math.pi * k / 10), 0.024)
            for k in range(11)]
    tube(bm, loop, 0.003, 5, mats['rope'])
    (nu, nz), (lu, lz), (ru, rz), (bu, bz) = pts['brush_neck'], pts['brush_left'], pts['brush_right'], pts['brush_bottom']
    tube(bm, [face.p(ou, oz - 0.0325, 0.024), face.p(nu, nz + 0.004, 0.024)], 0.009, 8, mats['stave'])
    half = (ru - lu) / 2
    cu = (ru + lu) / 2
    shape = ((0.00, 0.28, 0.0), (0.20, 0.50, 0.4), (0.50, 0.95, 0.9), (0.70, 1.00, 1.0), (0.88, 0.84, 1.0), (1.00, 0.42, 1.0))
    sections = []
    for t, wf, blend in shape:
        z = nz + (bz - nz) * t
        u = nu + (cu - nu) * blend
        sections.append([bm.verts.new(face.p(u + half * wf * math.cos(2 * math.pi * k / 12), z,
                                             0.026 + 0.016 * math.sin(2 * math.pi * k / 12))) for k in range(12)])
    for i in range(len(sections) - 1):
        for k in range(12):
            f = _quad(bm, sections[i][k], sections[i][(k + 1) % 12], sections[i + 1][(k + 1) % 12], sections[i + 1][k], mats['brush'])
            f.smooth = True
    for ring in (sections[0], sections[-1]):
        f = bm.faces.new(ring)
        f.material_index = mats['brush']
    (su, sz) = pts['brush_bristle_bottom']
    slab(bm, face, [(su - half * 0.7, sz), (su + half * 0.5, sz + 0.004), (bu + half * 0.55, bz - 0.003), (bu - half * 0.65, bz - 0.003)],
         0.012, 0.038, mats['hollow'])
    gu, gz = pts['gun_hook']
    return (bm, face.p(gu, gz, 0.0), face,
            [(gu, gz + 0.0125, 0.050, 0.0055, mats['iron']), (ou, oz + 0.004, 0.030, 0.005, mats['iron'])], [])


# ------------------------------------------------------------------------------------------------- cards and the arrow

A4 = (0.210, 0.297)


def true_size(pts: dict, width: float, height: float) -> dict:
    """The measured corners (u across, z up) set to a known sheet's size about their middle, keeping their tilt."""
    tl, tr, br, bl = (pts[k] for k in ('tl', 'tr', 'br', 'bl'))
    uc, zc = (sum(p[i] for p in (tl, tr, br, bl)) / 4 for i in (0, 1))
    ax, az = tr[0] - tl[0] + br[0] - bl[0], tr[1] - tl[1] + br[1] - bl[1]       # across
    n = math.hypot(ax, az)
    ax, az = ax / n, az / n
    dx, dz = az, -ax                                                            # down, square to it
    if dz > 0:
        dx, dz = -dx, -dz
    at = lambda s, t: (uc + s * width / 2 * ax + t * height / 2 * dx, zc + s * width / 2 * az + t * height / 2 * dz)
    return {'tl': at(-1, -1), 'tr': at(1, -1), 'br': at(1, 1), 'bl': at(-1, 1)}


def paper(item: dict, wall: Wall, mats: dict, size: tuple | None = None, printed: str | None = None):
    """A sheet pinned flat (its corners as measured, so it keeps its tilt). `size` sets a known paper size; `printed`
    is a chart material for the whole sheet: the face takes the page once (u across, v up), the edges and back take its
    blank bottom-right margin. One material, so the sheet stays one mesh (two would meet round its rim as a clash)."""
    pts = measured(item, wall)
    face = face_for(item, wall, pts, margin=0.0)
    if size:
        pts = {**pts, **true_size(pts, *size)}
    bm = bmesh.new()
    own_uv = bm.faces.layers.int.new('cyl_uv')       # faces that bring their own UVs (props.py's UV writer)
    uv = bm.loops.layers.uv.new('UVMap')
    tl, tr, br, bl = (pts[k] for k in ('tl', 'tr', 'br', 'bl'))

    def corner(s, t):                                                                  # s across, t down
        top = (tl[0] + (tr[0] - tl[0]) * s, tl[1] + (tr[1] - tl[1]) * s)
        bot = (bl[0] + (br[0] - bl[0]) * s, bl[1] + (br[1] - bl[1]) * s)
        return top[0] + (bot[0] - top[0]) * t, top[1] + (bot[1] - top[1]) * t

    d = 0.002
    ring = ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0))                              # anticlockwise from the room
    front = [bm.verts.new(face.p(*corner(s, t), d)) for s, t in ring]
    back = [bm.verts.new(face.p(*corner(s, t), 0.0)) for s, t in ring]
    stock = mats[printed or 'paper']
    faces = [_quad(bm, *front, stock), _quad(bm, *reversed(back), stock)]
    faces += [_quad(bm, back[i], back[(i + 1) % 4], front[(i + 1) % 4], front[i], stock) for i in range(4)]
    if printed:
        blank = ((0.80, 0.07), (0.80, 0.02), (0.95, 0.02), (0.95, 0.07))
        for k, f in enumerate(faces):
            f[own_uv] = 1
            for loop, st in zip(f.loops, blank if k else [(s, 1.0 - t) for s, t in ring]):
                loop[uv].uv = st
    uc = sum(p[0] for p in (tl, tr, br, bl)) / 4
    zc = sum(p[1] for p in (tl, tr, br, bl)) / 4
    backs = [(*corner(s, t), -0.0015) for s, t in ((0.5, 0.06), (0.06, 0.06), (0.94, 0.06), (0.5, 0.5))]
    return bm, face.p(uc, zc, 0.0), face, [], backs


def _inset(poly, by):
    """A polygon (anticlockwise) moved inwards by `by`, mitred."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        def inward(p, q):
            dx, dy = q[0] - p[0], q[1] - p[1]
            ln = math.hypot(dx, dy)
            return -dy / ln, dx / ln
        n1, n2 = inward(a, b), inward(b, c)
        mx, my = n1[0] + n2[0], n1[1] + n2[1]
        ln = math.hypot(mx, my)
        mx, my = mx / ln, my / ln
        reach = min(by / max(0.35, mx * n1[0] + my * n1[1]), 2.2 * by)
        out.append((b[0] + mx * reach, b[1] + my * reach))
    return out


def arrow(item: dict, wall: Wall, mats: dict):
    """The green way-out arrow with its white border and notched tail, pointing down."""
    pts = measured(item, wall)
    face = face_for(item, wall, pts, margin=0.0)
    bm = bmesh.new()
    shaft = pts['tail_r'][0] - pts['tail_l'][0]
    neck_l = pts['neck']
    neck_r = (neck_l[0] + shaft, neck_l[1])
    outline = [pts['tip'], pts['head_r'], neck_r, pts['tail_r'], pts['notch'], pts['tail_l'], neck_l, pts['head_l']]
    inner = _inset(outline, 0.011)
    d = 0.004
    front = [bm.verts.new(face.p(u, z, d)) for u, z in outline]
    back = [bm.verts.new(face.p(u, z, 0.0)) for u, z in outline]
    n = len(outline)
    for i in range(n):
        j = (i + 1) % n
        _quad(bm, back[i], back[j], front[j], front[i], mats['paper'])
    f = bm.faces.new(front)
    f.material_index = mats['paper']
    f = bm.faces.new(list(reversed(back)))
    f.material_index = mats['paper']
    f = bm.faces.new([bm.verts.new(face.p(u, z, d + 0.0015)) for u, z in inner])
    f.material_index = mats['arrow']
    uc = sum(p[0] for p in outline) / n
    zc = sum(p[1] for p in outline) / n
    backs = [(neck_l[0] + shaft / 2, z, -0.0015) for z in (pts['notch'][1] - 0.02, neck_l[1], pts['tip'][1] + 0.05)]
    return bm, face.p(uc, zc, 0.0), face, [], backs


# ------------------------------------------------------------------------------------------------- build

PALETTE = {
    'stave': ('weathered-oak', 'chalk-dusted'), 'hoop': ('mill-props', 'apron-grey'),
    'band_green': ('ext-mill-paint', 'zaans-green'), 'band_dark': ('ext-mill-paint', 'cap-blue'),
    'lid': ('weathered-oak', 'chalk-whitened'), 'sack': ('ext-mill-paint', 'cap-blue'),
    'case': ('ext-mill-paint', 'zaans-green'), 'door': ('weathered-oak', 'chalk-dusted'),
    'brass': ('mill-props', 'apron-yellow'), 'clog': ('mill-props', 'apron-yellow'),
    'hollow': ('cap-brake-blocks', 'charred-elm'), 'brush': ('weathered-oak', 'chalk-dusted'),
    'rope': ('rope', 'indoor'), 'iron': ('wrought-iron', 'default'), 'notice': ('mill-signage', 'drive-wall-notice'),
    'grey': ('mill-props', 'apron-grey'), 'white': ('ext-mill-paint', 'rail-white'), 'paper': ('ext-mill-paint', 'rail-white'),
    'arrow': ('ext-mill-paint', 'zaans-green'),
    # the jars, in the colours
    'green': ('mill-paint-greens', 'light-green'),
    'cream': ('weathered-oak', 'chalk-whitened'), 'tan': ('weathered-oak', 'chalk-whitened'),
    'ochre': ('mill-props', 'apron-yellow'), 'brown': ('weathered-oak', 'chalk-dusted'),
    'darkbrown': ('cap-brake-blocks', 'charred-elm'), 'red': ('mill-paint-greens', 'red-accent'),
    'redpink': ('mill-paint-greens', 'red-accent'), 'redbrown': ('ext-mill-paint', 'wheel-red'),
    'palegreen': ('ext-mill-paint', 'skirt-green'), 'blue': ('ext-mill-paint', 'cap-blue'),
    'paleblue': ('ext-mill-paint', 'stage-door-blue'),
}


def hanging_shelf(item: dict, wall: Wall, mats: dict):
    """A plank held off the wall by two thin struts up to one nail above its middle, with the small dark jar on it
    (walk 1 f1442/f1448 for where, IMG_2037 f93 for what).  It hangs where measured, so it is not settled."""
    pts = measured(item, wall)
    (u0, z0), (u1, z1) = pts['left'], pts['right']
    uc, zc = (u0 + u1) / 2, (z0 + z1) / 2
    d0 = item['off']
    d1, half = d0 + item['depth'], item['thick'] / 2
    face = Face(wall, item['wall'], [u0, u1], [zc, zc + item['nail_up']])
    bm = bmesh.new()
    block(bm, face, u0, u1, zc - half, zc + half, d0, d1, mats['door'])
    top = face.p(uc, zc + item['nail_up'], 0.013)
    for u in (u0 + 0.05, u1 - 0.05):
        tube(bm, [face.p(u, zc + half + 0.006, (d0 + d1) / 2), top], 0.008, 8, mats['door'])
    wall.peg(bm, face, face.p(uc, zc + item['nail_up'], 0.003), 0.005, mats['iron'])
    base = face.p(uc, zc + half + 0.001, (d0 + d1) / 2)
    r, h = item['jar']
    lathe(bm, base, [(r * 0.92, 0.0), (r, h * 0.12), (r, h * 0.68), (r * 0.45, h * 0.86), (r * 0.45, h)], 14,
          [mats['darkbrown']] * 4, cap_bottom=mats['darkbrown'], cap_top=mats['tan'])
    return bm, face.p(uc, zc, (d0 + d1) / 2), face


def hose_pipe(item: dict, wall: Wall, mats: dict):
    """The white water pipe up from the hose reel with its shut-off valve (IMG_2052 f1323).  It runs on the wall's boards
    and stops where a brace or rail of the model crosses it, as it passes behind them."""
    pts = measured(item, wall)
    n = wall.normal(item['wall'])
    right = wall.right_of(n)
    u, z0 = pts['foot']
    zv, zm = pts['valve'][1], pts['upper'][1]
    r = item['r']
    boards = max(wall.hit(n, u, z) + wall.lean * (z - z0) for z in (z0, zv, zm))     # the deepest: boards, not a brace

    def p(z: float, off: float = 0.0) -> Vector:                                     # on the axis; off = into the room
        return n * (boards - r - item['gap'] - wall.lean * (z - z0) - off) + right * u + UP * z

    along = (p(z0 + 1.0) - p(z0)).normalized()
    full = (p(zm) - p(z0)).length
    run = lambda a, d, length: stops(wall.bvh, a, d, right * (2 * r), n * (2 * r), length)
    low, above = run(p(z0), along, full), run(p(zm), along, 0.5)
    bm = bmesh.new()
    if low >= full:
        tube(bm, [p(z0), p(zm) + along * above], r, 10, mats['white'])
    else:
        tube(bm, [p(z0), p(z0) + along * low], r, 10, mats['white'])
        tube(bm, [p(zm) - along * run(p(zm), -along, full), p(zm) + along * above], r, 10, mats['white'])
    body = item['valve_r']
    proud = body - r                                 # the body is fatter than the pipe: forward, so its back clears too
    tube(bm, [p(zv - 0.055, proud), p(zv + 0.055, proud)], body, 12, mats['white'])
    # its lever, a hair in front of the body
    knob = p(zv, proud + body + 0.008 + 0.0015)
    tube(bm, [knob - right * 0.012, knob + right * 0.075], 0.008, 8, mats['iron'])
    return bm, p(z0), n


def _brick(bm, a: Vector, along: Vector, across: Vector, up: Vector, mat: int):
    """A square-cut timber: from the middle of one end `a`, `along` to the other, `across` x `up` its section."""
    v = [bm.verts.new(a + along * e + across * i + up * j) for e in (0.0, 1.0) for i in (-0.5, 0.5) for j in (-0.5, 0.5)]
    for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        _quad(bm, *(v[k] for k in q), mat)


def sw_ropes(item: dict, wall: Wall, mats: dict):
    """The two rope bundles on the south-west side and the rail they hang from (walk 1 f807 from the north, f1516 from
    the north-east; recon's stereo and splat points agree).  The rail is not in the wall model: it is built here.  Its
    south-east end is square where the frames show it (f1492..f1532); north-west it runs on to the wall (f1668, f1924)."""
    low = Vector(v4.point(item['rail']['low'], wall.z_floor))
    high = Vector(v4.point(item['rail']['high'], wall.z_floor))
    right = Vector((high.x - low.x, high.y - low.y, 0.0)).normalized()      # along the rail, towards the north-west
    n = Vector((-right.y, right.x, 0.0))                                     # out towards the wall
    face = (low.dot(n) + high.dot(n)) / 2
    z0, z1 = low.z, high.z
    depth = item['rail']['depth']
    end = n * (face + depth / 2) + right * low.dot(right) + UP * ((z0 + z1) / 2)
    reach = stops(wall.bvh, end, right, n * depth, UP * (z1 - z0), 4.0)
    if reach >= 4.0:
        raise SystemExit('drive_floor: the rope rail finds no wall timber to end on')
    bm = bmesh.new()
    _brick(bm, end, right * reach, n * depth, UP * (z1 - z0), mats['door'])
    origin = None
    for coil in item['coils']:
        c = Vector(v4.point(coil['at'], wall.z_floor))
        half_w, half_h = coil['half']
        top = c + UP * half_h
        # the bundle: four long loops of rope sharing their top, a little apart front to back
        for d, wide, long, side in ((-0.024, 1.00, 1.00, 0.000), (-0.008, 0.80, 0.96, 0.010), (0.008, 0.92, 0.88, -0.012),
                                    (0.024, 0.68, 0.98, 0.004)):
            h = half_h * long
            loop = [top - UP * h + n * d + right * (side + half_w * wide * math.cos(t)) + UP * (h * math.sin(t))
                    for t in (math.pi / 2 + 2 * math.pi * k / 24 for k in range(25))]
            tube(bm, loop, 0.012, 7, mats['rope'])
        for drop in (0.085, 0.108, 0.131):                                  # the turns that bind it
            ring = [top - UP * drop + right * (half_w * 0.46 * math.cos(t)) + n * (0.040 * math.sin(t))
                    for t in (2 * math.pi * k / 16 for k in range(17))]
            tube(bm, ring, 0.010, 7, mats['rope'])
        # a loop of it up over a peg driven into the rail, a hair off the iron all the way round
        peg = top + UP * item['peg_up'] + n * ((face - c.dot(n)) - 0.035)
        keep = 0.009 + 0.011 + 0.002
        over = [peg + right * (keep * math.cos(math.pi * k / 6)) + UP * (keep * math.sin(math.pi * k / 6)) for k in range(7)]
        tube(bm, [top + right * 0.016] + over + [top - right * 0.016], 0.011, 7, mats['rope'])
        tube(bm, [peg - n * 0.016, peg + n * (0.035 - 0.001)], 0.009, 8, mats['iron'])
        origin = origin or c
    return bm, origin, n


def notice_pose(V: dict):
    """sign-drive-notice (the sheet by the south-east corner): (back-face centre, normal into the room, width, height)."""
    data = load()
    item = data['wall']['sign-drive-notice']
    wall = Wall(V)
    pts = measured(item, wall)
    face = face_for(item, wall, pts, margin=0.0)
    w = (pts['tr'][0] - pts['tl'][0] + pts['br'][0] - pts['bl'][0]) / 2
    h = (pts['tl'][1] + pts['tr'][1] - pts['bl'][1] - pts['br'][1]) / 2
    uc = sum(pts[k][0] for k in pts) / 4
    zc = sum(pts[k][1] for k in pts) / 4
    sheet = bmesh.new()
    block(sheet, face, uc - w / 2, uc + w / 2, zc - h / 2, zc + h / 2, 0.0, 0.004, 0)
    off, slid, depth = wall.settle(sheet, face)
    sheet.free()
    print(f'drive floor: sign-drive-notice on {item["wall"]}, back {depth:.3f} m from the upright'
          + (f', slid {slid * 100:+.1f} cm' if slid else ''))
    return face.p(uc, zc, 0.0) + off, face.front, w, h


def build(V: dict, ensure, finalize, yaw_for_front, group):
    """Every drive-floor object this module owns, under `group` (part:drive-barrels)."""
    data = load()
    wall = Wall(V)
    slots, mats = [], {}
    for name, (mid, variant) in PALETTE.items():
        key = f'{mid}/{variant}'
        found = next((i for i, (k, _) in enumerate(slots) if k == key), None)
        if found is None:
            slots.append((key, ensure(mid, variant)))
            found = len(slots) - 1
        mats[name] = found
    pairs = [m for _, m in slots]

    for obj_id, k in data['barrels'].items():
        bm, at, moved = keg(data['keg'], k, wall, mats)
        print(f'drive floor: {obj_id} at {at.x:.3f}, {at.y:.3f}' + (f' (moved {moved * 100:.1f} cm in off the wall)' if moved else ''))
        finalize(obj_id, bm, pairs, at, 0.0, group)

    bm, origin, out = hose_pipe(data['hose_pipe'], wall, mats)
    finalize('drive-hose-pipe-1', bm, pairs, origin, yaw_for_front(-out), group)

    bm, origin, out = sw_ropes(data['sw_ropes'], wall, mats)
    finalize('drive-sw-ropes-1', bm, pairs, origin, yaw_for_front(-out), group)

    w = data['wall']
    clog_body, (card, tag, (cu, cz)) = clogs(w['drive-clog-1'], wall, mats)
    made = {
        'drive-cabinet-1': cabinet(data['cabinet'], w['drive-cabinet-1'], wall, mats),
        'drive-clog-1': clog_body,
        'drive-dustpan-1': scoop(w['drive-dustpan-1'], wall, mats),
        'drive-broom-1': gun_and_brush(w['drive-broom-1'], wall, mats),
        'drive-wall-label-1': paper(w['drive-wall-label-1'], wall, mats),
        'drive-wall-a4-1': paper(w['drive-wall-a4-1'], wall, mats, size=A4, printed='notice'),
        'drive-exit-arrow-1': arrow(w['drive-exit-arrow-1'], wall, mats),
    }
    bm, origin, face = hanging_shelf(w['drive-nw-hanging-shelf-1'], wall, mats)
    finalize('drive-nw-hanging-shelf-1', bm, pairs, origin, yaw_for_front(face.front), group)

    for obj_id, (bm, origin, face, pegs, backs) in made.items():
        off, slid, depth = wall.settle(bm, face)
        bmesh.ops.translate(bm, verts=bm.verts, vec=off)
        for u, z, d, r, mat in pegs:
            wall.peg(bm, face, face.p(u, z, d) + off, r, mat)
        if obj_id == 'drive-clog-1':
            card_off, _, _ = wall.settle(card, tag, extra=BVHTree.FromBMesh(bm))
            bmesh.ops.translate(card, verts=card.verts, vec=card_off)
            wall.fasten(card, tag, [tag.p(cu, cz, -0.0015) + card_off], mats['iron'])
            _merge(bm, card)
        nailed = bool(backs) and wall.fasten(bm, face, [face.p(u, z, d) + off for u, z, d in backs], mats['iron'])
        print(f'drive floor: {obj_id} on {w[obj_id]["wall"]}, back {depth:.3f} m from the upright'
              + (f', slid {slid * 100:+.1f} cm' if slid else '') + (', nailed' if nailed else ''))
        finalize(obj_id, bm, pairs, origin + off, yaw_for_front(face.front), group)
