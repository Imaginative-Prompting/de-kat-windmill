"""The north down-stair from the drive floor to the ground floor, with its hatch and guard, as IMG_2052 shows the top
(f1383, f1400, f1414) and IMG_2053 shows the foot (f24, f48): a steep open flight on two stringers with its tread tenons
through them, a round pole and a flat board raked down its right side and a pole down its left, each ending on a short
crossbar over the foot, an upright prop under the right stringer, and on the drive floor four posts with level boards
running to the wall on both sides of the hatch.

Numbers: blender/measured/drive-floor.json "down_stair".  The flight hangs from the hatch's near lip at its measured rake
and ends on floors.z['floor-0'] wherever that is; its treads divide the real rise.  Pieces that reach the model's wall
stop on it: the rails break where the wall under the drive floor (or the shed) crosses them, and are whole again if
it moves out.  The left rail's crossbar is a copy of the right one (no frame sees it).

build_mill.py takes the hatch from Flight.hatch() before it cuts floor 1, and the three meshes from stair(), rails()
and guard().  The rails are an object of their own: they hang between the guard's posts and the stringers.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import v4
from .drive_floor import load, stops
from .drive_stair import DUSTY, SKIN, TIMBER, _board, _post, _solid

CAP = 'bed-stone'       # the grey cap on the corner post
CLEAR = 0.004           # a piece to the wall it stops against


def _overlap(a, b, gap: float = 0.003) -> bool:
    """Do two convex outlines in the side view come within gap of each other?"""
    for poly in (a, b):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            nx, ny = q[1] - p[1], p[0] - q[0]
            size = math.hypot(nx, ny)
            pa = [(x * nx + y * ny) / size for x, y in a]
            pb = [(x * nx + y * ny) / size for x, y in b]
            if max(pa) + gap < min(pb) or max(pb) + gap < min(pa):
                return False
    return True


def _wall_tree(*names: str) -> BVHTree:
    bpy.context.view_layer.update()
    verts, polys = [], []
    for name in names:
        ob = bpy.data.objects[name]
        mw, base = ob.matrix_world, len(verts)
        verts += [mw @ v.co for v in ob.data.vertices]
        polys += [[base + i for i in p.vertices] for p in ob.data.polygons]
    return BVHTree.FromPolygons(verts, polys)


class Flight:
    """The flight's own frame: s runs down it (level), t to its right, z is the model's height."""

    def __init__(self, z0: float, z1: float, floor_thickness: float):
        self.d = load()['down_stair']
        a = Vector((*v4.point(self.d['lip']), 0.0))
        b = Vector((*v4.point(self.d['toward']), 0.0))
        self.lip = a
        self.down = (b - a).normalized()
        self.right = Vector((self.down.y, -self.down.x, 0.0))
        self.z0, self.z1 = z0, z1
        self.under = z1 - floor_thickness
        rake = math.radians(self.d['rake_deg'])
        self.sin, self.cos = math.sin(rake), math.cos(rake)
        self.cot = self.cos / self.sin
        self.foot = (z1 - z0) * self.cot          # where the stringers' top edge meets the ground floor

    def at(self, s: float, t: float, z: float) -> Vector:
        p = self.lip + self.down * s + self.right * t
        return Vector((p.x, p.y, z))

    def edge(self, z: float) -> float:
        """s of the stringers' top edge at height z."""
        return (self.z1 - z) * self.cot

    def h(self, z_v4: float) -> float:
        return v4.on_floor(z_v4, self.z1)

    def hatch(self):
        """The hole in floor 1 as build_mill keeps them: (centre, axis, half along it, half across)."""
        (s0, s1), (t0, t1) = self.d['hatch']['s'], self.d['hatch']['t']
        return self.at((s0 + s1) / 2, (t0 + t1) / 2, 0.0), self.down.copy(), (s1 - s0) / 2, (t1 - t0) / 2

    def _side(self, mb, outline, t0: float, t1: float, mat: str, along: Vector):
        """A flat piece: an outline of (s, z) seen from the flight's side, from t0 to t1."""
        pts = [(float(s), float(z)) for s, z in outline]
        if sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1])) < 0:
            pts.reverse()
        _solid(mb, [self.at(s, t0, z) for s, z in pts], [self.at(s, t1, z) for s, z in pts], mat, along)

    def _in_front(self, wall: BVHTree, near: BVHTree, a: Vector, b: Vector,
                  section: list[Vector]) -> list[tuple[float, float]]:
        """The stretches of the line a -> b, in metres from a, where a piece of this cross-section stays in front of the
        wall (seen from the middle of the mill) and touches nothing of `near`."""
        length = (b - a).length
        u = (b - a) / length
        spans, start, last = [], None, 0.0
        for i in range(int(length / 0.01) + 2):
            k = min(length, i * 0.01)
            free = True
            for off in section:
                q = a + u * k + off
                out = Vector((q.x, q.y, 0.0)).normalized()
                if wall.ray_cast(q - out * 0.6, out, 0.6 + CLEAR)[0] is not None or near.find_nearest(q, CLEAR)[0] is not None:
                    free = False
                    break
            if free and start is None:
                start = k
            if not free and start is not None:
                spans.append((start, last))
                start = None
            last = k
        if start is not None:
            spans.append((start, length))
        return [(k0, k1) for k0, k1 in spans if k1 - k0 > 0.15]

    def _crossbar(self, pole: dict) -> list[Vector]:
        """Its side outline: square on the stringer, the other end cut to the pole it carries."""
        c = self.d['crossbar']
        p1 = Vector((self.foot + c['from'][0], self.z0 + c['from'][1]))
        p2 = Vector((self.foot + c['to'][0], self.z0 + c['to'][1]))
        e = (p2 - p1).normalized()
        up = Vector((-e.y, e.x)) * (c['height'] / 2)
        s_top, z_top = pole['top'][0], self.h(pole['top'][1])
        off = (pole['r'] + SKIN) / self.sin

        def meet(q):
            return q + e * ((s_top + (z_top - q.y) * self.cot - off - q.x) / (e.x + e.y * self.cot))

        return [p1 - up, meet(p1 - up), meet(p1 + up), p1 + up]

    def stair(self, mb):
        d = self.d
        st, tread = d['stringer'], d['tread']
        slope = self.down * self.cos - Vector((0.0, 0.0, self.sin))
        # stringers: their top edge leaves the lip at floor level and stops on the ground floor; notched under floor 1
        across = st['width'] / self.sin
        for tc in st['t']:
            self._side(mb, [(SKIN, self.z1 - SKIN / self.cot), (self.edge(self.z0 + SKIN), self.z0 + SKIN),
                            (self.edge(self.z0 + SKIN) - across, self.z0 + SKIN),
                            (self.edge(self.under - SKIN) - across, self.under - SKIN), (SKIN, self.under - SKIN)],
                       tc - st['thick'] / 2, tc + st['thick'] / 2, TIMBER, slope)
        # treads
        steps = max(2, round((self.z1 - self.z0) / d['riser']))
        heights = [self.z1 - (self.z1 - self.z0) * i / steps for i in range(1, steps)]
        t0, t1 = st['t'][0] + st['thick'] / 2 + SKIN, st['t'][1] - st['thick'] / 2 - SKIN
        for z in heights:
            s1 = self.edge(z) - SKIN
            s0 = s1 - tread['depth']
            self._side(mb, [(s0, z - tread['thick']), (s1, z - tread['thick']), (s1, z), (s0, z)], t0, t1, TIMBER,
                       self.right)
        # the prop, and the tread tenons that show past both stringers (not where a crossbar or the prop covers one)
        bars = {side: self._crossbar(d[f'pole_{side}']) for side in ('w', 'e')}
        prop = d['prop']
        s = self.foot - prop['back']
        outline = [(s - prop['size'][0] / 2, self.z0 + SKIN), (s + prop['size'][0] / 2, self.z0 + SKIN),
                   (s + prop['size'][0] / 2, self.z0 + prop['up']), (s - prop['size'][0] / 2, self.z0 + prop['up'])]
        face = st['t'][1] + st['thick'] / 2 + SKIN
        self._side(mb, outline, face, face + prop['size'][1], TIMBER, Vector((0.0, 0.0, 1.0)))
        blocked = {'w': [[tuple(p) for p in bars['w']]], 'e': [[tuple(p) for p in bars['e']], outline]}
        for side, tc, out in (('w', st['t'][0], -1), ('e', st['t'][1], 1)):
            face = tc + out * (st['thick'] / 2 + SKIN)
            for z in heights:
                tenon = [(self.edge(z) - 0.05, z - 0.034), (self.edge(z) - 0.012, z - 0.034),
                         (self.edge(z) - 0.012, z - 0.004), (self.edge(z) - 0.05, z - 0.004)]
                if not any(_overlap(tenon, other) for other in blocked[side]):
                    self._side(mb, tenon, *sorted((face, face + out * 0.012)), TIMBER, self.right)

    def rails(self, mb):
        wall = _wall_tree('part:base')
        near = _wall_tree('part:base', 'part:shed')
        d = self.d
        slope = self.down * self.cos - Vector((0.0, 0.0, self.sin))
        bars = {side: self._crossbar(d[f'pole_{side}']) for side in ('w', 'e')}
        for side, bar in bars.items():
            e = (bar[1] - bar[0]).normalized()
            self._side(mb, bar, *d['crossbar'][f't_{side}'], TIMBER, self.down * e.x + Vector((0.0, 0.0, e.y)))
        for key in ('pole_e', 'pole_w'):
            pole = d[key]
            s_top, z_top = pole['top'][0], self.h(pole['top'][1])
            z_end = self.z0 + pole['foot_up']
            a = self.at(s_top, pole['t'], z_top)
            b = self.at(s_top + (z_top - z_end) * self.cot, pole['t'], z_end)
            u = (b - a).normalized()
            turn = Vector((0.0, 0.0, 1.0)).rotation_difference(u).to_matrix().to_4x4()
            r = pole['r']
            up = u.cross(self.right)
            section = [(self.right * math.cos(k * math.pi / 4) + up * math.sin(k * math.pi / 4)) * r for k in range(8)]
            for k0, k1 in self._in_front(wall, near, a, b, section):
                mb.cylinder(r, k0, k1, n=12, m=Matrix.Translation(a) @ turn, mat=TIMBER)
        self._flat_rail(mb, wall, near, bars['e'], slope)

    def _flat_rail(self, mb, wall: BVHTree, near: BVHTree, bar: list[Vector], slope: Vector):
        """The right side's board rail: square at the top, its foot let down onto the crossbar."""
        rail = self.d['board_e']
        top = Vector((rail['top'][0], self.h(rail['top'][1])))
        u = Vector((self.cos, -self.sin))
        half = Vector((self.sin, self.cos)) * (rail['width'] / 2)
        e = (bar[2] - bar[3]).normalized()                       # the crossbar's top edge
        n = Vector((-e.y, e.x))

        def meet(q):
            return q + u * (n.dot(bar[3] + n * SKIN - q) / n.dot(u))

        foot = [meet(top + half), meet(top - half)]
        length = ((foot[0] + foot[1]) / 2 - top).length
        t0, t1 = rail['t']
        mid = (t0 + t1) / 2
        a = self.at(top.x, mid, top.y)
        b = self.at(*((top + u * length).x, mid, (top + u * length).y))
        wide = self.down * half.x + Vector((0.0, 0.0, half.y))
        thick = self.right * ((t1 - t0) / 2)
        section = [wide + thick, wide - thick, -wide + thick, -wide - thick]
        for k0, k1 in self._in_front(wall, near, a, b, section):
            upper = [top + u * k0 + half, top + u * k0 - half]
            lower = foot if k1 >= length - 1e-6 else [top + u * k1 + half, top + u * k1 - half]
            self._side(mb, [upper[0], upper[1], lower[1], lower[0]], t0, t1, TIMBER, slope)

    def guard(self, mb):
        wall = _wall_tree('part:base', 'part:weeg')
        d = self.d
        for post in d['posts'].values():
            s, t = post['at']
            top = self.h(post['top'])
            _post(mb, self.at(s, t, self.z1 + SKIN), self.at(s, t, top), post['size'], self.down, DUSTY)
            if post.get('cap'):
                _post(mb, self.at(s, t, top + SKIN), self.at(s, t, top + post['cap']), post['size'], self.down, CAP, end=1.0)
        for fence, u, start, length in (
                (d['fence_w'], self.down, (d['fence_w']['s'][0], d['fence_w']['t']), d['fence_w']['s']),
                (d['fence_e'], self.right, (d['fence_e']['s'], d['fence_e']['t'][0]), d['fence_e']['t'])):
            side = Vector((-u.y, u.x, 0.0))
            for z_v4 in fence['z']:
                a = self.at(start[0], start[1], self.h(z_v4))
                reach = stops(wall, a, u, side * fence['thick'], Vector((0.0, 0.0, fence['height'])), length[1] - length[0],
                              back=0.001)
                _board(mb, a, a + u * reach, fence['height'], fence['thick'], DUSTY)
