"""The flat-2 stage door's inside and the stairs it leads to (release 13, the stage-door work), built from the walk IMG_2052.

Every measured position comes from blender/measured/stage-door.json (written by tools/interior/export_spec.py: raw v4
measurements scaled once to true metres), never typed here. What the model already knows - floor levels, wall faces,
corner posts, the thatch - arrives in a Ctx, so a wall or floor move is a rebuild, not an edit. Row ids in comments are
the inventory's (review/entry-r13/inventory.md); anything inferred rather than seen says "estimated".

Members are convex solids cut by planes (a stringer's level foot, a post's notch for a plank, a board's end on a wall),
so every bearing is computed from what it bears on. Different nodes or materials keep >= 0.5 mm apart (the clash gate
counts crossing triangles); members of one node and material may meet face to face.
"""
import json
import math
import os

from mathutils import Matrix, Vector

from .geom import MeshBuilder, frame

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(HERE, 'measured', 'stage-door.json')

GAP = 0.0007            # contact gap between different nodes or materials
UP = Vector((0.0, 0.0, 1.0))
EPS = 1e-7


def load(path=SPEC):
    with open(path) as f:
        return json.load(f)


def load_geom(path=SPEC):
    return load(path)['geom']


def hdir(az_deg):
    a = math.radians(az_deg)
    return Vector((math.sin(a), math.cos(a), 0.0))


def at(p2, z=0.0):
    return Vector((p2[0], p2[1], z))


def v3(p):
    return Vector((p[0], p[1], p[2]))


def lerp(a, b, t):
    return a + (b - a) * t


# ============================================================================================ convex solids
class Solid:
    __slots__ = ('faces',)

    def __init__(self, faces):
        self.faces = [[Vector(p) for p in f] for f in faces]

    def points(self):
        for f in self.faces:
            yield from f

    def zmin(self):
        return min(p.z for p in self.points())

    def zmax(self):
        return max(p.z for p in self.points())


def _planar(faces):
    """Split any non-planar quad into two triangles, so plane cuts stay exact."""
    out = []
    for f in faces:
        if len(f) == 4:
            n = (f[1] - f[0]).cross(f[2] - f[0])
            if n.length > 1e-9 and abs(n.normalized().dot(f[3] - f[0])) > 1e-6:
                out.append([f[0], f[1], f[2]])
                out.append([f[0], f[2], f[3]])
                continue
        out.append(f)
    return out


def hexa(bottom, top):
    """A six-faced solid from four bottom points and their four partners (same order round)."""
    b, t = [Vector(p) for p in bottom], [Vector(p) for p in top]
    faces = [list(reversed(b)), list(t)] + [[b[i], b[(i + 1) % 4], t[(i + 1) % 4], t[i]] for i in range(4)]
    return Solid(_planar(faces))


def prism(poly, ext):
    """A planar polygon swept by the vector ext."""
    p = [Vector(q) for q in poly]
    n = len(p)
    faces = [list(reversed(p)), [q + ext for q in p]] + [[p[i], p[(i + 1) % n], p[(i + 1) % n] + ext, p[i] + ext]
                                                         for i in range(n)]
    return Solid(_planar(faces))


def box(o, ax, ay, az):
    """The parallelepiped with corner o and edge vectors ax, ay, az."""
    o, ax, ay, az = Vector(o), Vector(ax), Vector(ay), Vector(az)
    b = [o, o + ax, o + ax + ay, o + ay]
    return hexa(b, [p + az for p in b])


def bar(a, b, side, w, up, h):
    """A bar whose centre line runs a -> b, w wide along `side` and h high along `up` (both made square to a->b)."""
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    s = Vector(side) - d * Vector(side).dot(d)
    s.normalize()
    u = Vector(up) - d * Vector(up).dot(d)
    u -= s * u.dot(s)
    u.normalize()
    q = [-s * (w / 2) - u * (h / 2), s * (w / 2) - u * (h / 2), s * (w / 2) + u * (h / 2), -s * (w / 2) + u * (h / 2)]
    return hexa([a + k for k in q], [b + k for k in q])


def _dedupe_ring(pts):
    out = []
    for p in pts:
        if not out or (p - out[-1]).length > 2e-6:
            out.append(p)
    if len(out) > 1 and (out[0] - out[-1]).length <= 2e-6:
        out.pop()
    return out


def cut(solid, n, d):
    """Keep the part of a convex solid with n . x <= d, closed again on the cutting plane."""
    n = Vector(n)
    ln = n.length
    n, d = n / ln, d / ln
    faces, on, removed = [], [], False
    for f in solid.faces:
        dist = [n.dot(p) - d for p in f]
        if all(x <= EPS for x in dist):
            faces.append(f)
            on.extend(p for p, x in zip(f, dist) if abs(x) <= 1e-6)
            continue
        removed = True
        poly = []
        m = len(f)
        for i in range(m):
            a, b, da, db = f[i], f[(i + 1) % m], dist[i], dist[(i + 1) % m]
            if da <= EPS:
                poly.append(a)
            if (da < -EPS and db > EPS) or (da > EPS and db < -EPS):
                poly.append(a.lerp(b, da / (da - db)))
        poly = _dedupe_ring(poly)
        if len(poly) >= 3:
            faces.append(poly)
        on.extend(p for p in poly if abs(n.dot(p) - d) <= 1e-6)
    if not removed:
        return solid
    if faces and not any(all(abs(n.dot(p) - d) <= 1e-6 for p in f) for f in faces):
        cap = []
        for p in on:
            if all((p - q).length > 2e-6 for q in cap):
                cap.append(p)
        if len(cap) >= 3:
            c = sum(cap, Vector((0, 0, 0))) / len(cap)
            e1 = n.orthogonal().normalized()
            e2 = n.cross(e1)
            cap.sort(key=lambda p: math.atan2((p - c).dot(e2), (p - c).dot(e1)))
            faces.append(cap)
    return Solid(faces)


def above(solid, z):
    return cut(solid, -UP, -z)


def below(solid, z):
    return cut(solid, UP, z)


def zslab(solid, z0, z1):
    return below(above(solid, z0), z1)


def _newell(pts):
    n = Vector((0.0, 0.0, 0.0))
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n.x += (a.y - b.y) * (a.z + b.z)
        n.y += (a.z - b.z) * (a.x + b.x)
        n.z += (a.x - b.x) * (a.y + b.y)
    return n.normalized() if n.length > 1e-12 else Vector((0.0, 0.0, 1.0))


def emit(mb, solid, mat, grain=None):
    """Add a closed solid to a MeshBuilder with shared vertices; wood grain (U) runs along `grain`."""
    if len(solid.faces) < 4:
        return
    verts, faces = [], []
    for f in solid.faces:
        ids = []
        for p in f:
            for i, q in enumerate(verts):
                if (p - q).length <= 3e-6:
                    break
            else:
                i = len(verts)
                verts.append(p)
            if not ids or ids[-1] != i:
                ids.append(i)
        if len(ids) > 1 and ids[0] == ids[-1]:
            ids.pop()
        if len(ids) >= 3:
            faces.append(ids)
    uvs = None
    if grain is not None:
        g = Vector(grain).normalized()
        uvs = []
        for ids in faces:
            pts = [verts[i] for i in ids]
            nf = _newell(pts)
            if abs(nf.dot(g)) > 0.85:                                   # end grain, compressed like MeshBuilder.beam
                e1 = nf.orthogonal().normalized()
                e2 = nf.cross(e1)
                uvs.append([(p.dot(e1) * 2.5, p.dot(e2) * 2.5) for p in pts])
            else:
                gu = (g - nf * g.dot(nf)).normalized()
                gv = nf.cross(gu)
                uvs.append([(p.dot(gu), p.dot(gv)) for p in pts])
    mb.add(verts, faces, None, mat, uvs=uvs)


# ============================================================================================ round things
def tube_mesh(pts, r, segs=8, closed=False):
    """(verts, faces) of a round rod swept along a polyline (capped, or a closed loop)."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tangents = []
    for i in range(n):
        if closed:
            t = (pts[(i + 1) % n] - pts[i]).normalized() + (pts[i] - pts[i - 1]).normalized()
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = (pts[i + 1] - pts[i]).normalized() + (pts[i] - pts[i - 1]).normalized()
        tangents.append(t.normalized())
    ref = _newell(pts) if closed else tangents[0].orthogonal().normalized()
    rings = []
    for p, t in zip(pts, tangents):
        a = ref - t * ref.dot(t)
        a = a.normalized() if a.length > 1e-6 else t.orthogonal().normalized()
        if not closed:
            ref = a
        b = t.cross(a)
        rings.append([p + (a * math.cos(2 * math.pi * k / segs) + b * math.sin(2 * math.pi * k / segs)) * r
                      for k in range(segs)])
    verts = [v for ring in rings for v in ring]
    faces = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        for k in range(segs):
            faces.append((i * segs + k, i * segs + (k + 1) % segs, j * segs + (k + 1) % segs, j * segs + k))
    if not closed:
        faces.append(tuple(reversed(range(segs))))
        faces.append(tuple(range((n - 1) * segs, n * segs)))
    return verts, faces


def tube(mb, pts, r, mat, segs=8, closed=False):
    verts, faces = tube_mesh(pts, r, segs, closed)
    mb.add(verts, faces, None, mat)


def ring_points(c, normal, radius, n=14):
    e1 = Vector(normal).orthogonal().normalized()
    e2 = Vector(normal).normalized().cross(e1)
    return [Vector(c) + (e1 * math.cos(2 * math.pi * k / n) + e2 * math.sin(2 * math.pi * k / n)) * radius for k in range(n)]


def ball_mesh(c, r, nu=8, nv=5):
    c = Vector(c)
    verts = [c + Vector((0, 0, -r))]
    for j in range(1, nv):
        t = -math.pi / 2 + math.pi * j / nv
        verts += [c + Vector((r * math.cos(t) * math.cos(2 * math.pi * i / nu), r * math.cos(t) * math.sin(2 * math.pi * i / nu),
                              r * math.sin(t))) for i in range(nu)]
    verts.append(c + Vector((0, 0, r)))
    top = len(verts) - 1
    faces = [(0, 1 + (i + 1) % nu, 1 + i) for i in range(nu)]
    for j in range(nv - 2):
        a, b = 1 + j * nu, 1 + (j + 1) * nu
        faces += [(a + i, a + (i + 1) % nu, b + (i + 1) % nu, b + i) for i in range(nu)]
    a = 1 + (nv - 2) * nu
    faces += [(a + i, a + (i + 1) % nu, top) for i in range(nu)]
    return verts, faces


# ============================================================================================ what the model knows
class Ctx:
    """The model values the stage-door pieces bear on (all from blender/dimensions.json through build_mill)."""

    def __init__(self, *, z0, z1, z2, ft, z_stage, z_base_top, rot, bearing2, shell, post_top, wtop,
                 beam_w, beam_h, thatch_r, girders1, girders2, thatch_out=None):
        self.thatch_out = thatch_out                  # flat radius of the thatch's outer skin at z (the doorway)
        self.girders1 = girders1                      # floor-1's and floor-2's girder centre lines (floor-local y)
        self.girders2 = girders2
        self.z0, self.z1, self.z2, self.ft = z0, z1, z2, ft
        self.f2_under = z2 - ft
        self.z_stage, self.z_base_top = z_stage, z_base_top
        self.rot, self.bearing2 = rot, bearing2
        self.shell = shell                            # the leaning outer wall and its corner posts (mill/shell.py)
        self.post_top, self.wtop = post_top, wtop     # where the shell's corner posts end; the weeg boards' top
        self.post_half = shell.post_w / 2
        self.beam_w, self.beam_h = beam_w, beam_h
        self.thatch_r = thatch_r                      # corner radius of the thatch's inner skin at z

    def flat_n(self, k=0):
        """Outward normal of flat 2 (k=0), turned k * 45 degrees."""
        return hdir(self.bearing2 + 45.0 * k)

    def wall_r(self, z):
        """Flat distance of the wall boards' inside face at height z (the weeg's lining starts on it too)."""
        return self.shell.r_in(z)

    def inside_walls(self, solid, gap):
        """Cut a solid back to `gap` inside the eight leaning wall faces."""
        if not solid.faces:
            return solid
        for k in range(8):
            n = self.flat_n(k)
            solid = cut(solid, (n.x, n.y, self.shell.lean), self.shell.r_in(0.0) - gap)
        return solid

    def corner_k(self, az_deg):
        """The shell's index of the corner that bears az_deg (compass)."""
        return min(range(8), key=lambda k: abs((90.0 - math.degrees(self.shell.corner_angle(k)) - az_deg + 180) % 360 - 180))

    def post_in(self, z, k):
        """Radius of corner post k's inside face at height z."""
        return self.shell.post_inner_r(z, k)

    def local_xy(self, p):
        """World (x, y) -> floor-local (planks and girders run along local x)."""
        c, s = math.cos(self.rot), math.sin(self.rot)
        return (c * p[0] + s * p[1], -s * p[0] + c * p[1])

    def world_xy(self, x, y):
        c, s = math.cos(self.rot), math.sin(self.rot)
        return Vector((c * x - s * y, s * x + c * y, 0.0))


# ============================================================================================ shared measured lines
def f2(G, s, r, z=0.0):
    """flat-2 (s south along the flat, r out from the axis), as measured -> world."""
    fr = G['frame2']
    return Vector((s * fr['t'][0] + r * fr['n'][0], s * fr['t'][1] + r * fr['n'][1], z))


def n_post_edges(G, z):
    """The north post's west face at height z: its south and north corners."""
    gp = G['guard']['n_post']
    out = []
    for key in ('sw', 'nw'):
        e = gp[key]
        out.append(Vector((e['p'][0] + e['d'][0] * (z - e['z']), e['p'][1] + e['d'][1] * (z - e['z']), z)))
    return out


def s_post_sw(G, z):
    sp = G['guard']['s_post']
    a, b = v3(sp['sw0']), v3(sp['sw1'])
    p = a + (b - a) * ((z - a.z) / (b.z - a.z))
    return Vector((p.x, p.y, z))


def s_post_section(G, z):
    sp = G['guard']['s_post']
    sw = s_post_sw(G, z)
    a, d = hdir(sp['az_w']) * sp['w'], at(sp['dir_d']).normalized() * sp['d']
    return [sw, sw + a, sw + a + d, sw + d]


def plank_line(G, band):
    """West face line of a stair-head plank: from the south post's west edge to the north post's, at the band's height."""
    z = 0.5 * (band[0] + band[1])
    ps = s_post_sw(G, z)
    pn = n_post_edges(G, z)[1]
    d = Vector((pn.x - ps.x, pn.y - ps.y, 0.0))
    length = d.length
    d.normalize()
    east = Vector((d.y, -d.x, 0.0))
    return ps, d, east, length


def bb_plane(G):
    bb = G['beams']['bb']
    return Vector(bb['face']['n']), bb['face']['d'], bb['depth']


def ladder_axis(G, z, off=0.0):
    ld = G['ladder']
    p0 = v3(ld['p0'])
    u = at(ld['u'])
    w = at(ld['w']).normalized()
    return p0 + (u * ld['slope_h'] + UP) * (z - p0.z) + w * off


def stair13(G, a, b, z):
    st = G['stair']
    return at(st['origin']) + at(st['u']).normalized() * a + at(st['ns']).normalized() * b + UP * z


# ============================================================================================ flat 2: the landing
def landing(G, ctx, info):
    mb = MeshBuilder()
    hd, bd = G['landing']['header'], G['landing']['boards']
    sp = G['guard']['s_post']
    # the east beam: from under the north post south to the south post's north face
    h0, dh = at(hd['p0']), hdir(hd['az'])
    eh = Vector((-dh.y, dh.x, 0.0))
    zm = 0.5 * (hd['z0'] + hd['z1'])
    s = bar(h0 + UP * zm, h0 + dh * 2.0 + UP * zm, eh, hd['w'], UP, hd['z1'] - hd['z0'])
    a = hdir(sp['az_w'])
    s = cut(s, -a, -(a.dot(s_post_sw(G, zm)) + sp['w'] + GAP))
    emit(mb, s, 'post-timber', dh)
    # seven boards: east ends on the measured line, west ends 2 mm off the wall
    ne, se = at(bd['ne']), at(bd['se'])
    edge = se - ne
    length = edge.length
    e = edge / length
    w = (length - (bd['n'] - 1) * bd['gap']) / bd['n']
    run = hdir(bd['run_az'])
    for k in range(bd['n']):
        a0 = k * (w + bd['gap'])
        p = [ne + e * a0, ne + e * (a0 + w), ne + e * (a0 + w) + run * 2.5, ne + e * a0 + run * 2.5]
        s = prism([q + UP * bd['z0'] for q in p], UP * (bd['z1'] - bd['z0']))
        emit(mb, ctx.inside_walls(s, 0.002), 'floor', run)
    under_landing(G, ctx, info, mb)
    return mb


def under_landing(G, ctx, info, mb):
    """The small frame under the landing, in front of the wall boards."""
    U = G['under']
    n = ctx.flat_n()

    def corners(sr_list, rr_list, zz):
        return [f2(G, s, r, z) for s in sr_list for r in rr_list for z in zz]

    group = []
    for key in ('stud', 'ledger', 'panel', 'block'):
        o = U[key]
        group += corners(o['s'], o['r'], (o['z0'], o['z1']))
    br = U['brace']
    group += corners((br['s0'], br['s1']), br['r'], (br['z0'], br['z1']))
    shift = max(0.0, max(p.dot(n) - (ctx.wall_r(p.z) - 0.002) for p in group))
    if shift > 0:
        info['flags'].append(f'under-landing frame moved {100 * shift:.1f} cm in off the wall boards')
    mv = -n * shift
    fr = G['frame2']
    ft2, fn2 = at(fr['t']), at(fr['n'])

    def sbox(s0, s1, r0, r1, z0, z1):
        return box(f2(G, s0, r0, z0) + mv, ft2 * (s1 - s0), fn2 * (r1 - r0), UP * (z1 - z0))

    st, tr, lg = U['stud'], U['trimmer'], U['ledger']
    emit(mb, sbox(*st['s'], *st['r'], st['z0'], tr['z0'] - GAP), 'post-timber', UP)
    lg_s0 = lg['s'][0]
    _, b_w, moved = stair13_sides(G, ctx)
    if moved:                                       # with the old wall both are pushed in and their ends would cross
        head = stair13_run(G, G['stair']['top_cut'])[0]
        lg_s0 = max(lg_s0, max(stair13(G, head, b, 0.0).dot(ft2) for b in b_w) + 0.004)
    # estimated: the trimmer from the south post's west face to the ledger carries the stud's head
    s = sbox(*tr['s'], 3.0, lg['r'][0], tr['z0'], tr['z1'])
    sp = G['guard']['s_post']
    lo, hi = s_post_sw(G, tr['z0']), s_post_sw(G, tr['z1'])
    face = hdir(sp['az_w']).cross(hi - lo).normalized()      # the post's west face, which leans
    if face.dot(at(sp['dir_d'])) < 0:
        face = -face
    s = cut(s, face, face.dot(lo) - GAP)
    emit(mb, s, 'post-timber', fn2)
    emit(mb, sbox(lg_s0, lg['s'][1], *lg['r'], lg['z0'], lg['z1']), 'post-timber', ft2)
    # the brace: from the stud down to the south corner post
    p0 = f2(G, br['s0'], 0.5 * sum(br['r']), br['z0']) + mv
    p1 = f2(G, br['s1'], 0.5 * sum(br['r']), br['z1']) + mv
    d = (p1 - p0).normalized()
    s = bar(p0 - d * 0.15, p1 + d * 0.45, fn2, br['r'][1] - br['r'][0], UP, br['h'])
    s = cut(s, -ft2, -(st['s'][1] + GAP))                                   # off the stud's south face
    corner = ctx.bearing2 - 22.5
    p_n = hdir(corner + 90.0)                                              # the corner post's face toward flat 2
    s = cut(s, -p_n, -(ctx.post_half + GAP))
    emit(mb, s, 'post-timber', d)
    pn = U['panel']
    emit(mb, sbox(*pn['s'], *pn['r'], pn['z0'], lg['z0'] - GAP), 'shed', UP)
    bk = U['block']
    emit(mb, sbox(*bk['s'], *bk['r'], bk['z0'], lg['z0'] - GAP), 'post-timber', UP)
    # the pale board on the south corner post's north face: only where the wall leaves that face clear
    pb = U['pale_board']
    cd = hdir(corner)
    radial = f2(G, pb['s'], pb['r']).dot(cd)
    o = cd * (radial - pb['w'] / 2) + p_n * (ctx.post_half + GAP) + UP * pb['z0']
    s = box(o, cd * pb['w'], p_n * pb['t'], UP * (pb['z1'] - pb['z0']))
    if all(p.dot(ctx.flat_n(k)) <= ctx.wall_r(p.z) - 0.002 for p in s.points() for k in range(8)):
        emit(mb, s, 'upper-floor-pine', UP)
    else:
        info['flags'].append('pale board on the south corner post held: that face is behind the wall boards')


# ============================================================================================ flat 2: the stair down
def stair13_run(G, z):
    """Where a stringer of the stage-door flight stands along the run at height z: (lower edge, upper edge)."""
    st = G['stair']
    a = (st['deck_top'] - z) / st['slope']
    return a - st['lower_a0'], a - st['upper_a0']


def stair13_sides(G, ctx):
    """The two stringers' sides (east, west) and how far the west one has to come in off the wall (0 once it clears)."""
    st = G['stair']
    ns = at(st['ns']).normalized()
    b_e, b_w = list(st['east']), list(st['west'])
    n = ctx.flat_n()
    # the stringer's two ends, each against the leaning boards at the height of its highest point there
    ends = ((stair13_run(G, st['top_cut'])[0], st['top_cut']), (stair13_run(G, ctx.z1 + 0.001)[1], ctx.z1 + 0.001))
    over = max(stair13(G, a, b_w[0], 0).dot(n) - (ctx.wall_r(z) - 0.002) for a, z in ends)
    d = max(0.0, over) / max(0.5, -ns.dot(n))
    return b_e, [b_w[0] + d, b_w[1] + d], d


def stage_door_stair(G, ctx, info):
    """E13/E17: the steep flight from the landing north down to the drive floor (nine equal rises)."""
    st = G['stair']
    mb = MeshBuilder()
    u, ns = at(st['u']).normalized(), at(st['ns']).normalized()
    slope, deck, top = st['slope'], st['deck_top'], st['top_cut']
    zf = ctx.z1 + 0.001
    a_lo, a_up = (lambda z: stair13_run(G, z)[0]), (lambda z: stair13_run(G, z)[1])
    b_e, b_w, moved = stair13_sides(G, ctx)
    if moved:
        info['flags'].append(f'stage-door stair: far stringer moved {100 * moved:.1f} cm in off the old wall face '
                             f'(inert once the floor-1 boards stand at their true 4.16 m)')
    side = [(a_lo(top), top), (a_up(top), top), (a_up(zf), zf), (a_lo(zf), zf)]
    grain = u - UP * slope
    for b0, b1 in (b_e, b_w):
        s = prism([stair13(G, a, b0, z) for a, z in side], ns * (b1 - b0))
        emit(mb, s, 'upper-floor-pine', grain)
    rise = (deck - ctx.z1) / st['rises']
    for k in range(1, st['rises']):
        z = ctx.z1 + k * rise
        a1 = a_up(z)
        s = box(stair13(G, a1 - st['tread_depth'], b_w[1], z - st['tread_t']), u * st['tread_depth'],
                ns * (b_e[0] - b_w[1]), UP * st['tread_t'])
        emit(mb, s, 'upper-floor-pine', ns)
    info['stair13'] = dict(rise=round(rise, 4), rises=st['rises'], foot=ctx.z1, top=deck, west=b_w, east=b_e)
    return mb


# ============================================================================================ flat 2: posts and rails
def guard(G, ctx, info):
    mb = MeshBuilder()
    gd = G['guard']
    t = gd['planks']['t']
    bands = gd['planks']['bands']
    hd = G['landing']['header']
    h0, dh = at(hd['p0']), hdir(hd['az'])
    eh = Vector((-dh.y, dh.x, 0.0))
    nh, d_bb, _ = bb_plane(G)
    e09 = G['beams']['e09']['face']
    n09, d09 = Vector(e09['n']), e09['d']

    def post(section, z0, extra):
        """A leaning post, notched for the planks (their west faces flush with it) and cut where `extra` says."""
        z_top = ctx.f2_under - GAP
        whole = hexa(section(z0), section(z_top))
        breaks = {z0, z_top}
        for b0, b1 in bands:
            breaks |= {b0 - GAP, b1 + GAP}
        for z, _ in extra:
            breaks |= {z} if z0 < z < z_top else set()
        zs = sorted(breaks)
        for za, zb in zip(zs, zs[1:]):
            s = zslab(whole, za, zb)
            zmid = 0.5 * (za + zb)
            for band in bands:
                if band[0] - GAP < zmid < band[1] + GAP:
                    ps, _, east, _ = plank_line(G, band)
                    s = cut(s, -east, -(east.dot(ps) + t + GAP))
            for z, fn in extra:
                s = fn(s, za, zb)
            emit(mb, s, 'post-timber', UP)

    # E04, the north post (below the landing it passes the beam's east face)
    npd = gd['n_post']
    east_n = at(npd['east']).normalized()

    def sec_n(z):
        sw, nw = n_post_edges(G, z)
        return [sw, nw, nw + east_n * npd['depth'], sw + east_n * npd['depth']]

    hz = hd['z1'] + GAP
    bbz = npd['clip_bb']['above']
    cbb = Vector((npd['clip_bb']['n'][0], npd['clip_bb']['n'][1], 0.0)).normalized()
    post(sec_n, npd['z0'], [
        (hz, lambda s, za, zb: cut(s, -eh, -(eh.dot(h0) + hd['w'] / 2 + GAP)) if zb <= hz + 1e-6 else s),
        (bbz, lambda s, za, zb: cut(s, -cbb, -npd['clip_bb']['min']) if za >= bbz - 1e-6 else s)])
    # E03, the south post (its head passes behind the beam E09)
    sp = gd['s_post']
    z09 = sp['clip_e09_above']
    post(lambda z: s_post_section(G, z), sp['z0'], [
        (z09, lambda s, za, zb: cut(s, n09, d09 - 0.002) if za >= z09 - 1e-6 else s)])
    # E05-E07, the three planks across the stair head
    for band in bands:
        ps, d, east, length = plank_line(G, band)
        s = box(ps + UP * (band[0] - ps.z), d * length, east * t, UP * (band[1] - band[0]))
        emit(mb, s, 'upper-floor-pine', d)
    # E08/E18, the two short rails from the south post back to the wall
    rr = gd['return_rails']
    d_rr = hdir(rr['az'])
    a_w = hdir(sp['az_w'])
    D = Door(G, ctx.bearing2, G['door']['r_ref'])
    lining = lambda z: ctx.shell.r_in(z) + D.set_back(1, z, ctx.shell) - 0.001
    k_l = lining(8.2) - lining(7.2)
    for z0, z1 in rr['bands']:
        zm = 0.5 * (z0 + z1)
        ne = s_post_section(G, zm)[2]
        start = ne + a_w * (rr['t'] / 2 + GAP)
        s = bar(start, start + d_rr * 2.0, a_w, rr['t'], UP, z1 - z0)
        s = cut(s, Vector((D.n.x, D.n.y, -k_l)), lining(7.2) - k_l * 7.2)
        emit(mb, ctx.inside_walls(s, 0.004), 'upper-floor-pine', d_rr)
    # the cleat on the middle plank's west face (the pole handrail leans on it)
    cl = gd['cleat']
    ps, d, east, _ = plank_line(G, bands[1])
    l0, l1 = (cl['y0'] - ps.y) / d.y, (cl['y1'] - ps.y) / d.y
    o = ps + d * l0 - east * cl['t']
    s = box(Vector((o.x, o.y, cl['z0'])), d * (l1 - l0), east * cl['t'], UP * (cl['z1'] - cl['z0']))
    emit(mb, s, 'upper-floor-pine', d)
    # E11, the stepped boarding under the DANGER sign, and the strip that returns it to the north post
    bo = gd['boarding']
    p, a = at(bo['p']), hdir(bo['az'])
    fn = hdir(bo['face_az'])
    first, last = bo['boards'][0][0], bo['boards'][-1][1]
    zbot = lambda al: lerp(bo['z_bot'][0], bo['z_bot'][1], (al - first) / (last - first))
    for a0, a1, ztop in bo['boards']:
        poly = [p + a * a0 + UP * zbot(a0), p + a * a1 + UP * zbot(a1), p + a * a1 + UP * ztop, p + a * a0 + UP * ztop]
        emit(mb, prism(poly, -fn * bo['t']), 'upper-floor-pine', UP)
    stp = gd['strip']
    p1 = at(stp['p1'])

    def strip_face(z):
        nw = n_post_edges(G, z)[1]
        d_ = Vector((p1.x - nw.x, p1.y - nw.y, 0.0)).normalized()
        out = Vector((-d_.y, d_.x, 0.0))                                    # away from the post
        a_ = nw + out * GAP
        b_ = Vector((p1.x, p1.y, z)) + out * GAP
        return [a_, b_, b_ + out * stp['t'], a_ + out * stp['t']]

    # the walk shows the DANGER card in front of this strip, so the strip's front edge stops behind it
    sg = sign_info(G)
    s = cut(hexa(strip_face(bo['z_bot'][0]), strip_face(stp['z_top'])), sg['face_n'],
            sg['face_n'].dot(sg['center']) - 0.0012)
    emit(mb, s, 'upper-floor-pine', UP)
    return mb


# ============================================================================================ flat 2: overhead timbers
def beams(G, ctx, info):
    mb = MeshBuilder()
    bm = G['beams']
    nh, d_bb, depth = bb_plane(G)
    bb = bm['bb']
    z_top = ctx.f2_under - GAP
    # BB: the girder over the stair head, from the north corner of flat 2 to the far side of the tower
    c0, u = at(bb['c0']), at(bb['u'])
    u = (u - nh * u.dot(nh)).normalized()        # exactly square to the face, so the face is the plane the rest is cut to
    c_mid = c0 + nh * ((d_bb - depth / 2) - nh.dot(c0))
    zm = 0.5 * (bb['z0'] + z_top)
    s = bar(c_mid - u * 5.0 + UP * zm, c_mid + u * 5.0 + UP * zm, nh, depth, UP, z_top - bb['z0'])
    apo = min(ctx.thatch_r(z) for z in (bb['z0'], zm, z_top)) * math.cos(math.pi / 8) - 0.002
    for k in range(8):
        s = cut(s, ctx.flat_n(k), apo)
    emit(mb, s, 'cap-frame-oak', u)
    ends = [max(s.points(), key=lambda p: p.dot(u) * sg) for sg in (1, -1)]
    info['bb'] = dict(ends=[tuple(round(v, 3) for v in p) for p in ends], z0=bb['z0'], z1=z_top)
    # estimated: a seat block at each end, standing on the corner post's head
    for end in ends:
        az = math.degrees(math.atan2(end.x, end.y))
        corner = min((ctx.bearing2 + 22.5 + 45.0 * k for k in range(8)), key=lambda c: abs((c - az + 180) % 360 - 180))
        cd, cp = hdir(corner), hdir(corner + 90.0)
        z0 = ctx.post_top + GAP
        r0 = ctx.post_in(z0, ctx.corner_k(corner)) + 0.004
        r1 = r0 + 0.163
        seat = box(cd * r0 - cp * 0.12 + UP * z0, cd * (r1 - r0), cp * 0.24, UP * (bb['z0'] - GAP - z0))
        seat = cut(cut(seat, nh, d_bb), -nh, -(d_bb - depth))
        for k in range(8):
            seat = cut(seat, ctx.flat_n(k), apo)
        emit(mb, seat, 'cap-frame-oak', UP)
    # E09: the beam under floor 2, from the south post east to BB (its west face is a measured, slightly canted plane)
    e9 = bm['e09']
    n9, d9 = Vector(e9['face']['n']), e9['face']['d']
    n9h = Vector((n9.x, n9.y, 0.0))

    def on_face(base, z, n_, d_):
        nh_ = Vector((n_.x, n_.y, 0.0))
        k = (d_ - n_.dot(Vector((base.x, base.y, z)))) / nh_.length_squared
        return Vector((base.x + nh_.x * k, base.y + nh_.y * k, z))

    def canted_bar(p0, along, length, depth_, z0, z1):
        a0, a1 = p0, p0 + along * length
        back = n9h.normalized() * depth_
        bot = [on_face(a0, z0, n9, d9), on_face(a1, z0, n9, d9)]
        top = [on_face(a0, z1, n9, d9), on_face(a1, z1, n9, d9)]
        return hexa([bot[0], bot[1], bot[1] + back, bot[0] + back], [top[0], top[1], top[1] + back, top[0] + back])

    a9 = hdir(e9['az'])
    p9 = at(e9['p0'])
    s = canted_bar(p9, a9, 1.4, e9['body'], e9['z0'], z_top)
    s = cut(s, -nh, -(d_bb + GAP))
    emit(mb, s, 'cap-frame-oak', a9)
    # E14: the long brace from floor 2 down past the south post to the south corner post
    e14 = bm['e14']
    n14, d14 = Vector(e14['face']['n']).normalized(), e14['face']['d']
    up0, up1 = v3(e14['up'][0]), v3(e14['up'][1])
    lo0, lo1 = v3(e14['lo'][0]), v3(e14['lo'][1])
    ax = (up1 - up0) + (lo1 - lo0)
    ax = (ax - n14 * ax.dot(n14)).normalized()
    m = n14.cross(ax).normalized()
    c = (up0 + up1 + lo0 + lo1) / 4
    c -= n14 * (n14.dot(c) - d14)
    if m.dot((up0 + up1) / 2 - c) < 0:
        m = -m
    w_up = m.dot((up0 + up1) / 2 - c)
    w_lo = m.dot((lo0 + lo1) / 2 - c)
    quad = [c - ax * 2.4 + m * w_lo, c + ax * 0.9 + m * w_lo, c + ax * 0.9 + m * w_up, c - ax * 2.4 + m * w_up]
    brace = prism(quad, n14 * e14['body'])
    brace = below(brace, z_top)
    corner = ctx.bearing2 - 22.5
    cd9 = hdir(corner)                                          # onto the corner post's leaning inside face
    brace = cut(brace, (cd9.x, cd9.y, ctx.shell.line['in_per_m']), ctx.post_in(0.0, ctx.corner_k(corner)) - 0.002)
    brace = cut(brace, -UP, -(ctx.z_base_top + 0.101))        # its tip ends on the corner's seam cap (z 7.00-7.096)
    brace = ctx.inside_walls(brace, 0.003)
    west = cut(brace, a9, a9.dot(p9) - GAP)
    east = below(cut(brace, -a9, -(a9.dot(p9) - GAP)), e9['z0'] - GAP)
    emit(mb, west, 'cap-frame-oak', ax)
    emit(mb, east, 'cap-frame-oak', ax)
    # K: the short block under E09, flush with its face, clear of the brace
    k = bm['k']
    ak = hdir(k['az'])
    s = canted_bar(at(k['p']), ak, k['length'], k['depth'], k['z0'], e9['z0'] - 0.001)
    s = cut(s, m, m.dot(c) + w_lo - 0.001)
    emit(mb, s, 'cap-frame-oak', ak)
    info['e14'] = dict(foot=tuple(round(v, 3) for v in min(brace.points(), key=lambda p: p.z)))
    return mb


# ============================================================================================ flat 2: the pole handrail
def handrail(G, ctx, info):
    mb = MeshBuilder()
    hr = G['handrail']
    top = v3(hr['pole_top'])
    d = Vector(hr['pole_dir']).normalized()
    r = hr['r']
    gd = G['guard']
    cl = gd['cleat']
    ps, _, east, _ = plank_line(G, gd['planks']['bands'][1])
    west = -east
    face = west.dot(ps) + cl['t']
    ts = [(z - top.z) / d.z for z in (cl['z1'], cl['z0'])]
    clear = min(west.dot(top + d * max(0.0, t)) - face - r for t in ts)
    if clear < 0.001:
        top = top + west * (0.001 - clear)
        info['flags'].append(f'pole handrail moved {100 * (0.001 - clear):.1f} cm west to rest on the cleat, not through it')
    t_end = (ctx.z1 + 0.001 + r * math.sqrt(max(0.0, 1 - d.z * d.z)) - top.z) / d.z
    end = top + d * t_end
    mb.cylinder(r, 0.0, (end - top).length, n=12, m=frame(top, d, (0, 0, 1)), mat='upper-floor-pine')
    info['pole'] = dict(top=tuple(round(v, 3) for v in top), foot=tuple(round(v, 3) for v in end))
    # the square support under it
    st, sp = G['stair'], hr['support']
    u, ns = at(st['u']).normalized(), at(st['ns']).normalized()
    o = stair13(G, sp['a'] - sp['w'] / 2, sp['ns'] - sp['w'] / 2, ctx.z1 + GAP)
    s = box(o, u * sp['w'], ns * sp['w'], UP * (top.z - ctx.z1))
    e = (UP - d * d.z).normalized()
    lat = d.cross(e).normalized()
    ls = [lat.dot(p - top) for p in s.points()]
    l0 = 0.0 if min(ls) < 0 < max(ls) else min(abs(v) for v in ls)
    under = math.sqrt(max(0.0, r * r - min(l0, r) ** 2)) + GAP
    s = cut(s, e, e.dot(top) - under)
    emit(mb, s, 'upper-floor-pine', UP)
    # the hank of fibre hanging beside it from a loop round the pole
    bu = hr['bundle']
    knot = v3(bu['knot'])
    q = top + d * d.dot(knot - top)
    loop_r = r + 0.004 + GAP
    tube(mb, ring_points(q, d, loop_r), 0.004, 'rope', segs=6, closed=True)
    tube(mb, [q - e * (loop_r + 0.0035), knot], 0.004, 'rope', segs=6)
    mb.add(*ball_mesh(knot, 0.017), None, 'rope')
    c = stair13(G, bu['a'], bu['ns'], 0.0)
    for i in range(bu['n']):
        h1 = math.sin(i * 12.9898) * 43758.5453
        h2 = math.sin(i * 78.233) * 12345.6789
        fx, fy = (h1 - math.floor(h1)) - 0.5, (h2 - math.floor(h2)) - 0.5
        z_end = bu['z_long'] if i % 6 == 0 else bu['z_end'] + 0.03 * fy
        end_p = c + u * (fx * bu['w']) + ns * (fy * bu['w'] * 0.7) + UP * z_end
        mid = knot.lerp(end_p, 0.35) + UP * -0.01
        tube(mb, [knot, mid, end_p], 0.0025, 'rope', segs=5)
    return mb


def sign_info(G):
    sg = G['sign_danger']
    nh, d_bb, _ = bb_plane(G)
    c = v3(sg['c'])
    short = d_bb + 0.0012 - nh.dot(c)
    if short > 0:
        c += nh * short
    face = Vector((sg['n'][0], sg['n'][1], 0.0)).normalized()
    return dict(center=c, face_n=face, size=(2 * sg['r'], 2 * sg['r']), thk=sg['t'])


# ============================================================================================ flat 6: lower flight
def x01_line(G, ctx):
    x = G['x01']
    f, d, b = at(x['f']), at(x['d']).normalized(), at(x['b']).normalized()
    a_floor = (ctx.z1 - x['z_nose0']) / x['slope']
    return dict(f=f, d=d, b=b, a_floor=a_floor, a_top=(x['z_top'] - x['z_nose0']) / x['slope'], z_top=x['z_top'])


def x02_front(G):
    """The landing beam's north face: point B and the unit directions along it (to the wall) and square into it."""
    y = G['x02']
    b = at(y['b'])
    ab = (at(y['a']) - b).normalized()
    south = Vector((ab.y, -ab.x, 0.0))
    return b, ab, south


def x02_end(G):
    """How far along that face the landing runs from B: to the lower flight's east stringer, its outer face. IMG_2052
    f1186-f1204 unwarped onto the face show wall boards past that stringer, no beam or deck edge."""
    x = G['x01']
    b, ab, _ = x02_front(G)
    return ab.dot(at(x['f']) - at(x['b']).normalized() * (x['str_b'] + x['str_t'] / 2) - b) - 0.001


def east_flight(G, ctx, info):
    """X01/X05 with their treads (stair-1-2-east) and the rails, struts and guard bar (handrail-stair-1-2-east)."""
    x = G['x01']
    mb, mh = MeshBuilder(), MeshBuilder()
    f, d, b = at(x['f']), at(x['d']).normalized(), at(x['b']).normalized()
    k = x['slope']
    sec = math.sqrt(1 + k * k)
    z_nose = lambda a: x['z_nose0'] + k * a
    pt = lambda a, bb, z: f + d * a + b * bb + UP * z
    deck = G['x02']['deck_z1']
    bm_b, _, south = x02_front(G)
    a_max = south.dot(bm_b - f) / south.dot(d) - 0.001
    zf = ctx.z1 + 0.001
    grain = d + UP * k
    for sg in (-1, 1):
        b0 = sg * x['str_b'] - x['str_t'] / 2
        a0, a1 = -0.8, 2.0
        side = [pt(a0, b0, z_nose(a0) + x['perp'][0] * sec), pt(a1, b0, z_nose(a1) + x['perp'][0] * sec),
                pt(a1, b0, z_nose(a1) + x['perp'][1] * sec), pt(a0, b0, z_nose(a0) + x['perp'][1] * sec)]
        s = prism(side, b * x['str_t'])
        s = zslab(s, zf, x['z_top'])
        s = cut(s, south, south.dot(bm_b) - 0.001)
        emit(mb, s, 'wood-dusted', grain)
    tr = x['tread']
    inner = x['str_b'] - x['str_t'] / 2
    rise = (x['z_top'] - ctx.z1) / x['rises']
    for i in range(1, x['rises']):
        z = ctx.z1 + i * rise
        a0 = (z - x['z_nose0']) / k - tr['front']
        s = box(pt(a0, -inner, z - tr['t']), d * tr['depth'], b * (2 * inner), UP * tr['t'])
        emit(mb, s, 'wood-dusted', b)
    info['x01'] = dict(rise=round(rise, 4), rises=x['rises'], foot_a=round((ctx.z1 - x['z_nose0']) / k, 3), a_max=round(a_max, 3))
    # handrails
    rl = x['rail']
    z_rail = lambda a: rl['z0'] + k * a
    half = rl['h'] / 2 * sec
    for bb, a_end in ((rl['b_w'], rl['a_end_w']), (rl['b_e'], rl['a_end_e'])):
        b0 = bb - rl['w'] / 2
        a0 = rl['a_start']
        side = [pt(a0, b0, z_rail(a0) - half), pt(a_end, b0, z_rail(a_end) - half),
                pt(a_end, b0, z_rail(a_end) + half), pt(a0, b0, z_rail(a0) + half)]
        s = ctx.inside_walls(prism(side, b * rl['w']), 0.003)
        emit(mh, s, 'wood-dusted', grain)
        info.setdefault('rail_ends', []).append(tuple(round(v, 3) for v in max(s.points(), key=lambda p: p.z)))
    # posts and struts outside the stringers (screwed to the rails' sides)
    po = x['post']
    b_out = x['str_b'] + x['str_t'] / 2 + po['w'] / 2 + GAP

    def strut(bb, pa, pb):
        (a0, z0), (a1, z1) = pa, pb
        z1 = ctx.z1 + GAP if z1 is None else z1
        p0, p1 = pt(a0, bb, z0), pt(a1, bb, z1)
        axis = (p1 - p0).normalized()
        s = bar(p0 - axis * 0.02, p1 + axis * 0.05, b, po['w'], d, po['d'])
        if pb[1] is None:
            s = above(s, ctx.z1 + GAP)
        else:
            s = below(above(s, ctx.z1 + GAP), max(z0, z1) + 0.02)
            if bb > 0 and max(z0, z1) > deck > min(z0, z1) - 0.05:          # the west upper strut stands on the landing;
                s = above(s, deck + GAP)                                    # the east one runs down its stringer's side
        emit(mh, s, 'wood-dusted', axis)

    for sg in (-1, 1):
        for pa, pb in po['struts']:
            strut(sg * b_out, pa, pb)
    strut(b_out, *po['west_brace'])
    ap = x['a_post']
    p = at(ap['p'])
    s = box(p - d * (po['d'] / 2) - b * (po['w'] / 2) + UP * (x['z_top'] + GAP), d * po['d'], b * po['w'],
            UP * (ap['z_top'] - x['z_top'] - GAP))
    emit(mh, s, 'wood-dusted', UP)
    gb = x['guard_bar']
    ld = G['ladder']
    w = at(ld['w']).normalized()
    p0 = at(gb['p0'], gb['z'])
    face = ld['str_off'][1] + ld['str_t'] / 2
    # the bar runs from the post to the roped ladder's north-east stringer, at the ladder's own height there
    target = ladder_axis(G, gb['z'], face)
    aim = (target - p0).normalized()
    s = bar(p0 + aim * (po['d'] / 2), target + aim * 0.15, d, po['w'], UP, po['d'])
    s = cut(s, -w, -(w.dot(ladder_axis(G, gb['z'], 0.0)) + face + GAP))
    emit(mh, s, 'wood-dusted', aim)
    return mb, mh


# ============================================================================================ flat 6: the landing
def landing6(G, ctx, info):
    mb = MeshBuilder()
    y = G['x02']
    b, ab, south = x02_front(G)
    end = x02_end(G)
    s = box(b + UP * y['z0'], ab * end, south * y['depth'], UP * (y['z1'] - y['z0']))
    s = ctx.inside_walls(s, 0.003)
    emit(mb, s, 'cap-frame-oak', ab)
    c, dd = at(y['c']), at(y['dd'])
    west = Vector(((c - b).y, -(c - b).x, 0.0)).normalized()              # outward, past the deck's west edge
    cd = (dd - c).normalized()
    rear = Vector((cd.y, -cd.x, 0.0))                                     # outward, past the deck's south edge
    depth = south.dot(c - b) + 0.35
    o = 0.0
    while o < depth:
        s = box(b - ab * 0.4 + south * o + UP * (y['z1'] + GAP), ab * 2.4, south * y['board_w'],
                UP * (y['deck_z1'] - y['z1'] - GAP))
        s = cut(s, west, west.dot(b))
        s = cut(s, rear, rear.dot(c))
        s = cut(s, ab, ab.dot(b) + end)                                   # behind, the boards still meet the wall
        s = ctx.inside_walls(s, 0.003)
        emit(mb, s, 'floor', ab)
        o += y['board_w'] + 0.003
    s = box(c + UP * y['z0'] - rear * 0.10, cd * 2.0, rear * 0.10, UP * (y['z1'] - y['z0']))
    s = ctx.inside_walls(cut(s, west, west.dot(b)), 0.003)
    emit(mb, s, 'cap-frame-oak', cd)
    # the crooked post under the deck
    p_top, p_mid = v3(y['post'][0]), v3(y['post'][1])
    p_foot = at(y['post'][2], ctx.z1)
    z_hi = y['z1']
    p_head = p_mid + (p_top - p_mid) * ((z_hi - p_mid.z) / (p_top.z - p_mid.z))
    for pa, pb in ((p_mid, p_head), (p_foot, p_mid)):
        axis = (pb - pa).normalized()
        s = bar(pa - axis * 0.08, pb + axis * 0.08, ab, y['post_s'], south, y['post_s'])
        s = zslab(s, ctx.z1 + GAP if pa == p_foot else pa.z, z_hi if pb == p_head else pb.z)
        emit(mb, s, 'post-timber', axis)
    info['x02'] = dict(deck=y['deck_z1'])
    return mb


# ============================================================================================ flat 6: the roped ladder
def ladder(G, ctx, info):
    mb = MeshBuilder()
    ld = G['ladder']
    w = at(ld['w']).normalized()
    u = at(ld['u']).normalized()
    ax = (at(ld['u']) * ld['slope_h'] + UP).normalized()
    m = (u - ax * ax.dot(u)).normalized()
    zf, zt = ctx.z1 + 0.001, ctx.z2
    for off in ld['str_off']:
        p0, p1 = ladder_axis(G, zf - 0.4, off), ladder_axis(G, zt + 0.4, off)
        s = bar(p0, p1, w, ld['str_t'], m, ld['str_h'])
        emit(mb, ctx.inside_walls(zslab(s, zf, zt), 0.003), 'cap-frame-oak', ax)
    rg = ld['rung']
    inner0 = ld['str_off'][0] + ld['str_t'] / 2
    inner1 = ld['str_off'][1] - ld['str_t'] / 2
    zs = []
    for k in range(rg['k'][0], rg['k'][1] + 1):
        z = rg['z0'] + k * rg['pitch']
        if z - rg['t'] / 2 <= zf or z + rg['t'] / 2 >= zt - 0.03:
            continue
        zs.append(round(z, 3))
        p = ladder_axis(G, z, inner0)
        s = box(p - u * (rg['h'] / 2) - UP * (rg['t'] / 2), w * (inner1 - inner0), u * rg['h'], UP * rg['t'])
        emit(mb, ctx.inside_walls(s, 0.003), 'cap-frame-oak', w)
    info['ladder'] = dict(rungs=len(zs), foot=tuple(round(v, 3) for v in ladder_axis(G, ctx.z1, ld['str_off'][0])),
                          top=tuple(round(v, 3) for v in ladder_axis(G, ctx.z2, 0.0)))
    # the floor-2 hatch over it (estimated), a rectangle in the floor's frame: the stringers' footprint through the floor
    # and headroom behind the climber, ending no further than the girder south of it (the grid stays whole); the ladder
    # leans on its far edge (floor-local +y), so no margin there
    if ctx.local_xy(u)[1] < 0.9:
        raise RuntimeError('the roped ladder no longer leans toward floor-local +y: the hatch rule needs a new side')
    stringers, behind = [], []
    half_h = ld['str_h'] / 2
    for z in (ctx.f2_under - 0.01, ctx.z2):
        for off in (ld['str_off'][0] - ld['str_t'] / 2, ld['str_off'][1] + ld['str_t'] / 2):
            for sm in (-half_h, half_h):
                stringers.append(ctx.local_xy(ladder_axis(G, z - m.z * sm, off) + m * sm))
            behind.append(ctx.local_xy(ladder_axis(G, ctx.z2, off) - u * G['hatch']['headroom']))
    margin = G['hatch']['margin']
    near = min(p[1] for p in stringers)
    south = max(y + ctx.beam_w / 2 for y in ctx.girders2 if y + ctx.beam_w / 2 <= near)
    xs = [p[0] for p in stringers + behind]
    y0 = max(min(p[1] for p in stringers + behind) - margin, south)
    info['hatch'] = (min(xs) - margin, max(xs) + margin, y0, max(p[1] for p in stringers) + 0.002)
    return mb


# ============================================================================================ flat 6: NO EXIT board
def _letter_outline(ch, w, h, s):
    """One closed outline (counter-clockwise, x right, y up from the letter's lower left) for N, E, X, I and T, with
    strokes s wide - one polygon per letter, so no two faces lie on each other. The O is a ring (_letter_ring)."""
    if ch == 'I':
        return [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    if ch == 'T':
        a, b = (w - s) / 2, (w + s) / 2
        return [(a, 0.0), (b, 0.0), (b, h - s), (w, h - s), (w, h), (0.0, h), (0.0, h - s), (a, h - s)]
    if ch == 'E':
        m = s + 0.8 * (w - s)
        return [(0.0, 0.0), (w, 0.0), (w, s), (s, s), (s, (h - s) / 2), (m, (h - s) / 2), (m, (h + s) / 2),
                (s, (h + s) / 2), (s, h - s), (w, h - s), (w, h), (0.0, h)]
    if ch == 'N':
        wv = s * math.hypot(1.0, h / w)                                     # the diagonal's height on a vertical line
        low = lambda x: (h - wv) * (1 - x / (w - s))
        high = lambda x: h - (x - s) * (h - wv) / (w - s)
        return [(0.0, 0.0), (s, 0.0), (s, low(s)), (w - s, 0.0), (w, 0.0), (w, h), (w - s, h), (w - s, high(w - s)),
                (s, h), (0.0, h)]
    if ch == 'X':
        wh = s
        for _ in range(8):
            wh = s / math.sin(math.atan2(h, w - wh))                        # a leg's width on a horizontal line
        y = (w / 2 - wh) * h / (w - wh)
        return [(0.0, 0.0), (wh, 0.0), (w / 2, y), (w - wh, 0.0), (w, 0.0), ((w + wh) / 2, h / 2), (w, h),
                (w - wh, h), (w / 2, h - y), (wh, h), (0.0, h), ((w - wh) / 2, h / 2)]
    raise KeyError(ch)


def _letter_ring(mb, on_board, cx, cy, rx, ry, st, segs=28):
    """The letter O: an elliptical ring `st` wide, standing a hair proud of the board."""
    verts = []
    for lift in (GAP, GAP + 0.0012):
        for ax, ay in ((rx, ry), (rx - st, ry - st)):
            verts += [on_board(cx + ax * math.cos(2 * math.pi * k / segs), cy + ay * math.sin(2 * math.pi * k / segs), lift)
                      for k in range(segs)]
    i = lambda lift, ring, k: lift * 2 * segs + ring * segs + k % segs
    faces = []
    for k in range(segs):
        faces.append((i(1, 0, k), i(1, 0, k + 1), i(1, 1, k + 1), i(1, 1, k)))        # front
        faces.append((i(0, 0, k + 1), i(0, 0, k), i(0, 1, k), i(0, 1, k + 1)))        # back
        faces.append((i(0, 0, k), i(0, 0, k + 1), i(1, 0, k + 1), i(1, 0, k)))        # outer wall
        faces.append((i(0, 1, k + 1), i(0, 1, k), i(1, 1, k), i(1, 1, k + 1)))        # inner wall
    mb.add(verts, faces, None, 'shed')


def no_exit(G, ctx, info):
    """The rope-rimmed board hung behind the ladder: cream, NO over EXIT in black."""
    nx = G['noexit']
    mb = MeshBuilder()
    c = v3(nx['c'])
    h, v = Vector(nx['h']).normalized(), Vector(nx['v']).normalized()
    v = (v - h * v.dot(h)).normalized()
    n = Vector(nx['n']).normalized()
    n = (n - h * n.dot(h) - v * n.dot(v)).normalized()
    thick = 0.012

    def outline(grow, depth):
        u0, u1, v0, v1 = nx['u0'] - grow, nx['u1'] + grow, nx['v0'] - grow, nx['v1'] + grow
        rr = nx['corner_r'] + grow
        pts = []
        for cx, cy, a0 in ((u1 - rr, v1 - rr, 0.0), (u0 + rr, v1 - rr, 90.0), (u0 + rr, v0 + rr, 180.0), (u1 - rr, v0 + rr, 270.0)):
            for k in range(7):
                a = math.radians(a0 + 15.0 * k)
                pts.append(c + h * (cx + rr * math.cos(a)) + v * (cy + rr * math.sin(a)) - n * depth)
        return pts

    emit(mb, prism(outline(0.0, 0.0), -n * thick), 'door-white-trim', h)
    rim = 0.008
    tube(mb, outline(rim + GAP, thick / 2), rim, 'rope', segs=7, closed=True)
    def on_board(x, y, lift):
        return c + h * x + v * y + n * lift

    for word in nx['words']:
        ch_h, st, base = word['h'], word['stroke'], word['v']
        for ch, left, width in word['letters']:
            if ch == 'O':
                _letter_ring(mb, on_board, left + width / 2, base + ch_h / 2, width / 2, ch_h / 2, st)
                continue
            poly = [on_board(left + x, base + y, GAP) for x, y in _letter_outline(ch, width, ch_h, st)]
            emit(mb, prism(poly, n * 0.0012), 'shed')
    # estimated: two short cords from the board's top corners up to the ladder's stringers, each ending on its face
    ld = G['ladder']
    w = at(ld['w']).normalized()
    u = at(ld['u']).normalized()
    ax = (at(ld['u']) * ld['slope_h'] + UP).normalized()
    m = (u - ax * ax.dot(u)).normalized()
    l0 = v3(ld['p0'])
    for off, uu in ((ld['str_off'][0], nx['u1'] - 0.07), (ld['str_off'][1], nx['u0'] + 0.07)):
        p = c + h * uu + v * (nx['v1'] + 0.016) - n * (thick / 2)
        d = (ladder_axis(G, p.z + 0.04, off) - p).normalized()              # under the rope's loop
        # how far along d the stringer's section (str_t along w, str_h along m, round its axis) is entered, and how
        # steeply d meets that face: the cord's flat end stops with its rim short of it
        enter = [((abs(q) - half) / abs(dq), abs(dq)) for q, dq, half in
                 ((w.dot(p - l0) - off, w.dot(d), ld['str_t'] / 2), (m.dot(p - l0), m.dot(d), ld['str_h'] / 2))
                 if abs(q) > half]
        t_in, cos_in = max(enter)
        reach = t_in - (0.004 * math.sqrt(max(0.0, 1 - cos_in * cos_in)) + 0.0012) / cos_in
        tube(mb, [p - d * 0.004, p + d * reach], 0.004, 'rope', segs=6)
        info.setdefault('cords', []).append(round(reach, 3))
    return mb


# ============================================================================================ barrier and ladder below
def barrier(G, ctx, info):
    """The two-board barrier beside the roped ladder: a post at its north end; at its south both boards lap the outer face
    of the ladder's south-west stringer, notched where they pass its back edge."""
    br = G['barrier']
    mb = MeshBuilder()
    p0 = at(br['p0'])
    ld = G['ladder']
    w = at(ld['w']).normalized()
    u = at(ld['u']).normalized()
    ax = (at(ld['u']) * ld['slope_h'] + UP).normalized()
    m = (u - ax * ax.dot(u)).normalized()                    # square to the stringer, toward its back (the barrier's side)
    l0 = v3(ld['p0'])
    face = w.dot(l0) + ld['str_off'][0] - ld['str_t'] / 2    # the stringer's outer face: w . x = face
    back = m.dot(l0) + ld['str_h'] / 2 + GAP                 # and its back edge: m . x = back
    t = br['board_t']
    dirs = []
    for z, e in zip(br['bands'], br['ends']):
        d = (at(e) - p0).normalized()
        side = Vector((-d.y, d.x, 0.0))
        # swing the board about the post (a centimetre or two) so that its end just touches the stringer's face
        want = face - GAP - t / 2 * abs(side.dot(w))
        end = at(e) + side * ((want - w.dot(at(e))) / side.dot(w))
        d = (end - p0).normalized()
        side = Vector((-d.y, d.x, 0.0))
        dirs.append(d)
        a = p0 + d * (br['post'] / 2 + GAP)
        s = box(a - side * t / 2 + UP * (z - br['board_h'] / 2), d * (end - a).dot(d), side * t, UP * br['board_h'])
        emit(mb, cut(s, -m, -back), 'wood-dusted', d)                        # post to the stringer's back edge
        emit(mb, cut(cut(s, m, back), w, face - GAP), 'wood-dusted', d)      # on past it, notched onto the face
    d = ((dirs[0] + dirs[1]) / 2).normalized()
    side = Vector((-d.y, d.x, 0.0))
    s = box(p0 - d * br['post'] / 2 - side * br['post'] / 2 + UP * (ctx.z1 + GAP), d * br['post'], side * br['post'],
            UP * (br['post_top'] - ctx.z1 - GAP))
    emit(mb, s, 'wood-dusted', UP)
    info['barrier'] = dict(p0=tuple(round(v, 3) for v in p0), post_half=br['post'] / 2, dir=(d.x, d.y),
                           lengths=[round((at(e) - p0).length, 3) for e in br['ends']])
    return mb


def up_ladder(G, ctx, info):
    """The steep open stair from the ground floor up to the drive floor, east of the barrier: two stringers and equal
    steps at walk 2's pitch. Where walk 1 shows the floor-1 boards end, the stringers carry on under them: seated on
    their underside and butted against the face of the first girder behind the edge."""
    up = G['upstair']
    mb = MeshBuilder()
    foot = at(up['foot'])
    run = hdir(up['bearing'])
    side = Vector((run.y, -run.x, 0.0))                            # level, to the climber's right (east)
    north = ctx.world_xy(0.0, 1.0)                                 # floor-local +y
    rise = ctx.z1 - ctx.z0
    k = math.tan(math.radians(up['pitch']))
    sec = math.sqrt(1 + k * k)
    half, st, drop = up['clear'] / 2, up['str_t'], up['str_d'] * sec       # drop: the stringer's depth, plumb
    p = lambda a, b, z: foot + run * a + side * b + UP * z
    edge = up['edge_y']
    face = min(y for y in ctx.girders1 if y - ctx.beam_w / 2 > edge) - ctx.beam_w / 2
    stop = north.dot(ctx.world_xy(0.0, face)) - GAP                # the girder's near face
    under = ctx.z1 - ctx.ft - 0.003                                # the boards' underside
    # distance along the climb at which a line b to the side of the centre reaches floor-local y
    along = lambda y, b: (y - ctx.local_xy(foot + side * b)[1]) / run.dot(north)
    a_under = (under - ctx.z0) / k                                 # where the front arris meets the boards
    for b0 in (-half - st, half):
        seat = a_under < along(face - GAP, b0 + st / 2) - 0.002   # one choice for both faces: equal rings
        rings = []
        for b in (b0, b0 + st):
            a_edge, a_face = along(edge - GAP, b), along(face - GAP, b)
            if ctx.z0 + k * a_edge > under:
                raise RuntimeError('stair-0-1-up meets the floor-1 edge above the boards: the head needs another form')
            a_top = min(a_under, a_face - 0.001) if seat else a_face
            ring = [(0.001 / k, ctx.z0 + 0.001), (a_top, ctx.z0 + k * a_top)] + ([(a_face, under)] if seat else [])
            ring += [(a_face, ctx.z0 + k * a_face - drop), ((0.001 + drop) / k, ctx.z0 + 0.001)]
            rings.append([p(a, b, z) for a, z in ring])
        mb.solid(rings, mat='wood-dusted')
    # tread tops: the board lying across the foot, then `treads` treads from `first` in equal rises up to floor 1
    n = up['treads']
    step = (rise - up['first']) / n
    for z in [ctx.z0 + 0.001 + up['tread_t']] + [ctx.z0 + up['first'] + i * step for i in range(n)]:
        s = box(p((z - ctx.z0) / k, -half, z - up['tread_t']), run * up['tread_d'], side * up['clear'], UP * up['tread_t'])
        emit(mb, cut(s, north, stop), 'wood-dusted', side)
    info['upstair'] = dict(foot=tuple(round(v, 3) for v in foot), top=tuple(round(v, 3) for v in p(rise / k, 0, ctx.z1)),
                           slope_deg=up['pitch'], treads=n, first=up['first'], rise=round(step, 4),
                           past_edge=round(ctx.local_xy(p(rise / k, 0, ctx.z1))[1] - edge, 3))
    return mb


def well_rects(G, ctx, info):
    """The floor-1 opening over that stair, floor-local rects (x0, x1, y0, y1). Its north edge is the board edge the stair
    bears on, its west edge runs by the barrier's rails, its east edge just past the stair, drawn in for the foot of the
    flat-6 landing's post. Returns (the cuts for the planks, the one rect the trimmers frame)."""
    br, up = info['barrier'], G['upstair']
    p0, p1 = Vector((*br['p0'], 0.0)), Vector((br['p0'][0] + br['dir'][0], br['p0'][1] + br['dir'][1], 0.0))
    (xa, ya), (xb, yb) = ctx.local_xy(p0), ctx.local_xy(p1)
    y1 = up['edge_y']
    y0 = y1 - 0.825                                                # estimated: headroom for a climber
    x0 = xa + (xb - xa) * ((y0 + y1) / 2 - ya) / (yb - ya) - 0.014         # the barrier at the opening's middle
    foot = at(up['foot'])
    run = hdir(up['bearing'])
    east = Vector((run.y, -run.x, 0.0)) * (up['clear'] / 2 + up['str_t'])
    north = ctx.world_xy(0.0, 1.0)
    head = foot + run * ((y1 - ctx.local_xy(foot)[1]) / run.dot(north))
    x_head = ctx.local_xy(head + east)[0] + 0.03
    post = at(G['x02']['post'][2])
    x_post = ctx.local_xy(post)[0] - G['x02']['post_s'] * 0.75
    y_step = y1 - 0.17                                             # from here south the stair is under the trimmers
    cuts = [(x0, x_head, y_step, y1), (x0, min(x_head, x_post), y0, y_step)]
    return cuts, (x0, x_head, y0, y1)


# ============================================================================================ flat 2: the doorway
class Door:
    """The doorway's coordinates: s sideways (south +, as measured in the walk's frame), dr out from the weeg face."""

    def __init__(self, G, bearing, face):
        fr = G['frame2']
        n_m, t_m = at(fr['n']).normalized(), at(fr['t']).normalized()
        self.n, self.t = hdir(bearing), hdir(bearing - 90.0)
        self.face, self.d = face, G['door']
        # a measured s is a place in the world: its sideways position in the model's (turned) doorway is a + b * s
        self.a = self.t.dot(n_m) * self.d['r_ref']
        self.b = self.t.dot(t_m)

    def lat(self, s):
        """Offset from the flat's middle (south +) of a measured s."""
        return self.a + self.b * s

    def p(self, s, dr, z):
        return self.n * (self.face + dr) + self.t * self.lat(s) + UP * z

    def board_edge(self, side, z, dr=0.0):
        """Where flat 2's wall boards stop (measured s): side -1 the north run's end, +1 the south run's start, at
        height z and depth dr. 3 mm off the sill and jambs; above the cheek's foot the south boards run to its back,
        or to the jamb where the cheek ends against it."""
        wg, j = self.d['weeg'], self.d['jamb']
        if z < wg['cut_below_z']:
            return wg['below_s'][0 if side < 0 else 1]
        if side < 0:
            return line_z(j['n']['outer'])(z) - 0.003
        if z <= wg['cheek_split_z'] + 1e-6:
            return line_z(j['s']['outer'])(z) + 0.003
        m = wg['mitre']
        return max((self.d['r_ref'] + dr - m['r0']) / m['k'] + 0.002, line_z(j['s']['outer'])(z) + 0.003)

    def jamb_front(self, side, z):
        """The front face (dr) of the north (side -1) or south (+1) jamb at height z."""
        j = self.d['jamb']
        f = j['front']
        return f['dr0'] + f['k'] * (z - f['z']) + (j['s']['front_off'] if side > 0 else 0.0)

    def set_back(self, side, z, shell):
        """How far (dr, + outwards) flat 2's clapboards beside that jamb stand off the shell's face: the walk shows them
        meeting the jamb just behind its front, where the doorway was measured; towards the corner they run out to the
        shell."""
        return (self.jamb_front(side, z) - 0.003) - (shell.lip(z) - self.face)

    def keep(self, solid, ks, kr, kz, c):
        """The part of a solid with ks * s + kr * dr + kz * z <= c."""
        n = self.t * (ks / self.b) + self.n * kr + UP * kz
        return cut(solid, n, c + ks * self.a / self.b + kr * self.face)

    def slab(self, s0, s1, dr0, dr1, z0, z1):
        """s0..s1 by dr0..dr1 by z0..z1; each limit a number or a function of z (s) / of z (dr)."""
        f = lambda v, z: v(z) if callable(v) else v
        ring = lambda z: [self.p(f(s0, z), f(dr0, z), z), self.p(f(s1, z), f(dr0, z), z),
                          self.p(f(s1, z), f(dr1, z), z), self.p(f(s0, z), f(dr1, z), z)]
        return hexa(ring(z0), ring(z1))


def line_z(spec):
    """[s at z0, z0, ds/dz] -> s(z)."""
    return lambda z: spec[0] + spec[2] * (z - spec[1])


def drape_z(dr_spec, s):
    """The lower edge of the thatch draped over the door's south corner, at s."""
    pts = dr_spec['edge']
    if s <= pts[0][0]:
        return pts[0][1]
    for (s0, z0), (s1, z1) in zip(pts, pts[1:]):
        if s <= s1:
            return z0 + (z1 - z0) * (s - s0) / (s1 - s0)
    return pts[-1][1]


def door_frame(G, ctx):
    """E01: everything fixed about the flat-2 doorway - jambs with their rebates, blue reveals and ironwork, sill and
    riser, head board, lintel, the thatch draped over the south corner and the green-and-red cheek under it."""
    d = G['door']
    D = Door(G, ctx.bearing2, G['door']['r_ref'])
    mb = MeshBuilder()
    j, sl = d['jamb'], d['sill']
    dr_f = lambda z: D.jamb_front(-1, z)                        # the north jamb's front
    dr_s = lambda z: D.jamb_front(1, z)                         # the south jamb's front, further out
    dr_b = lambda z: dr_f(z) - j['depth']                       # both jambs' back
    z_top = j['z_top']
    rb = lambda s: sl['rb']['dr'] + sl['rb']['k'] * (s - sl['rb']['s'])           # the sill nose's upper edge
    nose = (sl['z_nose'] - sl['z0']) / sl['toe']
    # the sill's top is one plane falling to the nose: z_back at the doorway's middle, a few mm more or less at the ends
    # (the nose runs out of square, so a level back edge would twist it)
    s_mid_sill = (sl['s0'] + sl['s1']) / 2
    m_top = (sl['z_back'] - sl['z_nose']) / (rb(s_mid_sill) - sl['back_dr'])
    top = lambda s, dr: sl['z_nose'] + m_top * (rb(s) - dr)

    def on_sill(solid):
        """A jamb's foot: down onto the sill's top behind the nose, down the nose's face in front of it."""
        k, c0 = sl['rb']['k'], sl['rb']['dr'] - sl['rb']['k'] * sl['rb']['s']
        back = D.keep(solid, -k, 1.0, 0.0, c0)                                     # dr <= rb(s)
        back = D.keep(back, m_top * k, -m_top, -1.0, -sl['z_nose'] - m_top * c0 - GAP)   # above the sill's top
        front = D.keep(solid, k, -1.0, 0.0, -c0)                                   # dr >= rb(s)
        front = D.keep(front, nose * k, -nose, -1.0, -sl['z_nose'] - nose * c0 - GAP)
        return [back, front]

    def jamb_part(s0, s1, front, za, zb, mat):
        solid = D.slab(s0, s1, dr_b, front, za, zb)
        for piece in ([solid] if za > sl['z_back'] + 0.01 else on_sill(solid)):
            emit(mb, piece, mat, UP)

    z_foot = sl['z0']                                      # cut back by on_sill
    # north jamb: the full-depth outer band, then the rebated band whose inner edge steps back in two stretches
    n_out, n_mid, n_in = line_z(j['n']['outer']), line_z(j['n']['mid']), line_z(j['n']['inner'])
    jamb_part(n_out, n_mid, dr_f, z_foot, d['head_board']['z1'], 'door-white-trim')
    full, relief, diag = j['n']['full'], j['n']['relief'], j['diag']
    profile = [(z_foot, 0.0), (full[0][1], 0.0), (full[0][1] + diag, -relief), (full[1][0] - diag, -relief),
               (full[1][0], 0.0), (full[1][1], 0.0), (full[1][1] + diag, -relief), (full[2][0] - diag, -relief),
               (full[2][0], 0.0), (z_top, 0.0)]
    rebate = lambda z: dr_f(z) - j['step']
    for (za, oa), (zb, ob) in zip(profile, profile[1:]):
        inner = lambda z, za=za, zb=zb, oa=oa, ob=ob: n_in(z) + oa + (ob - oa) * (z - za) / (zb - za)
        jamb_part(n_mid, lambda z, f=inner: f(z) - 0.004, rebate, za, zb, 'door-white-trim')
        jamb_part(lambda z, f=inner: f(z) - 0.0035, inner, rebate, za, zb, 'stage-door-blue')
    # south jamb: its inner edge steps at the three ledge heights
    s_out = line_z(j['s']['outer'])
    pts = j['s']['inner']
    for (za, sa), (zb, sb) in zip(pts, pts[1:]):
        if zb - za < 1e-6:
            continue
        inner = lambda z, za=za, zb=zb, sa=sa, sb=sb: sa + (sb - sa) * (z - za) / (zb - za)
        za_, zb_ = (z_foot if za == pts[0][0] else za), min(zb, z_top)
        jamb_part(lambda z, f=inner: f(z) + 0.004, s_out, dr_s, za_, zb_, 'door-white-trim')
        jamb_part(inner, lambda z, f=inner: f(z) + 0.0035, dr_s, za_ if za == pts[0][0] else za_ + GAP, zb_ - GAP,
                  'stage-door-blue')
    kp, st = j['keeper'], j['strike']
    kz = (kp['z0'] + kp['z1']) / 2
    face_s = lambda z: next(n_in(z) + oa + (ob - oa) * (z - za) / (zb - za)
                            for (za, oa), (zb, ob) in zip(profile, profile[1:]) if za <= z <= zb)
    breaks = sorted({kp['z0'], kp['z1']} | {z for z, _ in profile if kp['z0'] < z < kp['z1']})
    for za, zb in zip(breaks, breaks[1:]):
        emit(mb, D.slab(lambda z: face_s(z) + GAP, lambda z: face_s(z) + 0.004, dr_b(kz) + 0.012, dr_b(kz) + 0.045,
                        za, zb), 'iron')
    emit(mb, D.slab(st['s0'], st['s1'], lambda z: dr_s(z) + GAP, lambda z: dr_s(z) + 0.004, st['z0'], st['z1']), 'iron')
    # the hinge side: a pintle plate on the north jamb under each knuckle of the leaf, with its stub to the pin
    lf = d['leaf']
    pin_dr = lambda z: lf['pin']['dr'] + lf['pin']['k'] * (z - lf['pin']['z'])
    for zk in lf['knuckle_z']:
        z0, z1 = zk - lf['knuckle_h'] / 2 - 0.040, zk - lf['knuckle_h'] / 2 - 0.0012
        emit(mb, D.slab(lf['pintle'][0], lf['pintle'][1], lambda z: dr_f(z) + GAP, lambda z: dr_f(z) + 0.0055, z0, z1),
             'iron')
        emit(mb, D.slab(lf['pin']['s'] - 0.007, lf['pin']['s'] + 0.007, lambda z: dr_f(z) + 0.0055,
                        lambda z: pin_dr(z) + 0.007, z0 + 0.010, z1), 'iron')
    # sill (its nose's upper edge runs slightly out of square) and the board under it
    ends = [(sl['s0'], rb(sl['s0'])), (sl['s1'], rb(sl['s1']))]
    low = [D.p(sl['s0'], sl['back_dr'], sl['z0']), D.p(ends[0][0], ends[0][1] + sl['toe'], sl['z0']),
           D.p(ends[1][0], ends[1][1] + sl['toe'], sl['z0']), D.p(sl['s1'], sl['back_dr'], sl['z0'])]
    high = [D.p(sl['s0'], sl['back_dr'], top(sl['s0'], sl['back_dr'])), D.p(ends[0][0], ends[0][1], sl['z_nose']),
            D.p(ends[1][0], ends[1][1], sl['z_nose']), D.p(sl['s1'], sl['back_dr'], top(sl['s1'], sl['back_dr']))]
    emit(mb, hexa(low, high), 'shed', D.t)
    ri = d['riser']
    # out to flat 2's lining, which stands inside the shell's face beside the door: further at the north jamb than at
    # the south one, so the board's outer face runs a little out of square and no slot is left at either end
    z_r = (max(ri['z0'], ctx.z_base_top + GAP), sl['z0'] - GAP)
    out_r = lambda side, z: ctx.shell.r_in(z) + D.set_back(side, d['jamb']['front']['z'], ctx.shell) - 0.001 - D.face
    low, high = ([D.p(sl['s0'], ri['dr0'], z), D.p(sl['s1'], ri['dr0'], z), D.p(sl['s1'], out_r(1, z), z),
                  D.p(sl['s0'], out_r(-1, z), z)] for z in z_r)
    emit(mb, hexa(low, high), 'shed', D.t)
    # lintel and the block under its north end
    for k, mat in (('lintel', 'wood-dark'), ('block', 'wood-dark')):
        b = d[k]
        emit(mb, D.slab(b['s0'], b['s1'], b['dr0'], b['dr1'], b['z0'], b['z1']), mat, D.t)
    # head board, its south end shaved under the drape
    hb, drp = d['head_board'], d['drape']
    start = max(hb['s0'], n_mid(hb['z0']) + GAP)
    cuts = [start] + [p[0] for p in drp['edge'] if start < p[0] < hb['s1']] + [hb['s1']]
    for s0, s1 in zip(cuts, cuts[1:]):
        t0, t1 = (min(hb['z1'], drape_z(drp, s) - 0.002) for s in (s0, s1))
        s0_top = max(hb['s0'], n_mid(t0) + GAP) if s0 == start else s0
        low = [D.p(s0, hb['dr0'], hb['z0']), D.p(s1, hb['dr0'], hb['z0']), D.p(s1, hb['dr1'], hb['z0']),
               D.p(s0, hb['dr1'], hb['z0'])]
        high = [D.p(s0_top, hb['dr0'], t0), D.p(s1, hb['dr0'], t1), D.p(s1, hb['dr1'], t1), D.p(s0_top, hb['dr1'], t0)]
        emit(mb, hexa(low, high), 'door-white-trim', D.t)
    # the netted thatch draped over the south corner: in front of the jamb where they overlap
    out_dr = lambda z: ctx.thatch_out(z) - D.face - drp['skin_gap']
    s_j0 = pts[-1][1]
    wall_s = south_face(G, ctx, D)
    cuts = sorted({drp['s0'], s_j0, s_out(z_top) + GAP, drp['edge'][-1][0]}
                  | {p[0] for p in drp['edge'] if p[0] > drp['s0']})
    for s0, s1 in zip(cuts, cuts[1:]):
        za, zb = drape_z(drp, s0), drape_z(drp, s1)
        mid = (s0 + s1) / 2
        if s_j0 - 1e-6 <= mid <= s_out(z_top) + GAP:
            back = lambda s, z: max(drp['dr_in'], dr_s(z) + GAP)    # in front of the jamb
        elif mid > s_out(z_top):
            back = lambda s, z: max(drp['dr_in'], wall_s(s) + SOUTH_LINING[0] + GAP)   # in front of the lining there
        else:
            back = lambda s, z: drp['dr_in']
        low = [D.p(s0, back(s0, za), za), D.p(s1, back(s1, zb), zb), D.p(s1, out_dr(zb), zb), D.p(s0, out_dr(za), za)]
        high = [D.p(s0, back(s0, drp['z_top']), drp['z_top']), D.p(s1, back(s1, drp['z_top']), drp['z_top']),
                D.p(s1, out_dr(drp['z_top']), drp['z_top']), D.p(s0, out_dr(drp['z_top']), drp['z_top'])]
        emit(mb, hexa(low, high), 'thatch-netted')
    # and its top turns up behind the reed's cut edge above it: no sliver to look into from below
    f_top = out_dr(drp['z_top'])
    emit(mb, D.slab(drp['s0'], drp['edge'][-1][0], f_top - 0.003, f_top, drp['z_top'], drp['z_top'] + 0.012),
         'thatch-netted')
    # the cheek is upright and the south jamb leans away from it toward the head: a dark lining behind the cheek's
    # inner end closes the opening between them (and past the head board's end, up under the drape)
    back = (-0.115, -0.096)                                          # behind the cheek's deepest corner
    z_lo, z_mid, z_hi = d['weeg']['cheek_split_z'], hb['z0'] - GAP, hb['z1']
    s_lin = d['cheek']['n_face']['s0'] + 0.07                        # the lining ends 7 cm south of the cheek's face
    emit(mb, D.slab(lambda z: s_out(z) + GAP, s_lin, back[0], back[1], z_lo, z_mid), 'wall-interior', UP)
    emit(mb, D.slab(hb['s1'] + GAP, s_lin, back[0], back[1], z_mid, z_hi), 'wall-interior', UP)
    # the head's joints (jambs / head board / drape / the reed above) are gaps of a millimetre or two with the dark mill
    # behind: one board behind them all, above the opening, so no level eye on the stage sees through the frame
    behind = D.slab(n_out(z_hi) - 0.02, drp['edge'][-1][0] + 0.05, -0.192, -0.178, d['lintel']['z0'] + 0.002,
                    z_hi + 0.008)
    skin = lambda z: ctx.thatch_r(z) * math.cos(math.pi / 8)               # the thatch's inner skin (flat radius)
    k_skin = (skin(z_hi) - skin(z_hi - 0.2)) / 0.2
    emit(mb, D.keep(behind, 0.0, 1.0, -k_skin, skin(z_hi) - k_skin * z_hi - 0.002 - D.face), 'wall-interior', UP)
    door_south_boards(G, ctx, D, mb)
    door_cheek(G, ctx, D, mb)
    return mb


SOUTH_LINING = (-0.020, -0.032)      # the boards' inside lining over the weeg's top: front and back off the wall's face


def south_face(G, ctx, D):
    """The wall's face (dr) south of the door at measured s on the weeg's top: the shell, drawn in towards the jamb."""
    sh, za = ctx.shell, ctx.wtop - 0.002
    s_jamb = line_z(G['door']['jamb']['s']['outer'])(za)
    corner = sh.half_width(za, sh.thickness)

    def face(s):
        w = max(0.0, min(1.0, (corner - D.lat(s)) / (corner - D.lat(s_jamb))))
        return sh.lip(za) - D.face + w * D.set_back(1, za, sh)

    return face


def door_south_boards(G, ctx, D, mb):
    """South of the cheek the stage wall's top board runs on up behind the netted eave end (seen round its rounded
    corner and under the drape: no seam above the top one), lined inside up to the door head. Both stop at the cheek."""
    d = G['door']
    ee, drp, z_top = d['eave_end'], d['drape'], d['head_board']['z1'] - 0.001
    s_end, drape_r = ee['boards_s'], drp['edge'][-1][0]
    za, zb = ctx.wtop - 0.002, ee['boards_top']                    # from 2 mm above the weeg's top strip
    face = south_face(G, ctx, D)
    s_jamb = line_z(d['jamb']['s']['outer'])(za)

    def board(base, t0, t1, s0, s1, front, back, mat):
        """From s0 (None: mitred on the cheek's back, clear of the jamb and the head board's end) to s1, bottom base,
        top t0..t1; its front at `front(z)` and its back at `back`, both from the wall's face."""
        hb = d['head_board']
        ring = []
        for z0_, z1_ in ((base, base), (t0, t1)):
            end = lambda dr: max(D.board_edge(1, z0_, dr), hb['s1'] + GAP if z0_ > hb['z0'] else 0.0)
            sa = s0 if s0 is not None else end(face(s_jamb) + front(z0_))
            sa_b = s0 if s0 is not None else end(face(s_jamb) + back)
            a_f = D.p(sa, face(sa) + front(z0_), z0_)
            a_b = D.p(sa_b, face(sa_b) + back, z0_)
            b_f, b_b = D.p(s1, face(s1) + front(z1_), z1_), D.p(s1, face(s1) + back, z1_)
            ring.append([a_f, b_f, b_b, a_b])
        emit(mb, hexa(ring[0], ring[1]), mat, D.t)

    bevel = lambda z: -0.004 - 0.012 * (z - za) / (zb - za)        # flush on the top strip's face, leaning in above
    under = lambda s: min(zb, drape_z(drp, s) - 0.004)
    s_a = D.board_edge(1, 8.5, face(s_jamb))
    prev, t_prev = None, under(s_a)
    for s1 in [s for s, _ in drp['edge'] if s_a + 0.02 < s < drape_r - 0.005] + [drape_r]:
        board(za, t_prev, under(s1), prev, s1, bevel, -0.019, 'paint-weeg')
        prev, t_prev = s1, under(s1)
    board(za, zb, zb, drape_r + 0.001, s_end, bevel, -0.019, 'paint-weeg')
    board(ctx.wtop + 0.002, z_top, z_top, None, s_end, lambda z: SOUTH_LINING[0], SOUTH_LINING[1], 'wall-interior')


def eave_edge(G, z):
    """The netted eave end's north edge (measured s) at height z: the net's outline, kept 6 mm clear of the cheek and,
    from the drape's height up, 3 mm clear of the drape's side."""
    d = G['door']
    pts, ck, drp = d['eave_end']['outline'], d['cheek'], d['drape']
    if z <= pts[0][0]:
        s = pts[0][1]
    elif z >= pts[-1][0]:
        s = pts[-1][1]
    else:
        (z0, s0), (z1, s1) = next(p for p in zip(pts, pts[1:]) if p[1][0] >= z)
        s = s0 + (s1 - s0) * (z - z0) / (z1 - z0)
    ring = ck['bottom'] + ck['outer'] + ck['top']                 # (d, z): d runs out along the cheek
    reach = [da + (db - da) * (z - za) / (zb - za) for (da, za), (db, zb) in zip(ring, ring[1:] + ring[:1])
             if min(za, zb) <= z <= max(za, zb) and abs(zb - za) > 1e-6]
    if reach:
        s = max(s, ck['n_face']['s0'] + ck['s_off'] + ck['n_face']['ks'] * max(reach) + 0.006)
    if z >= drp['edge'][-1][1] - 0.02:
        s = max(s, drp['edge'][-1][0] + 0.003)
    return s


def eave_end(G, mb, D, roll_pts, roll_v, r_wf, flank, v_flank, top_z, lat_cut, mat):
    """The netted eave end south of the visitor's door (inventory E01, the f560 / f590), added to the thatch mesh: the
    flat's own roll and flank from the joint northwards, the lower corner rounded away and the edge turned back to the
    wall, in front of the green boards the door's frame runs up behind it. From the foot of the door's netted drape up
    the two are one surface, as in the frames.

    roll_pts: the eave roll's section as (dr past r_wf, z), P1 first; roll_v: its grain V. flank: ((z0, r0), (z1, r1)),
    the straight flank above P1 as flat radii; v_flank: its grain V at z0 and z1. top_z: where the door's cut through
    the flank ends. lat_cut: the joint's lateral position at P1 (the cut closes towards the flat's middle going up)."""
    ee, drp = G['door']['eave_end'], G['door']['drape']
    drape_s, drape_foot = drp['edge'][-1]
    (z0, r0), (z1, r1) = flank
    rows = [(z, r_wf + dr, v, lat_cut) for (dr, z), v in zip(roll_pts[::-1], roll_v[::-1])]
    for z in [z for z in (8.40, 8.43, drape_foot, 8.54, 8.62, 8.70, 8.78) if z < top_z - 0.02] + [top_z]:
        k = (z - z0) / (z1 - z0)
        r = r0 + (r1 - r0) * k
        rows.append((z, r, v_flank[0] + (v_flank[1] - v_flank[0]) * k, lat_cut * r / r0))
    verts, uvs = [], []
    for z, r, v, lat_joint in rows:
        flush = min(max((z - drape_foot) / 0.03 + 1.0, 0.0), 1.0)   # 0: the rounded corner; 1: into the drape
        s_e = (1 - flush) * eave_edge(G, z) + flush * (drape_s + 0.0009)
        s_a = min(s_e + (1 - flush) * ee['round_s'] + flush * 0.03, ee['joint_s'] - 0.01)   # the turn leaves the roll
        d_r = r - r_wf
        d_e = max(d_r - ((1 - flush) * ee['round_d'] + flush * drp['skin_gap']), 0.003)
        cols = [(D.lat(s_e + 0.015), 0.003), (D.lat(s_e), d_e)]
        cols += [(D.lat(s_a - (s_a - s_e) * math.cos(a)), max(d_e + (d_r - d_e) * math.sin(a), 0.003))
                 for a in (math.radians(k) for k in (22.5, 45.0, 67.5, 90.0))]
        cols.append((lat_joint, d_r))
        verts += [D.n * (r_wf + dr) + D.t * lat + Vector((0, 0, z)) for lat, dr in cols]
        u = [lat_joint]                                           # U runs along the surface from the joint
        for (la, da), (lb, db) in zip(cols[::-1], cols[-2::-1]):
            u.append(u[-1] - math.hypot(la - lb, da - db))
        uvs.append([(x, v) for x in u[::-1]])
    n = len(uvs[0])
    faces, face_uvs = [], []
    for i in range(len(rows) - 1):
        for j in range(n - 1):
            faces.append((i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j))
            face_uvs.append([uvs[i][j], uvs[i][j + 1], uvs[i + 1][j + 1], uvs[i + 1][j]])
    mb.add(verts, faces, None, mat, uvs=face_uvs)


def door_cheek(G, ctx, D, mb):
    """The thin shaped board standing out from the south side under the drape: green, with a red band along its edge."""
    ck, drp = G['door']['cheek'], G['door']['drape']
    nf = ck['n_face']
    s_of = lambda d: nf['s0'] + nf['ks'] * d
    lim = lambda d: drape_z(drp, s_of(d) + ck['s_off']) - 0.004
    red = ck['red_inner']
    green = [p for p in ck['bottom'] if p[0] < red[0][0]] + red + [p for p in ck['top'] if p[0] < red[-1][0]]
    band = [red[0]] + [p for p in ck['bottom'] if p[0] > red[0][0]] + ck['outer'] + [ck['top'][0]] + red[:0:-1]
    ext = D.p(ck['s_off'], ck['dr_off'], 0.0) - D.p(0.0, 0.0, 0.0)

    def under_drape(poly, step=0.008):
        """The part of a (d, z) outline 4 mm under the drape: a real cut along its edge (moving the corners down would
        lay the two colours' edges on each other)."""
        pts = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            n = max(1, math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
            pts += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
        i0 = next(i for i, (d, z) in enumerate(pts) if z <= lim(d))           # start under the drape
        pts = pts[i0:] + pts[:i0]
        out, left_at = [], None
        for a, b in zip(pts, pts[1:] + pts[:1]):
            ha, hb = a[1] - lim(a[0]), b[1] - lim(b[0])
            if ha <= 0:
                out.append(a)
            if (ha <= 0) != (hb <= 0):
                d = a[0] + (b[0] - a[0]) * ha / (ha - hb)
                if ha <= 0:
                    left_at = d
                else:                                           # back under: first follow the drape's edge there
                    n = max(1, math.ceil(abs(d - left_at) / 0.004))
                    out += [(left_at + (d - left_at) * i / n, lim(left_at + (d - left_at) * i / n)) for i in range(1, n)]
                out.append((d, lim(d)))
        return [p for i, p in enumerate(out) if math.dist(p, out[i - 1]) > 1e-5]

    on_red = {tuple(p) for p in red}
    for poly, shift, mat in ((green, -0.0006, 'door-cheek-green'), (band, 0.0006, 'door-cheek-red')):
        pts = under_drape([(d + (shift if (d, z) in on_red else 0.0), z) for d, z in poly])
        face = [D.p(s_of(d), nf['dr0'] + nf['kr'] * d, z) for d, z in pts]
        emit(mb, prism(face, ext), mat, UP)


def door_leaf(G, ctx):
    """E01's leaf, standing open outward: three green boards lined blue, blue ledges, two knuckles and straps."""
    lf = G['door']['leaf']
    D = Door(G, ctx.bearing2, G['door']['r_ref'])
    mb = MeshBuilder()
    pin_dr = lambda z: lf['pin']['dr'] + lf['pin']['k'] * (z - lf['pin']['z'])
    ref = lambda z: pin_dr(z) - lf['ref_back']
    off = lambda a: (lambda z: ref(z) + a)
    w = (lf['s1'] - lf['s0'] - (lf['boards'] - 1) * lf['gap']) / lf['boards']
    solids = []
    for i in range(lf['boards']):
        s0 = lf['s0'] + i * (w + lf['gap'])
        solids.append((D.slab(s0, s0 + w, off(0.010), off(0.0222), lf['z0'], lf['z1']), 'stage-door-blue', UP))
        solids.append((D.slab(s0, s0 + w, off(0.0229), off(0.035), lf['z0'], lf['z1']), 'paint', UP))
    for za, zb in lf['ledges']:
        solids.append((D.slab(lf['s0'] + 0.012, lf['s1'] - 0.012, off(-0.025), off(0.0093), za, min(zb, lf['z1'])),
                       'stage-door-blue', D.t))
    axis = (UP + D.n * lf['pin']['k']).normalized()
    pivot = D.p(lf['pin']['s'], pin_dr(lf['pin']['z']), lf['pin']['z'])
    turn = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(-lf['open_deg']), 4, axis) @ Matrix.Translation(-pivot)
    for zk in lf['knuckle_z']:
        c = D.p(lf['pin']['s'], pin_dr(zk), zk)
        half = axis * (lf['knuckle_h'] / 2)
        solids.append((tube_solid(c - half, c + half, lf['knuckle_r'], 10), 'iron', None))
        # the strap from the knuckle across the leaf's outer face
        solids.append((D.slab(lf['pin']['s'] + lf['knuckle_r'] - 0.002, lf['s0'] + 0.36, off(0.0357), off(0.0405),
                              zk - 0.017, zk + 0.017), 'iron', D.t))
    for solid, mat, grain in solids:
        moved = Solid([[turn @ p for p in f] for f in solid.faces])
        emit(mb, moved, mat, None if grain is None else turn.to_3x3() @ grain)
    return mb, pivot


def tube_solid(a, b, r, n):
    """A closed n-sided rod from a to b."""
    axis = (b - a).normalized()
    u = axis.orthogonal().normalized()
    v = axis.cross(u)
    ring = [u * (r * math.cos(2 * math.pi * i / n)) + v * (r * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return prism([a + k for k in ring], b - a)


# ============================================================================================ the pigment kegs
def plan_dist(p, poly):
    """Distance in plan from p to a convex polygon (0 inside it)."""
    n = len(poly)
    turn = 1.0 if sum(poly[i].x * poly[(i + 1) % n].y - poly[(i + 1) % n].x * poly[i].y for i in range(n)) > 0 else -1.0
    inside, best = True, 1e9
    for i in range(n):
        a, e = poly[i], poly[(i + 1) % n] - poly[i]
        if turn * (e.x * (p.y - a.y) - e.y * (p.x - a.x)) < 0:
            inside = False
        t = max(0.0, min(1.0, (p - a).dot(e) / e.length_squared))
        best = min(best, (p - a - e * t).length)
    return 0.0 if inside else best


def kegs(G, rot, floor_wall, upper_wall):
    """The nine kegs under the panorama board, where the walk shows them: (six floor centres, three upper centres, the
    furthest any had to move off its measured place to clear the model's wall, the obstacles and each other). A wall is
    (flat radius of the boards' inside face, obstacles) at the height where that tier comes nearest it. Where the
    picks put a keg past the boards it stands against them (one standpoint: the boards are the better depth). Each
    obstacle is (outline, push): a convex plan polygon the keg must clear and the way it gives way (into the room, never
    along the wall: that would shove the whole row). The upper three rest on the lids under them."""
    kg = G['barrels']
    r = kg['r']
    keep = r + 0.003
    flats = [Vector((math.cos(rot + k * math.pi / 4), math.sin(rot + k * math.pi / 4))) for k in range(8)]

    def clear(p, face_r, obstacles):
        for n in flats:
            over = p.dot(n) - (face_r - keep)
            if over > 0:
                p = p - n * over
        for poly, push in obstacles:
            if plan_dist(p, poly) < keep:
                lo, hi = 0.0, 1.0
                for _ in range(24):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if plan_dist(p + push * mid, poly) < keep else (lo, mid)
                p = p + push * hi
        return p

    def settle(seen, face_r, obstacles):
        at_ = [p.copy() for p in seen]
        for _ in range(200):
            at_ = [clear(p, face_r, obstacles) for p in at_]
            for i in range(len(at_)):
                for j in range(i + 1, len(at_)):
                    d = at_[j] - at_[i]
                    short = 2 * r + 0.003 - d.length
                    if short > 0:
                        d.normalize()
                        at_[i] -= d * short / 2
                        at_[j] += d * short / 2
        return [clear(p, face_r, obstacles) for p in at_]

    seen = [Vector((p[0], p[1])) for p in kg['floor']]
    up_seen = [Vector((p[0], p[1])) for p in kg['upper']]
    floor, upper = settle(seen, *floor_wall), settle(up_seen, *upper_wall)
    return floor, upper, max((a - b).length for a, b in zip(floor + upper, seen + up_seen))


# ============================================================================================ lantern and rope
def lantern(ln, hung_from):
    """A hanging square lantern as the walk shows it (f700-f880): bottom plate, four glass panes in brass corners, a flat
    top plate with a round vent knob, the wire bail from its sides up to a hook, and the cord up to `hung_from`."""
    mb = MeshBuilder()
    c = at(ln['c'])
    F = frame(c, (0, 0, 1), x_hint=tuple(hdir(ln['az'])))
    s, (g0, g1), top = ln['side'], ln['glass'], ln['knob_top']
    mb.box((s + 0.02, s + 0.02, 0.012), center=(0, 0, g0 - 0.007), m=F, mat='lamp-brass')
    mb.box((s, s, g1 - g0), center=(0, 0, 0.5 * (g0 + g1)), m=F, mat='lamp-glass')
    off = s / 2 + 0.007 + GAP
    for sx in (-1, 1):
        for sy in (-1, 1):
            mb.box((0.014, 0.014, g1 - g0 - 0.0005), center=(sx * off, sy * off, 0.5 * (g0 + g1 - 0.0005)), m=F,
                   mat='lamp-brass')
    plate = g1 + 0.015
    mb.box((s + 0.032, s + 0.032, plate - g1 - GAP), center=(0, 0, 0.5 * (g1 + GAP + plate)), m=F, mat='lamp-brass')
    mb.cylinder(0.035, plate, top - 0.01, n=12, m=F, mat='lamp-brass')
    mb.cylinder(0.04, top - 0.01, top, n=12, m=F, mat='lamp-brass')
    hook = top + 0.13
    for sy in (-1, 1):
        a = c + F.to_3x3() @ Vector((0.0, sy * (s / 2 + 0.01), plate + 0.002))
        b = c + F.to_3x3() @ Vector((0.0, sy * 0.006, hook - 0.002))
        mb.cylinder(0.0022, 0.0, (b - a).length, n=6, m=frame(a, tuple((b - a).normalized()), (1, 0, 0)), mat='lamp-brass')
    mb.cylinder(0.012, hook, hook + 0.012, n=8, m=F, mat='lamp-brass')
    mb.cylinder(0.0045, hook + 0.012 + GAP, hung_from - GAP, n=8, m=F, mat='rope')     # a thin pale cord (f700, f880)
    return mb, c


def rope_paths(G, corner_az, post_inner, post_half):
    """The swag from the roped ladder to its iron eye on the corner post, and the end hanging below the eye.
    Returns (rope paths [(points, radius, closed)], knots [(centre, radius)], iron paths, the eye)."""
    rp, ld = G['rope'], G['ladder']
    r = rp['r']
    knot, eye, tail = v3(rp['knot']), v3(rp['eye']), v3(rp['tail'])
    cd = hdir(corner_az)
    cp = Vector((-cd.y, cd.x, 0.0))

    def on_post(p, radial):
        # the views look almost along the radius, so the point keeps its height and side offset (kept on the face)
        lat = max(-(post_half - 0.015), min(post_half - 0.015, p.dot(cp)))
        return cd * radial + cp * lat + UP * p.z

    ring_r = r + 0.0045 + 0.0008
    # the eye stands far enough off the post that the rope's end can leave the ring on its far side and still hang clear
    eye = on_post(eye, post_inner(eye.z) - 0.05)
    tail = on_post(tail, post_inner(tail.z) - rp['tail_knot_r'] - 0.002)
    ropes, iron = [], []
    pts = []
    for i in range(17):
        f = i / 16
        p = knot.lerp(eye, f)
        p.z -= rp['sag'] * f * (1 - f)
        pts.append(p)
    ropes.append((pts, r, False))
    # round the south-west stringer: a level loop resting on the rung beside the knot (the stringer leans, so its level
    # cut is longer along the climb than its own section)
    w = at(ld['w']).normalized()
    u = at(ld['u']).normalized()
    rg = ld['rung']
    rung_top = max(z for z in (rg['z0'] + k * rg['pitch'] for k in range(rg['k'][0], rg['k'][1] + 1))
                   if z <= knot.z + 0.02) + rg['t'] / 2
    c = ladder_axis(G, max(knot.z, rung_top + r + 0.0015), ld['str_off'][0])
    lean = math.hypot(1.0, ld['slope_h'])
    hu, hw = (ld['str_h'] / 2 + r + 0.0015) * lean, ld['str_t'] / 2 + r + 0.0012
    loop = [c + u * hu + w * hw, c - u * hu + w * hw, c - u * hu - w * hw, c + u * hu - w * hw]
    dense = []
    for i in range(4):
        a, b = loop[i], loop[(i + 1) % 4]
        dense += [a.lerp(b, j / 4) for j in range(4)]
    ropes.append((dense, r, True))
    near = min(dense, key=lambda q: (q - knot).length)
    ropes.append(([near, knot], r, False))
    t = (pts[-1] - pts[-2]).normalized()
    past = eye + Vector((t.x, t.y, 0.0)).normalized() * 0.030                # through the ring, then down
    drop = past - UP * (ring_r + 0.0045 + r + 0.004)
    ropes.append(([eye, past, drop, drop.lerp(tail, 0.5) - cd * 0.004, tail], r * 0.9, False))
    knots = [(knot, r * 1.8), (tail, rp['tail_knot_r'])]
    iron.append((ring_points(eye, t, ring_r), 0.0045, True))
    foot = eye + (cd - t * cd.dot(t)).normalized() * ring_r          # the ring's own point nearest the post
    iron.append(([foot, foot + cd * (post_inner(foot.z) - GAP - foot.dot(cd))], 0.004, False))
    return ropes, knots, iron, eye


# ============================================================================================ everything on the floors
def build(G, ctx):
    """All stage-door objects: {obj id: (MeshBuilder, parent)} and what the floors, signs and gates need to know."""
    info = {'flags': []}
    out = {}
    out['landing-stage-door'] = (landing(G, ctx, info), 'part:floor-2')
    out['guardrail-stage-door'] = (guard(G, ctx, info), 'part:floor-2')
    out['beam-stage-door'] = (beams(G, ctx, info), 'part:floor-2')
    out['handrail-stage-door'] = (handrail(G, ctx, info), 'part:stair-1-2')
    out['stair-1-2-stage-door'] = (stage_door_stair(G, ctx, info), 'part:stair-1-2')
    flight, rails = east_flight(G, ctx, info)
    out['stair-1-2-east'] = (flight, 'part:stair-1-2')
    out['handrail-stair-1-2-east'] = (rails, 'part:stair-1-2')
    out['landing-flat-6'] = (landing6(G, ctx, info), 'part:stair-1-2')
    out['ladder-roped-east'] = (ladder(G, ctx, info), 'part:stair-1-2')
    out['sign-no-exit-east'] = (no_exit(G, ctx, info), 'part:stair-1-2')
    out['guardrail-stair-0-1-up'] = (barrier(G, ctx, info), 'part:stair-0-1')
    out['stair-0-1-up'] = (up_ladder(G, ctx, info), 'part:stair-0-1')
    info['well'], info['well_trim'] = well_rects(G, ctx, info)
    info['sign'] = sign_info(G)
    return out, info
