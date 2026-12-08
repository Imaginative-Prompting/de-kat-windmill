"""The drive floor's south corner as measured on IMG_2052 (drive-floor work, R13): the raised landing and open stair under the
closed stage door on the south-south-west flat, with its guard rails, its handrail pole and the stick that carries the
pole's lower end; and the short picket run by the south-east corner.

Numbers: blender/measured/drive-floor.json (raw v4), converted by mill/v4.py; heights stand on floors.z['floor-1'].  The
landing's back edge and the side rails stop on the model's own wall (part:base, part:weeg), so a new shell moves them with
a rebuild.  Every piece is a separate solid that bears on its neighbour with a millimetre or so between them: two
materials never cross and never share an edge.

build_mill.py calls add(M, V, obj_id) where it used to build each of them.
"""
from __future__ import annotations

import math

from mathutils import Vector

from . import v4
from .drive_floor import UP, Wall, load
from .geom import MeshBuilder, frame

SKIN = 0.001        # between two pieces that bear on each other
TIMBER = 'upper-floor-pine'
DUSTY = 'wood-dusted'


def _flat(p) -> Vector:
    x, y = v4.point(p[:2])
    return Vector((x, y, 0.0))


def _at(p: Vector, z: float) -> Vector:
    return Vector((p.x, p.y, z))


def _left(u: Vector) -> Vector:
    return Vector((-u.y, u.x, 0.0))


def _solid(mb, ring0: list[Vector], ring1: list[Vector], mat: str, along: Vector, end: float = 2.5):
    """A prism between two matching rings (ring0 -> ring1, each counter-clockwise seen from ring1's side), with the wood
    grain running `along`; the end faces are mapped `end` times finer (end grain; 1 for what is not wood)."""
    n = len(ring0)
    verts = ring0 + ring1
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    a = along.normalized()
    uvs = []
    for f in faces:
        pts = [verts[i] for i in f]
        normal = (pts[1] - pts[0]).cross(pts[-1] - pts[0]).normalized()
        across = normal.cross(a)
        if across.length < 0.3:                                   # an end grain face
            across = normal.orthogonal().normalized()
            other = normal.cross(across)
            uvs.append([(p.dot(across) * end, p.dot(other) * end) for p in pts])
        else:
            across.normalize()
            uvs.append([(p.dot(a), p.dot(across)) for p in pts])
    mb.add(verts, faces, mat=mat, uvs=uvs)


def _extrude(mb, plan: list[Vector], z0: float, z1: float, mat: str, along: Vector):
    """A plan polygon (any winding) between two heights."""
    area = sum(p.x * q.y - q.x * p.y for p, q in zip(plan, plan[1:] + plan[:1]))
    plan = plan if area > 0 else plan[::-1]
    _solid(mb, [_at(p, z0) for p in plan], [_at(p, z1) for p in plan], mat, along)


def _post(mb, c0: Vector, c1: Vector, size: float, u: Vector, mat: str, end: float = 2.5):
    """A square post from c0 to c1 (it may lean) with level ends, one face square to u."""
    h = size / 2
    n = _left(u)
    ring = [(-u - n) * h, (u - n) * h, (u + n) * h, (-u + n) * h]
    _solid(mb, [c0 + r for r in ring], [c1 + r for r in ring], mat, c1 - c0, end)


def _board(mb, a: Vector, b: Vector, height: float, thick: float, mat: str):
    """A board on edge from a to b (level), height tall."""
    mb.beam(a, b, thick, height, up=(0, 0, 1), mat=mat)


def _closest(one: tuple[Vector, Vector], two: tuple[Vector, Vector]) -> tuple[Vector, Vector]:
    """The nearest pair of points of two segments' lines, kept within the segments."""
    (p, p1), (q, q1) = one, two
    u, v, w = p1 - p, q1 - q, p - q
    a, b, c, d, e = u.dot(u), u.dot(v), v.dot(v), u.dot(w), v.dot(w)
    s = min(1.0, max(0.0, (b * e - c * d) / (a * c - b * b)))
    t = min(1.0, max(0.0, (b * s + e) / c))
    s = min(1.0, max(0.0, (b * t - d) / a))
    return p + u * s, q + v * t


def flat4_stair(wall: Wall, s: dict) -> tuple[MeshBuilder, str, object]:
    z0 = wall.z_floor

    def z(h):
        return v4.on_floor(h, z0)

    deck = z(s['deck_z'])
    fw, fe, corner = _flat(s['front_w']), _flat(s['front_e']), _flat(s['corner'])
    head, foot = _flat(s['head']), _flat(s['foot'])
    run = (foot - head).length
    heading = (foot - head).normalized()                 # down the flight
    side = _left(heading)                                # to the flight's north side
    rise = z(s['head'][2]) - z0
    slope = rise / run
    mb = MeshBuilder()

    # ---- the landing, in (q across, w towards the stage door)
    back = wall.normal('SSW')
    across = -Wall.right_of(back)                        # towards the stair

    def q_of(p):
        return p.dot(across)

    def w_of(p):
        return p.dot(back)

    def pt(q, w):
        return across * q + back * w

    q_w, q_e = q_of(fw), q_of(fe)
    w_c = w_of(corner)

    def edge_q(w, behind=0.004):
        """The landing's east edge, square to the flight, `behind` the stair's head."""
        return (head.dot(heading) - behind - w * back.dot(heading)) / across.dot(heading)

    def w_front(q):
        if q <= q_e:
            return w_of(fw) + (w_of(fe) - w_of(fw)) * (q - q_w) / (q_e - q_w)
        t = min(1.0, (q - q_e) / (edge_q(w_c) - q_e))
        return w_of(fe) + (w_c - w_of(fe)) * t

    def w_back(qa, qb):
        hits = [wall.hit(back, -(qa + (qb - qa) * k / 6), h) for k in range(7) for h in (deck - 0.04, deck)]
        hits = [h for h in hits if h is not None]
        if not hits:
            raise SystemExit('drive_stair: no wall behind the flat-4 landing')
        return min(hits) - 0.004

    nose_w, nose_t = 0.09, 0.043                         # the long front board, 3 mm proud of the others
    _extrude(mb, [pt(q_w, w_front(q_w)), pt(q_e, w_front(q_e)), pt(q_e, w_front(q_e) + nose_w), pt(q_w, w_front(q_w) + nose_w)],
             deck + 0.003 - nose_t, deck + 0.003, DUSTY, across)
    cuts = [q_w + (q_e - q_w) * k / 5 for k in range(6)]
    for qa, qb in zip(cuts, cuts[1:]):                   # boards running back to the wall, behind the front board
        qa, qb = qa + 0.002, qb - 0.002
        wb = w_back(qa, qb)
        _extrude(mb, [pt(qa, w_front(qa) + nose_w + SKIN), pt(qb, w_front(qb) + nose_w + SKIN), pt(qb, wb), pt(qa, wb)],
                 deck - 0.040, deck, DUSTY, back)
    qa = q_e + 0.002                                     # the last one: cut slant at the front, square to the stair
    wb = w_back(qa, edge_q(w_c))
    _extrude(mb, [pt(qa, w_front(qa)), pt(edge_q(w_c), w_c), pt(edge_q(wb), wb), pt(qa, wb)],
             deck - 0.040, deck, DUSTY, back)

    # ---- two joists under it and the two inner posts that carry the back one
    j_top = deck - 0.040 - SKIN
    j_bot = j_top - 0.11
    front_dir = (fe - fw).normalized()
    j1a = pt(q_w + 0.04, w_front(q_w + 0.04) + 0.09)
    j1b = pt(q_e - 0.02, w_front(q_e - 0.02) + 0.09)
    mb.beam(_at(j1a, (j_top + j_bot) / 2), _at(j1b, (j_top + j_bot) / 2), 0.06, j_top - j_bot, up=(0, 0, 1), mat=DUSTY)
    u1, u2 = _flat(s['under'][0]), _flat(s['under'][1])
    j2_dir = (u1 - u2).normalized()

    def on_j2(q):
        return u2 + j2_dir * ((q - q_of(u2)) / j2_dir.dot(across))

    j2_end = on_j2(edge_q(w_of(u1), behind=0.007))
    mb.beam(_at(on_j2(q_w + 0.06), (j_top + j_bot) / 2), _at(j2_end, (j_top + j_bot) / 2),
            0.06, j_top - j_bot, up=(0, 0, 1), mat=DUSTY)
    for p in (u1, u2):
        _post(mb, _at(p, z0 + SKIN), _at(p, j_bot - SKIN), s['under_size'], front_dir, DUSTY)

    # ---- the two guard posts: under the landing to the joists, then from the boards up towards floor 2
    pw = _flat(s['post_w'])
    e_lo, e_hi = (Vector(v4.point(p, z0)) for p in s['post_e'])

    def pe(h):
        return e_lo + (e_hi - e_lo) * ((h - e_lo.z) / (e_hi.z - e_lo.z))

    top = z(s['post_top'])
    rail_u = (_at(pe(z(s['rails'][1][0])), 0.0) - pw).normalized()
    sw, se = s['post_w_size'], s['post_e_size']
    for foot_z, top_z in ((z0 + SKIN, j_bot - SKIN), (deck + 0.003 + SKIN, top)):
        _post(mb, _at(pw, foot_z), _at(pw, top_z), sw, rail_u, TIMBER)
        _post(mb, pe(foot_z), pe(top_z), se, rail_u, TIMBER)

    # ---- three boards between the posts, and three from the west post back to the wall
    side_dir = (_flat(s['side_to']) - pw).normalized()
    square = abs(side_dir.dot(_left(rail_u)))
    start = (sw / 2 + abs(side_dir.dot(rail_u)) * s['rail_t'] / 2) / square + 0.002
    for centre, height in s['rails']:
        h = z(centre)
        east = pe(h)
        u = (_at(east, 0.0) - pw).normalized()
        _board(mb, _at(pw + u * (sw / 2 + 0.002), h), east - u * (se / 2 + 0.003), height, s['rail_t'], TIMBER)
        origin = _at(pw + side_dir * start, h)
        cross = _left(side_dir) * (s['rail_t'] / 2)
        hits = [wall.bvh.ray_cast(origin + off + UP * dz, side_dir, 2.0)
                for off in (cross, -cross) for dz in (-height / 2, 0.0, height / 2)]
        reach = [(hit[0] - origin).dot(side_dir) for hit in hits if hit[0] is not None]
        if not reach:
            raise SystemExit('drive_stair: the west side rails of the flat-4 landing find no wall')
        _board(mb, origin, origin + side_dir * (min(reach) - 0.004), height, s['rail_t'], TIMBER)

    # ---- the flight: two stringers cut level at the floor and plumb at the landing, open treads between them
    half_v = 0.08 / math.cos(math.atan(slope))           # a 16 cm board, measured vertically

    def flight(t, h, off=0.0):
        """t: level distance up the flight from its foot; h: height; off: towards the north side."""
        return foot - heading * t + side * off + UP * h

    t_end = run - 0.002
    outline = [((-half_v + 0.002) / slope, z0 + 0.002), ((half_v + 0.002) / slope, z0 + 0.002),
               (t_end, z0 + t_end * slope - half_v), (t_end, deck - 0.002),
               ((deck - 0.002 - z0 - half_v) / slope, deck - 0.002)]
    thick, width = 0.038, s['flight_width']
    for off in (0.0, -width):
        ring0 = [flight(t, h, off - thick / 2) for t, h in outline]
        ring1 = [flight(t, h, off + thick / 2) for t, h in outline]
        _solid(mb, ring0, ring1, DUSTY, -heading + UP * slope)
    n = int(s['treads'])
    for k in range(1, n + 1):
        h = z0 + rise * k / (n + 1)
        t = (h - 0.0175 - z0) / slope
        mb.beam(flight(t, h - 0.0175, -width + thick / 2 + SKIN), flight(t, h - 0.0175, -thick / 2 - SKIN),
                0.15, 0.035, up=(0, 0, 1), mat=DUSTY)

    # ---- the handrail pole, the stick that carries its lower end, and a cleat to the east post at its upper end
    lo, hi = (Vector(v4.point(p, z0)) for p in s['pole'])
    r = s['pole_r']
    mb.cylinder(r, 0.0, (hi - lo).length, n=10, m=frame(lo, hi - lo, x_hint=tuple(side)), mat=TIMBER)

    a, b = (Vector(v4.point(p, z0)) for p in s['stick'])
    a.z = z0 + SKIN + s['stick_r'] * 0.25                # a leaning round foot, just off the boards
    on_pole, on_stick = _closest((lo, hi), (a, b))
    gap = on_pole - on_stick                             # bring the two to bear on each other, not into each other
    shift = gap.normalized() * (gap.length - r - s['stick_r'] - SKIN)
    a, b = a + shift, b + shift
    a.z = z0 + SKIN + s['stick_r'] * 0.25
    mb.cylinder(s['stick_r'], 0.0, (b - a).length, n=10, m=frame(a, b - a, x_hint=tuple(side)), mat=TIMBER)

    zc = hi.z - 0.05
    on_rail = lo + (hi - lo) * ((zc - lo.z) / (hi.z - lo.z))
    centre = _at(pe(zc), zc)
    way = _at(on_rail - centre, 0.0).normalized()
    cross = _left(way) * 0.02
    near = se / 2
    while min(max(abs((way * near + k * cross).dot(rail_u)), abs((way * near + k * cross).dot(_left(rail_u))))
              for k in (-1, 1)) < se / 2 + SKIN:
        near += 0.001
    axis = (hi - lo).normalized()
    far = _at(on_rail - centre, 0.0).length

    def clear_of_pole(length):
        corners = [centre + way * length + k * cross + UP * dz for k in (-1, 1) for dz in (-0.02, 0.02)]
        return min(((c - lo) - axis * (c - lo).dot(axis)).length for c in corners)

    while far > near and clear_of_pole(far) < r + SKIN:
        far -= 0.001
    mb.beam(centre + way * near, centre + way * far, 0.04, 0.04, up=(0, 0, 1), mat=TIMBER)

    return mb, 'part:stair-1-2', frame(_at(head, z0), (0, 0, 1), x_hint=tuple(heading))


def corner_fence(wall: Wall, s: dict) -> tuple[MeshBuilder, str, object]:
    z0 = wall.z_floor

    def z(h):
        return v4.on_floor(h, z0)

    east, west = _flat(s['east']), _flat(s['west'])
    u = (west - east).normalized()
    n = _left(u)                                         # towards the wall: the rails and posts are behind the pickets
    length = (west - east).length
    pw, pt, post = s['picket_w'], s['picket_t'], s['post']
    mb = MeshBuilder()
    count = int(round((length - pw) / s['pitch'])) + 1
    pitch = (length - pw) / (count - 1)
    for k in range(count):
        p = east + u * (pw / 2 + pitch * k)
        mb.beam(_at(p, z(s['picket_z0'])), _at(p, z(s['top'])), pw, pt, up=tuple(n), mat=DUSTY)
    rail_off = n * (pt / 2 + SKIN + s['rail_t'] / 2)
    for lo, hi in s['rails']:
        mid = (z(lo) + z(hi)) / 2
        mb.beam(_at(east + rail_off, mid), _at(west + rail_off, mid), s['rail_t'], z(hi) - z(lo), up=(0, 0, 1), mat=DUSTY)
    post_off = n * (pt / 2 + SKIN + s['rail_t'] + SKIN + post / 2)
    post_top = z(s['rails'][0][1]) + 0.03
    for p in (east + u * (post / 2), west - u * (post / 2)):
        _post(mb, _at(p + post_off, z0 + SKIN), _at(p + post_off, post_top), post, u, DUSTY)
    return mb, 'part:stair-0-1', frame(_at(east, z0), (0, 0, 1), x_hint=tuple(u))


BUILDERS = {'stair-1-2-flat-4': (flat4_stair, 'stair_flat4'),
            'drive-corner-stair-fence': (corner_fence, 'corner_fence')}


def add(M, V: dict, obj_id: str):
    """Build one of the two and register it with build_mill's model, once part:base and part:weeg stand."""
    builder, key = BUILDERS[obj_id]
    mb, parent, F = builder(Wall(V), load()[key])
    M.obj(obj_id, mb, F, parent=parent, space='world', prefix='obj:')
