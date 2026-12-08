"""The drive floor's wall as measured on IMG_2052: the timber against the boards of flats 0, 5 and 7, and where the
things that hang on the walls and corner posts stand.  Data: blender/measured/drive-wall.json (raw v4 points and model
sizes); build_mill.py (timber, signs, pegs) and the props (wall items) both read it through here.

Every timber is a prism between two depths into the room (room_d, from the boards' inside face), so it follows the
wall's lean.  Whatever runs along a flat ends 1 mm off the corner posts' side faces.  Where two braces cross, brace a
runs whole and brace b is cut along it (1 mm each side), so no two solids overlap.

Plain math on tuples (mill/shell.py), so it can be checked outside Blender.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from mill import v4

DATA = json.loads((Path(__file__).resolve().parents[1] / 'measured' / 'drive-wall.json').read_text())
GAP = 0.001


def local(sh, flat, raw):
    """A raw v4 point as (s, z, room_d) on a flat."""
    s, z, d = sh.local(flat, v4.point(raw))
    return s, z, -d


# --- timber ----------------------------------------------------------------------------------------------------------
def _line(sh, flat, pts):
    """(m, k) of z = m + k s through two measured points of a brace's centre line."""
    (s0, z0, _), (s1, z1, _) = (local(sh, flat, p) for p in pts)
    k = (z1 - z0) / (s1 - s0)
    return z0 - k * s0, k


def _post_end(sh, side, d, z_of_s):
    """The s where a member whose edge is z = z_of_s(s) meets the post on `side` (+1 / -1), at room depth d."""
    s = side * (sh.post_face_s(6.5, -d) - GAP)
    for _ in range(3):
        s = side * (sh.post_face_s(z_of_s(s), -d) - GAP)
    return s


def _prism(mb, sh, flat, outline, room_d, mat):
    """outline(d) -> [(s, z), ...] at room depth d; the solid between the two depths.  A depth of 0 (nailed flat on the
    boards) is built 1 mm clear of the lining's face, so no two faces lie in one plane."""
    rings = [[sh.point(flat, s, z, -d) for s, z in outline(d)] for d in (max(d, GAP) for d in room_d)]
    mb.solid(rings, mat=mat)


def _braces(mb, sh, flat, spec, mat):
    (ma, ka), (mb_, kb) = _line(sh, flat, spec['a']), _line(sh, flat, spec['b'])
    assert ka > 0 > kb, f'flat {flat}: brace a must rise towards +s and brace b towards -s'
    half = spec['width'] / 2
    ha, hb = half * math.hypot(1, ka), half * math.hypot(1, kb)
    gv = GAP * math.hypot(1, ka)
    a_lo, a_up = (lambda s: ma + ka * s - ha), (lambda s: ma + ka * s + ha)
    b_lo, b_up = (lambda s: mb_ + kb * s - hb), (lambda s: mb_ + kb * s + hb)

    def whole_a(d):
        l_lo, r_lo = _post_end(sh, -1, d, a_lo), _post_end(sh, 1, d, a_lo)
        l_up, r_up = _post_end(sh, -1, d, a_up), _post_end(sh, 1, d, a_up)
        return [(l_lo, a_lo(l_lo)), (r_lo, a_lo(r_lo)), (r_up, a_up(r_up)), (l_up, a_up(l_up))]

    # brace b, cut where it meets brace a: left of the crossing it stands on a's upper edge, right of it under a
    cut_l = [(mb_ + h - ma - ha - gv) / (ka - kb) for h in (-hb, hb)]
    cut_r = [(mb_ + h - ma + ha + gv) / (ka - kb) for h in (-hb, hb)]

    def b_left(d):
        l_lo, l_up = _post_end(sh, -1, d, b_lo), _post_end(sh, -1, d, b_up)
        return [(l_lo, b_lo(l_lo)), (cut_l[0], b_lo(cut_l[0])), (cut_l[1], b_up(cut_l[1])), (l_up, b_up(l_up))]

    def b_right(d):
        r_lo, r_up = _post_end(sh, 1, d, b_lo), _post_end(sh, 1, d, b_up)
        return [(cut_r[0], b_lo(cut_r[0])), (r_lo, b_lo(r_lo)), (r_up, b_up(r_up)), (cut_r[1], b_up(cut_r[1]))]

    for outline in (whole_a, b_left, b_right):
        _prism(mb, sh, flat, outline, spec['room_d'], mat)
    return {'a': (ma, ka, ha), 'b': (mb_, kb, hb)}


def _infill(mb, sh, flat, spec, braces, mat):
    """The board between the two lower arms of the X, from bottom_z up to top_z (or to where the arms meet)."""
    (mp, kp, hp), (mn, kn, hn) = braces['a'], braces['b']
    ap, an = hp + GAP * math.hypot(1, kp), hn + GAP * math.hypot(1, kn)
    left, right = (lambda z: (z + ap - mp) / kp), (lambda z: (z + an - mn) / kn)
    apex = ((mp - ap) / kp - (mn - an) / kn) / (1 / kp - 1 / kn)
    z0 = v4.height(spec['bottom_z'])
    z1 = min(v4.height(spec['top_z']), apex) if 'top_z' in spec else apex

    def outline(d):
        pts = [(left(z0), z0), (right(z0), z0), (right(z1), z1)]
        return pts if z1 >= apex - 1e-6 else pts + [(left(z1), z1)]

    _prism(mb, sh, flat, outline, spec['room_d'], mat)


def _rail(mb, sh, flat, z0, z1, room_d, mat):
    """A member running level along a flat from post to post."""
    def outline(d):
        e0, e1 = sh.post_face_s(z0, -d) - GAP, sh.post_face_s(z1, -d) - GAP
        return [(-e0, z0), (e0, z0), (e1, z1), (-e1, z1)]

    _prism(mb, sh, flat, outline, room_d, mat)


def add_timber(mb, sh, floor_z, wall_top, mat='post-timber'):
    """The surveyed wall timber on flats 0, 5 and 7: X braces, level rails, studs and the infill between the arms."""
    for key, spec in DATA['timber'].items():
        flat = int(key)
        braces = _braces(mb, sh, flat, spec['braces'], mat)
        rail = spec.get('rail')
        rail_z = [v4.height(z) for z in rail['z']] if rail else None
        if rail:
            _rail(mb, sh, flat, rail_z[0], rail_z[1], rail['room_d'], mat)
        if 'infill' in spec:
            _infill(mb, sh, flat, spec['infill'], braces, mat)
        for stud in spec.get('studs', []):
            s_c = local(sh, flat, stud['at'])[0]
            s0, s1 = s_c - stud['width'] / 2, s_c + stud['width'] / 2
            if stud.get('from') == 'rail':                   # the king stud: from the rail up to the wall's top
                z_lo, tops = rail_z[1] + GAP, (wall_top, wall_top)
            elif stud['under'] == 'rail':
                z_lo, tops = floor_z + GAP, (rail_z[0] - GAP, rail_z[0] - GAP)
            else:                                           # sawn to the underside of brace a
                m, k, h = braces['a']
                z_lo, tops = floor_z + GAP, tuple(m + k * s - h - GAP * math.hypot(1, k) for s in (s0, s1))
            _prism(mb, sh, flat, lambda d: [(s0, z_lo), (s1, z_lo), (s1, tops[1]), (s0, tops[0])], stud['room_d'], mat)


def add_knee_brace(mb, sh, flat, side, s_top, z_ref, z_top, s_ref, width=0.11, room_d=(0.003, 0.133), mat='post-timber'):
    """An unsurveyed flat's knee brace: from the post on `side` up to a plumb cut at side * s_top, along the line
    through (side * s_ref, z_ref) and (side * s_top, z_top)."""
    k = (z_top - z_ref) / (side * (s_top - s_ref))
    m = z_ref - k * side * s_ref
    half = width / 2 * math.hypot(1, k)
    lo, up = (lambda s: m + k * s - half), (lambda s: m + k * s + half)

    def outline(d):
        e_lo, e_up = _post_end(sh, side, d, lo), _post_end(sh, side, d, up)
        return [(e_lo, lo(e_lo)), (side * s_top, lo(side * s_top)), (side * s_top, up(side * s_top)), (e_up, up(e_up))]

    _prism(mb, sh, flat, outline, room_d, mat)
    return m, k, half


def add_rail(mb, sh, flat, z_mid, height, room_d, mat='post-timber', past=None):
    """A level rail from post to post. `past` = a brace's (m, k, half) with k < 0 that crosses it: the rail is cut to the
    brace's edges (the brace runs through the joint)."""
    z0, z1 = z_mid - height / 2, z_mid + height / 2
    if past is None:
        _rail(mb, sh, flat, z0, z1, room_d, mat)
        return
    m, k, half = past
    gap = GAP * math.hypot(1, k) / -k
    near = lambda z: (z + half - m) / k - gap              # the brace's lower edge at height z
    far = lambda z: (z - half - m) / k + gap               # its upper edge

    def piece_a(d):
        return [(-sh.post_face_s(z0, -d) + GAP, z0), (near(z0), z0), (near(z1), z1), (-sh.post_face_s(z1, -d) + GAP, z1)]

    def piece_b(d):
        return [(far(z0), z0), (sh.post_face_s(z0, -d) - GAP, z0), (sh.post_face_s(z1, -d) - GAP, z1), (far(z1), z1)]

    for outline in (piece_a, piece_b):
        _prism(mb, sh, flat, outline, room_d, mat)


# --- things on the walls and posts ------------------------------------------------------------------------------------
def item(name):
    return DATA['items'][name]


def face_rect(sh, name):
    """(flat, s0, s1, z0, z1, room_back, room_front) of a flat thing measured by its corners or its centre and size."""
    it = item(name)
    flat = it['flat']
    if 'quad' in it:
        pts = [local(sh, flat, p) for p in it['quad']]
        s = sorted(p[0] for p in pts)
        z = sorted(p[1] for p in pts)
        s0, s1, z0, z1 = sum(s[:2]) / 2, sum(s[2:]) / 2, sum(z[:2]) / 2, sum(z[2:]) / 2
    else:
        sc, zc, _ = local(sh, flat, it['centre'])
        w, h = it['size']
        s0, s1, z0, z1 = sc - w / 2, sc + w / 2, zc - h / 2, zc + h / 2
    back, front = it['room_d']
    return flat, s0, s1, z0, z1, back, front


def board_corners(sh, flat, s0, s1, z0, z1, back, front):
    """A flat board facing into the room, leaning with the wall, in the corner order of build_mill's sign boards:
    front-left, front-right, back-right, back-left at z0, then the same at z1 (left as the viewer sees it is +s)."""
    return [sh.point(flat, s, z, -d) for z in (z0, z1) for s, d in ((s1, front), (s0, front), (s0, back), (s1, back))]


def corner_frame(sh, corner, p):
    """(u, v) of a model point in a corner's frame: u out along the bisector, v across (+ counter-clockwise)."""
    a = sh.corner_angle(corner)
    c, s = math.cos(a), math.sin(a)
    x, y = p[0] - sh.cx, p[1] - sh.cy
    return x * c + y * s, y * c - x * s


def post_item(sh, name):
    """(corner, u, v, z) of a thing measured by its centre on a corner post."""
    it = item(name)
    p = v4.point(it['centre'])
    u, v = corner_frame(sh, it['corner'], p)
    return it['corner'], u, v, p[2]


def post_card(sh, name):
    """(corner, v centre, width, z centre, height, u of its back, u of its front) of a card on a post's inside face."""
    it = item(name)
    corner = it['corner']
    pts = [v4.point(p) for p in it['quad']]
    v = sorted(corner_frame(sh, corner, p)[1] for p in pts)
    z = sorted(p[2] for p in pts)
    v0, v1, z0, z1 = sum(v[:2]) / 2, sum(v[2:]) / 2, sum(z[:2]) / 2, sum(z[2:]) / 2
    back = min(sh.post_inner_r(z0, corner), sh.post_inner_r(z1, corner)) - GAP
    return corner, (v0 + v1) / 2, v1 - v0, (z0 + z1) / 2, z1 - z0, back, back - it['proud']


def exit_board(sh):
    """(left end, right end of the top edge as the viewer reads it, height, thickness) of the free-standing board."""
    it = item('sign-drive-exit-board')
    a, b = (v4.point(p) for p in it['top_edge'])
    return a, b, it['height'], it['thickness']


def clog_centre(sh, floor_z):
    """The pair of clogs on flat 7 (props._add_dutch_clog), their flat soles on the boards: nearest at the heel, where
    the leaning wall is closest, 2.6 mm off.  Along the wall they hang where they did before."""
    z = floor_z + 1.76
    nx, ny, _ = sh.normal(7)
    s = sh.local(7, (3.66 + 0.066 * nx, 0.77 + 0.066 * ny, z))[0]
    return sh.point(7, s, z, -0.0215)


def shift(sh, name, floor_z):
    """How far an unmeasured wall item moves with the wall: (dx, dy, 0)."""
    flat, top = DATA['moved_with_wall']['flat'][name]
    return sh.from_old(flat, floor_z + top)
