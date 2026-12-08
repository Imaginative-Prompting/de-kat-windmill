"""The chisel frame where it comes up through the drive floor, as IMG_2052 shows it (f640, f666, f756, f805, f890, f1155,
f1492): a tall post under its bolster, a shorter post, the iron-strapped guide beam with its bolts and its open mortise,
a leaning post standing on the guide, the top of the stamper stowed in it, and the iron drum on its bracket.  It replaces
the bearing saddle and strut that stood in front of the cam wheel where the footage has nothing (f1876).  The camshaft's
low bearing block stays in build_mill.py.

Numbers: blender/measured/drive-floor.json "kapperij_upper" (raw v4), converted by mill/v4.py; heights stand on
floors.z['floor-1'].  The guide is one solid with holes where timber passes through it, and a slot in its front face for
each chisel under it.  The chisels stand further out from the camshaft than the stems in the footage, so they cannot run
through mortises like the real ones; and the clash gate sweeps each one up to the cam radius (app/tools/clash/analyze.ts), past
its real lift and just over the guide's top.  The leaning post's foot is notched round the slot it stands over.
"""
from __future__ import annotations

from mathutils import Matrix, Vector

from . import v4
from .drive_floor import load
from .drive_stair import DUSTY, SKIN, TIMBER, _at, _flat, _post

IRON = 'tub-iron'
CLEAR = 0.02            # a chisel to the notch round it


def _grid(mb, to_world, xs, ys, zs, holes, mat):
    """A box in local (along, across, up) cut by `holes` (each a box ((x0, x1), (y0, y1), (z0, z1))), as one surface:
    the box is split on every hole's planes and only faces between a solid cell and an empty one are made."""
    def cuts(lo, hi, axis):
        vals = {lo, hi} | {v for h in holes for v in h[axis] if lo < v < hi}
        return sorted(vals)

    X, Y, Z = cuts(*xs, 0), cuts(*ys, 1), cuts(*zs, 2)

    def solid(i, j, k):
        if not (0 <= i < len(X) - 1 and 0 <= j < len(Y) - 1 and 0 <= k < len(Z) - 1):
            return False
        mid = ((X[i] + X[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2, (Z[k] + Z[k + 1]) / 2)
        return not any(all(h[a][0] < mid[a] < h[a][1] for a in range(3)) for h in holes)

    verts, index, faces, uvs = [], {}, [], []
    flip = (to_world(1, 0, 0) - to_world(0, 0, 0)).cross(to_world(0, 1, 0) - to_world(0, 0, 0)).z < 0

    def vert(p):
        if p not in index:
            index[p] = len(verts)
            verts.append(to_world(*p))
        return index[p]

    def face(corners, axis):
        if flip:
            corners = corners[::-1]
        faces.append([vert(c) for c in corners])
        if axis == 0:                                             # an end of the beam: end grain
            uvs.append([(c[1] * 2.5, c[2] * 2.5) for c in corners])
        else:                                                     # grain runs along the beam
            uvs.append([(c[0], c[2 if axis == 1 else 1]) for c in corners])

    for i in range(len(X) - 1):
        for j in range(len(Y) - 1):
            for k in range(len(Z) - 1):
                if not solid(i, j, k):
                    continue
                x0, x1, y0, y1, z0, z1 = X[i], X[i + 1], Y[j], Y[j + 1], Z[k], Z[k + 1]
                if not solid(i - 1, j, k):
                    face([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], 0)
                if not solid(i + 1, j, k):
                    face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], 0)
                if not solid(i, j - 1, k):
                    face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], 1)
                if not solid(i, j + 1, k):
                    face([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], 1)
                if not solid(i, j, k - 1):
                    face([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], 2)
                if not solid(i, j, k + 1):
                    face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], 2)
    mb.add(verts, faces, mat=mat, uvs=uvs)


def add_upper_frame(mb, V, floor_z: float, chisels: dict):
    """chisels: plan centres, section (along, across), the height of their tops at rest and how far up they can be posed
    (the clash gate's sweep), as the build makes them."""
    s = load()['kapperij_upper']

    def h(z):
        return v4.on_floor(z, floor_z)

    # local frame: origin at the near end of the guide's front face, x along it, y into the timber (to the camshaft)
    o, e = _flat(s['beam'][0]), _flat(s['beam'][1])
    run = (e - o).length
    ax = (e - o) / run
    ay = Vector((-ax.y, ax.x, 0.0))
    if ay.dot(-o) < 0:                                            # the camshaft passes through the upright's axis
        ay = -ay

    def world(x, y, z):
        return _at(o + ax * x + ay * y, z)

    def local(p):
        q = _flat(p) - o
        return q.dot(ax), q.dot(ay)

    depth = v4.length(s['beam_depth'])
    t = v4.length(s['strap_t'])
    z0, z1 = (h(z) for z in s['beam_z'])
    sz0, sz1 = (h(z) for z in s['strap_z'])

    # holes through the guide: the posts and stem that pass it, and the empty mortise
    holes = []
    posts = {}
    for key in ('post_near', 'post_mid', 'stem'):
        p, size = s[key]
        size = v4.length(size)
        x, y = local(p)
        posts[key] = (x, y, size)
        holes.append(((x - size / 2 - SKIN, x + size / 2 + SKIN), (y - size / 2 - SKIN, y + size / 2 + SKIN), (z0 - 1, z1 + 1)))
    p, mx, my = s['mortise']
    x, y = local(p)
    holes.append(((x - v4.length(mx) / 2, x + v4.length(mx) / 2), (y - v4.length(my) / 2, y + v4.length(my) / 2), (z0 - 1, z1 + 1)))

    # a slot over each chisel that stands under the guide
    w, d = chisels['section']
    notch_top = chisels['top'] + chisels['sweep'] + CLEAR
    notches = []
    for c in chisels['centres']:
        q = Vector((c.x, c.y, 0.0)) - o
        x, y = q.dot(ax), q.dot(ay)
        if x - w / 2 - CLEAR < run:
            notches.append(((x - w / 2 - CLEAR, x + w / 2 + CLEAR), (-1.0, y + d / 2 + CLEAR), (min(z0, sz0) - 1, notch_top)))

    # the guide beam and the iron strap along its front face
    _grid(mb, world, (0.0, run), (t + SKIN, depth), (z0, z1), holes + notches, DUSTY)
    cut = [(hx, (-1.0, 1.0), hz) for hx, hy, hz in holes if hy[0] < t + SKIN]      # where timber also passes the strap
    _grid(mb, world, (0.0, run), (0.0, t), (sz0, sz1), cut + notches, IRON)
    for p in s['bolts']:
        x, _ = local(p[:2])
        z = h(p[2])
        _grid(mb, world, (x - 0.018, x + 0.018), (-0.016, -SKIN), (z - 0.018, z + 0.018), [], IRON)

    # the posts through it: both stand on floor-1; the near one runs up to its bolster under floor 2's beam
    x, y, size = posts['post_near']
    top = h(s['post_near_top'])
    _post(mb, world(x, y, floor_z + SKIN), world(x, y, top), size, ax, TIMBER)
    length, bolster_top = v4.length(s['bolster'][0]), h(s['bolster'][1])
    _grid(mb, world, (x - length / 2, x + length / 2), (y - size / 2, y + size / 2), (top + SKIN, bolster_top), [], DUSTY)
    x, y, size = posts['post_mid']
    _post(mb, world(x, y, floor_z + SKIN), world(x, y, h(s['post_mid_top'])), size, ax, TIMBER)
    # the stowed stamper's stem: from just over the pestle below it, up through the guide
    x, y, size = posts['stem']
    _post(mb, world(x, y, chisels['pestle_top'] + CLEAR), world(x, y, h(s['stem_top'])), size, ax, TIMBER)
    # the leaning post standing on the guide; where a chisel can rise past the guide's top, its foot is notched round it
    lo, hi = s['post_far']
    size = v4.length(s['post_far_size'])
    c_lo, c_hi = _at(_flat(lo), z1 + SKIN), _at(_flat(hi), h(hi[2]))
    if notch_top > c_lo.z:
        x, y = local(lo)
        _grid(mb, world, (x - size / 2, x + size / 2), (y - size / 2, y + size / 2), (c_lo.z, notch_top), notches, TIMBER)
        c_lo = c_lo.lerp(c_hi, (notch_top + SKIN - c_lo.z) / (c_hi.z - c_lo.z))
    _post(mb, c_lo, c_hi, size, ax, TIMBER)

    # the iron drum on a bracket off the near post
    p, dz0, dz1 = s['drum']
    r = v4.length(s['drum_r'])
    x, y = local(p)
    dz0, dz1 = h(dz0), h(dz1)
    mb.cylinder(r, dz0, dz1, n=18, m=Matrix.Translation(world(x, y, 0.0)), mat=IRON)
    _grid(mb, world, (x - 0.025, x + 0.025), (y - 0.025, y + 0.025), (dz1 + SKIN, dz1 + 0.06), [], IRON)
    px, py, psize = posts['post_near']
    _grid(mb, world, (x - r, px - psize / 2 - SKIN), (y - 0.07, y + 0.07), (dz0 - 0.10, dz0 - SKIN), [], DUSTY)
