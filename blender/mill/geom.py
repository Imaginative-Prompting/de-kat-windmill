"""Mesh building blocks for the grey mill (pure bpy/mathutils, no operators).

Everything is built as plain vertex/face lists in a part's LOCAL frame, then turned into one Blender mesh per part
(one draw call per part and material). Frames are 4x4 matrices whose columns are the local axes in world space.
"""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

TAU = 2.0 * math.pi


# ---------------------------------------------------------------------------------------------- frames

def frame(origin, z_axis, x_hint=(1.0, 0.0, 0.0)):
    """A right-handed frame: local Z = z_axis, local X = x_hint made perpendicular, origin = origin."""
    z = Vector(z_axis).normalized()
    x = Vector(x_hint)
    x = (x - z * x.dot(z))
    if x.length < 1e-6:
        alt = Vector((0.0, 1.0, 0.0)) if abs(z.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        x = alt - z * alt.dot(z)
    x.normalize()
    y = z.cross(x)
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2], m[i][3] = x[i], y[i], z[i], origin[i]
    return m


def rot_z(angle):
    return Matrix.Rotation(angle, 4, 'Z')


def translate(v):
    return Matrix.Translation(Vector(v))


# ---------------------------------------------------------------------------------------------- builder

def grain_uvs(verts, faces):
    """Planar UVs in metres for each face, U (the grain) along its longest edge."""
    out = []
    for f in faces:
        p = [Vector(verts[i]) for i in f]
        edges = [p[(i + 1) % len(p)] - p[i] for i in range(len(p))]
        u = max(edges, key=lambda e: e.length).normalized()
        v = (p[1] - p[0]).cross(p[2] - p[0]).normalized().cross(u)
        out.append([(q.dot(u), q.dot(v)) for q in p])
    return out

class MeshBuilder:
    """Accumulates vertices and faces (with a material NAME per face, see PALETTE) in one local frame."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.face_mats = []
        self.face_uvs = []  # optional per-face (uv_list, raw_uvs): if raw_uvs=False, in metres (divided by scale_m)

    def add(self, verts, faces, m=None, mat='wood', uvs=None, raw_uvs=False):
        base = len(self.verts)
        for v in verts:
            v = Vector(v)
            if m is not None:
                v = m @ v
            self.verts.append((v.x, v.y, v.z))
        for idx, f in enumerate(faces):
            self.faces.append([base + i for i in f])
            self.face_mats.append(mat if isinstance(mat, str) else mat[idx])
            self.face_uvs.append((uvs[idx], raw_uvs) if uvs is not None else None)

    def warp(self, move, since=0):
        """Move every vertex added since len(verts) was `since` through move((x, y, z)) (an affine move keeps the
        faces planar)."""
        self.verts[since:] = [tuple(move(v)) for v in self.verts[since:]]

    def solid(self, rings, m=None, mat='wood'):
        """A closed solid through rings of equal length (the end rings capped), wound outward whatever the ring order,
        with the grain U along each face's longest edge."""
        n = len(rings[0])
        verts = [p for ring in rings for p in ring]
        faces = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]
                 for i in range(len(rings) - 1) for j in range(n)]
        faces += [list(range(n - 1, -1, -1)), [(len(rings) - 1) * n + j for j in range(n)]]
        pts = [Vector(p) for p in verts]
        if sum(pts[f[0]].dot(pts[f[j]].cross(pts[f[j + 1]])) for f in faces for j in range(1, len(f) - 1)) < 0:
            faces = [f[::-1] for f in faces]
        self.add(verts, faces, m, mat, uvs=grain_uvs(verts, faces))

    def chamfered_shaft(self, half, levels, m=None, mat='wood'):
        """A square shaft (faces on +-X and +-Y at `half`) along Z through levels [(z, c), ...] in ascending z, where c is
        how far the corners are cut back along each face there (0 = sharp). A level pair 0 -> c is a stopped chamfer.
        Grain U along Z, like box()."""
        verts, rings = [], []
        for z, c in levels:
            ring = []
            for k in range(4):
                a, b = k * math.pi / 2, (k + 1) * math.pi / 2
                n0, n1 = (math.cos(a), math.sin(a)), (math.cos(b), math.sin(b))
                t0, t1 = (-n0[1], n0[0]), (-n1[1], n1[0])
                if c <= 0.0:
                    verts.append((half * (n0[0] + t0[0]), half * (n0[1] + t0[1]), z))
                    ring += [len(verts) - 1] * 2
                else:
                    verts.append((half * n0[0] + (half - c) * t0[0], half * n0[1] + (half - c) * t0[1], z))
                    verts.append((half * n1[0] - (half - c) * t1[0], half * n1[1] - (half - c) * t1[1], z))
                    ring += [len(verts) - 2, len(verts) - 1]
            rings.append(ring)

        def tidy(f):
            return [v for i, v in enumerate(f) if v != f[i - 1]]

        faces = [tidy([r0[j], r0[(j + 1) % 8], r1[(j + 1) % 8], r1[j]])
                 for r0, r1 in zip(rings, rings[1:]) for j in range(8)]
        faces = [f for f in faces if len(f) >= 3]
        caps = [tidy(rings[0][::-1]), tidy(rings[-1])]
        uvs = []
        for f in faces:
            p = [Vector(verts[i]) for i in f]
            nrm = (p[1] - p[0]).cross(p[2] - p[0])
            t = Vector((-nrm.y, nrm.x, 0.0)).normalized()
            uvs.append([(q.z, q.dot(t)) for q in p])
        uvs += [[(verts[i][0] * 2.5, verts[i][1] * 2.5) for i in f] for f in caps]   # compressed end grain
        self.add(verts, faces + caps, m, mat, uvs=uvs)

    def merge(self, other, m=None):
        base = len(self.verts)
        for v in other.verts:
            v = Vector(v)
            if m is not None:
                v = m @ v
            self.verts.append((v.x, v.y, v.z))
        for f, mi, fuv in zip(other.faces, other.face_mats, other.face_uvs):
            self.faces.append([base + i for i in f])
            self.face_mats.append(mi)
            self.face_uvs.append(fuv)

    @property
    def empty(self):
        return not self.faces

    # -- primitives (all take an optional transform m applied to the local primitive) --

    def box(self, size, center=(0, 0, 0), m=None, mat='wood'):
        """Box with grain U aligned along its longest dimension (and compressed end-grain on end faces)."""
        sx, sy, sz = (s / 2.0 for s in size)
        cx, cy, cz = center
        v = [(cx + x * sx, cy + y * sy, cz + z * sz) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        # faces: 0:-Z, 1:+Z, 2:-Y, 3:+Y, 4:-X, 5:+X
        f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        # Pick longest axis for U (wood grain runs along U)
        if sz >= sx and sz >= sy:
            long_ax = 2  # Z (vertical posts, spindles, stampers)
        elif sx >= sy:
            long_ax = 0  # X
        else:
            long_ax = 1  # Y
        uvs = []
        for fi, face in enumerate(f):
            # Face normal axis: 0/1 -> Z(2), 2/3 -> Y(1), 4/5 -> X(0)
            n_ax = 2 if fi < 2 else (1 if fi < 4 else 0)
            pts = [v[i] for i in face]
            if n_ax == long_ax:
                # End-grain cap (compressed cross-grain)
                axes = [a for a in (0, 1, 2) if a != n_ax]
                uvs.append([(p[axes[0]] * 2.5, p[axes[1]] * 2.5) for p in pts])
            else:
                other_ax = [a for a in (0, 1, 2) if a != n_ax and a != long_ax][0]
                uvs.append([(p[long_ax], p[other_ax]) for p in pts])
        self.add(v, f, m, mat, uvs=uvs)

    def hollow_box(self, outer_xy, inner_xy, z0, z1, center_xy=(0, 0), m=None, mat='wood'):
        """Rectangular frame/collar extruded along Z from z0 to z1 with a real rectangular through-hole (inner_xy)
        inside outer_xy. Built from 4 non-overlapping watertight bars (0.5 mm inset on joints -> zero self-clash)."""
        ox, oy = outer_xy
        ix, iy = inner_xy
        cx, cy = center_xy
        cz, hz = 0.5 * (z0 + z1), (z1 - z0)
        tx = 0.5 * (ox - ix)
        ty = 0.5 * (oy - iy)
        if tx > 1e-4:
            self.box((tx, oy, hz), center=(cx - 0.5 * (ix + tx), cy, cz), m=m, mat=mat)
            self.box((tx, oy, hz), center=(cx + 0.5 * (ix + tx), cy, cz), m=m, mat=mat)
        if ty > 1e-4:
            span_x = max(1e-4, ix - 0.001)
            self.box((span_x, ty, hz), center=(cx, cy - 0.5 * (iy + ty), cz), m=m, mat=mat)
            self.box((span_x, ty, hz), center=(cx, cy + 0.5 * (iy + ty), cz), m=m, mat=mat)

    def hexa(self, corners, m=None, mat='wood', uvs=None, raw_uvs=False):
        """A six-faced solid from 8 corners: bottom 4 then top 4."""
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add(corners, f, m, mat, uvs=uvs, raw_uvs=raw_uvs)

    def beam(self, a, b, w, h, up=(0, 0, 1), mat='wood', m=None):
        """A box beam from point a to point b, cross-section w (sideways) x h (along 'up' made perpendicular).
        UV grain (U) runs strictly along the beam length; end caps get compressed end-grain."""
        a, b = Vector(a), Vector(b)
        d = b - a
        length = d.length
        if length < 1e-6:
            return
        fr = frame(a, d, up)  # local Z along the beam, local X ~ up, local Y sideways
        v = []
        for z in (0.0, length):
            for (x, y) in ((-h / 2, -w / 2), (h / 2, -w / 2), (h / 2, w / 2), (-h / 2, w / 2)):
                v.append((x, y, z))
        # hexa faces: (0,3,2,1) z=0 cap, (4,5,6,7) z=L cap, (0,1,5,4) y=-w/2, (1,2,6,5) x=+h/2, (2,3,7,6) y=+w/2, (3,0,4,7) x=-h/2
        uvs = [
            [(v[i][0] * 2.5, v[i][1] * 2.5) for i in (0, 3, 2, 1)],  # start cap (end grain)
            [(v[i][0] * 2.5, v[i][1] * 2.5) for i in (4, 5, 6, 7)],  # end cap (end grain)
            [(v[i][2], v[i][0]) for i in (0, 1, 5, 4)],               # side y=-w/2: U=along length
            [(v[i][2], v[i][1]) for i in (1, 2, 6, 5)],               # side x=+h/2: U=along length
            [(v[i][2], v[i][0]) for i in (2, 3, 7, 6)],               # side y=+w/2: U=along length
            [(v[i][2], v[i][1]) for i in (3, 0, 4, 7)],               # side x=-h/2: U=along length
        ]
        mm = fr if m is None else m @ fr
        self.hexa(v, mm, mat, uvs=uvs)

    def tapered_beam(self, a, b, wh0, wh1, up=(0, 0, 1), mat='wood', m=None):
        a, b = Vector(a), Vector(b)
        d = b - a
        length = d.length
        if length < 1e-6:
            return
        fr = frame(a, d, up)
        v = []
        for z, (w, h) in ((0.0, wh0), (length, wh1)):
            for (x, y) in ((-h / 2, -w / 2), (h / 2, -w / 2), (h / 2, w / 2), (-h / 2, w / 2)):
                v.append((x, y, z))
        uvs = [
            [(v[i][0] * 2.5, v[i][1] * 2.5) for i in (0, 3, 2, 1)],
            [(v[i][0] * 2.5, v[i][1] * 2.5) for i in (4, 5, 6, 7)],
            [(v[i][2], v[i][0]) for i in (0, 1, 5, 4)],
            [(v[i][2], v[i][1]) for i in (1, 2, 6, 5)],
            [(v[i][2], v[i][0]) for i in (2, 3, 7, 6)],
            [(v[i][2], v[i][1]) for i in (3, 0, 4, 7)],
        ]
        mm = fr if m is None else m @ fr
        self.hexa(v, mm, mat, uvs=uvs)

    def cylinder(self, r, z0, z1, n=16, m=None, mat='wood', r1=None, caps=True, phase=0.0):
        """Prism along local Z from z0 to z1 (radius r at z0, r1 at z1).
        UV grain (U) runs along the cylinder axis Z on the barrel; planar (x, y) on caps."""
        r1 = r if r1 is None else r1
        rm = 0.5 * (r + r1)
        v = []
        for k in range(n):
            a = phase + TAU * k / n
            v.append((r * math.cos(a), r * math.sin(a), z0))
        for k in range(n):
            a = phase + TAU * k / n
            v.append((r1 * math.cos(a), r1 * math.sin(a), z1))
        f = []
        uvs = []
        for k in range(n):
            k1 = (k + 1) % n
            f.append((k, k1, n + k1, n + k))
            s0 = rm * (TAU * k / n)
            s1 = rm * (TAU * (k + 1) / n)
            # U along axis Z (grain lengthwise on shafts), V around circumference
            uvs.append([(z0, s0), (z0, s1), (z1, s1), (z1, s0)])
        if caps:
            f0 = tuple(reversed(range(n)))
            f1 = tuple(range(n, 2 * n))
            f.append(f0)
            uvs.append([(v[i][0], v[i][1]) for i in f0])
            f.append(f1)
            uvs.append([(v[i][0], v[i][1]) for i in f1])
        self.add(v, f, m, mat, uvs=uvs)

    def tube(self, r_in, r_out, z0, z1, n=32, m=None, mat='wood', phase=0.0,
             cap_mat=None, inner_mat=None, planar_caps=False):
        """A ring (annulus) extruded along local Z.
        UV grain (U) flows tangentially around the circumference (matching curved oak wheel rim segments).
        Optional cap_mat / inner_mat assign distinct materials to the flat top/bottom rings and inner wall.
        If planar_caps=True, top/bottom rings get 1:1 normalized [0..1] planar disc UVs centered at (0.5, 0.5)."""
        v = []
        for z in (z0, z1):
            for r in (r_in, r_out):
                for k in range(n):
                    a = phase + TAU * k / n
                    v.append((r * math.cos(a), r * math.sin(a), z))
        def i(zi, ri, k):
            return zi * 2 * n + ri * n + (k % n)
        f_out, uv_out = [], []
        f_in, uv_in = [], []
        f_cap, uv_cap = [], []
        r_mid = 0.5 * (r_in + r_out)
        inv_d = 0.5 / max(r_out, 1e-6)
        for k in range(n):
            a0, a1 = TAU * k / n, TAU * (k + 1) / n
            so0, so1 = r_out * a0, r_out * a1
            si0, si1 = r_in * a0, r_in * a1
            sm0, sm1 = r_mid * a0, r_mid * a1
            f_out.append((i(0, 1, k), i(0, 1, k + 1), i(1, 1, k + 1), i(1, 1, k)))  # outer
            uv_out.append([(so0, z0), (so1, z0), (so1, z1), (so0, z1)])
            f_in.append((i(0, 0, k + 1), i(0, 0, k), i(1, 0, k), i(1, 0, k + 1)))  # inner
            uv_in.append([(si1, z0), (si0, z0), (si0, z1), (si1, z1)])
            fb = (i(0, 0, k), i(0, 0, k + 1), i(0, 1, k + 1), i(0, 1, k))          # bottom
            ft = (i(1, 0, k + 1), i(1, 0, k), i(1, 1, k), i(1, 1, k + 1))          # top
            f_cap.append(fb)
            f_cap.append(ft)
            if planar_caps:
                uv_cap.append([(0.5 + v[idx][0] * inv_d, 0.5 + v[idx][1] * inv_d) for idx in fb])
                uv_cap.append([(0.5 + v[idx][0] * inv_d, 0.5 + v[idx][1] * inv_d) for idx in ft])
            else:
                # Exact planar metric (x, y) on flat annular caps -> 0% radial stretch on wide discs/beds/runners!
                uv_cap.append([(v[idx][0], v[idx][1]) for idx in fb])
                uv_cap.append([(v[idx][0], v[idx][1]) for idx in ft])
        if cap_mat is None and inner_mat is None and not planar_caps:
            self.add(v, f_out + f_in + f_cap, m, mat, uvs=uv_out + uv_in + uv_cap)
        else:
            # Share one vertex set so the ring stays a single watertight closed manifold!
            base = len(self.verts)
            for p in v:
                pv = Vector(p)
                if m is not None:
                    pv = m @ pv
                self.verts.append((pv.x, pv.y, pv.z))
            for face_list, uv_list, fmat, fraw in (
                (f_out, uv_out, mat, False),
                (f_in, uv_in, inner_mat or mat, False),
                (f_cap, uv_cap, cap_mat or mat, planar_caps),
            ):
                for face, fuv in zip(face_list, uv_list):
                    self.faces.append([base + idx for idx in face])
                    self.face_mats.append(fmat)
                    self.face_uvs.append((fuv, fraw))

    def prism_polygon(self, pts, z0, z1, m=None, mat='wood', caps=True):
        """Extrude a 2D polygon (list of (x, y), any winding, may be concave) from z0 to z1."""
        n = len(pts)
        if signed_area(pts) < 0:
            pts = list(reversed(pts))
        v = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
        f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        if caps:
            f.append(tuple(reversed(range(n))))
            f.append(tuple(range(n, 2 * n)))
        self.add(v, f, m, mat)

    def quad_strip(self, rows, m=None, mat='wood', closed=False, uv_mode=None):
        """Surface between consecutive rows of points (each row the same length).
        uv_mode='fall_line': U = circumferential arc metres along rows, V = slope fall-line metres across rows
        (so reed thatch stems run straight down the slope from ridge to eaves)."""
        nr, nc = len(rows), len(rows[0])
        v = [p for row in rows for p in row]
        f = []
        uvs = [] if uv_mode == 'fall_line' else None
        cols = nc if closed else nc - 1
        # Precompute cumulative fall-line distance per column and symmetric per-column width (zero skew on tapered caps)
        if uv_mode == 'fall_line':
            v_dist = [[0.0] * nc for _ in range(nr)]
            for r in range(1, nr):
                for c in range(nc):
                    p0, p1 = Vector(rows[r - 1][c]), Vector(rows[r][c])
                    v_dist[r][c] = v_dist[r - 1][c] + (p1 - p0).length
            # Column centre u from the widest row (eaves) so adjacent gores align smoothly while tapering cleanly
            w_row = [[0.0] * cols for _ in range(nr)]
            for r in range(nr):
                for c in range(cols):
                    w_row[r][c] = (Vector(rows[r][(c + 1) % nc]) - Vector(rows[r][c])).length
            widest_r = max(range(nr), key=lambda rr: sum(w_row[rr]))
            u_mid = [0.0] * cols
            acc = 0.0
            for c in range(cols):
                u_mid[c] = acc + 0.5 * w_row[widest_r][c]
                acc += w_row[widest_r][c]
        for r in range(nr - 1):
            for c in range(cols):
                c1 = (c + 1) % nc
                f.append((r * nc + c, r * nc + c1, (r + 1) * nc + c1, (r + 1) * nc + c))
                if uv_mode == 'fall_line':
                    um = u_mid[c]
                    hb = 0.5 * w_row[r][c]
                    ht = 0.5 * w_row[r + 1][c]
                    uvs.append([
                        (um - hb, v_dist[r][c]),
                        (um + hb, v_dist[r][c1]),
                        (um + ht, v_dist[r + 1][c1]),
                        (um - ht, v_dist[r + 1][c]),
                    ])
        self.add(v, f, m, mat, uvs=uvs)

    # -- output --

    def to_mesh(self, name, materials, make_uvs=False):
        """materials: dict name -> bpy material. Only the materials this part uses become its slots."""
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.verts, [], self.faces)
        used = []
        for mn in self.face_mats:
            if mn not in used:
                used.append(mn)
        for mn in used:
            me.materials.append(materials[mn])
        index = {mn: i for i, mn in enumerate(used)}
        for poly, mn in zip(me.polygons, self.face_mats):
            poly.material_index = index[mn]
        me.validate(clean_customdata=False)
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        if make_uvs:
            uv_layer = bm.loops.layers.uv.verify()
            scales = []
            for mat in me.materials:
                sx = float(mat.get('windmill_scale_m_x', 1.0)) or 1.0
                sy = float(mat.get('windmill_scale_m_y', 1.0)) or 1.0
                scales.append((sx, sy))
            for fi, f in enumerate(bm.faces):
                sx, sy = scales[f.material_index] if f.material_index < len(scales) else (1.0, 1.0)
                explicit = self.face_uvs[fi] if fi < len(self.face_uvs) else None
                if explicit is not None:
                    uv_pts, raw_uvs = explicit
                    if len(uv_pts) == len(f.loops):
                        if raw_uvs:
                            for loop, (u_v, v_v) in zip(f.loops, uv_pts):
                                loop[uv_layer].uv = (u_v, v_v)
                        else:
                            for loop, (u_m, v_m) in zip(f.loops, uv_pts):
                                loop[uv_layer].uv = (u_m / sx, v_m / sy)
                        continue
                n = f.normal
                ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                for loop in f.loops:
                    co = loop.vert.co
                    if az >= ax and az >= ay:
                        u, v = co.x / sx, co.y / sy
                    elif ax >= ay:
                        u, v = co.y / sx, co.z / sy
                    else:
                        u, v = co.x / sx, co.z / sy
                    loop[uv_layer].uv = (u, v)
        # Only recalculate normals on CLOSED manifold connected components; open shells
        # (water, ground, single-skin thatch/lining) preserve their explicit outward winding.
        bm.edges.ensure_lookup_table()
        visited = set()
        closed_faces = []
        for f in bm.faces:
            if f in visited:
                continue
            comp = []
            stack = [f]
            visited.add(f)
            is_closed = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for e in cur.edges:
                    if len(e.link_faces) != 2:
                        is_closed = False
                    for nf in e.link_faces:
                        if nf not in visited:
                            visited.add(nf)
                            stack.append(nf)
            if is_closed:
                closed_faces.extend(comp)
        if closed_faces:
            bmesh.ops.recalc_face_normals(bm, faces=closed_faces)
        bm.to_mesh(me)
        bm.free()
        for poly in me.polygons:
            poly.use_smooth = False
        me.update()
        return me


def signed_area(pts):
    a = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        a += x0 * y1 - x1 * y0
    return a / 2.0


def octagon(r_corner, rot):
    """The 8 corners of a regular octagon whose FLATS face rot + k*45 deg (radians)."""
    return [(r_corner * math.cos(rot + math.pi / 8 + k * math.pi / 4),
             r_corner * math.sin(rot + math.pi / 8 + k * math.pi / 4)) for k in range(8)]


def flat_r(r_corner):
    return r_corner * math.cos(math.pi / 8)


def corner_r(r_flat):
    return r_flat / math.cos(math.pi / 8)


def interval_subtract(iv, cuts):
    """Subtract a list of (a, b) intervals from interval iv=(a, b). Returns the remaining pieces."""
    pieces = [iv]
    for c0, c1 in cuts:
        out = []
        for a, b in pieces:
            if c1 <= a or c0 >= b:
                out.append((a, b))
                continue
            if c0 > a:
                out.append((a, c0))
            if c1 < b:
                out.append((c1, b))
        pieces = out
    return [(a, b) for a, b in pieces if b - a > 0.05]


def convex_chord(poly, y, x_dir_lo=-1e9, x_dir_hi=1e9):
    """x-interval where the horizontal line at y crosses a convex polygon (list of (x, y)); None if it misses."""
    xs = []
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 - y) * (y1 - y) <= 0 and abs(y1 - y0) > 1e-9:
            t = (y - y0) / (y1 - y0)
            xs.append(x0 + t * (x1 - x0))
    if len(xs) < 2:
        return None
    return (max(min(xs), x_dir_lo), min(max(xs), x_dir_hi))


# ---------------------------------------------------------------------------------------------- materials

PALETTE = {
    # name: (base colour, roughness, metallic). Distinct casts so parts read cleanly even before textures stream.
    'wood': ((0.52, 0.48, 0.43), 0.80, 0.0),
    'wood-dark': ((0.30, 0.28, 0.26), 0.85, 0.0),
    'wood-dusted': ((0.64, 0.61, 0.57), 0.88, 0.0),
    'wood-chalk': ((0.78, 0.73, 0.64), 0.90, 0.0),
    'cog': ((0.70, 0.66, 0.58), 0.72, 0.0),
    'iron': ((0.20, 0.20, 0.21), 0.50, 0.75),
    'cast-iron': ((0.16, 0.16, 0.18), 0.58, 0.82),
    'stone': ((0.66, 0.66, 0.64), 0.90, 0.0),
    'bed-stone': ((0.38, 0.40, 0.43), 0.78, 0.0),
    'thatch': ((0.34, 0.30, 0.25), 0.95, 0.0),
    'thatch-netted': ((0.27, 0.32, 0.24), 0.95, 0.0),
    'paint': ((0.16, 0.36, 0.30), 0.60, 0.0),          # Zaans green woodwork
    'paint-light': ((0.918, 0.878, 0.824), 0.55, 0.0), # R13 broken white (gebroken wit, lin G/R=0.91, B/R=0.79) rails, trim, gear arms
    'paint-red': ((0.58, 0.18, 0.16), 0.52, 0.0),      # red accents (winding wheel rim, runner hub brackets)
    'door-white-trim': ((0.88, 0.89, 0.89), 0.45, 0.0),  # crisp Zaans white stage-door frame trim
    'door-cheek-green': ((0.24, 0.36, 0.28), 0.45, 0.0),  # the stage door cheek's dark olive gloss (IMG_2052)
    'door-cheek-red': ((0.80, 0.07, 0.11), 0.48, 0.0),    # its bright red edge band
    'paint-blue': ((0.0044, 0.0232, 0.0844), 0.62, 0.0),  # Zaanse Prussian blue cap soffit (sRGB #0e2a52, cap-soffit-spec.md)
    'paint-weeg': ((0.48, 0.62, 0.54), 0.60, 0.0),     # sage-green octagon skirt & mid railing slats
    'stage-door-blue': ((0.40, 0.48, 0.53), 0.50, 0.0), # pale sky-blue/grey stage door leaf (IMG_2052 t25)
    'roof': ((0.56, 0.34, 0.26), 0.85, 0.0),           # terracotta pantiles
    'shed': ((0.14, 0.15, 0.16), 0.85, 0.0),           # black-tarred exterior boarding
    'shed-door': ((0.14, 0.32, 0.28), 0.68, 0.0),      # Zaans-green shed doors
    'drying-racks': ((0.68, 0.67, 0.65), 0.88, 0.0),   # white slatted drying shed chalk racks (1:1 planar)
    'dekat-sign': ((0.18, 0.34, 0.31), 0.46, 0.0),     # 'DE KAT' water-side fascia sign (1:1 planar)
    'wall-interior': ((0.44, 0.36, 0.28), 0.86, 0.0),  # warm aged interior timber boarding
    'proj-gf-east-partition': ((0.38, 0.29, 0.20), 0.84, 0.0),  # footage-projected NE/East ground-floor plank partition
    'proj-gf-south-partition': ((0.41, 0.33, 0.25), 0.85, 0.0), # footage-projected South ground-floor plank partition
    'proj-gf-partitions': ((0.40, 0.31, 0.23), 0.85, 0.0),      # R10 unified East+South ground-floor partition atlas
    'red-room-wall': ((0.44, 0.41, 0.38), 0.86, 0.0),           # Red Room weathered pale-grey horizontal wall planks
    'red-room-win-green': ((0.06, 0.14, 0.11), 0.58, 0.0),      # Red Room near-black dark-green viewing window frames
    'post-timber': ((0.46, 0.41, 0.35), 0.86, 0.0),    # ground-floor rough-hewn oak posts
    'floor': ((0.50, 0.46, 0.41), 0.82, 0.0),          # worn pine floor planks (upper floors)
    'floor-ground': ((0.58, 0.54, 0.48), 0.84, 0.0),   # chalk-dusted ground-floor pine boards
    'stage-deck': ((0.46, 0.33, 0.24), 0.68, 0.0),     # wet stage deck planks (tangential per-segment UV)
    'rope': ((0.62, 0.57, 0.47), 0.92, 0.0),           # hemp rope
    'ground': ((0.22, 0.28, 0.18), 0.96, 0.0),         # Kalverringdijk dyke grass (env-dyke-grass-path:dyke-grass)
    'dyke-path': ((0.44, 0.42, 0.39), 0.90, 0.0),      # Kalverringdijk crest path (env-dyke-grass-path:dyke-path)
    'water': ((0.12, 0.18, 0.24), 0.18, 0.0),          # Zaan river water (env-zaan-water:default)
    'sail': ((0.38, 0.24, 0.18), 0.90, 0.0),           # russet-brown sailcloth (double-sided)
    'sail-lattice': ((0.18, 0.22, 0.20), 0.62, 0.0),   # painted sail lattice & boards
    # WP-21 ground-floor footage-derived materials
    'runner-n-face': ((0.62, 0.56, 0.48), 0.88, 0.0),    # Runner B granite face w/ traced red X (1:1 disc UV)
    'runner-n-face-a': ((0.60, 0.55, 0.47), 0.88, 0.0),  # Runner A granite face w/ traced red X (1:1 disc UV)
    'runner-n-rim': ((0.64, 0.62, 0.56), 0.90, 0.0),     # pale cream-grey runner rolling rim
    'chalk-bed': ((0.82, 0.80, 0.75), 0.94, 0.0),        # swept white chalk grinding bed top
    'chalk-curb': ((0.72, 0.70, 0.65), 0.90, 0.0),       # pale chalk-whitened curb rim
    'barrier-rope': ((0.66, 0.60, 0.50), 0.92, 0.0),     # twisted hemp barrier rope around bed-n
    'danger-sign': ((0.12, 0.12, 0.12), 0.65, 0.0),      # hanging black 'DANGER' sign (1:1 planar)
    'info-plaque': ((0.78, 0.76, 0.72), 0.55, 0.0),      # '3000 kg' info plaque on foreground post (1:1 planar)
    'lamp-glass': ((0.95, 0.86, 0.62), 0.25, 0.0),       # warm hanging lamp glass globe
    'window-glass': ((0.76, 0.84, 0.86), 0.10, 0.0),     # clear historic Red Room viewing-window glass
    'lamp-brass': ((0.55, 0.44, 0.24), 0.42, 0.85),      # aged brass lamp housing/chain
    'red-runner': ((0.46, 0.22, 0.18), 0.88, 0.0),       # Red Room ochre/red pigment-stained runner
    'red-bed': ((0.42, 0.18, 0.15), 0.90, 0.0),          # Red Room pigment-stained bed & curb
    'tub-staves': ((0.42, 0.32, 0.24), 0.84, 0.0),       # chopping tub outer oak staves
    'tub-interior': ((0.38, 0.16, 0.14), 0.88, 0.0),     # chopping tub red-stained dyewood interior
    'tub-iron': ((0.22, 0.20, 0.20), 0.55, 0.78),        # chopping tub iron hoops & ratchet hardware
    'kapperij-beam': ((0.44, 0.35, 0.27), 0.86, 0.0),    # kapperij stamp-frame beams & stamper posts
    # WP-21c drive-floor footage-derived materials (IMG_2037)
    'drive-oak-pale': ((0.64, 0.58, 0.49), 0.84, 0.0),   # pale chalk-dusted oak gears (cam-wheel, lower-wallower, camshaft)
    'drive-oak-warm': ((0.46, 0.37, 0.28), 0.82, 0.0),   # warm oak gear rims/arms (stone-wheel-n/s, lantern flanges)
    'drive-cogs': ((0.56, 0.48, 0.36), 0.78, 0.0),       # worn hornbeam/oak gear cogs
    'drive-iron': ((0.24, 0.22, 0.21), 0.54, 0.80),      # dark wrought-iron gear bands, bolts, lantern staves
    'drive-shaft': ((0.50, 0.43, 0.35), 0.84, 0.0),      # octagonal upright shaft & square spindles
    'floor-drive': ((0.56, 0.50, 0.42), 0.84, 0.0),      # drive-floor dusty pine planks (floor-1)
    # WP-21d exterior surroundings materials (IMG_2065/2058)
    'quay-timber': ((0.16, 0.14, 0.12), 0.84, 0.0),      # wet dark quay & crane-dock timber edging
    'reeds': ((0.33, 0.28, 0.19), 0.84, 0.0),            # winter Phragmites riverbank reed cards (alpha MASK)
    'skyline': ((0.55, 0.58, 0.61), 0.96, 0.0),          # distant Zaanse Schans skyline backdrop (alpha BLEND)
    # WP-21f upper floors & cap interior materials
    'cap-interior-thatch': ((0.26, 0.22, 0.17), 0.92, 0.0),  # dark aged interior reed thatch & rafters
    'cap-bw-rim': ((0.40, 0.31, 0.22), 0.72, 0.0),           # polished brake-wheel oak rim & arms
    'cap-wallower-oak': ((0.44, 0.36, 0.26), 0.78, 0.0),     # wallower oak disc & wedges
    'cap-brake-blocks': ((0.19, 0.16, 0.13), 0.86, 0.0),     # friction-charred elm brake blocks
    'cap-brake-lever': ((0.36, 0.29, 0.22), 0.82, 0.0),      # heavy oak brake lever (vangbalk)
    'cap-frame-oak': ((0.38, 0.32, 0.25), 0.84, 0.0),        # cap frame, upper joists & ladders
    'cap-curb-greased': ((0.22, 0.19, 0.16), 0.65, 0.0),     # grease-darkened cap curb ring
    'upper-floor-pine': ((0.48, 0.42, 0.34), 0.82, 0.0),     # upper-floor worn pine boards (floor-2/3/4)
    'cap-windshaft-iron': ((0.16, 0.16, 0.18), 0.56, 0.82),  # cast-iron windshaft & askop
    # WP-24b camera-projected PBR (0..1 UVMap_Footage charts, omit uv_scale_m)
    'proj-stone-wheel-n': ((0.50, 0.42, 0.32), 0.82, 0.0),
    'proj-stone-wheel-s': ((0.50, 0.42, 0.32), 0.82, 0.0),
    'proj-lantern': ((0.48, 0.39, 0.30), 0.82, 0.0),
    'proj-lower-wallower': ((0.58, 0.52, 0.44), 0.84, 0.0),
    'proj-cam-wheel': ((0.60, 0.54, 0.46), 0.84, 0.0),
    'proj-upright-shaft': ((0.50, 0.43, 0.35), 0.84, 0.0),
    'proj-floor-1': ((0.56, 0.50, 0.42), 0.84, 0.0),
    'proj-tub': ((0.40, 0.28, 0.22), 0.86, 0.0),
    'proj-kapperij-frame': ((0.44, 0.35, 0.27), 0.86, 0.0),
    'proj-stamperpotten': ((0.44, 0.36, 0.28), 0.86, 0.0),
    'proj-runner-n-1': ((0.46, 0.22, 0.18), 0.88, 0.0),
    'proj-runner-n-2': ((0.46, 0.22, 0.18), 0.88, 0.0),
    'proj-bed-n': ((0.42, 0.18, 0.15), 0.90, 0.0),
    # WP-24c exterior camera-projected PBR (0..1 UVMap_Footage charts, omit uv_scale_m)
    'proj-ext-shed-walls': ((0.14, 0.15, 0.16), 0.85, 0.0),
    'proj-ext-shed-roof': ((0.56, 0.34, 0.26), 0.85, 0.0),
    'proj-ext-thatch-body': ((0.32, 0.30, 0.24), 0.95, 0.0),
    'proj-ext-stage-deck': ((0.46, 0.33, 0.24), 0.68, 0.0),
    'proj-ext-stage-skirt': ((0.48, 0.62, 0.54), 0.60, 0.0),
    'proj-ext-drying-shed': ((0.22, 0.20, 0.18), 0.85, 0.0),
    # WP-21e mill signage boards (1:1 [0..1] planar charts, omit uv_scale_m)
    'sign-drive-exit-board': ((0.84, 0.82, 0.74), 0.58, 0.0),
    'sign-drive-exit-light': ((0.16, 0.62, 0.34), 0.30, 0.0),
    'sign-stage-door-danger': ((0.76, 0.18, 0.16), 0.52, 0.0),
    'sign-drive-krommenie': ((0.24, 0.32, 0.42), 0.55, 0.0),
    'sign-drive-panorama': ((0.58, 0.52, 0.42), 0.62, 0.0),
    'sign-drive-notice': ((0.86, 0.84, 0.80), 0.65, 0.0),
    'sign-ground-verfwaren': ((0.38, 0.36, 0.32), 0.68, 0.0),
    'sign-r10-atlas': ((0.50, 0.48, 0.44), 0.62, 0.0),          # R10 unified 8-sign opaque mill signage atlas
    # WP-25 interior props materials (mill-props)
    'prop-apron-yellow': ((0.76, 0.66, 0.32), 0.86, 0.0),
    'prop-apron-grey': ((0.502, 0.494, 0.486), 0.88, 0.0),
    'prop-red-enamel': ((0.64, 0.14, 0.12), 0.36, 0.0),
    'prop-hood-grey': ((0.502, 0.494, 0.486), 0.36, 0.0),      # coated canvas of the stone-spindle hoods
    'prop-hood-yellow': ((0.776, 0.604, 0.333), 0.36, 0.0),
}

# Authoritative material assignment per docs/contract.md ("the model decides, the app follows"):
# builder_key -> (catalog_material_id, catalog_variant_id, blender_name, (sx, sy), is_tileable)
# Every visible mesh material (except environment-lit ground & water) maps to assets/materials/catalog.json
# and exports extras.library = {"material": ..., "variant": ..., "uv_scale_m": [sx, sy]} (uv_scale_m for tileables).
LIBRARY_MAP = {
    'wood':            ('weathered-oak',       'default',         'mat_weathered_oak',           (1.2, 1.2),  True),
    'wood-dark':       ('weathered-oak',       'default',         'mat_weathered_oak',           (1.2, 1.2),  True),
    'wood-dusted':     ('weathered-oak',       'chalk-dusted',    'mat_weathered_oak_dusted',    (1.2, 1.2),  True),
    'wood-chalk':      ('weathered-oak',       'chalk-whitened',  'mat_weathered_oak_chalk_whitened', (1.2, 1.2), True),
    'cog':             ('weathered-oak',       'chalk-dusted',    'mat_weathered_oak_dusted',    (1.2, 1.2),  True),
    'iron':            ('wrought-iron',        'default',         'mat_wrought_iron',            (0.5, 0.5),  True),
    'cast-iron':       ('cast-iron',           'default',         'mat_cast_iron',               (0.5, 0.5),  True),
    'stone':           ('granite',             'default',         'mat_granite',                 (1.0, 1.0),  True),
    'bed-stone':       ('hardstone-bluestone', 'default',         'mat_hardstone_bluestone',     (1.0, 1.0),  True),
    'thatch':          ('ext-reed-thatch',     'mossy',           'mat_ext_thatch_mossy',        (1.6, 1.6),  True),
    'thatch-netted':   ('ext-reed-thatch',     'netted',          'mat_ext_thatch_netted',       (1.6, 1.6),  True),
    'paint':           ('ext-mill-paint',      'zaans-green',     'mat_ext_zaans_green',         (1.0, 1.0),  True),
    'paint-light':     ('ext-mill-paint',      'rail-white',      'mat_ext_rail_white',          (1.0, 1.0),  True),
    'paint-red':       ('ext-mill-paint',      'wheel-red',       'mat_ext_wheel_red',           (1.0, 1.0),  True),
    'paint-blue':      ('ext-mill-paint',      'cap-blue',        'mat_ext_cap_blue',            (1.0, 1.0),  True),
    'paint-weeg':      ('ext-mill-paint',      'skirt-green',     'mat_ext_skirt_green',         (1.0, 1.0),  True),
    'stage-door-blue': ('ext-mill-paint',      'stage-door-blue', 'mat_ext_stage_door_blue',     (1.0, 1.0),  True),
    'door-cheek-green': ('ext-mill-paint',     'door-cheek-green', 'mat_ext_door_cheek_green',   (1.0, 1.0),  True),
    'door-cheek-red':   ('ext-mill-paint',     'door-cheek-red',   'mat_ext_door_cheek_red',     (1.0, 1.0),  True),
    'roof':            ('ext-shed-cladding',   'red-pantiles',    'mat_ext_red_pantiles',        (2.0, 2.0),  True),
    'shed':            ('ext-shed-cladding',   'tarred-boarding', 'mat_ext_tarred_boarding',     (2.0, 2.0),  True),
    'shed-door':       ('ext-shed-cladding',   'shed-door',       'mat_ext_shed_door',           (1.0, 1.0),  True),
    'drying-racks':    ('ext-shed-cladding',   'drying-racks',    'mat_ext_drying_racks',        (1.0, 1.0),  False),
    'dekat-sign':      ('ext-dekat-sign',      'default',         'mat_ext_dekat_sign',          (1.8, 0.35), False),
    'wall-interior':   ('kapperij-timber',     'wall-boards',     'mat_kapperij_wall',           (1.2, 1.2),  True),
    'proj-gf-east-partition':  ('ground-projected', 'gf-east-partition',  'mat_proj_gf_east_partition',  (1.0, 1.0), False),
    'proj-gf-south-partition': ('ground-projected', 'gf-south-partition', 'mat_proj_gf_south_partition', (1.0, 1.0), False),
    'proj-gf-partitions':      ('ground-projected', 'gf-partitions',      'mat_proj_gf_partitions',      (1.0, 1.0), False),
    'red-room-wall':           ('red-room-pigment', 'stain-overlay',      'mat_red_room_stain_overlay',  (1.2, 1.2), True),
    'red-room-win-green':      ('mill-paint-greens','dark-green',         'mat_mill_green_dark',         (1.0, 1.0), True),
    'door-white-trim':         ('mill-paint-greens','white-trim',         'mat_mill_white_trim',         (1.0, 1.0), True),
    'post-timber':     ('runner-post-timber',  'default',         'mat_runner_post_timber',      (0.8, 1.2),  True),
    'floor':           ('worn-pine-floor',     'default',         'mat_worn_pine_floor',         (1.8, 1.8),  True),
    'floor-ground':    ('runner-floor-boards', 'default',         'mat_runner_floor_boards',     (2.0, 2.0),  True),
    'stage-deck':      ('ext-stage-deck',      'chevron-wet',     'mat_ext_stage_deck_chevron',  (2.0, 2.0),  True),
    'rope':            ('rope',                'indoor',          'mat_rope_indoor',             (0.25, 0.25), True),
    'sail':            ('ext-sailcloth-brown', 'default',         'mat_ext_sailcloth_brown',     (0.8, 0.8),  True),
    'sail-lattice':    ('sail-lattice-wood',   'default',         'mat_sail_lattice_wood',       (1.0, 1.0),  True),
    'runner-n-face':       ('runner-projected',      'runner-s-1',       'mat_proj_runner_s_1',         (1.0, 1.0),  False),
    'runner-n-face-a':     ('runner-projected',      'runner-s-2',       'mat_proj_runner_s_2',         (1.0, 1.0),  False),
    'runner-n-rim':    ('runner-granite-red',  'rim',             'mat_runner_granite_rim',      (1.0, 1.0),  True),
    'chalk-bed':       ('chalk-bed-curb',      'bed',             'mat_chalk_bed',               (1.5, 1.5),  True),
    'chalk-curb':      ('chalk-bed-curb',      'curb',            'mat_chalk_curb',              (1.5, 1.5),  True),
    'barrier-rope':    ('rope',                'indoor',          'mat_rope_indoor',             (0.25, 0.25), True),
    'danger-sign':     ('runner-barrier-rope', 'danger-sign',     'mat_runner_danger_sign',      (0.25, 0.25), False),
    'info-plaque':     ('runner-info-plaque',  'default',         'mat_runner_info_plaque',      (0.55, 0.68), False),
    'lamp-glass':      ('runner-lamp',         'glass',           'mat_runner_lamp_glass',       (0.20, 0.28), True),
    'window-glass':    ('window-glass',        'clear',           'mat_window_glass_clear',      (1.0, 1.0),   True),
    'lamp-brass':      ('runner-lamp',         'brass',           'mat_runner_lamp_brass',       (0.20, 0.28), True),
    'red-runner':      ('red-room-pigment',    'runner-ochre',    'mat_red_room_runner',         (1.5, 1.5),  True),
    'red-bed':         ('red-room-pigment',    'bed-ochre',       'mat_red_room_bed',            (1.5, 1.5),  True),
    'tub-staves':      ('chopping-tub',        'staves',          'mat_chopping_tub_staves',     (0.9, 0.9),  True),
    'tub-interior':    ('chopping-tub',        'interior-red',    'mat_chopping_tub_interior',   (0.9, 0.9),  True),
    'tub-iron':        ('chopping-tub',        'iron-ratchet',    'mat_chopping_tub_iron',       (0.9, 0.9),  True),
    'kapperij-beam':   ('kapperij-timber',     'beam',            'mat_kapperij_beam',           (1.2, 1.2),  True),
    'drive-oak-pale':  ('drive-oak-gears',     'pale-dusted',     'mat_drive_oak_gear_pale',     (1.5, 1.5),  True),
    'drive-oak-warm':  ('drive-oak-gears',     'warm-rim',        'mat_drive_oak_gear_warm',     (1.5, 1.5),  True),
    'drive-cogs':      ('drive-gear-cogs',     'default',         'mat_drive_gear_cogs',         (0.6, 0.6),  True),
    'drive-iron':      ('drive-iron-bands',    'default',         'mat_drive_iron_bands',        (0.8, 0.8),  True),
    'drive-shaft':     ('drive-upright-shaft', 'default',         'mat_drive_upright_shaft',     (1.2, 1.8),  True),
    'floor-drive':     ('drive-floor-boards',  'default',         'mat_drive_floor_boards',      (2.0, 2.0),  True),
    'quay-timber':         ('env-quay-timber',       'default',          'mat_env_quay_timber',         (2.0, 2.0),  True),
    'ground':              ('env-dyke-grass-path',   'dyke-grass',       'mat_env_dyke_grass',          (2.2, 2.2),  True),
    'dyke-path':           ('env-dyke-grass-path',   'dyke-path',        'mat_env_dyke_path',           (2.2, 2.2),  True),
    'water':               ('env-zaan-water',        'default',          'mat_env_zaan_water',          (3.5, 3.5),  True),
    'reeds':               ('env-foreground-reeds',  'default',          'mat_env_foreground_reeds',    (1.4, 1.6),  True),
    'skyline':             ('env-skyline-backdrop',  'default',          'mat_env_skyline_backdrop',    (1.0, 1.0),  False),
    'cap-interior-thatch': ('cap-interior-thatch',   'default',          'mat_cap_interior_thatch',     (1.5, 1.5),  True),
    'cap-bw-rim':          ('cap-brake-wheel',       'rim-polished',     'mat_cap_brake_wheel_rim',     (1.5, 1.5),  True),
    'cap-wallower-oak':    ('cap-brake-wheel',       'wallower-oak',     'mat_cap_wallower_oak',        (1.5, 1.5),  True),
    'cap-brake-blocks':    ('cap-brake-blocks',      'charred-elm',      'mat_cap_brake_blocks',        (1.4, 1.4),  True),
    'cap-brake-lever':     ('cap-brake-blocks',      'lever-oak',        'mat_cap_brake_lever',         (1.4, 1.4),  True),
    'cap-frame-oak':       ('cap-structural-timber', 'frame-oak',        'mat_cap_frame_oak',           (2.0, 2.0),  True),
    'cap-curb-greased':    ('cap-structural-timber', 'curb-greased',     'mat_cap_curb_greased',        (2.0, 2.0),  True),
    'upper-floor-pine':    ('cap-structural-timber', 'upper-floor-pine', 'mat_upper_floor_pine',        (2.0, 2.0),  True),
    'cap-windshaft-iron':  ('cap-windshaft-iron',    'default',          'mat_cap_windshaft_iron',      (1.2, 1.2),  True),
    'proj-stone-wheel-n':  ('drive-projected',       'stone-wheel-n',    'mat_proj_stone_wheel_n',      (1.0, 1.0),  False),
    'proj-stone-wheel-s':  ('drive-projected',       'stone-wheel-s',    'mat_proj_stone_wheel_s',      (1.0, 1.0),  False),
    'proj-lantern':        ('drive-projected',       'lantern',          'mat_proj_lantern',            (1.0, 1.0),  False),
    'proj-lower-wallower': ('drive-projected',       'lower-wallower',   'mat_proj_lower_wallower',     (1.0, 1.0),  False),
    'proj-cam-wheel':      ('drive-projected',       'cam-wheel',        'mat_proj_cam_wheel',          (1.0, 1.0),  False),
    'proj-upright-shaft':  ('drive-projected',       'upright-shaft',    'mat_proj_upright_shaft',      (1.0, 1.0),  False),
    'proj-floor-1':        ('drive-projected',       'floor-1',          'mat_proj_floor_1',            (1.0, 1.0),  False),
    'proj-tub':            ('kapperij-projected',    'tub',              'mat_proj_tub',                (1.0, 1.0),  False),
    'proj-kapperij-frame': ('kapperij-projected',    'kapperij-frame',   'mat_proj_kapperij_frame',     (1.0, 1.0),  False),
    'proj-stamperpotten':  ('kapperij-projected',    'stamperpotten',    'mat_proj_stamperpotten',      (1.0, 1.0),  False),
    'proj-runner-n-1':        ('kapperij-projected',    'runner-n-1',              'mat_proj_runner_n_1',              (1.0, 1.0),  False),
    'proj-runner-n-2':        ('kapperij-projected',    'runner-n-2',              'mat_proj_runner_n_2',              (1.0, 1.0),  False),
    'proj-bed-n':             ('kapperij-projected',    'bed-n',                   'mat_proj_bed_n',                   (1.0, 1.0),  False),
    'proj-ext-shed-walls':    ('exterior-projected',    'shed-walls',              'mat_proj_ext_shed_walls',          (1.0, 1.0),  False),
    'proj-ext-shed-roof':     ('exterior-projected',    'shed-roof',               'mat_proj_ext_shed_roof',           (1.0, 1.0),  False),
    'proj-ext-thatch-body':   ('exterior-projected',    'thatch-body',             'mat_proj_ext_thatch_body',         (1.0, 1.0),  False),
    'proj-ext-stage-deck':    ('exterior-projected',    'stage-deck',              'mat_proj_ext_stage_deck',          (1.0, 1.0),  False),
    'proj-ext-stage-skirt':   ('exterior-projected',    'stage-skirt',             'mat_proj_ext_stage_skirt',         (1.0, 1.0),  False),
    'proj-ext-drying-shed':   ('exterior-projected',    'drying-shed',             'mat_proj_ext_drying_shed',         (1.0, 1.0),  False),
    'sign-drive-exit-board':  ('mill-signage',          'drive-exit-board',        'mat_sign_drive_exit_board',        (1.0, 1.0),  False),
    'sign-drive-exit-light':  ('mill-signage',          'drive-exit-light',        'mat_sign_drive_exit_light',        (1.0, 1.0),  False),
    'sign-stage-door-danger': ('mill-signage',          'stage-door-danger',       'mat_sign_stage_door_danger',       (1.0, 1.0),  False),
    'sign-drive-krommenie':   ('mill-signage',          'drive-krommenie-board',   'mat_sign_drive_krommenie_board',   (1.0, 1.0),  False),
    'sign-drive-panorama':    ('mill-signage',          'drive-wall-panorama',     'mat_sign_drive_wall_panorama',     (1.0, 1.0),  False),
    'sign-drive-notice':      ('mill-signage',          'drive-wall-notice',       'mat_sign_drive_wall_notice',       (1.0, 1.0),  False),
    'sign-ground-verfwaren':  ('mill-signage',          'ground-verfwaren-board',  'mat_sign_ground_verfwaren_board',  (1.0, 1.0),  False),
    'sign-r10-atlas':         ('mill-signage',          'signs-atlas',             'mat_sign_r10_atlas',               (1.0, 1.0),  False),
    'prop-apron-yellow':      ('mill-props',            'apron-yellow',            'mat_prop_apron_yellow',            (0.6, 0.6),  True),
    'prop-apron-grey':        ('mill-props',            'apron-grey',              'mat_prop_apron_grey',              (0.6, 0.6),  True),
    'prop-red-enamel':        ('mill-props',            'red-enamel',              'mat_prop_red_enamel',              (0.6, 0.6),  True),
    'prop-hood-grey':         ('mill-props',            'hood-grey',               'mat_prop_hood_grey',               (0.6, 0.6),  True),
    'prop-hood-yellow':       ('mill-props',            'hood-yellow',             'mat_prop_hood_yellow',             (0.6, 0.6),  True),
}

PBR_MAP = {k: v[2] for k, v in LIBRARY_MAP.items()}


def _stamp_library_extras(mt, slot):
    """Stamp contract extras.library + physical UV tile scale onto a Blender material (both grey & pbr)."""
    entry = LIBRARY_MAP.get(slot)
    if entry is None:
        mt['windmill_scale_m_x'] = 1.0
        mt['windmill_scale_m_y'] = 1.0
        return
    mat_id, var_id, _bname, (sx, sy), is_tileable = entry
    mt['windmill_scale_m_x'] = float(sx)
    mt['windmill_scale_m_y'] = float(sy)
    lib_meta = {'material': mat_id, 'variant': var_id}
    if is_tileable:
        lib_meta['uv_scale_m'] = [float(sx), float(sy)]
    mt['library'] = lib_meta


def materials(mode='grey', tex_res='1k'):
    mats = {}
    for name, (col, rough, metal) in PALETTE.items():
        mt = bpy.data.materials.new(('pbr-' if mode == 'pbr' else 'grey-') + name)
        mt.diffuse_color = (*col, 1.0)
        try:
            mt.use_nodes = True
        except AttributeError:
            pass
        bsdf = mt.node_tree.nodes.get('Principled BSDF') if mt.node_tree else None
        if bsdf is not None:
            bsdf.inputs['Base Color'].default_value = (*col, 1.0)
            bsdf.inputs['Roughness'].default_value = rough
            bsdf.inputs['Metallic'].default_value = metal
            if name == 'window-glass':
                bsdf.inputs['Alpha'].default_value = 0.18
                mt.diffuse_color = (*col, 0.18)
                if hasattr(mt, 'blend_method'):
                    mt.blend_method = 'BLEND'
        # Only genuine two-sided single-sheet cards keep doubleSided=true (sail cloth, reed cards, skyline backdrop);
        # all closed outward-wound solid volumes (including shed roof/walls, window-glass boxes, and two-skin thatch)
        # enable backface culling so opposite faces and flush solid seams never z-fight in baked lightmaps.
        mt.use_backface_culling = name not in ('sail', 'reeds', 'skyline')
        _stamp_library_extras(mt, name)
        mats[name] = mt

    if mode == 'pbr':
        import sys
        from pathlib import Path
        here = Path(__file__).resolve()
        # Locate blender/materials/build_materials.py (this checkout, else the main checkout two levels up)
        candidates = [here.parents[2], here.parents[4] if len(here.parents) > 4 else here.parents[2]]
        lib = {}
        for root in candidates:
            mat_mod = root / 'blender' / 'materials' / 'build_materials.py'
            assets_dir = root / 'assets' / 'materials'
            if mat_mod.is_file() and assets_dir.is_dir() and any(assets_dir.glob('*/*.png')):
                if str(mat_mod.parent) not in sys.path:
                    sys.path.insert(0, str(mat_mod.parent))
                import build_materials as bm_lib  # noqa: E402
                bm_lib.ROOT = root
                bm_lib.ASSETS_DIR = assets_dir
                lib = bm_lib.build_all_materials(resolution=tex_res)
                break
        if not lib:
            raise RuntimeError('PBR mode requested, but blender/materials/build_materials.py + assets/materials/ not found')
        for slot, bname in PBR_MAP.items():
            if bname in lib:
                mats[slot] = lib[bname]
                _stamp_library_extras(mats[slot], slot)
        # In-memory scalar BSDF calibration (preserves clean glTF 2.0 texture links, never edits blender/materials/):
        # Keep reed thatch strictly matte (metallic 0, low dielectric specular) so curved cap thatch never looks metallic.
        for th_slot in ('thatch', 'thatch-netted'):
            mt = mats.get(th_slot)
            if mt and mt.node_tree:
                bsdf = mt.node_tree.nodes.get('Principled BSDF')
                if bsdf is not None:
                    bsdf.inputs['Metallic'].default_value = 0.0
                    if 'Specular IOR Level' in bsdf.inputs:
                        bsdf.inputs['Specular IOR Level'].default_value = 0.12
        for ok_name in ('mat_weathered_oak', 'mat_weathered_oak_dusted', 'mat_weathered_oak_chalk_whitened'):
            mt = lib.get(ok_name)
            if mt and mt.node_tree:
                bsdf = mt.node_tree.nodes.get('Principled BSDF')
                if bsdf is not None and 'Specular IOR Level' in bsdf.inputs:
                    bsdf.inputs['Specular IOR Level'].default_value = 0.22
    return mats
