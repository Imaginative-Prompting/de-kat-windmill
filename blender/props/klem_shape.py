"""The wooden clamps (klemmen) under each stone-spindle hood, as filmed in IMG_2052 (v4 cameras). No bpy.

Spindle frame: axis at (0, 0), face 0's normal +x, z = height. Each clamp is a pinwheel round the square: a slim batten
on every face (2.2 cm out, 2.6 cm high) running 11 cm past one corner and just past the other, the odd faces' battens
lapped over the even faces'; outboard of each batten near its short end a cleat block; at each crossing an iron nut
above and a bolt end below, with a hooked flat iron hanging from under it. The north spindle carries one clamp with
square-cut ends; the south carries two whose long ends taper to a point.
Measured: batten section from its edges in f1740-f1798, ends -0.30 / +0.215 from the axis (dense cloud and strips),
north height 5.75 (cloud top surfaces), south 5.810 and 5.527 (turntable fit over f1243, f1260, f1972; f1860).
"""
from __future__ import annotations

import math

CLAMPS = {"n": (5.750,), "s": (5.810, 5.527)}     # clamp mid-heights
TIP = {"n": None, "s": -0.380}                     # pointed ends of the long side (None: sawn square at T_FAR)
W_R, W_Z = 0.022, 0.026                            # batten section: radial, vertical
T_FAR, T_NEAR = -0.300, 0.215                      # batten ends along its face (counter-clockwise tangent)
GAP = 0.003                                        # battens off the timber
CLEAT = {"t": (0.125, 0.190), "r_out": 0.268, "z": (-0.019, 0.026)}   # relative to the clamp mid-height
NUT_R, TAIL_R = 0.013, 0.007
STRAP = ((0.009, 0.000), (0.040, -0.006), (0.064, -0.028), (0.073, -0.058), (0.067, -0.090), (0.050, -0.114))
STRAP_W, STRAP_T = 0.026, 0.007


def _face(k):
    a = k * math.pi / 2
    n = (math.cos(a), math.sin(a))
    return n, (-n[1], n[0])


def _xy(n, t, r, s):
    return (n[0] * r + t[0] * s, n[1] * r + t[1] * s)


class _Mesh:
    def __init__(self):
        self.verts, self.faces, self.mats = [], [], []

    def loft(self, rings, mat):
        """Closed solid through rings of equal length; faces wound outward (checked by the signed volume)."""
        base, m = len(self.verts), len(rings[0])
        for ring in rings:
            self.verts.extend(ring)
        faces = []
        for i in range(len(rings) - 1):
            a, b = base + i * m, base + (i + 1) * m
            faces += [[a + j, a + (j + 1) % m, b + (j + 1) % m, b + j] for j in range(m)]
        faces.append([base + j for j in reversed(range(m))])
        faces.append([base + (len(rings) - 1) * m + j for j in range(m)])
        vol = 0.0
        for f in faces:
            p0 = self.verts[f[0]]
            for j in range(1, len(f) - 1):
                p1, p2 = self.verts[f[j]], self.verts[f[j + 1]]
                vol += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2])
                        + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]))
        if vol < 0:
            faces = [list(reversed(f)) for f in faces]
        self.faces += faces
        self.mats += [mat] * len(faces)


def _rect(n, t, r0, r1, s, z0, z1):
    return [(*_xy(n, t, r0, s), z0), (*_xy(n, t, r1, s), z0), (*_xy(n, t, r1, s), z1), (*_xy(n, t, r0, s), z1)]


def crossings(half):
    """Spindle-frame (x, y) of the four crossings: face k's batten with face k-1's, at face k's long end."""
    rc = half + GAP + W_R / 2
    out = []
    for k in range(4):
        n, t = _face(k)
        out.append(_xy(n, t, rc, -rc))
    return out


def build(side, half):
    """(verts, faces, mats) of that spindle's clamps; mats: 'wood' battens and cleats, 'iron' hardware."""
    mesh = _Mesh()
    r0, r1 = half + GAP, half + GAP + W_R
    for z_mid in CLAMPS[side]:
        for k in range(4):
            n, t = _face(k)
            z = z_mid + (W_Z / 2 if k % 2 else -W_Z / 2)
            z0, z1 = z - W_Z / 2 + 0.0003, z + W_Z / 2 - 0.0003
            rings = [_rect(n, t, r0, r1, T_FAR, z0, z1), _rect(n, t, r0, r1, T_NEAR, z0, z1)]
            if TIP[side] is not None:
                rm = (r0 + r1) / 2
                rings.insert(0, _rect(n, t, rm - 0.003, rm + 0.003, TIP[side], z - 0.0035, z + 0.0035))
            mesh.loft(rings, "wood")
            c0, c1 = CLEAT["t"]
            cz0, cz1 = z_mid + CLEAT["z"][0], z_mid + CLEAT["z"][1]
            mesh.loft([_rect(n, t, r1 + 0.0006, CLEAT["r_out"], c0, cz0, cz1),
                       _rect(n, t, r1 + 0.0006, CLEAT["r_out"], c1, cz0, cz1)], "wood")
        for c in crossings(half):
            for z0, z1, r in ((z_mid + W_Z + 0.0004, z_mid + W_Z + 0.012, NUT_R),
                              (z_mid - W_Z - 0.016, z_mid - W_Z - 0.0004, TAIL_R)):
                ring = [(c[0] + r * math.cos(q * math.pi / 4), c[1] + r * math.sin(q * math.pi / 4)) for q in range(8)]
                mesh.loft([[(x, y, z0) for x, y in ring], [(x, y, z1) for x, y in ring]], "iron")
            ln = math.hypot(*c)
            d = (c[0] / ln, c[1] / ln)
            side_v = (-d[1], d[0])
            z_top = z_mid - W_Z - 0.0045
            pts = [(s, z_top + dz) for s, dz in STRAP]
            rings = []
            for i, (s, z) in enumerate(pts):
                a, b = pts[max(0, i - 1)], pts[min(len(pts) - 1, i + 1)]
                tx, tz = b[0] - a[0], b[1] - a[1]
                tl = math.hypot(tx, tz)
                nx, nz = -tz / tl, tx / tl                     # in-plane normal of the flat iron
                ring = []
                for u, w in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    so = s + nx * STRAP_T / 2 * w
                    ring.append((c[0] + d[0] * so + side_v[0] * STRAP_W / 2 * u,
                                 c[1] + d[1] * so + side_v[1] * STRAP_W / 2 * u, z + nz * STRAP_T / 2 * w))
                rings.append(ring)
            mesh.loft(rings, "iron")
    return mesh.verts, mesh.faces, mesh.mats
