"""Wooden gearing for the grey mill: radial cogs, face cogs, lantern staves, rims, arms, and the phase solver that
interleaves the teeth of every meshing pair at rest.

Every wheel is built in its own LOCAL frame: local Z = its axis of rotation, origin on the axis, positive rotation =
the real turning direction. Cog k sits at local angle phase + k * 2*pi/n (measured from local +X toward +Y).
"""
import math

from mathutils import Matrix, Vector

from .geom import TAU, frame


class Tooth:
    """Proportions of a wooden cog relative to the pitch p (all from blender/dimensions.json)."""

    def __init__(self, pitch, height_frac, thick_root_frac, thick_tip_frac, clearance_frac=0.25):
        self.p = pitch
        self.h = height_frac * pitch               # working height, centred on the pitch line
        self.c = clearance_frac * self.h           # gap between a tooth tip and the other wheel's rim
        self.t_root = thick_root_frac * pitch      # tangential thickness at the root
        self.t_tip = thick_tip_frac * pitch        # ... at the tip


def pitch_radius(n, pitch):
    return n * pitch / TAU


def _cog_hexa_uvs(l0, l1, w0, w1, h0, h1, axis='r'):
    """Metre-space UVs for a 6-faced cog/shank/pin hexa with corners ordered:
      bottom 4 (h0): 0:(l0,-w0), 1:(l1,-w1), 2:(l1,+w1), 3:(l0,+w0)
      top    4 (h1): 4:(l0,-w0), 5:(l1,-w1), 6:(l1,+w1), 7:(l0,+w0)
    hexa face order:
      0:(0,3,2,1) bottom (h0)   -> grain along length l (U=l, V=w)
      1:(4,5,6,7) top (h1)      -> grain along length l (U=l, V=w)
      2:(0,1,5,4) side -w       -> grain along length l (U=l, V=h)
      3:(1,2,6,5) OUTER TIP l1  -> END GRAIN (compressed cross-section)
      4:(2,3,7,6) side +w       -> grain along length l (U=l, V=h)
      5:(3,0,4,7) inner root l0 -> END GRAIN (compressed cross-section)
    """
    L = [(l0, -w0, h0), (l1, -w1, h0), (l1, w1, h0), (l0, w0, h0),
         (l0, -w0, h1), (l1, -w1, h1), (l1, w1, h1), (l0, w0, h1)]
    if axis == 'r':
        return [
            [(L[i][0], L[i][1]) for i in (0, 3, 2, 1)],              # bottom: U=radial length
            [(L[i][0], L[i][1]) for i in (4, 5, 6, 7)],              # top: U=radial length
            [(L[i][0], L[i][2]) for i in (0, 1, 5, 4)],              # flank -t: U=radial length
            [(L[i][1] * 2.8, L[i][2] * 2.8) for i in (1, 2, 6, 5)],  # outer tip face: END GRAIN
            [(L[i][0], L[i][2]) for i in (2, 3, 7, 6)],              # flank +t: U=radial length
            [(L[i][1] * 2.8, L[i][2] * 2.8) for i in (3, 0, 4, 7)],  # root face: END GRAIN
        ]
    else:
        # axis == 'z' (vertical face cogs or vertical locking pins: grain runs along h = local Z!)
        return [
            [(L[i][0] * 2.8, L[i][1] * 2.8) for i in (0, 3, 2, 1)],  # root/bottom end: END GRAIN
            [(L[i][0] * 2.8, L[i][1] * 2.8) for i in (4, 5, 6, 7)],  # outer tip end: END GRAIN
            [(L[i][2], L[i][0]) for i in (0, 1, 5, 4)],              # flank -t: U=axial length
            [(L[i][2], L[i][1]) for i in (1, 2, 6, 5)],              # outer radial face: U=axial length
            [(L[i][2], L[i][0]) for i in (2, 3, 7, 6)],              # flank +t: U=axial length
            [(L[i][2], L[i][1]) for i in (3, 0, 4, 7)],              # inner radial face: U=axial length
        ]


def radial_cogs(mb, n, R, tooth, z0, z1, phase=0.0, mat='cog', embed=-0.004,
                r_rim_in=None, key_mat='wood-dusted', crown_chamfer=0.0):
    """Cogs sticking out radially from a rim at R - h/2 - c, tips at R + h/2, axial span z0..z1 (local).
    Zero-clash construction: cog roots sit cleanly outside the polygonal rim (4 mm), shanks sit 6 mm inside the
    inner rim chord apothem, and locking pins split above/below the shank so no two solids interpenetrate.
    Optional `crown_chamfer` tapers the outer tip axially by `crown_chamfer` m on each side (strictly inside the
    original tooth envelope, preserving exact pitch & meshing clearance)."""
    r0 = R - tooth.h / 2 - tooth.c - embed
    r1 = R + tooth.h / 2
    zc = (z0 + z1) / 2.0
    zw = (z1 - z0)
    sh_z0, sh_z1 = zc - zw * 0.34, zc + zw * 0.34
    sh_t = tooth.t_root * 0.68
    pin_r0 = (r_rim_in - 0.048) if r_rim_in is not None else 0.0
    pin_r1 = (r_rim_in - 0.022) if r_rim_in is not None else 0.0
    pin_t = sh_t * 0.52
    pin_z0, pin_z1 = zc - zw * 0.56, zc + zw * 0.56
    cog_uvs = _cog_hexa_uvs(r0, r1, tooth.t_root / 2, tooth.t_tip / 2, z0, z1, axis='r')
    if r_rim_in is not None:
        rs_in, rs_out = r_rim_in - 0.060, r_rim_in - 0.006
        shank_uvs = _cog_hexa_uvs(rs_in, rs_out, sh_t / 2, sh_t / 2, sh_z0, sh_z1, axis='r')
        pin_uvs_lo = _cog_hexa_uvs(pin_r0, pin_r1, pin_t / 2, pin_t / 2, pin_z0, sh_z0 - 0.001, axis='z')
        pin_uvs_hi = _cog_hexa_uvs(pin_r0, pin_r1, pin_t / 2, pin_t / 2, sh_z1 + 0.001, pin_z1, axis='z')
    ch = max(0.0, min(crown_chamfer, zw * 0.12))
    for k in range(n):
        a = phase + TAU * k / n
        e = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0))
        corners = [
            r0 * e - tooth.t_root / 2 * t + Vector((0, 0, z0)),
            r1 * e - tooth.t_tip / 2 * t + Vector((0, 0, z0 + ch)),
            r1 * e + tooth.t_tip / 2 * t + Vector((0, 0, z0 + ch)),
            r0 * e + tooth.t_root / 2 * t + Vector((0, 0, z0)),
            r0 * e - tooth.t_root / 2 * t + Vector((0, 0, z1)),
            r1 * e - tooth.t_tip / 2 * t + Vector((0, 0, z1 - ch)),
            r1 * e + tooth.t_tip / 2 * t + Vector((0, 0, z1 - ch)),
            r0 * e + tooth.t_root / 2 * t + Vector((0, 0, z1)),
        ]
        mb.hexa(corners, None, mat, uvs=cog_uvs)
        if r_rim_in is not None:
            sc = []
            for z in (sh_z0, sh_z1):
                zv = Vector((0, 0, z))
                sc += [rs_in * e - sh_t / 2 * t + zv, rs_out * e - sh_t / 2 * t + zv,
                       rs_out * e + sh_t / 2 * t + zv, rs_in * e + sh_t / 2 * t + zv]
            mb.hexa(sc, None, mat, uvs=shank_uvs)
            for (pz0, pz1, puv) in ((pin_z0, sh_z0 - 0.001, pin_uvs_lo), (sh_z1 + 0.001, pin_z1, pin_uvs_hi)):
                pc = []
                for z in (pz0, pz1):
                    zv = Vector((0, 0, z))
                    pc += [pin_r0 * e - pin_t / 2 * t + zv, pin_r1 * e - pin_t / 2 * t + zv,
                           pin_r1 * e + pin_t / 2 * t + zv, pin_r0 * e + pin_t / 2 * t + zv]
                mb.hexa(pc, None, key_mat, uvs=puv)


def face_cogs(mb, n, R, tooth, breadth, z_face, direction, phase=0.0, mat='cog', embed=-0.001,
              z_back=None, key_mat='wood-dusted'):
    """Cogs standing on a wheel's face at z_face, pointing along local Z * direction (+1/-1), length h + c,
    radial breadth centred on R. Zero-clash construction: cog roots sit 1 mm clear of z_face, shanks sit 1 mm
    clear of z_back, and locking pins split inner/outer clear of the shank."""
    length = tooth.h + tooth.c
    za = z_face - direction * embed
    zb = z_face + direction * length
    rin, rout = R - breadth / 2, R + breadth / 2
    sh_in, sh_out = R - breadth * 0.34, R + breadth * 0.34
    sh_t = tooth.t_root * 0.68
    pin_in, pin_out = R - breadth * 0.45, R + breadth * 0.45
    pin_t = sh_t * 0.52
    cog_uvs = _cog_hexa_uvs(rin, rout, tooth.t_root / 2, tooth.t_tip / 2, 0.0, abs(zb - za), axis='z')
    if z_back is not None:
        z_s0 = z_back - direction * 0.001
        z_s1 = z_back - direction * 0.056
        z_p0 = z_back - direction * 0.018
        z_p1 = z_back - direction * 0.044
        shank_uvs = _cog_hexa_uvs(sh_in, sh_out, sh_t / 2, sh_t / 2, 0.0, abs(z_s1 - z_s0), axis='z')
        pin_uvs_in = _cog_hexa_uvs(pin_in, sh_in - 0.001, pin_t / 2, pin_t / 2, 0.0, abs(z_p1 - z_p0), axis='r')
        pin_uvs_out = _cog_hexa_uvs(sh_out + 0.001, pin_out, pin_t / 2, pin_t / 2, 0.0, abs(z_p1 - z_p0), axis='r')
    for k in range(n):
        a = phase + TAU * k / n
        e = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0))
        corners = []
        for z, half in ((za, tooth.t_root / 2), (zb, tooth.t_tip / 2)):
            zv = Vector((0, 0, z))
            corners += [rin * e - half * t + zv, rout * e - half * t + zv, rout * e + half * t + zv,
                        rin * e + half * t + zv]
        mb.hexa(corners, None, mat, uvs=cog_uvs)
        if z_back is not None:
            sc = []
            for z in (z_s0, z_s1):
                zv = Vector((0, 0, z))
                sc += [sh_in * e - sh_t / 2 * t + zv, sh_out * e - sh_t / 2 * t + zv,
                       sh_out * e + sh_t / 2 * t + zv, sh_in * e + sh_t / 2 * t + zv]
            mb.hexa(sc, None, mat, uvs=shank_uvs)
            for (pr0, pr1, puv) in ((pin_in, sh_in - 0.001, pin_uvs_in), (sh_out + 0.001, pin_out, pin_uvs_out)):
                pc = []
                for z in (z_p0, z_p1):
                    zv = Vector((0, 0, z))
                    pc += [pr0 * e - pin_t / 2 * t + zv, pr1 * e - pin_t / 2 * t + zv,
                           pr1 * e + pin_t / 2 * t + zv, pr0 * e + pin_t / 2 * t + zv]
                mb.hexa(pc, None, key_mat, uvs=puv)


def staves(mb, n, R, diameter, z0, z1, phase=0.0, mat='iron', sides=16, collar=True):
    """Iron lantern staves (ijzeren staven) with smooth circular profile and seated hollow end collars (zero overlap)."""
    r_st = diameter / 2
    for k in range(n):
        a = phase + TAU * k / n
        m = Matrix.Translation(Vector((R * math.cos(a), R * math.sin(a), 0.0)))
        mb.cylinder(r_st, z0 + 0.001, z1 - 0.001, n=sides, m=m, mat=mat)
        if collar:
            mb.tube(r_st + 0.001, diameter * 0.62, z0 + 0.001, z0 + 0.035, n=12, m=m, mat=mat)
            mb.tube(r_st + 0.001, diameter * 0.62, z1 - 0.035, z1 - 0.001, n=12, m=m, mat=mat)


def rim_splice_plates(mb, r_mid, z_face, direction, count=8, plate_len=0.38, plate_w=0.09, mat='iron',
                      plate_thick=0.012, washers=False, phase=0.0):
    """Wrought-iron splice straps & bolt heads (lasplaten) standing 1 mm proud of rim face (zero coplanar clash).
    When `washers=True`, adds heavy square wrought-iron washers + proud hex nuts (De Kat IMG_2037 hero detail)."""
    z0 = z_face + direction * 0.001
    z1 = z_face + direction * (0.001 + plate_thick)
    zw0 = z1 + direction * 0.001
    zw1 = z1 + direction * (0.009 if washers else 0.001)
    zb0 = (zw1 if washers else z1) + direction * 0.001
    zb1 = zb0 + direction * (0.020 if washers else 0.014)
    for k in range(count):
        a = phase + TAU * (k + 0.5) / count
        e = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0))
        rin, rout = r_mid - plate_w / 2, r_mid + plate_w / 2
        cs = []
        for z in (min(z0, z1), max(z0, z1)):
            zv = Vector((0, 0, z))
            cs += [rin * e - plate_len / 2 * t + zv, rout * e - plate_len / 2 * t + zv,
                   rout * e + plate_len / 2 * t + zv, rin * e + plate_len / 2 * t + zv]
        mb.hexa(cs, None, mat)
        for s_off in (-plate_len * 0.34, 0.0, plate_len * 0.34):
            bp = r_mid * e + s_off * t
            if washers:
                hw = 0.024
                wc = []
                for z in (min(zw0, zw1), max(zw0, zw1)):
                    zv = Vector((0, 0, z))
                    wc += [bp - hw * e - hw * t + zv, bp + hw * e - hw * t + zv,
                           bp + hw * e + hw * t + zv, bp - hw * e + hw * t + zv]
                mb.hexa(wc, None, mat)
            mb.cylinder(0.020 if washers else 0.018, min(zb0, zb1), max(zb0, zb1), n=6,
                        m=Matrix.Translation((bp.x, bp.y, 0)), mat=mat)


def shaft_wedges(mb, r_shaft, z0, z1, count=8, mat='wood-dusted', phase=0.0):
    """Wooden wedges (wiggen) driven round an octagonal shaft with 2 mm clearance from shaft and disc faces."""
    r0, r1 = r_shaft + 0.002, r_shaft + 0.068
    w = 0.045
    za, zb = z0 + 0.002, z1 - 0.002
    w_uvs = _cog_hexa_uvs(r0, r1, w, w, za, zb, axis='z')
    for k in range(count):
        a = phase + TAU * k / count
        e = Vector((math.cos(a), math.sin(a), 0.0))
        t = Vector((-math.sin(a), math.cos(a), 0.0))
        cs = []
        for z, rr in ((za, r1), (zb, r0 + 0.032)):
            zv = Vector((0, 0, z))
            cs += [r0 * e - w * t + zv, rr * e - w * t + zv, rr * e + w * t + zv, r0 * e + w * t + zv]
        mb.hexa(cs, None, mat, uvs=w_uvs)


def arms(mb, r_hub, r_rim, z0, z1, width, offset, mat='wood', pairs=2, rim_clear=0.004, interlock=False):
    """Dutch crossing arms (kruisarmen): `pairs` pairs of parallel beams running to rim inside (r_rim - rim_clear).
    When `interlock=True` (with pairs=2), pair 0 runs continuously across the full wheel chord and pair 1 splits
    cleanly around pair 0 into 3 non-overlapping segments, forming a true solid `#` crossing square around the shaft."""
    zc, h = (z0 + z1) / 2, (z1 - z0)
    r_outer = r_rim - rim_clear
    if interlock and pairs == 2:
        c_in = offset - width / 2 - 0.002
        c_out = offset + width / 2 + 0.002
        for p in range(2):
            a = math.pi * p / 2
            d = Vector((math.cos(a), math.sin(a), 0.0))
            s = Vector((-math.sin(a), math.cos(a), 0.0))
            for side in (-1, 1):
                off = side * offset
                outer_off = abs(off) + width / 2 + 0.002
                if outer_off >= r_outer - 0.01:
                    continue
                half = math.sqrt(max(0.0, r_outer ** 2 - outer_off ** 2))
                if p == 0:
                    mb.beam(s * off - d * half + Vector((0, 0, zc)),
                            s * off + d * half + Vector((0, 0, zc)), width, h, up=(0, 0, 1), mat=mat)
                else:
                    # 3 clean non-overlapping segments meeting pair 0 with 2 mm mortise clearance
                    segs = [(-half, -c_out), (-c_in, c_in), (c_out, half)]
                    for u0, u1 in segs:
                        if u1 - u0 > 0.02:
                            mb.beam(s * off + d * u0 + Vector((0, 0, zc)),
                                    s * off + d * u1 + Vector((0, 0, zc)), width, h, up=(0, 0, 1), mat=mat)
        return
    r_start = max(r_hub, offset + width / 2) + 0.003
    for p in range(pairs):
        a = math.pi * p / pairs
        d = Vector((math.cos(a), math.sin(a), 0.0))
        s = Vector((-math.sin(a), math.cos(a), 0.0))
        for side in (-1, 1):
            off = side * offset
            outer_off = abs(off) + width / 2 + 0.002
            if outer_off >= r_outer - 0.01:
                continue
            half = math.sqrt(max(0.0, r_outer ** 2 - outer_off ** 2))
            if half <= r_start + 0.02:
                continue
            for dir_s in (-1, 1):
                a0 = s * off + d * (dir_s * r_start) + Vector((0, 0, zc))
                a1 = s * off + d * (dir_s * half) + Vector((0, 0, zc))
                mb.beam(a0, a1, width, h, up=(0, 0, 1), mat=mat)


# ---------------------------------------------------------------------------------------------- meshing

def _local_angle(F, P):
    q = F.inverted() @ Vector(P)
    return math.atan2(q.y, q.x), math.hypot(q.x, q.y)


def _tangent(F, phi):
    return (F.to_3x3() @ Vector((-math.sin(phi), math.cos(phi), 0.0))).normalized()


def flip(F):
    """The same frame turned 180 deg about its local X: local Z (the spin axis) reversed, origin kept."""
    return F @ Matrix.Rotation(math.pi, 4, 'X')


def orient_driven(F_drive, F_driven, P):
    """Return F_driven, flipped if needed, so that a POSITIVE turn of both wheels moves their teeth the same way at
    the contact point P (which is what meshing teeth do). Returns (frame, flipped?)."""
    phi_a, _ = _local_angle(F_drive, P)
    phi_b, _ = _local_angle(F_driven, P)
    if _tangent(F_drive, phi_a).dot(_tangent(F_driven, phi_b)) > 0:
        return F_driven, False
    return flip(F_driven), True


def mesh_phase(F_a, R_a, n_a, phase_a, F_b, R_b, n_b, P):
    """Phase of wheel B's cog 0 so that B's cogs sit half a pitch from A's cogs at the contact point P (teeth
    interleaved at rest). Both pitch circles must carry the same pitch."""
    pitch_a, pitch_b = TAU * R_a / n_a, TAU * R_b / n_b
    if abs(pitch_a - pitch_b) > 1e-6:
        raise ValueError(f'pitch mismatch {pitch_a:.5f} vs {pitch_b:.5f}')
    phi_a, ra = _local_angle(F_a, P)
    phi_b, rb = _local_angle(F_b, P)
    ta, tb = _tangent(F_a, phi_a), _tangent(F_b, phi_b)
    if ta.dot(tb) < 0.5:
        raise ValueError('wheels turn against each other at the contact: fix the driven axis (orient_driven)')
    step_a = TAU / n_a
    # signed arc from the contact to A's nearest cog, along the common tangent
    d = (phase_a - phi_a) % step_a
    if d > step_a / 2:
        d -= step_a
    s_a = R_a * d
    s_b = s_a + pitch_a / 2
    step_b = TAU / n_b
    return (phi_b + s_b / R_b) % step_b


def wheel_frame(origin, axis, x_hint=(0.0, 0.0, 1.0)):
    return frame(origin, axis, x_hint)
