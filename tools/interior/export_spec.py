"""The stage-door piece's ONE export from the measurements to the model: blender/measured/stage-door.json.

Every number below that is wrapped in a converter was measured on IMG_2052 in the measurement world v4
(27-windmill/local/track/2052/world-candidate-r13-v4/cameras.json; picks in tools/interior/picks/2052-*-v4.json) and is
written here RAW. v4 reads short of true size, its origin is 5.6 cm west of the real axis and its north is 2.65 deg off
the map's; the ONE function that corrects all three is recon's, imported from 27-windmill/tools/recon/truemetres.py:

    model = (0, 0, 7.10) + 1.026 * turn(+2.65 deg bearing) @ (v4 - (0.0546, -0.0019, 7.10))

A number is converted by WHAT IT IS: L a length or an offset from another measured point; Z a height; XY, P a world
position; AZ a bearing; DIR a direction, normal or lean vector; plane / PL a plane n . X = d; S, R a position in flat 2's
frame (both coordinates go through together, because the turn mixes them); SD a sideways position in the doorway.
Lengths, heights and ratios of lengths do not change. IMG_2053 readings (the ground floor) are written raw too and go
through recon's walk-2 correction (W2). What the model already knows (floor levels, wall faces, the thatch, the corner
posts) is NOT exported: the build reads it from blender/dimensions.json and works out every bearing against it, so a wall
or floor move is a rebuild, not an edit here.

"flat-2 frame": s = distance along the flat's tangent toward the south, r = distance out from the axis square to the flat.
Raw (v4) numbers are in v4's frame at azimuth 290.4; written (model) numbers are on the model's flat-2 axes at 290.4.

usage: python3 tools/interior/export_spec.py [--out blender/measured/stage-door.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LANE.parents[1] / "tools/recon"))          # the one converter every tool uses
import truemetres as TM                                             # noqa: E402

SCALE = TM.K

FRAME2_N = (-0.937275, 0.348591)   # flat 2: outward, azimuth 290.4
FRAME2_T = (-0.348591, -0.937275)  # along the flat, toward the south


def P(x, y, z):
    """A world position measured in v4."""
    return [round(float(c), 4) for c in TM.model_from_v4((x, y, z))]


def XY(x, y):
    return P(x, y, 7.10)[:2]


def AZ(az):
    """A compass bearing read in v4."""
    return round(float(TM.model_az(az)), 3)


def DIR(*v):
    """A direction, normal or per-metre lean read in v4: turned, never scaled."""
    return [round(float(c), 6) for c in TM.model_dir(list(v))]


def Z(z):
    """A height measured in v4."""
    return P(0.0, 0.0, z)[2]


def L(v):
    """A length, or an offset from another measured point."""
    return round(SCALE * v, 4)


def _sr(s, r):
    """The v4 flat-2 point (s, r) at deck height -> (s, r) on the model's flat-2 axes."""
    q = TM.model_from_v4((s * FRAME2_T[0] + r * FRAME2_N[0], s * FRAME2_T[1] + r * FRAME2_N[1], 7.10))
    return (float(q[0] * FRAME2_T[0] + q[1] * FRAME2_T[1]), float(q[0] * FRAME2_N[0] + q[1] * FRAME2_N[1]))


def S(s, r):
    """The model s of the v4 point (s, r): r is where that s was read."""
    return round(_sr(s, r)[0], 4)


def R(r, s):
    """The model r of the v4 point (s, r)."""
    return round(_sr(s, r)[1], 4)


# The doorway. Its jamb fronts and the boards beside it, fitted on recon's dense points, run dr/ds = A_DOOR against v4's
# frame (about 292 deg in the model, 1.7 deg off the model's flat 2). It is built FLUSH on the model's boards, turned
# about its own middle (S_C, R_C): a sideways position moves by the middle's exact shift, depths stay relative to the face.
S_C, R_C, A_DOOR = 0.044, 3.92, -0.0169


def SD(s):
    """A sideways position of the doorway (or of the boards and thatch round it)."""
    return round(SCALE * s + (_sr(S_C, R_C)[0] - SCALE * S_C), 4)


def plane(n, d):
    """The v4 plane n . X = d in model metres (normal turned, recon's model_plane)."""
    m, e = TM.model_plane(n, d)
    return dict(n=[round(float(c), 6) for c in m], d=round(float(e), 4))


def PL(n, d):
    """Only the offset of an upright plane (n = its horizontal normal)."""
    return plane((n[0], n[1], 0.0), d)["d"]


def W2(v):
    """A length, or a height above the ground floor, read on IMG_2053 (walk 2 is short by recon's W2_K)."""
    return round(TM.W2_K * v, 4)


def hdir(az):
    a = math.radians(az)
    return (math.sin(a), math.cos(a))


# --------------------------------------------------------------------------------------------- flat 2: landing and under it
landing = dict(
    header=dict(p0=XY(-2.779, 1.669), az=AZ(198.1), w=L(0.044), z0=Z(6.80), z1=Z(6.9065),
                what="the landing's east beam, from under the north post to the south post"),
    boards=dict(ne=XY(-2.8635, 1.3547), se=XY(-3.2585, 0.3258), n=7, w=L(0.154), gap=L(0.004), run_az=AZ(292.0),
                z0=Z(6.907), z1=Z(6.945), what="seven boards, east ends measured, west ends on the wall"),
)
# A small frame standing in front of the floor-1 wall boards (recon's points: boards at 4.16 true; this frame 3.85-4.09).
under = dict(
    stud=dict(s=[S(0.712, 3.80), S(0.786, 3.80)], r=[R(3.75, 0.749), R(3.85, 0.749)], z0=Z(6.30), z1=Z(6.80),
              source="stereo + splat points, f1933"),
    trimmer=dict(s=[S(0.72, 3.60), S(0.78, 3.60)], z0=Z(6.80), z1=Z(6.906), confidence="estimated",
                 why="never seen; it carries the stud's head from the south post to the ledger"),
    ledger=dict(s=[S(-0.185, 3.96), S(0.84, 3.96)], r=[R(3.93, 0.33), R(3.985, 0.33)], z0=Z(6.80), z1=Z(6.906),
                confidence="estimated", why="hidden above; the block and the dark board hang from it"),
    brace=dict(s0=S(0.7865, 3.89), z0=Z(6.450), s1=S(1.301, 3.89), z1=Z(6.070), r=[R(3.84, 1.04), R(3.94, 1.04)],
               h=L(0.09), source="stereo points on its face"),
    panel=dict(s=[S(0.23, 3.956), S(0.79, 3.956)], r=[R(3.95, 0.51), R(3.962, 0.51)], z0=Z(6.36), z1=Z(6.80),
               confidence="estimated",
               why="reads black in the frames (no warm wood colour); depth not measurable, set just behind the block"),
    block=dict(s=[S(0.11, 3.925), S(0.237, 3.925)], r=[R(3.90, 0.17), R(3.9495, 0.17)], z0=Z(6.576), z1=Z(6.80),
               source="f1476 + f1930"),
    pale_board=dict(s=S(1.51, 3.90), r=R(3.90, 1.51), w=L(0.115), t=L(0.02), z0=Z(6.53), z1=Z(6.915),
                    source="f1476 + f1930: on the south corner post's north face once the octagon is turned"),
)
# --------------------------------------------------------------------------------------------- flat 2: the stair down
stair = dict(
    origin=XY(-2.779, 1.669), u=DIR(0.3289, 0.9444), ns=DIR(0.9444, -0.3289),   # u: down-run plan dir; ns: + toward the axis
    east=[L(-0.066), L(-0.0225)], west=[L(-0.717), L(-0.673)],
    upper_a0=L(0.306), lower_a0=L(0.429), slope=1.732, deck_top=Z(6.945), top_cut=Z(6.905), rises=9,
    tread_depth=L(0.12), tread_t=L(0.032),
    source="f1921 (near stringer, treads; far stringer from the second tread's lit nosing)",
)
# --------------------------------------------------------------------------------------------- flat 2: posts, rails, boards
guard = dict(
    n_post=dict(sw=dict(p=XY(-2.7393, 1.568), z=Z(7.5925), d=DIR(0.0649, 0.0034)),
                nw=dict(p=XY(-2.7162, 1.6467), z=Z(7.5958), d=DIR(0.0679, 0.0133)),
                east=DIR(0.9596, -0.2815), depth=L(0.046), z0=Z(6.80),
                clip_bb=dict(n=DIR(-0.8953, -0.4455), min=PL((-0.8953, -0.4455), 1.630), above=Z(8.31))),
    s_post=dict(sw0=P(-3.1155, 0.3998, 7.6513), sw1=P(-3.0103, 0.3702, 8.6118), az_w=AZ(17.5), w=L(0.086), d=L(0.05),
                dir_d=DIR(0.954, -0.301), z0=Z(6.80), clip_e09_above=Z(8.502)),
    planks=dict(t=L(0.025), bands=[[Z(7.796), Z(7.904)], [Z(7.425), Z(7.536)], [Z(7.123), Z(7.212)]]),
    return_rails=dict(az=AZ(289.0), t=L(0.02), bands=[[Z(8.12), Z(8.205)], [Z(7.54), Z(7.655)]]),
    # the cleat's ends on the middle plank's face (v4 x of that plank at y 1.36 and 1.60)
    cleat=dict(t=L(0.022), z0=Z(7.437), z1=Z(7.497), y0=XY(-2.818, 1.36)[1], y1=XY(-2.739, 1.60)[1]),
    boarding=dict(p=XY(-2.604, 1.706), az=AZ(330.0), face_az=AZ(240.0), t=L(0.02), z_bot=[Z(7.345), Z(7.42)],
                  boards=[[L(0.016), L(0.05), Z(8.312)], [L(0.05), L(0.16), Z(8.11)], [L(0.16), L(0.38), Z(7.985)],
                          [L(0.38), L(0.455), Z(7.755)]]),
    strip=dict(p1=XY(-2.629, 1.71), t=L(0.02), z_top=Z(8.31)),   # from the north post's corner to the boarding
)
handrail = dict(
    pole_top=P(-2.84, 1.436, 7.535), pole_dir=DIR(0.096, 0.4938, -0.8643), r=L(0.027),
    support=dict(a=L(0.19), ns=L(0.004), w=L(0.051)),
    bundle=dict(a=L(0.09), ns=L(0.03), w=L(0.10), n=25, z_top=Z(6.90), z_end=Z(6.63), z_long=Z(6.55),
                knot=P(-2.724, 1.735, 6.895), loop_r=L(0.031)),
)
beams = dict(
    bb=dict(face=plane((-0.8953, -0.4455, 0.0), 1.628), depth=L(0.28), z0=Z(8.314), c0=XY(-1.334, -0.664),
            u=DIR(-0.4462, 0.8949), what="the girder over the stair head; a standard 28 x 32 girder, underside as measured"),
    e09=dict(face=plane((0.454012, -0.887652, 0.077114), -1.02118), body=L(0.10), z0=Z(8.504), az=AZ(63.0),
             p0=XY(-2.95, 0.37), p1=XY(-2.196, 0.754)),
    k=dict(z0=Z(8.347), z1=Z(8.501), p=XY(-2.716, 0.492), az=AZ(243.0), length=L(0.25), depth=L(0.15)),
    e14=dict(face=plane((0.471545, -0.881814, 0.007022), -1.65463), body=L(0.12),
             up=[P(-3.363, 0.145, 8.331), P(-3.232, 0.216, 8.509)], lo=[P(-3.175, 0.244, 8.130), P(-3.004, 0.337, 8.378)],
             z_clip_e09=Z(8.502)),
)
sign_danger = dict(c=P(-2.7056, 1.7796, 8.2637), r=L(0.132), t=L(0.008), n=DIR(-0.8951, -0.4453, 0.0238))
lantern2 = dict(c=XY(-1.407, -0.697), side=L(0.15), az=AZ(83.7), glass=[Z(7.448), Z(7.806)], knob_top=Z(7.872))
# the drive floor's other lantern, over the east stair: fit to f700, f848, f1184, f1196 (4 px rms; recon's dense points
# lie on its west face)
lantern1 = dict(c=XY(1.530, 0.741), side=L(0.135), az=AZ(42.5), glass=[Z(7.317), Z(7.632)], knob_top=Z(7.715))

# --------------------------------------------------------------------------------------------- flat 6: the east side
x01 = dict(
    f=XY(3.091, 0.508), z_nose0=Z(5.28), slope=1.597, d=DIR(0.4242, -0.9056), b=DIR(-0.9056, -0.4242),   # b: + toward WSW
    str_b=L(0.35), str_t=L(0.048), perp=[L(-0.073), L(0.063)], z_top=Z(6.96), a_max=L(1.052), rises=9,
    tread=dict(front=L(0.05), depth=L(0.15), t=L(0.032), b=L(0.327)),
    rail=dict(w=L(0.05), h=L(0.07), z0=Z(5.91), b_w=L(0.372), b_e=L(-0.388), a_start=L(0.031), a_end_w=L(1.07),
              a_end_e=L(1.371)),
    post=dict(w=L(0.04), d=L(0.06), b=L(0.394),
              struts=[[[L(0.11), Z(6.05)], [L(0.07), None]],                # foot post, rail to floor
                      [[L(0.556), Z(6.827)], [L(0.565), Z(6.242)]],         # strut, rail to stringer: both
                      [[L(0.93), Z(7.40)], [L(1.02), Z(6.91)]]],            # upper strut     sides, f1186/f1200
              west_brace=[[L(0.55), Z(6.10)], [L(0.95), None]]),
    a_post=dict(p=XY(3.228, -0.61), z_top=Z(7.62)),
    guard_bar=dict(z=Z(7.48), p0=XY(3.215, -0.605)),
    source="f1186, f1200 (all lines land)",
)
x02 = dict(
    a=XY(4.054, -0.196), b=XY(3.19, -0.60), z0=Z(6.80), z1=Z(6.92), depth=L(0.10),
    deck_z1=Z(6.96), c=XY(3.12, -1.02), dd=XY(3.669, -1.226), board_w=L(0.15),
    post=[P(3.341, -0.755, 6.80), P(3.29, -0.713, 6.0), XY(3.245, -0.675)], post_s=L(0.05),
    what="the landing at the flat-6 door: b to a gives its front face's line; it ends at the lower flight's east "
         "stringer (entry.x02_end), and behind that the boards meet the floor-1 wall (dd end)",
)
ladder = dict(
    p0=P(2.837, -1.622, 6.36), slope_h=0.5228, u=DIR(-0.4848, 0.8746), w=DIR(0.875, 0.485), str_t=L(0.04), str_h=L(0.10),
    str_off=[L(-0.02), L(0.52)], rung=dict(z0=Z(6.36), pitch=L(0.21), k=[-5, 10], t=L(0.025), h=L(0.07), len=L(0.50)),
    source="f1156-f1228, f1332: stands on floor 1 inside the rope, runs up to a floor-2 hatch",
)
hatch = dict(headroom=L(0.82), margin=L(0.02), confidence="estimated",
             why="the hatch itself is never in frame; just large enough for the ladder and a head")
rope = dict(knot=P(2.919, -1.6847, 6.3657), sag=L(0.372),
            eye=P(3.035, -2.579, 6.213), tail=P(3.045, -2.569, 5.761), r=L(0.012),   # eye, tail: their rays on the post face
            tail_knot_r=L(0.029),
            source="f1200, f1210, f1332 (the tail's end knot only in f1332: the fence hides it in f1200)")
noexit = dict(
    n=DIR(-0.364, 0.863, -0.351), c=P(3.126, -1.36, 6.158), h=DIR(-0.921, -0.389, 0.0), v=DIR(-0.136, 0.323, 0.937),
    # right edge read at +0.39 +-0.03; kept symmetric so the barrier boards, which run past it, clear its rope rim
    u0=L(-0.355), u1=L(0.355), v0=L(-0.60), v1=L(0.10), corner_r=L(0.06),
    # lines of lettering: baseline v, letter height, stroke, and each letter's left edge and width (rectified f1098/1200/1320)
    words=[dict(v=L(-0.183), h=L(0.233), stroke=L(0.055), letters=[["N", L(-0.243), L(0.222)], ["O", L(0.003), L(0.226)]]),
           dict(v=L(-0.555), h=L(0.22), stroke=L(0.05), letters=[["E", L(-0.29), L(0.115)], ["X", L(-0.15), L(0.17)],
                                                                 ["I", L(0.055), L(0.05)], ["T", L(0.135), L(0.13)]])],
    source="f1098, f1130, f1200, f1320; the bottom edge is hidden in every frame (estimated)")
barrier = dict(p0=XY(2.305, -0.385), ends=[XY(2.947, -1.943), XY(2.920, -1.876)], bands=[Z(5.690), Z(5.980)],
               board_t=L(0.025), board_h=L(0.10), post=L(0.03), post_top=Z(6.132),
               source="fit to f1250-f1330 and f1860 (ends and bands lower first); the post's place along the run +-0.10; "
                      "its 3 cm section +-0.01 from the edges in f1238-f1246 (no motion blur there)")
# The ground-floor stair up to floor 1. Foot, bearing, pitch and width: walk 2 (recon's review/recon/ground/upstair.json,
# already true model metres: no XY() here). The floor-1 boards end where walk 1 shows them (edge_y, floor-local y: the
# edge in f1200 + f1228 and the dense points). The review (7 Dec): ground floor 0.76, the stair at 65.1 deg as
# measured. It reaches floor 1 7 cm north of that edge, so its head passes under the boards and bears on the girder
# behind them (mill/entry.py up_ladder). The foot's height is the model's floor-0 key, never a number here.
# Treads: the lowest five and the board lying across the foot from behind (f801: their west corners on the stringer's
# inner face), the next six triangulated from f933 + f950. A board on the floor, the first tread 28.1 cm above it, and
# 23 equal rises from there to floor 1 (18.2 cm on 0.76 -> 5.22); all eleven treads within 2.1 cm of that.
upstair = dict(foot=[3.649, -2.382], bearing=332.6, pitch=65.12, clear=0.574, str_t=0.066, str_d=0.15, tread_t=0.038,
               tread_d=0.15, first=0.281, treads=23, edge_y=-1.69, confidence="measured",
               source="IMG_2053 f933 + f950 (stringers, pitch; recon), IMG_2052 f1200 + f1228 (the floor's edge); "
                      "treads: f801 shows the TOPS of the lowest five; the lines picked on the stringer in f933 + f950 "
                      "are the UNDERSIDES of the next six (top = pick + tread_t); all 11 within 2.2 cm")

# --------------------------------------------------------------------------------------------- flat 2: the doorway
# Radii are stored relative to HIS weeg board face at the doorway (v4 3.955): the build adds them to the model's weeg face.
R_REF = 3.955


def DR(r):
    return L(r - R_REF)


door = dict(
    r_ref=R(R_REF, S_C),
    jamb=dict(front=dict(dr0=DR(3.970), z=Z(7.3), k=-0.064), depth=L(0.085), z_top=Z(8.766),
              n=dict(outer=[SD(-0.40), Z(7.9), -0.020], mid=[SD(-0.340), Z(7.9), -0.025], inner=[SD(-0.283), Z(7.9), -0.022],
                     full=[[None, Z(7.533)], [Z(7.975), Z(8.145)], [Z(8.575), Z(8.766)]], relief=L(0.028)),
              # the south jamb's front stands 2.2 cm further out than the north's line (true metres): the dense
              # points on its white face (+1.6..2.7 cm) and the clapboard seams that end on it (+1.6, +1.7 cm,
              # f506/f560/f590/f594) agree, and the frames show it flush with the boards
              s=dict(front_off=0.022, outer=[SD(0.488), Z(7.9), -0.012],
                     inner=[[Z(7.28), SD(0.442)], [Z(7.55), SD(0.442)], [Z(7.55), SD(0.433)], [Z(8.15), SD(0.428)],
                            [Z(8.15), SD(0.420)], [Z(8.575), SD(0.420)], [Z(8.575), SD(0.426)], [Z(8.766), SD(0.426)]]),
              step=L(0.012), diag=L(0.015),
              keeper=dict(z0=Z(8.15), z1=Z(8.20)), strike=dict(s0=SD(0.43), s1=SD(0.453), z0=Z(8.30), z1=Z(8.35))),
    sill=dict(s0=SD(-0.41), s1=SD(0.50), rb=dict(s=SD(-0.39), dr=DR(3.948 - A_DOOR * (-0.39 - S_C)), k=round(0.020 / 0.86 - A_DOOR, 4)),
              back_dr=DR(3.912), toe=L(0.053), z0=Z(7.104), z_nose=Z(7.310), z_back=Z(7.316)),
    riser=dict(dr0=DR(3.874), dr1=DR(3.912), z0=Z(6.998), z1=Z(7.102), confidence="estimated"),
    head_board=dict(z0=Z(8.768), z1=Z(8.822), s0=SD(-0.375), s1=SD(0.481), dr0=DR(3.816), dr1=DR(3.91)),
    lintel=dict(z0=Z(8.673), z1=Z(8.766), s0=SD(-0.298), s1=SD(0.424), dr0=DR(3.785), dr1=DR(3.835)),
    block=dict(z0=Z(8.591), z1=Z(8.671), s0=SD(-0.2974), s1=SD(-0.20), dr0=DR(3.79), dr1=DR(3.835)),
    drape=dict(edge=[[SD(s), Z(z)] for s, z in
                     ((0.40, 8.824), (0.45, 8.795), (0.48, 8.775), (0.53, 8.745), (0.567, 8.69), (0.582, 8.64),
                      (0.605, 8.60), (0.642, 8.558), (0.668, 8.52), (0.677, 8.475), (0.70, 8.44), (0.72, 8.41))],
               s0=SD(0.405), z_top=Z(8.822), dr_in=DR(3.815), skin_gap=0.008),
    # The netted eave end south of the door: where its edge turns back to the wall at each height (s), set so the built
    # end's silhouette lies on the net's lower-left edge in f590; where the wall shell's own eave roll takes over
    # (joint_s), how the end turns back, and how far up and south the wall boards seen behind it are run.
    eave_end=dict(outline=[[Z(z), SD(s)] for z, s in
                           ((8.1897, 0.926), (8.1910, 0.848), (8.2014, 0.767), (8.2423, 0.699), (8.2793, 0.702),
                            (8.3183, 0.700), (8.3768, 0.698), (8.5035, 0.741))],
                  # round_d: recon's dense points keep the netting within 4 cm of the roll's face right up to its edge, so
                  # the edge turns back under 10 cm (18 cm was fitted against the old wall, 17 cm short of true)
                  joint_s=SD(1.023), round_s=L(0.097), round_d=L(0.093), boards_top=Z(8.514),
                  boards_s=SD(0.975)),
    # The south cheek, in true metres. Its north face is fitted so the red band's two painted edges, traced in f506,
    # f530, f560, f590 and f594, agree between frames (0.5 cm rms): the inner edge on the face, the outer silhouette on
    # the back face 3.1 cm behind (the edge face is painted too). Recon's stereo cloud, its splat depth and three-view
    # corner picks agree. d runs out along the board from s0 / dr0; the inner end butts the south jamb; `top` is only
    # there to be cut by the thatch drape. Bottom edge from f590 and f594 (1 mm apart); red above 8.33 from those two.
    cheek=dict(n_face=dict(s0=0.3269, ks=0.625, dr0=-0.0096, kr=0.78), s_off=0.024, dr_off=-0.0193,
               bottom=[[0.0085, 7.9758], [0.033, 7.9757], [0.05, 7.976], [0.067, 7.978], [0.083, 7.981], [0.099, 7.9866]],
               outer=[[0.11, 7.994], [0.118, 8.005], [0.119, 8.03], [0.113, 8.06], [0.12, 8.09], [0.128, 8.12],
                      [0.134, 8.15], [0.1455, 8.18], [0.159, 8.21], [0.173, 8.24], [0.187, 8.27], [0.203, 8.30],
                      [0.218, 8.33], [0.233, 8.36], [0.251, 8.39], [0.265, 8.41], [0.279, 8.43], [0.291, 8.46],
                      [0.294, 8.50], [0.294, 8.54]],
               top=[[0.294, 8.56], [0.25, 8.60], [0.20, 8.64], [0.15, 8.68], [0.10, 8.75], [0.05, 8.80], [-0.0077, 8.82]],
               red_inner=[[0.078, 7.98], [0.091, 7.989], [0.096, 8.0], [0.10, 8.015], [0.101, 8.03], [0.102, 8.06],
                          [0.104, 8.09], [0.108, 8.12], [0.113, 8.15], [0.124, 8.18], [0.137, 8.21], [0.151, 8.24],
                          [0.166, 8.27], [0.182, 8.30], [0.199, 8.33], [0.216, 8.36], [0.235, 8.39], [0.249, 8.41],
                          [0.262, 8.43], [0.276, 8.46], [0.279, 8.50], [0.278, 8.54]]),
    leaf=dict(open_deg=117.0, pin=dict(s=SD(-0.356), dr=DR(3.983), z=Z(7.44), k=-0.04), s0=SD(-0.322), s1=SD(0.458),
              boards=3, gap=L(0.004), z0=Z(7.28), z1=Z(8.793), ref_back=L(0.043),
              ledges=[[Z(7.352), Z(7.519)], [Z(7.985), Z(8.141)], [Z(8.591), Z(8.793)]], knuckle_r=L(0.014),
              knuckle_h=L(0.09), knuckle_z=[Z(7.44), Z(8.64)], pintle=[SD(-0.368), SD(-0.344)]),
    # the flat's clapboard seams from the plinth up (f560, f590): the top one is the last the frames show
    weeg=dict(courses=[Z(7.4878), Z(7.6966), Z(7.9382), Z(8.1351)], cut_below_z=Z(7.318), below_s=[SD(-0.413), SD(0.503)],
              cheek_split_z=Z(7.947),
              plinth_dr=DR(3.965),
              lip=[DR(3.968), DR(3.955)]),
    # the inner skin is cut behind the south wall boards too (to their end, eave_end boards_s)
    thatch=dict(outer_s=[SD(-1.19), SD(0.72)], inner_s=[SD(-0.44), round(SD(0.975) + 0.002, 4)]),
    plank_ext=dict(s0=SD(-0.46), s1=SD(0.52)),
)
# the boards beside the door start over the sill: its top runs out of square, so clear its highest back corner by 1 mm
_sl, _rb = door["sill"], lambda s: door["sill"]["rb"]["dr"] + door["sill"]["rb"]["k"] * (s - door["sill"]["rb"]["s"])
_fall = (_sl["z_back"] - _sl["z_nose"]) / (_rb((_sl["s0"] + _sl["s1"]) / 2) - _sl["back_dr"])
door["weeg"]["cut_below_z"] = round(max(door["weeg"]["cut_below_z"], *(_sl["z_nose"] + _fall * (_rb(s) - _sl["back_dr"]) + 0.001
                                                                        for s in (_sl["s0"], _sl["s1"]))), 4)

# the south boards beside the door are mitred on the cheek's back face, as r = r0 + k * s
_ck, _nf = door["cheek"], door["cheek"]["n_face"]
_k = _nf["kr"] / _nf["ks"]
door["weeg"]["mitre"] = dict(r0=round(door["r_ref"] + _nf["dr0"] + _ck["dr_off"] - _k * (_nf["s0"] + _ck["s_off"]), 4),
                             k=round(_k, 4))
flat6 = dict(sill_top=Z(7.31), what="the flat-6 door sill the east landing serves (X04)")
# The pickpocket warning and the red-lettered board over it, on the corner post beside the up-ladder: IMG_2053 f921 (sharp:
# heights, right edges) and f955 (left edges), both on one upright plane through eight points picked in the two.
notice = dict(board=dict(z=W2(1.4495), w=W2(0.326), h=W2(0.091)), plate=dict(z=W2(1.261), w=W2(0.222), h=W2(0.215)),
              plate_dx=W2(-0.0095), source="IMG_2053 f921 + f955, +-1 cm in height, +-2 cm in width (f955 is blurred)")
# The pigment kegs under the panorama board (props.py), beside the east flight's foot: plan centres of the bottom six,
# from the north-east end to the stair (lid centre, lid width and floor contact on f1356 / f1368; kegs 5 and 6 checked
# on f1190). Their bellies are 0.43 m across and their lids 0.52 m above the floor.
barrels = dict(r=L(0.21), h=L(0.507), floor=[XY(x, y) for x, y in
               ((2.820, 2.810), (3.129, 2.525), (3.319, 2.107), (3.422, 1.670), (3.692, 1.321), (3.880, 0.913))],
               upper=[XY(x, y) for x, y in ((3.205, 2.356), (3.341, 1.949), (3.511, 1.591))],
               source="f1356, f1368; the three on top rest on the lids of kegs 2-5: their place along the wall from "
                      "the f1368 lid rays, their depth from the kegs under them")

geom = dict(frame2=dict(n=list(FRAME2_N), t=list(FRAME2_T), az=290.4), landing=landing, under=under, stair=stair,
            guard=guard, handrail=handrail, beams=beams, sign_danger=sign_danger, lantern2=lantern2, lantern1=lantern1, x01=x01, x02=x02,
            ladder=ladder, hatch=hatch, rope=rope, noexit=noexit, barrier=barrier, upstair=upstair, door=door,
            flat6=flat6, barrels=barrels, notice=notice,
            # the fire call point and the CEE socket on flat 5 (true metres already: s along the flat from its
            # middle, picked on f1200 / f1260 / f1332 and cast onto the leaning boards; the three agree to 3 cm).
            # The socket's white body shows above its red cap, so its box centre is 3.5 cm below the white's.
            fire=dict(call=dict(s=1.132, z=6.383), socket=dict(s=1.173, z=6.233)))


# --------------------------------------------------------------------------------------------- object-gate rows
def s2w(s, r):
    """flat-2 (s, r) in model metres -> world XY."""
    return (s * FRAME2_T[0] + r * FRAME2_N[0], s * FRAME2_T[1] + r * FRAME2_N[1])


def row(rid, name, p0, p1, across, up, tol=5, note=""):
    """A measured box from p0 to p1 (its long axis), `across` wide (horizontal, perpendicular) and `up` high."""
    d = [p1[i] - p0[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in d))
    el = math.degrees(math.asin(max(-1.0, min(1.0, d[2] / n))))
    az = math.degrees(math.atan2(d[0], d[1])) % 360 if abs(el) < 89 else 0.0
    return rid, dict(name=name, c=[round((p0[i] + p1[i]) / 2, 4) for i in range(3)], az=round(az, 2), el=round(el, 2),
                     size=[round(n, 4), round(across, 4), round(up, 4)], tol_cm=tol, note=note)


def vrow(rid, name, c_xy, z0, z1, width_az, width, depth, tol=5):
    """A vertical member: centre XY, z range, a section `width` along azimuth width_az and `depth` square to it.
    (object_gate's across axis for a vertical row is (cos az, -sin az), so az = width_az - 90.)"""
    return rid, dict(name=name, c=[round(c_xy[0], 4), round(c_xy[1], 4), round((z0 + z1) / 2, 4)],
                     az=round((width_az - 90) % 360, 2), el=90.0, size=[round(z1 - z0, 4), round(width, 4), round(depth, 4)],
                     tol_cm=tol, note="")


def mid(a, b, f=0.5):
    return [a[i] + (b[i] - a[i]) * f for i in range(len(a))]


def post_xy(p, z):
    return [p["p"][0] + p["d"][0] * (z - p["z"]), p["p"][1] + p["d"][1] * (z - p["z"])]


rows = {}
gb = guard["n_post"]
bd = landing["boards"]
run = hdir(bd["run_az"])
e_c = mid(bd["ne"], bd["se"])
half = 0.35
rows.update([row("E02", "landing at the door sill", [e_c[0], e_c[1], (bd["z0"] + bd["z1"]) / 2],
                 [e_c[0] + run[0] * 2 * half, e_c[1] + run[1] * 2 * half, (bd["z0"] + bd["z1"]) / 2],
                 math.dist(bd["ne"], bd["se"]), bd["z1"] - bd["z0"], note="the measured east part; west ends bear on the wall")])
hd = landing["header"]
h_az = hdir(hd["az"])
rows.update([row("E15", "landing east beam", [hd["p0"][0] + h_az[0] * 0.02, hd["p0"][1] + h_az[1] * 0.02, (hd["z0"] + hd["z1"]) / 2],
                 [hd["p0"][0] + h_az[0] * 1.2, hd["p0"][1] + h_az[1] * 1.2, (hd["z0"] + hd["z1"]) / 2], hd["w"], hd["z1"] - hd["z0"])])
# north post: a 4.6 cm deep board whose west face runs sw -> nw, leaning a little (rows at mid height)
zm = 7.95
sw, nw = post_xy(gb["sw"], zm), post_xy(gb["nw"], zm)
cxy = [(sw[0] + nw[0]) / 2 + gb["east"][0] * gb["depth"] / 2, (sw[1] + nw[1]) / 2 + gb["east"][1] * gb["depth"] / 2]
face_az = math.degrees(math.atan2(nw[0] - sw[0], nw[1] - sw[1])) % 360
rows.update([vrow("E04", "north post at the stair head", cxy, 7.40, 8.30, face_az, math.dist(sw, nw), gb["depth"])])
sp = guard["s_post"]
sp_c = mid(sp["sw0"], sp["sw1"], 0.35)
a = hdir(sp["az_w"])
cxy = [sp_c[0] + a[0] * sp["w"] / 2 + sp["dir_d"][0] * sp["d"] / 2, sp_c[1] + a[1] * sp["w"] / 2 + sp["dir_d"][1] * sp["d"] / 2]
rows.update([vrow("E03", "south post at the stair head", cxy, sp["sw0"][2] - 0.2, sp["sw0"][2] + 0.5, sp["az_w"], sp["w"], sp["d"])])
rr = guard["return_rails"]
d_rr = hdir(rr["az"])
north = (-d_rr[1], d_rr[0]) if -d_rr[1] * 0.3 + d_rr[0] * 0.9 > 0 else (d_rr[1], -d_rr[0])
for rid, (z0, z1), name in zip(("E08", "E18"), rr["bands"], ("upper", "lower")):
    z = (z0 + z1) / 2
    sw_ = [sp["sw0"][i] + (sp["sw1"][i] - sp["sw0"][i]) * (z - sp["sw0"][2]) / (sp["sw1"][2] - sp["sw0"][2]) for i in range(2)]
    ne = [sw_[0] + a[0] * sp["w"] + sp["dir_d"][0] * sp["d"], sw_[1] + a[1] * sp["w"] + sp["dir_d"][1] * sp["d"]]
    start = [ne[0] + north[0] * (rr["t"] / 2 + 0.001), ne[1] + north[1] * (rr["t"] / 2 + 0.001)]
    rows.update([row(rid, f"{name} return rail from the south post to the wall", [start[0], start[1], z],
                     [start[0] + d_rr[0] * 0.45, start[1] + d_rr[1] * 0.45, z], rr["t"], z1 - z0)])
for rid, (z0, z1), name in zip(("E05", "E06", "E07"), guard["planks"]["bands"], ("upper", "middle", "lower")):
    z = (z0 + z1) / 2
    s_end = [sp["sw0"][i] + (sp["sw1"][i] - sp["sw0"][i]) * (z - sp["sw0"][2]) / (sp["sw1"][2] - sp["sw0"][2]) for i in range(2)]
    n_end = post_xy(gb["nw"], z)
    t = guard["planks"]["t"]
    u = [n_end[0] - s_end[0], n_end[1] - s_end[1]]
    k = math.hypot(*u)
    e = [u[1] / k, -u[0] / k]          # east of the west face
    if e[0] < 0:
        e = [-e[0], -e[1]]
    rows.update([row(rid, f"{name} plank across the stair head", [s_end[0] + e[0] * t / 2, s_end[1] + e[1] * t / 2, z],
                     [n_end[0] + e[0] * t / 2, n_end[1] + e[1] * t / 2, z], t, z1 - z0)])
bb = beams["bb"]
n_bb = bb["face"]["n"]
# project the centre point onto the face plane, then step half the depth into the beam
k = bb["face"]["d"] - (n_bb[0] * bb["c0"][0] + n_bb[1] * bb["c0"][1])
c_face = [bb["c0"][0] + n_bb[0] * k, bb["c0"][1] + n_bb[1] * k]
c_mid = [c_face[0] - n_bb[0] * bb["depth"] / 2, c_face[1] - n_bb[1] * bb["depth"] / 2]
u = bb["u"]
rows.update([row("E16", "girder over the stair head", [c_mid[0] - u[0] * 1.0, c_mid[1] - u[1] * 1.0, bb["z0"] + 0.13],
                 [c_mid[0] + u[0] * 1.9, c_mid[1] + u[1] * 1.9, bb["z0"] + 0.13], bb["depth"], 0.26,
                 note="measured underside and west face; top meets floor 2 (the model's level)")])
sg = sign_danger
rows.update([row("E10", "DANGER roundel", [sg["c"][0], sg["c"][1], sg["c"][2]],
                 [sg["c"][0] - sg["n"][0] * sg["t"], sg["c"][1] - sg["n"][1] * sg["t"], sg["c"][2] - sg["n"][2] * sg["t"]],
                 2 * sg["r"], 2 * sg["r"])])
bo = guard["boarding"]
a = hdir(bo["az"])
fa = hdir(bo["face_az"])
s0, s1 = bo["boards"][0][0], bo["boards"][-1][1]
cz = (bo["z_bot"][1] + bo["boards"][2][2]) / 2
rows.update([row("E11", "stepped boarding under the DANGER sign",
                 [bo["p"][0] + a[0] * s0 - fa[0] * bo["t"] / 2, bo["p"][1] + a[1] * s0 - fa[1] * bo["t"] / 2, cz],
                 [bo["p"][0] + a[0] * s1 - fa[0] * bo["t"] / 2, bo["p"][1] + a[1] * s1 - fa[1] * bo["t"] / 2, cz],
                 bo["t"], bo["boards"][2][2] - bo["z_bot"][1], tol=8)])
hr = handrail
pt, pd = hr["pole_top"], hr["pole_dir"]
rows.update([row("E12", "pole handrail down the stair", pt, [pt[i] + pd[i] * 1.6 for i in range(3)], 2 * hr["r"], 2 * hr["r"])])
st = stair
u, ns = st["u"], st["ns"]
for rid, (b0, b1), name in (("E13", st["east"], "near stringer"), ("E17", st["west"], "far stringer")):
    b = (b0 + b1) / 2
    za = lambda a_: st["deck_top"] - (a_ + (st["upper_a0"] + st["lower_a0"]) / 2) * st["slope"]
    a0, a1 = 0.05, 0.62
    p0 = [st["origin"][0] + u[0] * a0 + ns[0] * b, st["origin"][1] + u[1] * a0 + ns[1] * b, za(a0)]
    p1 = [st["origin"][0] + u[0] * a1 + ns[0] * b, st["origin"][1] + u[1] * a1 + ns[1] * b, za(a1)]
    h_perp = (st["lower_a0"] - st["upper_a0"]) * st["slope"] * math.cos(math.atan(st["slope"]))
    rows.update([row(rid, f"stage-door stair, {name}", p0, p1, b1 - b0, h_perp, tol=6 if rid == "E13" else 10)])
bm = beams["e09"]
n = bm["face"]["n"]
a09 = hdir(bm["az"])
z = (bm["z0"] + 8.617) / 2
def on_plane(xy, z, pl):
    n_, d_ = pl["n"], pl["d"]
    k = (d_ - (n_[0] * xy[0] + n_[1] * xy[1] + n_[2] * z)) / (n_[0] ** 2 + n_[1] ** 2)
    return [xy[0] + n_[0] * k, xy[1] + n_[1] * k, z]
p0 = on_plane(bm["p0"], z, bm["face"])
p1 = on_plane(bm["p1"], z, bm["face"])
rows.update([row("E09", "beam under floor 2 at the stair head", p0, p1, 0.02, 8.617 - bm["z0"])])
e14 = beams["e14"]
c14 = [sum(q[i] for q in e14["up"] + e14["lo"]) / 4 for i in range(3)]
d14 = [(e14["up"][1][i] - e14["up"][0][i] + e14["lo"][1][i] - e14["lo"][0][i]) / 2 for i in range(3)]
k = math.sqrt(sum(c * c for c in d14))
d14 = [c / k for c in d14]
rows.update([row("E14", "diagonal brace to the south corner post", [c14[i] - d14[i] * 0.12 for i in range(3)],
                 [c14[i] + d14[i] * 0.12 for i in range(3)], 0.02, 0.28, note="west face as measured")])
ln = lantern2
rows.update([vrow("H12", "second drive-floor lantern", ln["c"], ln["glass"][0], ln["glass"][1], ln["az"], ln["side"], ln["side"])])
x = x01
d, b = x["d"], x["b"]
for rid, bb_, name in (("X01", x["str_b"], "west stringer"), ("X05", -x["str_b"], "east stringer")):
    zn = lambda a_: x["z_nose0"] + x["slope"] * a_ + (x["perp"][0] + x["perp"][1]) / 2 / math.cos(math.atan(x["slope"]))
    a0, a1 = 0.22, 0.92
    p0 = [x["f"][0] + d[0] * a0 + b[0] * bb_, x["f"][1] + d[1] * a0 + b[1] * bb_, zn(a0)]
    p1 = [x["f"][0] + d[0] * a1 + b[0] * bb_, x["f"][1] + d[1] * a1 + b[1] * bb_, zn(a1)]
    rows.update([row(rid, f"east lower flight, {name}", p0, p1, x["str_t"], x["perp"][1] - x["perp"][0])])
y = x02
rows.update([row("X02", "flat-6 landing front beam", [y["b"][0] + 0.03 * (y["a"][0] - y["b"][0]), y["b"][1] + 0.03 * (y["a"][1] - y["b"][1]), (y["z0"] + y["z1"]) / 2],
                 [y["b"][0] + 0.6 * (y["a"][0] - y["b"][0]), y["b"][1] + 0.6 * (y["a"][1] - y["b"][1]), (y["z0"] + y["z1"]) / 2],
                 0.02, y["z1"] - y["z0"])])
ld = ladder
u = ld["u"]
w = ld["w"]
at = lambda z, off: [ld["p0"][0] + (z - ld["p0"][2]) * ld["slope_h"] * u[0] + w[0] * off,
                     ld["p0"][1] + (z - ld["p0"][2]) * ld["slope_h"] * u[1] + w[1] * off, z]
for rid, off, name in (("X03", ld["str_off"][0], "south-west stringer"), ("X06", ld["str_off"][1], "north-east stringer")):
    rows.update([row(rid, f"roped ladder, {name}", at(5.7, off), at(7.6, off), ld["str_t"], ld["str_h"], tol=6)])
nx = noexit
h, v, n = nx["h"], nx["v"], nx["n"]
cu, cv_ = (nx["u0"] + nx["u1"]) / 2, (nx["v0"] + nx["v1"]) / 2
c = [nx["c"][i] + h[i] * cu + v[i] * cv_ for i in range(3)]
# the board leans back: the row's long axis is its own up vector, so across = its width and "up" = its thickness
rows.update([row("S03", "NO EXIT board", [c[i] - v[i] * (nx["v1"] - nx["v0"]) / 2 for i in range(3)],
                 [c[i] + v[i] * (nx["v1"] - nx["v0"]) / 2 for i in range(3)], nx["u1"] - nx["u0"], 0.02, tol=6)])
br = barrier
for rid, z, b_, name in (("S04", br["bands"][0], br["ends"][0], "lower"), ("S05", br["bands"][1], br["ends"][1], "upper")):
    a = br["p0"]
    rows.update([row(rid, f"barrier beside the roped ladder, {name} board",
                     [a[0] + 0.08 * (b_[0] - a[0]), a[1] + 0.08 * (b_[1] - a[1]), z],
                     [a[0] + 0.86 * (b_[0] - a[0]), a[1] + 0.86 * (b_[1] - a[1]), z], br["board_t"], br["board_h"], tol=6)])

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "blender/measured/stage-door.json"))
args = ap.parse_args()
out = dict(about="Generated by tools/interior/export_spec.py: do not edit by hand.",
           world="model: metres, X east, Y north, Z up",
           # the doorway is placed flush (see SD): model s = scale * v4 s + shift, on its own plane in v4
           door_flush=dict(s_c=S_C, slope=A_DOOR, r_ref_v4=R_REF, shift=SD(0.0)),
           v4_to_model=dict(scale=SCALE, v4=TM.F.tolist(), model=TM.M0.tolist(), heading_deg=TM.HEADING,
                            cameras="local/track/2052/world-candidate-r13-v4/cameras.json"),
           rows=rows, geom=geom)
Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
print("wrote", args.out, len(rows), "rows")
