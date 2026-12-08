"""The drive-floor pit fence, as measured on IMG_2052 (blender/measured/drive-fence.json, raw v4).

Pure geometry (no bpy), so the same mesh can be overlaid on the frames outside Blender. Pickets stand on the outer face,
three rails run on the pit side from post to post (mitred at the corners between posts), small square posts (turned as
filmed) stand on the floor behind the pickets, three posts have a foot strut into the pit, the gate leaf hangs between
its two posts with two braces and a latch, and one sloping handrail drops from a post to the track beam.

build() returns {part number: [(verts, faces, material), ...]} for obj:drive-fence-1..3, in model metres; every height
is taken from the floor_z given, so a move of the drive floor is a rebuild. The fence gives way to the building as it
is built (posts shift, rails and pickets are cut short), so a move of the wall or its braces is a rebuild too.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from mill import v4

SPEC = Path(__file__).resolve().parents[1] / "measured" / "drive-fence.json"
GAP = 0.003  # a butt joint: close enough to carry (<= 10 mm), clear of a mesh overlap
END_GAP = 0.0015  # a rail's sawn end on a post or the building (joinery wants <= 5 mm at the end's corners)
SKIN = 0.0005  # two faces that bear on each other: never coplanar
STAIR_GAP = 0.004  # TEMPORARY, against the OLD stair only: see build()'s `temporary`


# ---------------------------------------------------------------- 2D helpers (plan, or a vertical side plane)
def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _mul(a, k):
    return (a[0] * k, a[1] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _norm(a):
    length = math.hypot(a[0], a[1])
    return (a[0] / length, a[1] / length)


def _pit(u):
    return (u[1], -u[0])


def _clip(poly, point, normal):
    """The part of a convex polygon on the side `normal` points away from: dot(p - point, normal) <= 0."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        dp, dq = _dot(_sub(p, point), normal), _dot(_sub(q, point), normal)
        if dp <= 0:
            out.append(p)
        if dp * dq < 0:
            t = dp / (dp - dq)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def _intersection(a, b):
    """Overlap of two convex CCW polygons."""
    for i, p in enumerate(b):
        q = b[(i + 1) % len(b)]
        edge = _sub(q, p)
        a = _clip(a, p, (edge[1], -edge[0]))
        if len(a) < 3:
            return []
    return a


def _area(poly):
    return 0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1])) if poly else 0.0


def _ccw(poly):
    return poly if _area(poly) > 0 else poly[::-1]


def _rect(origin, u, n, s0, s1, o0, o1):
    """CCW plan rectangle: s along u, o along n, from `origin`."""
    pts = [_add(origin, _add(_mul(u, s), _mul(n, o))) for s, o in ((s0, o0), (s1, o0), (s1, o1), (s0, o1))]
    return _ccw(pts)


def _hull(points):
    """Convex hull (CCW) of plan points."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return []

    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(pts) + half(pts[::-1])


def _footprint(edges, z0, z1):
    """Plan outline of the part of a convex solid, given by its edges, that lies between z0 and z1."""
    pts = []
    for a, b in edges:
        pts += [(p[0], p[1]) for p in (a, b) if z0 <= p[2] <= z1]
        for z in (z0, z1):
            if (a[2] - z) * (b[2] - z) < 0:
                t = (z - a[2]) / (b[2] - a[2])
                pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return _hull(pts)


def _separate(a, b, margin=0.001):
    """The shortest move that takes convex polygon a clear of convex polygon b by `margin`; None when already clear."""
    best = None
    for poly in (a, b):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            if math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-9:
                continue
            axis = _norm((q[1] - p[1], p[0] - q[0]))
            a0, a1 = min(_dot(v, axis) for v in a), max(_dot(v, axis) for v in a)
            b0, b1 = min(_dot(v, axis) for v in b), max(_dot(v, axis) for v in b)
            if a1 <= b0 or b1 <= a0:
                return None
            back, on = a1 - b0 + margin, b1 - a0 + margin
            size, move = (back, _mul(axis, -back)) if back < on else (on, _mul(axis, on))
            if best is None or size < best[0]:
                best = (size, move)
    return best[1] if best else None


# ---------------------------------------------------------------- solids
def _extrude(poly, z0, z1):
    """Vertical prism on a plan polygon."""
    poly = _ccw(poly)
    k = len(poly)
    verts = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
    faces = [list(range(k))[::-1], [k + i for i in range(k)]]
    faces += [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    return verts, faces


def _side_extrude(poly_sz, origin, u, n, o0, o1):
    """A polygon drawn in a vertical plane (s along u, z up), extruded across it from offset o0 to o1."""
    poly = _ccw(poly_sz)
    k = len(poly)
    verts = []
    for o in (o0, o1):
        for s, z in poly:
            x, y = _add(origin, _add(_mul(u, s), _mul(n, o)))
            verts.append((x, y, z))
    faces = [list(range(k)), [k + i for i in range(k)][::-1]]
    faces += [[i, k + i, k + (i + 1) % k, (i + 1) % k] for i in range(k)]
    return verts, faces


def _bar(p0, p1, side, up, end0, end1):
    """A rectangular bar along p0 -> p1 (cross-section `side` x `up`), each end sawn by a plane (point, normal)."""
    d = [b - a for a, b in zip(p0, p1)]
    length = math.sqrt(sum(c * c for c in d))
    d = [c / length for c in d]
    across = _norm((d[1], -d[0]))
    across = (across[0], across[1], 0.0)
    vert = (across[1] * d[2] - across[2] * d[1], across[2] * d[0] - across[0] * d[2], across[0] * d[1] - across[1] * d[0])
    if vert[2] < 0:
        vert = tuple(-c for c in vert)
    corners = [tuple(p0[i] + across[i] * sa * side / 2 + vert[i] * su * up / 2 for i in range(3))
               for sa, su in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    verts = []
    for point, normal in (end0, end1):
        denom = sum(d[i] * normal[i] for i in range(3))
        for c in corners:
            t = sum((point[i] - c[i]) * normal[i] for i in range(3)) / denom
            verts.append(tuple(c[i] + d[i] * t for i in range(3)))
    faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i] for i in range(4)]
    return verts, faces


# ---------------------------------------------------------------- the fence
class _Run:
    def __init__(self, r, floor_z, rail_z):
        self.name = r["name"]
        self.a = v4.point(r["a"])
        self.b = v4.point(r["b"])
        self.u = _norm(_sub(self.b, self.a))
        self.n = _pit(self.u)
        self.L = math.hypot(*_sub(self.b, self.a))
        self.phase = v4.length(r["phase"])
        self.pitch = v4.length(r["pitch"])
        self.top = v4.on_floor(r["top"], floor_z)
        dz = v4.length(r["rail_dz"])
        self.rails = [(v4.on_floor(a, floor_z) + dz, v4.on_floor(b, floor_z) + dz) for a, b in r.get("rail_z", rail_z)]
        lo, hi = r.get("pickets", (-0.015, None))
        self.pickets = (v4.length(lo), v4.length(hi) if hi is not None else self.L + 0.015)
        self.to_wall = r.get("to_wall")
        self.to_post = r.get("to_post")  # the rails run on past this post's outer face to its far side
        self.rail_s = r.get("rail_s")    # measured ends of rails that run through their corners
        self.butt = (r.get("butt_a"), r.get("butt_b"))  # an end whose rails stop on another run's rails

    def at(self, s, o=0.0):
        return _add(self.a, _add(_mul(self.u, s), _mul(self.n, o)))


def _line_meet(p, u, q, w):
    """s along (p, u) where it meets the line (q, w); None when parallel."""
    den = u[0] * w[1] - u[1] * w[0]
    if abs(den) < 0.05:
        return None
    d = _sub(q, p)
    return (d[0] * w[1] - d[1] * w[0]) / den


def _top_of(solid, foot, z0, z1):
    """The height above which a convex solid no longer reaches into the vertical prism on `foot` from z0 to z1; None
    when it never does."""
    def meets(z):
        return abs(_area(_intersection(foot, _footprint(solid, z, z1)))) > 1e-7 if _footprint(solid, z, z1) else False

    if not meets(z0):
        return None
    lo, hi = z0, z1
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if meets(mid) else (lo, mid)
    return hi


def _bottom_of(solid, foot, z0, z1):
    """The height below which a convex solid that reaches into the vertical prism on `foot` from z0 to z1 does not."""
    def meets(z):
        under = _footprint(solid, z0, z)
        return bool(under) and abs(_area(_intersection(foot, under))) > 1e-7

    lo, hi = z0, z1
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if meets(mid) else (mid, hi)
    return lo


def _free_spans(solids, foot, z0, z1, gap, least=0.02):
    """The stretches of z0..z1 over `foot` that none of the solids takes up, `gap` clear of each; stubs under `least`
    are left out."""
    spans = [(z0, z1)]
    for solid in solids:
        left = []
        for a, b in spans:
            top = _top_of(solid, foot, a, b)
            if top is None:
                left.append((a, b))
                continue
            left += [(c, d) for c, d in ((a, _bottom_of(solid, foot, a, b) - gap), (top + gap, b)) if d - c >= least]
        spans = left
    return spans


def _keep_out_of(run, sweep, off, notes):
    """Swing a run out of the pit, about its end farther from the trouble, until its rails' pit face (off from the picket
    line) clears a turning part's sweep (x, y, radius) by 8 mm.  Returns None, or move(point) for what the run
    carries: the same swing, none at the pivot."""
    cx, cy, radius = sweep
    a, u, n, length = run.a, run.u, run.n, run.L
    s = min(max(_dot(_sub((cx, cy), a), u), 0.0), length)
    gap = math.hypot(*_sub((cx, cy), run.at(s, off))) - radius
    if gap >= 0.008:
        return None
    pivot_a = s >= length / 2
    arm = s if pivot_a else length - s
    away = _mul(n, -(0.008 - gap) / arm)  # per metre from the pivot
    if pivot_a:
        run.b = _add(run.b, _mul(away, length))
    else:
        run.a = _add(run.a, _mul(away, length))
    run.u = _norm(_sub(run.b, run.a))
    run.n = _pit(run.u)
    run.L = math.hypot(*_sub(run.b, run.a))
    notes.append(f"{run.name} run swung {(0.008 - gap) * length / arm * 100:.1f} cm out at its free end, clear of a "
                 "turning spindle")

    def move(p):
        d = _dot(_sub(p, a), u)
        return _add(p, _mul(away, min(max(d if pivot_a else length - d, 0.0), length)))

    return move


def build(floor_z: float, seat_z: float, wall_r, wall_rot_deg: float, notes: list | None = None, building=(),
          temporary=(), sweeps=()):
    """floor_z: the drive floor's top. seat_z: the top of the track beam the handrail rests on.
    wall_r(z) / wall_rot_deg: apothem of the octagon's inner face at height z (it leans) and its first flat bearing
    (the west run ends on it).
    building: the convex solids of the building near the fence, each a list of its edges ((x, y, z), (x, y, z)).
    temporary: solids (as `building`) that stand where the fence does only until they are replaced. Today: the
    stringers and treads of the OLD obj:stair-1-2-stage-door, which is not where the stair is and passes through the
    filmed fence. The fence stays where it was filmed; a rail stops STAIR_GAP short of such a solid, and a post or picket
    is cut STAIR_GAP above and below it. Remove with the caller's lines in props.py once the stage-door work's measured stair
    is in.
    sweeps: (x, y, radius) of what turns inside the pit; a run whose rails would stand in one is swung out of it.
    notes collects everything that had to be moved, trimmed or left out."""
    notes = [] if notes is None else notes
    spec = json.loads(SPEC.read_text())
    runs = [_Run(r, floor_z, spec["rail"]["z"]) for r in spec["runs"]]
    by_name = {r.name: r for r in runs}
    pk, rail, strut = spec["picket"], spec["rail"], spec["strut"]
    pk_w, pk_t = v4.length(pk["w"]), v4.length(pk["t"])
    o0, o1 = (v4.length(v) for v in rail["off"])
    swung = {}  # run name -> the moves its posts make with it
    for run in runs:
        for sweep in sweeps:
            move = _keep_out_of(run, sweep, o1, notes)
            if move:
                swung.setdefault(run.name, []).append(move)
    out = {1: [], 2: [], 3: []}
    run_part = {"A0": 3, "A": 3, "B": 3, "C": 3, "D": 3, "E": 3, "F": 2, "G": 2, "I": 2, "K": 1, "L9": 1, "S": 1}
    floor_gap = floor_z + GAP

    def H(z):
        return v4.on_floor(z, floor_z)

    # ---- posts: standing on the floor where they were measured. In the length of a run a post is nudged clear of its
    #      pickets; at a run's end the end picket gives way to the post instead. A rail that only grazes a post (up to
    #      18 mm) is let into it and runs past (f1180 shows the near rail crossing its corner post); else it butts.
    gate = spec["gate"]
    g_xy = {q["name"]: v4.point(q["xy"]) for q in spec["posts"] if q["name"] in ("G1", "G2")}
    gate_u = _norm(_sub(g_xy["G2"], g_xy["G1"]))
    nailed = {r.to_post: r for r in runs if r.to_post}
    posts = {}
    for p in spec["posts"]:
        c = v4.point(p["xy"])
        w = v4.length(p.get("w", spec["post"]["w"]))
        depth = v4.length(p["depth"]) if "depth" in p else w
        along = gate_u if p["runs"][0] == "GATE" else by_name[p["runs"][0]].u
        if "yaw" in p:  # the angle from +x of the side that is `w` wide; on a square post any of its four sides will do
            turns = range(4) if "depth" not in p else (0, 2)
            yaw = v4.angle(p["yaw"])
            u = max(((math.cos(a), math.sin(a)) for a in (math.radians(yaw + 90 * k) for k in turns)),
                    key=lambda v: _dot(v, along))
        else:
            u = along
        n = _pit(u)
        measured = c
        for name in p["runs"]:
            for move in swung.get(name, []):
                c = move(c)
        for _ in range(8):
            for name in p["runs"]:
                if name == "GATE":
                    continue
                run = by_name[name]
                s = _dot(_sub(c, run.a), run.u)
                if s < run.pickets[0] + 0.10 or s > run.pickets[1] - 0.10:
                    continue
                reach = abs(_dot(u, run.n)) * w / 2 + abs(_dot(n, run.n)) * depth / 2
                off = _dot(_sub(c, run.a), run.n)
                need = pk_t / 2 + 0.001 + reach  # never in the pickets
                if off < need - 1e-6:
                    c = _add(c, _mul(run.n, need - off))
        top = H(p["top"])
        # a post carries the rails of its runs: one that misses them by a hair is brought onto them (the post a run's
        # rails are nailed past, "to_post", by up to 3 cm)
        for run, reach in [(by_name[name], 0.01) for name in p["runs"] if name != "GATE"] + (
                [(nailed[p["name"]], 0.03)] if p["name"] in nailed else []):
            gap = min(_dot(_sub(q, run.a), run.n) for q in _rect(c, u, n, -w / 2, w / 2, -depth / 2, depth / 2)) - o1
            if SKIN < gap < reach:
                c = _add(c, _mul(run.n, SKIN - gap))
        for solid in building:
            outline = _footprint(solid, floor_gap, top)
            push = _separate(_rect(c, u, n, -w / 2, w / 2, -depth / 2, depth / 2), outline) if outline else None
            if push:
                c = _add(c, push)
        moved = math.hypot(*_sub(c, measured))
        if moved > 0.002:
            notes.append(f"post {p['name']} set {moved * 100:.1f} cm off its measured spot to clear its neighbours")
        foot = _rect(c, u, n, -w / 2, w / 2, -depth / 2, depth / 2)
        let_in, notches = set(), []  # the runs whose rails pass this post, and the (z0, z1, point, normal) cut out for them
        for name in p["runs"]:
            if name == "GATE":
                continue
            run = by_name[name]
            offs = [_dot(_sub(q, run.a), run.n) for q in foot]
            lo, hi = min(offs), max(offs)
            if hi <= o0 or lo >= o1:
                continue
            pit_side = (lo + hi) / 2 > (o0 + o1) / 2
            if (o1 - lo if pit_side else hi - o0) > 0.018:
                continue
            let_in.add(name)
            plane = ((_add(run.a, _mul(run.n, o1 + SKIN)), _mul(run.n, -1)) if pit_side
                     else (_add(run.a, _mul(run.n, o0 - SKIN)), run.n))
            notches += [(za - SKIN, zb + SKIN, *plane) for za, zb in run.rails]
        spans = _free_spans(temporary, foot, floor_gap, top, STAIR_GAP)
        if spans != [(floor_gap, top)]:
            notes.append(f"post {p['name']} cut TEMPORARILY for the old stair, keeping " + ", ".join(
                f"{(a - floor_z) * 100:.1f}-{(b - floor_z) * 100:.1f} cm" for a, b in spans))
        levels = sorted({floor_gap, top} | {z for za, zb, _, _ in notches for z in (za, zb) if floor_gap < z < top}
                        | {z for span in spans for z in span})
        for za, zb in zip(levels, levels[1:]):
            if not any(a <= za and zb <= b for a, b in spans):
                continue
            section = foot
            for na, nb, point, normal in notches:
                if na < (za + zb) / 2 < nb:
                    section = _clip(section, point, normal)
            if len(section) >= 3 and abs(_area(section)) > 1e-6:
                out[p["part"]].append((*_extrude(section, za, zb), "oak"))
        posts[p["name"]] = dict(c=c, u=u, n=n, w=w, foot=foot, part=p["part"], strut=p.get("strut", False),
                                depth=depth, runs=p["runs"], let_in=let_in)

    def _face(post, toward):
        """The post face looking most along `toward`: its outward normal and its distance from the post's centre."""
        normal = max((post["u"], _mul(post["u"], -1), post["n"], _mul(post["n"], -1)), key=lambda v: _dot(v, toward))
        half = post["w"] / 2 if abs(_dot(normal, post["u"])) > 0.5 else post["depth"] / 2
        return normal, half

    # ---- foot struts: from the post's pit face down into the pit
    slope = math.tan(math.radians(strut["deg"]))
    for p in posts.values():
        if not p["strut"]:
            continue
        pit = by_name[p["runs"][-1]].n
        fn, half = _face(p, pit)
        face = _add(p["c"], _mul(fn, half + GAP))
        z_face = H(strut["z_at_face"])
        p0 = (face[0], face[1], z_face)
        run_out = (z_face - floor_z) / slope
        p1 = (face[0] + fn[0] * run_out, face[1] + fn[1] * run_out, floor_z)
        out[p["part"]].append((*_bar(p0, p1, v4.length(strut["w"]), v4.length(strut["t"]),
                                     ((face[0], face[1], z_face), (fn[0], fn[1], 0.0)),
                                     ((0.0, 0.0, floor_gap), (0.0, 0.0, 1.0))), "oak"))

    # ---- rails: one mitred line through every run, cut where it meets a post or the wall
    rail_feet = []  # (run name, plan quad): the pickets of the OTHER runs must not cross these
    ends = []  # per run: (s0, s1) at each offset, mitred against its neighbours
    for i, run in enumerate(runs):
        e = {}
        for o in (o0, o1):
            s0, s1 = 0.0, run.L
            if i > 0:
                prev = runs[i - 1]
                m = _line_meet(run.at(0, o), run.u, prev.at(0, o), prev.u)
                s0 = m if m is not None else _dot(_sub(_mul(_add(prev.b, run.a), 0.5), run.a), run.u)
            if i + 1 < len(runs):
                nxt = runs[i + 1]
                m = _line_meet(run.at(0, o), run.u, nxt.at(0, o), nxt.u)
                s1 = m if m is not None else _dot(_sub(_mul(_add(run.b, nxt.a), 0.5), run.a), run.u)
            e[o] = (s0, s1)
        ends.append(e)
    for run, e in zip(runs, ends):
        wall_s = None   # for a run that ends on the wall: where its face `o` meets the wall at height z
        if run.to_wall == "a":
            bearing = math.atan2(run.a[1], run.a[0])
            k = round((bearing - math.radians(wall_rot_deg)) / (math.pi / 4))
            ang = math.radians(wall_rot_deg) + k * math.pi / 4
            nw = (math.cos(ang), math.sin(ang))

            def wall_s(o, z, run=run, nw=nw):
                return (wall_r(z) - GAP - _dot(run.at(0, o), nw)) / _dot(run.u, nw)

            for o in (o0, o1):
                e[o] = (wall_s(o, floor_z), e[o][1])    # the farthest the leaning wall gets
        if run.to_post:
            far = max(_dot(_sub(q, run.a), run.u) for q in posts[run.to_post]["foot"])
            for o in (o0, o1):
                e[o] = (e[o][0], far)
        if run.rail_s:
            for o in (o0, o1):
                e[o] = (v4.length(run.rail_s[0]), v4.length(run.rail_s[1]))
        for end, other in enumerate(run.butt):
            if other:
                face = by_name[other]
                for o in (o0, o1):
                    m = _line_meet(run.at(0, o), run.u, face.at(0, o1 + GAP), face.u)
                    e[o] = (m, e[o][1]) if end == 0 else (e[o][0], m)
        s_lo, s_hi = min(e[o0][0], e[o1][0]) - 0.001, max(e[o0][1], e[o1][1]) + 0.001

        def _cut(outline, side=0.0, end=END_GAP):
            """The stretch of this run's rail that a plan outline takes up, with the end gap; None when clear.
            side: how near the rail's faces the outline may come before it counts."""
            clash = _intersection(_rect(run.a, run.u, run.n, s_lo, s_hi, o0 - side, o1 + side),
                                  outline) if len(outline) > 2 else []
            if abs(_area(clash)) <= 1e-7:
                return None
            along = [_dot(_sub(q, run.a), run.u) for q in clash]
            return min(along) - end, max(along) + end

        post_cuts = [c for p in posts.values() if run.name not in p["let_in"] for c in [_cut(p["foot"])] if c]
        for level, (za, zb) in enumerate(run.rails):
            wall_cuts = [c for solid in building for c in [_cut(_footprint(solid, za, zb), END_GAP)] if c]
            for c0, c1 in wall_cuts:
                notes.append(f"{run.name} rail {level + 1} stops for the building at s={c0:.3f}..{c1:.3f}")
            # no stub left between the building and the run's own end
            wall_cuts = [(s_lo - 1 if c0 < s_lo + 0.05 else c0, s_hi + 1 if c1 > s_hi - 0.05 else c1) for c0, c1 in wall_cuts]
            temp_cuts, along_face = [], {}  # along_face: a square cut's s -> its s on each rail face (o0, o1)
            for solid in temporary:
                outline = _footprint(solid, za, zb)
                c = _cut(outline, STAIR_GAP, STAIR_GAP)
                if not c:
                    continue
                # sawn along the solid's face, so both corners of the end stand STAIR_GAP off it
                faces = []
                for o in (o0, o1):
                    hit = _intersection(_rect(run.a, run.u, run.n, s_lo, s_hi, o - 1e-4, o + 1e-4), outline)
                    s_hit = [_dot(_sub(q, run.a), run.u) for q in hit]
                    faces.append((min(s_hit) - STAIR_GAP, max(s_hit) + STAIR_GAP) if s_hit else c)
                temp_cuts.append(c)
                along_face[c[0]], along_face[c[1]] = (faces[0][0], faces[1][0]), (faces[0][1], faces[1][1])
                notes.append(f"{run.name} rail {level + 1} cut TEMPORARILY for the old stair at s={c[0]:.3f}..{c[1]:.3f}")
            cuts = []
            for c0, c1 in sorted(post_cuts + wall_cuts + temp_cuts):
                if cuts and c0 <= cuts[-1][1]:
                    cuts[-1] = (cuts[-1][0], max(cuts[-1][1], c1))
                else:
                    cuts.append((c0, c1))
            spans, start = [], None
            for c0, c1 in cuts:
                spans.append((start, c0))
                start = c1
            spans.append((start, None))
            # a rail ending on the leaning wall ends where the wall is at its own top
            e_level = e if wall_s is None else {o: (wall_s(o, zb), e[o][1]) for o in (o0, o1)}
            for sa, sb in spans:
                quad = []
                for s_end, o, at_end in ((sa, o0, 0), (sb, o0, 1), (sb, o1, 1), (sa, o1, 0)):
                    if s_end is None:
                        s = e_level[o][at_end]
                    else:
                        s = along_face[s_end][0 if o == o0 else 1] if s_end in along_face else s_end
                    quad.append(run.at(s, o))
                along0 = max(_dot(_sub(q, run.a), run.u) for q in (quad[0], quad[3]))
                along1 = min(_dot(_sub(q, run.a), run.u) for q in (quad[1], quad[2]))
                if along1 - along0 < 0.012:
                    continue
                rail_feet.append((run.name, _ccw(quad)))
                out[run_part[run.name]].append((*_extrude(quad, za, zb), "oak"))

    # ---- pickets: on the picket line, giving way to posts, earlier pickets and the other runs' rails
    placed = []
    z0 = H(pk["z0"])
    for run in runs:
        k = math.floor((run.pickets[0] - run.phase) / run.pitch)
        obstacles = [p["foot"] for p in posts.values()] + [q for name, q in rail_feet if name != run.name]
        obstacles += [f for f in (_footprint(solid, z0, run.top) for solid in building) if f]
        while True:
            s = run.phase + k * run.pitch
            k += 1
            if s < run.pickets[0] - 1e-6:
                continue
            if s > run.pickets[1] + 1e-6:
                break
            lo, hi = s - pk_w / 2, s + pk_w / 2
            for other in obstacles + placed:
                clash = _intersection(_rect(run.a, run.u, run.n, lo, hi, -pk_t / 2, pk_t / 2), other)
                if abs(_area(clash)) < 1e-6:
                    continue
                along = [_dot(_sub(q, run.a), run.u) for q in clash]
                if (min(along) + max(along)) / 2 > s:
                    hi = min(hi, min(along) - 0.001)
                else:
                    lo = max(lo, max(along) + 0.001)
            if hi - lo < 0.020:
                notes.append(f"{run.name} picket s={s:.3f} dropped ({max(0.0, hi - lo) * 100:.1f} cm left)")
                continue
            if hi - lo < pk_w - 1e-6:
                notes.append(f"{run.name} picket s={s:.3f} trimmed to {(hi - lo) * 100:.1f} cm")
            foot = _rect(run.a, run.u, run.n, lo, hi, -pk_t / 2, pk_t / 2)
            placed.append(foot)
            spans = _free_spans(temporary, foot, z0, run.top, STAIR_GAP)
            if spans != [(z0, run.top)]:
                notes.append(f"{run.name} picket s={s:.3f} cut TEMPORARILY for the old stair, keeping " + (", ".join(
                    f"{(a - z0) * 100:.1f}-{(b - z0) * 100:.1f} cm" for a, b in spans) or "nothing"))
            out[run_part[run.name]] += [(*_extrude(foot, za, zb), "oak") for za, zb in spans]

    # ---- the gate leaf between G1 and G2
    g1, g2 = posts["G1"], posts["G2"]
    u = _norm(_sub(g2["c"], g1["c"]))
    n = _pit(u)
    L = math.hypot(*_sub(g2["c"], g1["c"]))
    face0 = max(_dot(_sub(q, g1["c"]), u) for q in g1["foot"]) + GAP
    face1 = L + min(_dot(_sub(q, g2["c"]), u) for q in g2["foot"]) - GAP
    shift = v4.length(gate["picket_line"])
    r0, r1 = (v4.length(v) for v in gate["rail_off"])
    gz0, gz1 = (H(v) for v in gate["picket_z"])
    boards = [tuple(v4.length(v) for v in gate["stile"])]
    boards += [(v4.length(s) - pk_w / 2, v4.length(s) + pk_w / 2) for s in gate["pickets"]]
    boards.append(tuple(v4.length(v) for v in gate["end"]))
    for lo, hi in boards:
        lo, hi = max(lo, face0), min(hi, face1)
        foot = _rect(g1["c"], u, n, lo, hi, shift - pk_t / 2, shift + pk_t / 2)
        out[1].append((*_extrude(foot, gz0, gz1), "oak"))
    rails_z = [(H(a), H(b)) for a, b in gate["rails"]]
    for za, zb in rails_z:
        out[1].append((*_extrude(_rect(g1["c"], u, n, face0, face1, r0, r1), za, zb), "oak"))
    for brace in gate["braces"]:
        (sa, za), (sb, zb) = [(v4.length(s), H(z)) for s, z in brace["p"]]
        du = _norm((sb - sa, zb - za))
        half = v4.length(brace["w"]) / 2
        side = (-du[1] * half, du[0] * half)
        poly = [(sa - du[0] * 2 + side[0], za - du[1] * 2 + side[1]), (sa - du[0] * 2 - side[0], za - du[1] * 2 - side[1]),
                (sa + du[0] * 2 - side[0], za + du[1] * 2 - side[1]), (sa + du[0] * 2 + side[0], za + du[1] * 2 + side[1])]
        poly = _ccw(poly)
        upper, lower = brace["between_rails"]
        for point, normal in (((face0, 0), (-1, 0)), ((face1, 0), (1, 0)),
                              ((0, rails_z[upper][0] - 0.0005), (0, 1)), ((0, rails_z[lower][1] + 0.0005), (0, -1))):
            poly = _clip(poly, point, normal)
        out[1].append((*_side_extrude(poly, g1["c"], u, n, r0, r1), "oak"))
    latch = gate["latch"]
    (sa, za), (sb, zb) = [(v4.length(s), H(z)) for s, z in latch["ends"]]
    la, lb = (v4.length(v) for v in latch["off"])
    du = _norm((sb - sa, zb - za))
    half = v4.length(latch["w"]) / 2
    side = (-du[1] * half, du[0] * half)
    g1_front = max(_dot(_sub(q, g1["c"]), n) for q in g1["foot"]) + SKIN  # the latch lies on the post's pit face
    out[1].append((*_side_extrude([(sa + side[0], za + side[1]), (sa - side[0], za - side[1]),
                                   (sb - side[0], zb - side[1]), (sb + side[0], zb + side[1])],
                                  g1["c"], u, n, g1_front, g1_front + lb - la), "latch"))
    keep = gate["keeper"]
    (ks0, ks1), (kz0, kz1) = [v4.length(v) for v in keep["s"]], [H(v) for v in keep["z"]]
    ko0, ko1 = (v4.length(v) for v in keep["off"])
    out[1].append((*_extrude(_rect(g1["c"], u, n, ks0, ks1, ko0 + 0.0005, ko1), kz0, kz1), "oak"))

    # ---- the sloping handrail: from its post's face down to the track beam
    hr = spec["handrail"]
    p0, p1 = (v4.point(p, floor_z) for p in hr["p"])
    post = posts[hr["from_post"]]
    d = [b - a for a, b in zip(p0, p1)]
    face_n, half_face = _face(post, _norm((d[0], d[1])))  # the post face the rail leaves from
    face_pt = _add(post["c"], _mul(face_n, half_face + GAP))
    end0 = ((face_pt[0], face_pt[1], p0[2]), (face_n[0], face_n[1], 0.0))
    end1 = ((0.0, 0.0, seat_z + 0.001), (0.0, 0.0, 1.0))
    out[post["part"]].append((*_bar(p0, p1, v4.length(hr["side"]), v4.length(hr["up"]), end0, end1), "oak"))
    return out
