"""Blender: where two nodes of a built .blend cross (check_mesh gives only counts).
usage: blender -b <file.blend> -P tools/interior/clash_where.py -- "obj:a|obj:b" ["obj:c|part:d" ...]
A name takes its child objects with it; "=name" means that object alone. For each pair prints how many triangle pairs
overlap, clusters of the crossing points (centre, size) and the extent of each loose piece of the second node that is
crossed, in world metres."""
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_ray_tri

argv = sys.argv[sys.argv.index("--") + 1:]
deps = bpy.context.evaluated_depsgraph_get()


def tris_of(name):
    out = []
    alone, name = name.startswith("="), name.lstrip("=")
    obs = [o for o in bpy.data.objects
           if o.type == "MESH" and (o.name == name or (not alone and o.parent and o.parent.name == name))]
    for ob in obs:
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        M = ob.matrix_world
        co = [M @ v.co for v in me.vertices]
        for t in me.loop_triangles:
            mat = me.materials[t.material_index].name if me.materials else ""
            out.append(([co[i] for i in t.vertices], mat))
        ev.to_mesh_clear()
    return out


def bvh(tris):
    verts = [v for t, _ in tris for v in t]
    return BVHTree.FromPolygons(verts, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tris))], all_triangles=True)


def crossings(a, b):
    pts = []
    for p, q in ((a[0], a[1]), (a[1], a[2]), (a[2], a[0])):
        d = q - p
        L = d.length
        if L < 1e-9:
            continue
        hit = intersect_ray_tri(b[0], b[1], b[2], d, p, True)
        if hit is not None and (hit - p).dot(d) >= -1e-9 and (hit - p).length <= L + 1e-9:
            pts.append(hit)
    return pts


def pieces(tris, which):
    """The extents of the loose pieces (triangles joined at corners) that hold the triangles `which`."""
    parent = list(range(len(tris)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, (t, _) in enumerate(tris):
        for v in t:
            k = (round(v.x, 4), round(v.y, 4), round(v.z, 4))
            if k in seen:
                parent[root(i)] = root(seen[k])
            else:
                seen[k] = i
    boxes = {}
    wanted = {root(i) for i in which}
    for i, (t, mat) in enumerate(tris):
        r = root(i)
        if r not in wanted:
            continue
        lo, hi, m = boxes.get(r, (list(t[0]), list(t[0]), mat))
        for v in t:
            lo = [min(a, b) for a, b in zip(lo, v)]
            hi = [max(a, b) for a, b in zip(hi, v)]
        boxes[r] = (lo, hi, m)
    return list(boxes.values())


def clusters(points, r=0.05):
    out = []
    for p in points:
        for c in out:
            if any((p - q).length < r for q in c):
                c.append(p)
                break
        else:
            out.append([p])
    return out


for pair in argv:
    na, nb = pair.split("|")
    A, B = tris_of(na), tris_of(nb)
    if not A or not B:
        print(f"== {pair}: missing {na if not A else nb}")
        continue
    over = bvh(A).overlap(bvh(B))
    if na == nb:
        over = [(i, j) for i, j in over if i < j and A[i][1] != B[j][1]]
    pts, mats = [], set()
    for i, j in over:
        c = crossings(A[i][0], B[j][0]) + crossings(B[j][0], A[i][0])
        pts.extend(c)
        mats.add((A[i][1], B[j][1]))
    print(f"== {pair}: {len(over)} triangle pairs, materials {sorted(mats)[:4]}")
    for c in sorted(clusters(pts), key=len, reverse=True)[:6]:
        lo = Vector([min(p[k] for p in c) for k in range(3)])
        hi = Vector([max(p[k] for p in c) for k in range(3)])
        mid = (lo + hi) / 2
        print("   at (%.3f, %.3f, %.3f) size (%.3f, %.3f, %.3f) from %d points" % (*mid, *(hi - lo), len(c)))
    for lo, hi, m in pieces(B, {j for _, j in over})[:5]:
        print("   crosses %s piece x %.3f..%.3f y %.3f..%.3f z %.3f..%.3f" % (m, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
