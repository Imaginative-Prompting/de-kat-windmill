"""Blender: dump every mesh object's world-space triangles inside a box, keyed by its glTF node name (obj:/part:).
usage: blender -b <file.blend|glb> -P dump_region.py -- <out.npz> x0 x1 y0 y1 z0 z1"""
import sys
import bpy
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
out = argv[0]; x0, x1, y0, y1, z0, z1 = map(float, argv[1:7])
if bpy.data.filepath == "" and argv[7:]:
    bpy.ops.import_scene.gltf(filepath=argv[7])
deps = bpy.context.evaluated_depsgraph_get()
res = {}
for ob in bpy.data.objects:
    if ob.type != "MESH":
        continue
    ev = ob.evaluated_get(deps); me = ev.to_mesh()
    me.calc_loop_triangles()
    M = np.array(ob.matrix_world)
    co = np.array([v.co for v in me.vertices]) if len(me.vertices) else np.zeros((0, 3))
    if not len(co):
        ev.to_mesh_clear(); continue
    W = co @ M[:3, :3].T + M[:3, 3]
    tri = np.array([t.vertices[:] for t in me.loop_triangles], int)
    ev.to_mesh_clear()
    if not len(tri):
        continue
    T = W[tri]
    c = T.mean(1)
    m = (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > z0) & (c[:, 2] < z1)
    if m.any():
        res[ob.name] = T[m].astype(np.float32)
np.savez_compressed(out, **res)
print("DUMPED", len(res), "objects", sum(len(v) for v in res.values()), "tris")
