"""Which points of our model can be seen from where a phone was: ray casts with Blender's BVH (no GPU, no rendering).

  Blender -b --factory-startup --python tools/recon/visible_blender.py -- <job.npz> <out.npz>

job.npz: tris (n, 3, 3); and per patch k: samples_k (m, 3) points of our surfaces, eyes_k (e, 3) camera centres that saw
the real patch. out.npz: visible_k (m,) True where at least one of the eyes sees the sample with nothing of ours in front
(a hit nearer than the sample by more than 5 mm hides it). Used by geometry_gate.py, so that a face of ours hidden behind
another one never counts as matching what was filmed.
"""
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def main():
    job, out = sys.argv[sys.argv.index("--") + 1:]
    d = np.load(job)
    T = d["tris"]
    verts = T.reshape(-1, 3)
    tree = BVHTree.FromPolygons(verts.tolist(), np.arange(len(verts)).reshape(-1, 3).tolist(), all_triangles=True)
    result = {}
    k = 0
    while f"samples_{k}" in d:
        S, eyes = d[f"samples_{k}"].astype(float), d[f"eyes_{k}"].astype(float)
        vis = np.zeros(len(S), bool)
        for eye in eyes:
            todo = np.flatnonzero(~vis)
            way = S[todo] - eye
            dist = np.linalg.norm(way, axis=1)
            way /= dist[:, None]
            origin = Vector(eye)
            for i, direction, far in zip(todo, way.tolist(), dist.tolist()):
                loc, _, index, _ = tree.ray_cast(origin, direction, far - 0.005)
                vis[i] = index is None
        result[f"visible_{k}"] = vis
        print(f"patch {k}: {vis.sum():,} of {len(S):,} samples of ours visible from {len(eyes)} places", flush=True)
        k += 1
    np.savez(out, **result)


main()
