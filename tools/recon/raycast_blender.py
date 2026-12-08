"""Model depth and part at every pixel of given pinhole cameras, by ray casting (Blender's BVH; no GPU, no rendering).

  python tools/recon/raycast_blender.py prep <source glb> <tris.npz>            (any python with numpy: reads the GLB)
  Blender -b --factory-startup --python tools/recon/raycast_blender.py -- cast <tris.npz> <views.json> <out dir> [--max-width N]

views.json: {"views": [{"name", "viewmat" (4x4 world->camera, OpenCV axes), "K", "width", "height"}]} (the splat job's
format). Writes <out>/<name>.npz: depth (float32, metres along the optical axis, 0 = nothing hit), part (uint16, 0 =
nothing, else index into <out>/parts.json). Rays go through pixel centres (x+0.5, y+0.5), as gsplat and COLMAP do.
"""
import json
import sys
from pathlib import Path

import numpy as np


def prep(glb_path, out):
    sys.path.insert(0, str(Path(__file__).parent))
    import glb as glbio

    tris = glbio.load(glb_path)
    names = sorted(tris)
    T = np.concatenate([tris[n] for n in names]).astype(np.float32)
    part = np.concatenate([np.full(len(tris[n]), i + 1, np.uint16) for i, n in enumerate(names)])
    moving = glbio.turning(glb_path)
    np.savez_compressed(out, tris=T, part=part, names=np.array(names), moving=np.array([moving.get(n, "") for n in names]))
    print(f"{out}: {len(T):,} triangles, {len(names)} parts, {sum(1 for n in names if n in moving)} turn with a shaft")


def cast(tris_path, views_path, out, max_width):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    d = np.load(tris_path)
    T, part = d["tris"], d["part"]
    verts = T.reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    tree = BVHTree.FromPolygons(verts.tolist(), faces.tolist(), all_triangles=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts.json").write_text(json.dumps(dict(names=[str(n) for n in d["names"]], moving=[str(m) for m in d["moving"]])))
    for v in json.loads(Path(views_path).read_text())["views"]:
        V = np.array(v["viewmat"], float)
        K = np.array(v["K"], float)
        w, h = v["width"], v["height"]
        s = min(1.0, max_width / w) if max_width else 1.0
        w2, h2 = int(round(w * s)), int(round(h * s))
        fx, fy, cx, cy = K[0, 0] * w2 / w, K[1, 1] * h2 / h, K[0, 2] * w2 / w, K[1, 2] * h2 / h
        R, t = V[:3, :3], V[:3, 3]
        C = Vector(-R.T @ t)
        x, y = np.meshgrid((np.arange(w2) + 0.5 - cx) / fx, (np.arange(h2) + 0.5 - cy) / fy)
        D = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
        norm = np.linalg.norm(D, axis=1)
        world = (D / norm[:, None]) @ R                     # row vectors: R^T d
        depth = np.zeros(len(D), np.float32)
        hit = np.zeros(len(D), np.uint16)
        ray = tree.ray_cast
        for i, direction in enumerate(world.tolist()):
            loc, _, index, dist = ray(C, direction)
            if index is not None:
                depth[i] = dist / norm[i]
                hit[i] = part[index]
        np.savez_compressed(out / f"{v['name']}.npz", depth=depth.reshape(h2, w2), part=hit.reshape(h2, w2))
        print(f"{v['name']}: {w2}x{h2}, {np.mean(hit > 0):.0%} of pixels hit the model", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    cmd, args = argv[0], argv[1:]
    if cmd == "prep":
        prep(*args)
    elif cmd == "cast":
        max_width = int(args[args.index("--max-width") + 1]) if "--max-width" in args else 0
        cast(args[0], args[1], args[2], max_width)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
