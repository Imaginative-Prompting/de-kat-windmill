"""Renders from a trained 3D Gaussian splat (standard .ply) at given cameras with gsplat. Runs on a CUDA machine inside the
splat job (the Python GSPLAT_PYTHON names); standard library + numpy + torch + gsplat only.

  python splat_render.py <splat.ply> <cameras.json> <out dir>

cameras.json: {"views": [{"name", "viewmat" (4x4 world->camera, OpenCV axes), "K" (3x3), "width", "height",
"rgb": true|false, optional "near"/"far" (m: only splats centred between them, for thin slices)}]}.
Writes <out>/<name>.npz: depth (float32, alpha-weighted mean depth along the optical axis, metres), alpha (uint8) and,
when rgb is true, rgb (uint8).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "char": "i1", "int": "<i4",
             "int32": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def read_ply(path):
    """The splat's records, memory-mapped: the machine that renders has little host RAM to spare."""
    with open(path, "rb") as f:
        head = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            head.append(line)
            if line == "end_header":
                break
        offset = f.tell()
    if "format binary_little_endian 1.0" not in head:
        raise SystemExit("expected a binary little-endian ply")
    elements = [x for x in head if x.startswith("element")]
    if len(elements) != 1:
        raise SystemExit(f"expected one element, got {elements}")
    n = int(elements[0].split()[-1])
    fields = [(x.split()[2], PLY_TYPES[x.split()[1]]) for x in head if x.startswith("property")]
    return np.memmap(path, dtype=np.dtype(fields), mode="r", offset=offset, shape=(n,))


def main():
    import torch                       # here, so read_ply can be used where there is no GPU stack
    from gsplat import rasterization

    ply, cams, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    d = read_ply(ply)
    dev = torch.device("cuda")

    def col(names):  # one column at a time straight to the GPU: no second copy of the whole splat in host RAM
        t = torch.empty((len(d), len(names)), dtype=torch.float32, device=dev)
        for i, k in enumerate(names):
            t[:, i] = torch.from_numpy(np.array(d[k], dtype=np.float32)).to(dev)
        return t

    means = col(["x", "y", "z"])
    quats = torch.nn.functional.normalize(col(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=1)
    scales = torch.exp(col(["scale_0", "scale_1", "scale_2"]))
    opacity = torch.sigmoid(col(["opacity"])[:, 0])
    dc = col(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
    rest_names = sorted((k for k in d.dtype.names if k.startswith("f_rest_")), key=lambda k: int(k.rsplit("_", 1)[1]))
    sh = dc
    if rest_names:
        rest = col(rest_names)                                          # all of R's coefficients, then G's, then B's
        sh = torch.cat([dc, rest.reshape(len(d), 3, -1).transpose(1, 2)], 1)
    degree = int(math.isqrt(sh.shape[1])) - 1
    print(f"{len(d)} splats, SH degree {degree}", flush=True)
    for v in cams["views"]:
        V = torch.tensor(v["viewmat"], dtype=torch.float32, device=dev)[None]
        K = torch.tensor(v["K"], dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            img, alpha, _ = rasterization(means, quats, scales, opacity, sh, V, K, v["width"], v["height"],
                                          near_plane=v.get("near", 0.01), far_plane=v.get("far", 1e10),
                                          sh_degree=degree, render_mode="RGB+ED")
        data = dict(depth=img[0, ..., 3].cpu().numpy().astype(np.float32),
                    alpha=(alpha[0, ..., 0].clamp(0, 1) * 255).round().byte().cpu().numpy())
        if v.get("rgb"):
            data["rgb"] = (img[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy()
        np.savez_compressed(out / f"{v['name']}.npz", **data)
        print(v["name"], flush=True)


if __name__ == "__main__":
    main()
