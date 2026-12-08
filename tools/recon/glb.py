"""Minimal GLB reader (no compression extensions): every mesh triangle in the model's world, grouped by its nearest
'part:' / 'obj:' ancestor (or the node's own name). glTF is Y-up; the model world (Blender) is X east, Y north, Z up:
world = (gx, -gz, gy)."""
import json
import struct
from pathlib import Path

import numpy as np

_CT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _mat(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), float)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4); M[:3, :3] = R * s; M[:3, 3] = t
    return M


def load(path):
    b = Path(path).read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    binlen = struct.unpack_from("<I", b, off)[0]
    blob = b[off + 8: off + 8 + binlen]
    if j.get("extensionsRequired"):
        raise SystemExit(f"{path}: needs {j['extensionsRequired']}; use the source GLB, not a packed one")

    def acc(i):
        a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]
        dt = np.dtype("<" + _CT[a["componentType"]]); nc = _NC[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", 0) or dt.itemsize * nc
        raw = np.frombuffer(blob, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * nc, offset=start)
        out = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * nc), (stride, 1)).copy()
        return out.view(dt).reshape(a["count"], nc)

    nodes = j["nodes"]
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i
    world, group = {}, {}

    def wm(i):
        if i not in world:
            world[i] = (wm(parent[i]) if i in parent else np.eye(4)) @ _mat(nodes[i])
        return world[i]

    def grp(i):
        k = i
        while k is not None:
            nm = nodes[k].get("name", "")
            if nm.startswith(("part:", "obj:")):
                return nm
            k = parent.get(k)
        return nodes[i].get("name", f"node{i}")

    yup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # glTF -> Z-up world
    tris = {}
    for i, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        M = wm(i)
        mirrored = np.linalg.det(M[:3, :3]) < 0  # a mirrored node turns its winding (and face normals) inside out
        for prim in j["meshes"][nd["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            P = acc(prim["attributes"]["POSITION"]).astype(float)
            P = (yup @ ((M[:3, :3] @ P.T).T + M[:3, 3]).T).T
            idx = acc(prim["indices"]).ravel() if "indices" in prim else np.arange(len(P))
            idx = idx.reshape(-1, 3)
            tris.setdefault(grp(i), []).append(P[idx[:, [0, 2, 1]] if mirrored else idx])
    return {k: np.concatenate(v) for k, v in tris.items()}


SHAFTS = ("part:windshaft", "part:upright-shaft", "part:camshaft", "part:spindle-n", "part:spindle-s")


def turning(path):
    """{group name: shaft} for every group (as load() names them) that turns with one of the model's shafts: the shaft node
    itself or anything under it. These are the parts that move while the mill works."""
    b = Path(path).read_bytes()
    j = json.loads(b[20:20 + struct.unpack_from("<I", b, 12)[0]])
    nodes = j["nodes"]
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    out = {}
    for i, nd in enumerate(nodes):
        name = nd.get("name", "")
        if not name.startswith(("part:", "obj:")):
            continue
        k = i
        while k is not None:
            if nodes[k].get("name") in SHAFTS:
                out[name] = nodes[k]["name"][5:]
                break
            k = parent.get(k)
    return out


def widths(tri, smooth_deg=35.0):
    """For each triangle, how wide the face it belongs to is, in metres. Triangles that share an edge and whose normals
    are within smooth_deg make one face (a pipe of 12 or more sides is one; a box's sides and bevels stay apart); its
    width is the middle one of the three extents of its corners along their principal axes. A board's edge face is then
    as wide as the board is thick, a straight pipe as wide as it is across (a bent one reads wider)."""
    from scipy.sparse import coo_matrix                          # not at the top: Blender's python reads GLBs without scipy
    from scipy.sparse.csgraph import connected_components
    n = len(tri)
    if not n:
        return np.zeros(0)
    corner, vid = np.unique(np.round(tri.reshape(-1, 3), 4), axis=0, return_inverse=True)
    vid = vid.reshape(n, 3)
    edge = np.sort(np.stack([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]], 1), axis=2).reshape(-1, 2)
    of = np.repeat(np.arange(n), 3)
    order = np.lexsort((edge[:, 1], edge[:, 0]))
    edge, of = edge[order], of[order]
    shared = np.all(edge[1:] == edge[:-1], axis=1)
    i, j = of[:-1][shared], of[1:][shared]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    smooth = np.einsum("ij,ij->i", nrm[i], nrm[j]) >= np.cos(np.radians(smooth_deg))
    graph = coo_matrix((np.ones(int(smooth.sum())), (i[smooth], j[smooth])), shape=(n, n))
    label = connected_components(graph, directed=False)[1]
    by_face = np.argsort(label, kind="stable")
    out = np.empty(n)
    for members in np.split(by_face, np.flatnonzero(np.diff(label[by_face])) + 1):
        corners = corner[np.unique(vid[members])]                 # each corner once: repeats would tilt the axes
        corners = corners - corners.mean(0)
        along = corners @ np.linalg.eigh(corners.T @ corners)[1]
        out[members] = np.sort(along.max(0) - along.min(0))[1]
    return out


def sample(tri, spacing=0.02, rng=np.random.default_rng(0), attr=None):
    """Points on triangles at ~spacing m (area-weighted), with their face normals. With attr (one value per triangle) its
    value at each point is returned too."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a); area = np.linalg.norm(n, axis=1) / 2
    keep = area > 1e-10
    a, b, c, n, area = a[keep], b[keep], c[keep], n[keep], area[keep]
    n = n / (2 * area[:, None])
    k = rng.poisson(area / spacing ** 2)
    k = np.maximum(k, (area > spacing ** 2 / 4).astype(int))
    f = np.repeat(np.arange(len(a)), k)
    u, v = rng.random(len(f)), rng.random(len(f))
    flip = u + v > 1; u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = a[f] + u[:, None] * (b[f] - a[f]) + v[:, None] * (c[f] - a[f])
    return (P, n[f], f) if attr is None else (P, n[f], f, attr[keep][f])
