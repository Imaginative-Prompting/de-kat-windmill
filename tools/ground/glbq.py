"""Questions to a built GLB without Blender: the world bounds of a node (and its children), in the model's axes
(X east, Y north, Z up; glTF's Y-up turned back).

  glbq.py <file.glb> <node name> [...]          bounds, centre and horizontal radius of each node
  glbq.py <file.glb> --grep <text>              node names containing the text
"""
import json
import struct
import sys

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class Glb:
    def __init__(self, path):
        b = open(path, "rb").read()
        n = struct.unpack_from("<I", b, 12)[0]
        self.j = json.loads(b[20:20 + n])
        self.bin = b[20 + n + 8:]
        self.nodes = self.j["nodes"]
        self.parent = {c: i for i, nd in enumerate(self.nodes) for c in nd.get("children", [])}
        self.by_name = {nd.get("name"): i for i, nd in enumerate(self.nodes)}

    def local(self, nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M[:3, :3] = R * np.array(nd.get("scale", [1, 1, 1]), float)
        M[:3, 3] = nd.get("translation", [0, 0, 0])
        return M

    def world(self, i):
        M = self.local(self.nodes[i])
        while i in self.parent:
            i = self.parent[i]
            M = self.local(self.nodes[i]) @ M
        return M

    def accessor(self, i):
        a = self.j["accessors"][i]
        bv = self.j["bufferViews"][a["bufferView"]]
        dt, nc = CT[a["componentType"]], NC[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        size = dt().itemsize * nc
        if stride and stride != size:
            raw = np.frombuffer(self.bin, np.uint8, stride * a["count"], off).reshape(a["count"], stride)[:, :size]
            return np.frombuffer(raw.tobytes(), dt).reshape(a["count"], nc)
        return np.frombuffer(self.bin, dt, a["count"] * nc, off).reshape(a["count"], nc)

    def points(self, i):
        out = []
        stack = [i]
        while stack:
            k = stack.pop()
            nd = self.nodes[k]
            stack.extend(nd.get("children", []))
            if "mesh" in nd:
                M = self.world(k)
                for pr in self.j["meshes"][nd["mesh"]]["primitives"]:
                    P = self.accessor(pr["attributes"]["POSITION"]).astype(float)
                    P = P @ M[:3, :3].T + M[:3, 3]
                    out.append(np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1))     # glTF Y-up -> model Z-up
        return np.vstack(out) if out else np.zeros((0, 3))


def main():
    g = Glb(sys.argv[1])
    if sys.argv[2] == "--grep":
        for n in sorted(k for k in g.by_name if k and sys.argv[3] in k):
            print(n)
        return
    for name in sys.argv[2:]:
        if name not in g.by_name:
            print(name, ": no such node")
            continue
        P = g.points(g.by_name[name])
        lo, hi = P.min(0), P.max(0)
        c = (lo + hi) / 2
        r = np.hypot(*(P[:, :2] - c[:2]).T).max()
        print(f"{name}: lo {lo.round(3).tolist()} hi {hi.round(3).tolist()} centre {c.round(3).tolist()} rmax {r:.3f}  ({len(P)} verts)")


if __name__ == "__main__":
    main()
