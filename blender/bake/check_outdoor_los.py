"""Two bakes of one model, without and with --outdoor-los: did the flag only add?

    python3 blender/bake/check_outdoor_los.py <off dir> <on dir>

Each dir holds whole-mill/ (the bake's --out) and png/ (its --save-pngs-dir). Passes when the HDR scale is the same,
the only triangles whose lightmap UVs moved are ones the unflagged bake had in its flat-fill swatch, and every texel on
or within 5 of an island the unflagged bake packed is the same in both lossless lightmaps; and no texel differs
away from the new charts. Prints the light the crane,
the painted sign and the shed doors' frames read in each.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from outdoor_sight import GUTTER  # noqa: E402

CT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read(folder: Path):
    man = json.loads((folder / "whole-mill/manifest.json").read_text())
    raw = (folder / "whole-mill/mill-whole-mill.glb").read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    gl, blob = json.loads(raw[20:20 + n]), raw[20 + n + 8:]

    def acc(i):
        a = gl["accessors"][i]
        view = gl["bufferViews"][a["bufferView"]]
        off = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        dt, k = CT[a["componentType"]], NC[a["type"]]
        size = dt().itemsize
        stride = view.get("byteStride") or size * k
        if stride == size * k:
            return np.frombuffer(blob, dt, count=a["count"] * k, offset=off).reshape(-1, k).astype(float)
        return np.stack([np.frombuffer(blob, dt, count=k, offset=off + r * stride) for r in range(a["count"])]).astype(float)

    parent = {c: i for i, node in enumerate(gl["nodes"]) for c in node.get("children", [])}

    def local(node):
        m = np.eye(4)
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)))
        m[:3, 3] = node.get("translation", (0, 0, 0))
        return m

    meshes = {}
    for number, node in enumerate(gl["nodes"]):
        if "mesh" not in node or node.get("name") not in set(man["static_meshes"]):
            continue
        m, at_node = local(node), number
        while at_node in parent:
            at_node = parent[at_node]
            m = local(gl["nodes"][at_node]) @ m
        turn = np.linalg.inv(m[:3, :3])  # normals go by the inverse transpose
        for k, p in enumerate(gl["meshes"][node["mesh"]]["primitives"]):
            at = p["attributes"]
            idx = acc(p["indices"]).astype(int).ravel()
            mat = gl["materials"][p["material"]]["name"] if "material" in p else ""
            normals = acc(at["NORMAL"])[idx].reshape(-1, 3, 3).mean(axis=1) @ turn
            normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            meshes[(node["name"], k)] = (mat, acc(at["TEXCOORD_1"])[idx].reshape(-1, 3, 2), normals,
                                         (acc(at["POSITION"])[idx] @ m[:3, :3].T + m[:3, 3]).reshape(-1, 3, 3))
    png = np.asarray(Image.open(folder / "png/whole-mill_lightmap_desktop.png").convert("RGB"), np.int16)
    return man, meshes, png


def swatch(tri):  # glTF's v runs down: Blender's [0, 0.006]^2 corner is bottom-left of the image
    return (tri[..., 0].max(axis=1) <= 0.0065) & (tri[..., 1].min(axis=1) >= 0.9935)


def main() -> int:
    off_man, off, a = read(Path(sys.argv[1]))
    on_man, on, b = read(Path(sys.argv[2]))
    ok = True
    scales = off_man["lightmap"]["hdr_scale"], on_man["lightmap"]["hdr_scale"]
    print(f"HDR scale: {scales[0]} without, {scales[1]} with")
    ok &= scales[0] == scales[1]

    size = a.shape[0]
    used = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(used)
    added = Image.new("L", (size, size), 0)
    drawn_new = ImageDraw.Draw(added)
    moved = wrong = total = 0
    assert off.keys() == on.keys(), "the two bakes export different meshes"
    for key, (_, uv, _, _) in off.items():
        uv2 = on[key][1]
        assert uv.shape == uv2.shape, key
        dead = swatch(uv)
        differs = np.abs(uv - uv2).max(axis=(1, 2)) > 1e-6
        moved += int(differs.sum())
        wrong += int((differs & ~dead).sum())
        total += len(uv)
        for t in uv[~dead]:
            draw.polygon([(float(u) * size, float(v) * size) for u, v in t], fill=255, outline=255)
        for t in uv2[differs]:
            drawn_new.polygon([(float(u) * size, float(v) * size) for u, v in t], fill=255, outline=255)
    print(f"triangles: {total:,}; lightmap UVs moved on {moved:,}, of which {wrong} were not in the flat-fill swatch before")
    ok &= wrong == 0 and moved > 0

    near = np.asarray(used.filter(ImageFilter.MaxFilter(11))) > 0
    diff = np.abs(a - b).max(axis=2)
    print(f"texels on or within 5 of an island packed without the flag: {int(near.sum()):,}; max difference {int(diff[near].max())} "
          f"(elsewhere in the atlas {int((diff[~near] > 0).sum()):,} texels differ: the new charts)")
    ok &= int(diff[near].max()) == 0
    # a new chart's texels, its gutter, and the rounding of a triangle's edge
    at_new = np.asarray(added.filter(ImageFilter.MaxFilter(2 * (GUTTER + 2) + 1))) > 0
    stray = int((diff[~at_new] > 0).sum())
    print(f"texels differing more than {GUTTER + 2} from every new chart: {stray:,}")
    ok &= stray == 0

    def lin(img):
        s = img / 255.0
        return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)

    luma = np.array([0.2126, 0.7152, 0.0722])
    maps = [(lin(a.astype(float)) @ luma) * scales[0], (lin(b.astype(float)) @ luma) * scales[1]]
    rng = np.random.default_rng(1)

    shed = np.median(np.concatenate([pos.reshape(-1, 3) for (node, _), (_, _, _, pos) in off.items() if node == "part:shed"]), axis=0)

    def outward(name):
        """A door's or window's own wall: the way its frame is thinnest, pointed away from the shed's middle."""
        pts = np.concatenate([pos.reshape(-1, 3) for (node, _), (_, _, _, pos) in off.items() if node == name])
        axis = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)[2][-1]
        return axis if axis @ (pts.mean(axis=0) - shed) >= 0 else -axis

    def light(meshes, img, name, mats, facing):
        tris, areas = [], []
        for (node, _), (mat, uv, nrm, pos) in meshes.items():
            if node != name or mat not in mats:
                continue
            front = nrm @ facing > 0.7
            area = np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1) / 2
            tris.append(uv[front])
            areas.append(area[front])
        if not tris or not len(np.concatenate(tris)):
            return None
        tris, areas = np.concatenate(tris), np.concatenate(areas)
        pick = rng.choice(len(tris), 4000, p=areas / areas.sum())
        r = rng.random((4000, 2))
        r[r.sum(axis=1) > 1] = 1 - r[r.sum(axis=1) > 1]
        q = tris[pick, 0] + (tris[pick, 1] - tris[pick, 0]) * r[:, :1] + (tris[pick, 2] - tris[pick, 0]) * r[:, 1:]
        v = img[np.clip((q[:, 1] * size).astype(int), 0, size - 1), np.clip((q[:, 0] * size).astype(int), 0, size - 1)]
        return float(np.median(v)), float((np.abs(v - 0.06) < 0.003).mean())

    print("\nlight on the faces shown (crane: south, toward the water; doors and windows: their outer face), median linear and")
    print("the share still at the 0.06 fill:")
    south = np.array([0.0, 0.0, 1.0])  # glTF +z
    rows = [("crane post and base (white)", "part:crane", {"mat_ext_rail_white"}, south), ("crane timbers (green)", "part:crane", {"mat_ext_zaans_green"}, south),
            ("crane's DE KAT board", "part:crane", {"mat_ext_dekat_sign"}, south)]
    for name in sorted({k[0] for k in off if k[0].startswith(("obj:door-shed", "obj:window-shed"))}):
        rows.append((f"{name[4:]} frame (white)", name, {"mat_ext_rail_white"}, outward(name)))
    dark = []
    for label, name, mats, facing in rows:
        before, after = light(off, maps[0], name, mats, facing), light(on, maps[1], name, mats, facing)
        if before is None:
            print(f"  {label:36s} no such faces")
            continue
        print(f"  {label:36s} without {before[0]:.3f} ({before[1]:4.0%})   with {after[0]:.3f} ({after[1]:4.0%})")
        if after[1] > 0.10:
            dark.append(label)
    print(f"more than a tenth still at the fill with the flag: {', '.join(dark) or 'none'}")
    ok &= not dark
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
