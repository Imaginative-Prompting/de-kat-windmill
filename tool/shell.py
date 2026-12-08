"""Turn fitted wall/opening plans (`geometry`) into a watertight, zero-clash glTF 2.0 starter 3D room shell."""
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ingest import config_digest, digest, write_report
from world import check_metric_certified

# Okabe-Ito colour-blind-safe palette (RGB).
OI_DARK_BLUE = (0, 114, 178)
OI_SKY = (86, 180, 233)
OI_ORANGE = (230, 159, 0)
OI_VERMILION = (213, 94, 0)
OI_GREEN = (0, 158, 115)
OI_PURPLE = (204, 121, 167)


def b2g_vec(v):
    """Convert Blender Z-up (x, y, z) to glTF Y-up (x, z, -y) — det = +1 proper rotation."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[0], arr[2], -arr[1]], dtype=np.float64)
    return np.column_stack([arr[:, 0], arr[:, 2], -arr[:, 1]])


def _convex_hull_2d(points):
    """Andrew's monotone chain returning strictly CCW 2D convex hull vertices (N, 2)."""
    pts = sorted({(round(float(p[0]), 6), round(float(p[1]), 6)) for p in points})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _signed_area_2d(poly):
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(poly):
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) >= 3 and _signed_area_2d(poly) < 0:
        return poly[::-1].copy()
    return poly


def _ear_clip_2d(poly):
    """Triangulate a simple CCW 2D polygon into triangle index triples [(i, j, k), ...]."""
    poly = _ensure_ccw(poly)
    n = len(poly)
    if n < 3:
        return []
    idxs = list(range(n))
    tris = []

    def point_in_tri(p, a, b, c):
        v0 = c - a
        v1 = b - a
        v2 = p - a
        d00 = float(v0 @ v0)
        d01 = float(v0 @ v1)
        d02 = float(v0 @ v2)
        d11 = float(v1 @ v1)
        d12 = float(v1 @ v2)
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-12:
            return False
        inv = 1.0 / denom
        u = (d11 * d02 - d01 * d12) * inv
        v = (d00 * d12 - d01 * d02) * inv
        return (u >= -1e-9) and (v >= -1e-9) and (u + v <= 1.0 + 1e-9)

    guard = n * n + 10
    while len(idxs) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(idxs)
        for k in range(m):
            i0 = idxs[(k - 1) % m]
            i1 = idxs[k]
            i2 = idxs[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            blocked = False
            for j in idxs:
                if j in (i0, i1, i2):
                    continue
                if point_in_tri(poly[j], a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((i0, i1, i2))
                idxs.pop(k)
                ear_found = True
                break
        if not ear_found:
            break
    if len(idxs) == 3:
        tris.append((idxs[0], idxs[1], idxs[2]))
    return tris


def _clip_poly_halfplane(poly, a, b, c):
    """Clip 2D polygon against half-plane a*x + b*y + c >= 0 (Sutherland-Hodgman)."""
    if not poly:
        return []
    out = []
    n = len(poly)
    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        d0 = a * p0[0] + b * p0[1] + c
        d1 = a * p1[0] + b * p1[1] + c
        in0 = d0 >= -1e-12
        in1 = d1 >= -1e-12
        if in0 and in1:
            out.append(p1)
        elif in0 and not in1:
            t = d0 / (d0 - d1)
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
        elif not in0 and in1:
            t = d0 / (d0 - d1)
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
            out.append(p1)
    return out


def _subtract_interval(intervals, cut0, cut1):
    """Subtract [cut0, cut1] from a list of sorted disjoint intervals [(a, b), ...]."""
    if cut1 <= cut0:
        return intervals
    out = []
    for a, b in intervals:
        if cut1 <= a or cut0 >= b:
            out.append((a, b))
        else:
            if a < cut0:
                out.append((a, cut0))
            if cut1 < b:
                out.append((cut1, b))
    return out


def _rect_poly_2d(e0, td, nv, s0, s1, n0, n1):
    """Return 4 CCW corner tuples of an oriented 2D rectangle in XY."""
    pts = [
        e0 + s0 * td + n0 * nv,
        e0 + s1 * td + n0 * nv,
        e0 + s1 * td + n1 * nv,
        e0 + s0 * td + n1 * nv,
    ]
    poly = _ensure_ccw(np.asarray(pts, dtype=np.float64))
    return [(float(p[0]), float(p[1])) for p in poly]


def _poly2d_overlap_depth(poly_a, poly_b):
    """2D Separating Axis Theorem: return penetration depth (> 0 if overlapping, <= 0 if separated)."""
    pa = np.asarray(poly_a, dtype=np.float64)
    pb = np.asarray(poly_b, dtype=np.float64)
    min_overlap = float("inf")
    for poly in (pa, pb):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            length = float(np.linalg.norm(edge))
            if length < 1e-12:
                continue
            axis = np.array([-edge[1] / length, edge[0] / length])
            proj_a = pa @ axis
            proj_b = pb @ axis
            overlap = min(float(proj_a.max()), float(proj_b.max())) - max(float(proj_a.min()), float(proj_b.min()))
            if overlap <= 0.0:
                return overlap
            if overlap < min_overlap:
                min_overlap = overlap
    return min_overlap


def _merge_sorted_coords(vals, tol=1e-4):
    s = sorted(float(v) for v in vals)
    out = [s[0]]
    for v in s[1:]:
        if v - out[-1] > tol:
            out.append(v)
        else:
            out[-1] = 0.5 * (out[-1] + v)
    return out


class MeshBuilder:
    """Accumulates flat-shaded triangles in Blender Z-up metres with outward CCW winding and metric UVs."""

    def __init__(self):
        self.positions = []
        self.normals = []
        self.uvs = []
        self.indices = []

    def add_quad(self, p0, p1, p2, p3, uv0, uv1, uv2, uv3, desired_normal):
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        p3 = np.asarray(p3, dtype=np.float64)
        dn = np.asarray(desired_normal, dtype=np.float64)
        dn = dn / np.linalg.norm(dn)
        c = np.cross(p1 - p0, p2 - p0)
        if float(np.linalg.norm(c)) < 1e-12:
            return
        if float(c @ dn) < 0.0:
            p1, p3 = p3, p1
            uv1, uv3 = uv3, uv1
        base = len(self.positions)
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)):
            self.positions.append(p)
            self.normals.append(dn)
            self.uvs.append(uv)
        self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_tri(self, p0, p1, p2, uv0, uv1, uv2, desired_normal):
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        dn = np.asarray(desired_normal, dtype=np.float64)
        dn = dn / np.linalg.norm(dn)
        c = np.cross(p1 - p0, p2 - p0)
        if float(np.linalg.norm(c)) < 1e-12:
            return
        if float(c @ dn) < 0.0:
            p1, p2 = p2, p1
            uv1, uv2 = uv2, uv1
        base = len(self.positions)
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2)):
            self.positions.append(p)
            self.normals.append(dn)
            self.uvs.append(uv)
        self.indices.extend([base, base + 1, base + 2])

    def to_arrays_blender(self):
        return (
            np.asarray(self.positions, dtype=np.float64),
            np.asarray(self.normals, dtype=np.float64),
            np.asarray(self.uvs, dtype=np.float64),
            np.asarray(self.indices, dtype=np.uint32),
        )


def build_wall_segment_mesh(e0, td, nv, s0, s1, thickness, z_bot, z_top, openings, z_ceiling_ref=None):
    """Build a watertight 2-manifold wall solid with arbitrary rectangular openings (zero T-junctions)."""
    mb = MeshBuilder()
    t3 = np.array([td[0], td[1], 0.0], dtype=np.float64)
    n3 = np.array([nv[0], nv[1], 0.0], dtype=np.float64)
    z3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_ref = z_ceiling_ref if z_ceiling_ref is not None else z_top

    # Clip openings strictly inside [s0, s1] x [z_bot, z_top].
    clipped_ops = []
    for op in openings:
        os0 = max(s0, float(op["s0"]))
        os1 = min(s1, float(op["s1"]))
        oz0 = max(z_bot, float(op["z0"]))
        oz1 = min(z_top, float(op["z1"]))
        if os1 - os0 >= 0.05 and oz1 - oz0 >= 0.05:
            clipped_ops.append((os0, os1, oz0, oz1))

    s_breaks = [s0, s1]
    z_breaks = [z_bot, z_top]
    for os0, os1, oz0, oz1 in clipped_ops:
        s_breaks.extend([os0, os1])
        z_breaks.extend([oz0, oz1])
    s_grid = _merge_sorted_coords(s_breaks)
    z_grid = _merge_sorted_coords(z_breaks)
    ns = len(s_grid) - 1
    nz = len(z_grid) - 1

    solid = np.ones((ns, nz), dtype=bool)
    for i in range(ns):
        sm = 0.5 * (s_grid[i] + s_grid[i + 1])
        for j in range(nz):
            zm = 0.5 * (z_grid[j] + z_grid[j + 1])
            for os0, os1, oz0, oz1 in clipped_ops:
                if os0 < sm < os1 and oz0 < zm < oz1:
                    solid[i, j] = False
                    break

    def pt(s, n_off, z):
        xy = e0 + s * td + n_off * nv
        return np.array([xy[0], xy[1], z], dtype=np.float64)

    for i in range(ns):
        sa, sb = s_grid[i], s_grid[i + 1]
        if sb - sa < 1e-5:
            continue
        for j in range(nz):
            if not solid[i, j]:
                continue
            za, zb = z_grid[j], z_grid[j + 1]
            if zb - za < 1e-5:
                continue

            # Front interior face (n = 0, normal +nv) — metric UVs (u = s - s0, v = z_ref - z).
            mb.add_quad(
                pt(sa, 0.0, za), pt(sb, 0.0, za), pt(sb, 0.0, zb), pt(sa, 0.0, zb),
                (sa - s0, z_ref - za), (sb - s0, z_ref - za), (sb - s0, z_ref - zb), (sa - s0, z_ref - zb),
                n3,
            )
            # Back exterior face (n = -thickness, normal -nv).
            mb.add_quad(
                pt(sb, -thickness, za), pt(sa, -thickness, za), pt(sa, -thickness, zb), pt(sb, -thickness, zb),
                (sb - s0, z_ref - za), (sa - s0, z_ref - za), (sa - s0, z_ref - zb), (sb - s0, z_ref - zb),
                -n3,
            )
            # Left vertical boundary or opening jamb (normal -td).
            if i == 0 or not solid[i - 1, j]:
                mb.add_quad(
                    pt(sa, -thickness, za), pt(sa, 0.0, za), pt(sa, 0.0, zb), pt(sa, -thickness, zb),
                    (0.0, z_ref - za), (thickness, z_ref - za), (thickness, z_ref - zb), (0.0, z_ref - zb),
                    -t3,
                )
            # Right vertical boundary or opening jamb (normal +td).
            if i == ns - 1 or not solid[i + 1, j]:
                mb.add_quad(
                    pt(sb, 0.0, za), pt(sb, -thickness, za), pt(sb, -thickness, zb), pt(sb, 0.0, zb),
                    (0.0, z_ref - za), (thickness, z_ref - za), (thickness, z_ref - zb), (0.0, z_ref - zb),
                    t3,
                )
            # Bottom boundary or opening lintel soffit (normal -z).
            if j == 0 or not solid[i, j - 1]:
                mb.add_quad(
                    pt(sa, -thickness, za), pt(sb, -thickness, za), pt(sb, 0.0, za), pt(sa, 0.0, za),
                    (sa - s0, 0.0), (sb - s0, 0.0), (sb - s0, thickness), (sa - s0, thickness),
                    -z3,
                )
            # Top boundary or window sill (normal +z).
            if j == nz - 1 or not solid[i, j + 1]:
                mb.add_quad(
                    pt(sa, 0.0, zb), pt(sb, 0.0, zb), pt(sb, -thickness, zb), pt(sa, -thickness, zb),
                    (sa - s0, 0.0), (sb - s0, 0.0), (sb - s0, thickness), (sa - s0, thickness),
                    z3,
                )

    return mb


def build_extruded_slab_mesh(poly_xy, z_bot, z_top):
    """Build a watertight extruded slab from a simple 2D polygon (CCW) over [z_bot, z_top]."""
    poly = _ensure_ccw(poly_xy)
    tris = _ear_clip_2d(poly)
    if not tris:
        raise ValueError("Cannot triangulate degenerate slab polygon")
    mb = MeshBuilder()
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_dn = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x0, y0 = float(poly[:, 0].min()), float(poly[:, 1].min())

    for i0, i1, i2 in tris:
        a, b, c = poly[i0], poly[i1], poly[i2]
        # Top face (+Z)
        mb.add_tri(
            (a[0], a[1], z_top), (b[0], b[1], z_top), (c[0], c[1], z_top),
            (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0), (c[0] - x0, c[1] - y0),
            z_up,
        )
        # Bottom face (-Z)
        mb.add_tri(
            (a[0], a[1], z_bot), (c[0], c[1], z_bot), (b[0], b[1], z_bot),
            (a[0] - x0, a[1] - y0), (c[0] - x0, c[1] - y0), (b[0] - x0, b[1] - y0),
            z_dn,
        )

    # Outer rim faces (outward normal for CCW polygon is (dy, -dx, 0)).
    n = len(poly)
    perim = 0.0
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        edge = b - a
        elen = float(np.linalg.norm(edge))
        if elen < 1e-6:
            continue
        out_n = np.array([edge[1] / elen, -edge[0] / elen, 0.0], dtype=np.float64)
        mb.add_quad(
            (a[0], a[1], z_bot), (b[0], b[1], z_bot), (b[0], b[1], z_top), (a[0], a[1], z_top),
            (perim, 0.0), (perim + elen, 0.0), (perim + elen, z_top - z_bot), (perim, z_top - z_bot),
            out_n,
        )
        perim += elen
    return mb


def write_glb(out_path, mesh_specs, anchor_nodes, materials, asset_extras):
    """Write a standards-compliant glTF 2.0 binary (.glb) from Blender Z-up meshes (converted to glTF Y-up)."""
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    meshes = []
    nodes = []

    def append_bytes(data, target=None):
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    for ms in mesh_specs:
        pos_b, nrm_b, uvs, idx = ms["arrays"]
        pos_g = b2g_vec(pos_b).astype(np.float32)
        nrm_g = b2g_vec(nrm_b).astype(np.float32)
        uv_f = np.asarray(uvs, dtype=np.float32)
        idx_u = np.asarray(idx, dtype=np.uint32)

        bv_pos = append_bytes(pos_g.tobytes(), target=34962)
        bv_nrm = append_bytes(nrm_g.tobytes(), target=34962)
        bv_uv = append_bytes(uv_f.tobytes(), target=34962)
        bv_idx = append_bytes(idx_u.tobytes(), target=34963)

        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos, "componentType": 5126, "count": int(len(pos_g)), "type": "VEC3",
            "min": [float(v) for v in pos_g.min(axis=0)],
            "max": [float(v) for v in pos_g.max(axis=0)],
        })
        acc_nrm = len(accessors)
        accessors.append({
            "bufferView": bv_nrm, "componentType": 5126, "count": int(len(nrm_g)), "type": "VEC3",
        })
        acc_uv = len(accessors)
        accessors.append({
            "bufferView": bv_uv, "componentType": 5126, "count": int(len(uv_f)), "type": "VEC2",
        })
        acc_idx = len(accessors)
        accessors.append({
            "bufferView": bv_idx, "componentType": 5125, "count": int(len(idx_u)), "type": "SCALAR",
            "min": [int(idx_u.min())], "max": [int(idx_u.max())],
        })

        mesh_idx = len(meshes)
        meshes.append({
            "name": ms["name"],
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                "indices": acc_idx,
                "material": ms["material_idx"],
            }],
        })
        node = {"name": ms["name"], "mesh": mesh_idx}
        if ms.get("extras"):
            node["extras"] = ms["extras"]
        nodes.append(node)

    for anc in anchor_nodes:
        t_gl = b2g_vec(anc["pos_blender"])
        node = {
            "name": anc["name"],
            "translation": [round(float(t_gl[0]), 5), round(float(t_gl[1]), 5), round(float(t_gl[2]), 5)],
        }
        if anc.get("extras"):
            node["extras"] = anc["extras"]
        nodes.append(node)

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "capture-tool shell v1", "extras": asset_extras},
        "scene": 0,
        "scenes": [{"name": "starter-shell", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_json = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk_bin = struct.pack("<II", len(bin_chunks), 0x004E4942) + bytes(bin_chunks)
    out_path.write_bytes(header + chunk_json + chunk_bin)
    return total_len


def _load_glb_meshes(glb_path):
    """Parse a GLB v2 file and return (gltf_doc, {node_name: (pos_gl, nrm_gl, uv, idx)})."""
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        raise ValueError("GLB file too short")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        raise ValueError(f"Invalid GLB header: magic={magic} ver={version} len={total_len}/{len(raw)}")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    if jtype != 0x4E4F534A:
        raise ValueError("Missing JSON chunk in GLB")
    doc = json.loads(raw[20:20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, boff)
    if btype != 0x004E4942:
        raise ValueError("Missing BIN chunk in GLB")
    bin_buf = raw[boff + 8:boff + 8 + blen]

    def read_acc(ai):
        acc = doc["accessors"][ai]
        bv = doc["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ctype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc["componentType"]]
        comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(bin_buf, dtype=ctype, count=acc["count"] * comp, offset=off)
        return arr.reshape(acc["count"], comp) if comp > 1 else arr

    out = {}
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        prim = doc["meshes"][node["mesh"]]["primitives"][0]
        attrs = prim["attributes"]
        out[node["name"]] = (
            read_acc(attrs["POSITION"]).astype(np.float64),
            read_acc(attrs["NORMAL"]).astype(np.float64),
            read_acc(attrs["TEXCOORD_0"]).astype(np.float64),
            read_acc(prim["indices"]).astype(np.uint32),
        )
    return doc, out


def _ray_hits_mesh_blender(orig, rd, pos_b, idx, max_t=1.0):
    """Moller-Trumbore ray-triangle hit test along [0, max_t] in Blender Z-up coordinates."""
    tris = idx.reshape(-1, 3)
    v0 = pos_b[tris[:, 0]]
    v1 = pos_b[tris[:, 1]]
    v2 = pos_b[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(np.broadcast_to(rd, e2.shape), e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not valid.any():
        return 0
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = orig[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not valid.any():
        return 0
    q = np.cross(s, e1)
    v = f * np.einsum("ij,j->i", q, rd)
    valid &= (v >= 0.0) & (u + v <= 1.0)
    if not valid.any():
        return 0
    t = f * np.einsum("ij,ij->i", e2, q)
    hits = valid & (t > 1e-5) & (t < max_t)
    return int(hits.sum())


def verify_shell_glb(glb_path, solid_records, wall_plane_checks, opening_aperture_checks):
    """Independently re-read shell.glb and verify manifold topology, volumes, zero overlap, planes & openings."""
    doc, meshes = _load_glb_meshes(glb_path)
    mesh_reports = {}
    total_tris = 0
    total_verts = 0
    non_manifold_edges = 0
    degenerate_tris = 0
    flipped_normals = 0
    non_positive_volumes = 0

    for name, (pos_g, nrm_g, uv, idx) in meshes.items():
        tris = idx.reshape(-1, 3)
        total_tris += len(tris)
        total_verts += len(pos_g)
        if not (np.isfinite(pos_g).all() and np.isfinite(nrm_g).all() and np.isfinite(uv).all()):
            raise ValueError(f"{name}: non-finite vertex attributes in GLB")
        v0, v1, v2 = pos_g[tris[:, 0]], pos_g[tris[:, 1]], pos_g[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        deg = int((areas <= 1e-9).sum())
        degenerate_tris += deg
        tri_n = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        v_n = nrm_g[tris[:, 0]]
        flip = int((np.einsum("ij,ij->i", tri_n, v_n) < 0.99).sum())
        flipped_normals += flip
        vol = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)
        if vol <= 0.0:
            non_positive_volumes += 1

        # Quantized half-edge check at 0.1 mm resolution: every directed edge (a, b) must pair 1:1 with (b, a).
        qpts = [tuple(int(round(c * 10000.0)) for c in p) for p in pos_g]
        directed = {}
        for a, b, c in tris:
            qa, qb, qc = qpts[a], qpts[b], qpts[c]
            for u, v in ((qa, qb), (qb, qc), (qc, qa)):
                directed[(u, v)] = directed.get((u, v), 0) + 1
        bad_edges = sum(1 for (u, v), cnt in directed.items() if cnt != 1 or directed.get((v, u), 0) != 1)
        non_manifold_edges += bad_edges
        mesh_reports[name] = dict(
            triangles=int(len(tris)),
            vertices=int(len(pos_g)),
            volume_m3=round(vol, 4),
            watertight=bool(bad_edges == 0 and deg == 0 and flip == 0 and vol > 0),
            non_manifold_edges=bad_edges,
        )

    # Pairwise 3D SAT overlap check across all emitted solid prisms (walls, cabinets, floor, ceiling).
    overlaps = []
    for i in range(len(solid_records)):
        a = solid_records[i]
        for j in range(i + 1, len(solid_records)):
            b = solid_records[j]
            z_ov = min(a["z_top"], b["z_top"]) - max(a["z_bot"], b["z_bot"])
            if z_ov <= 1e-5:
                continue
            xy_ov = _poly2d_overlap_depth(a["poly_xy"], b["poly_xy"])
            if xy_ov > 1e-4:
                overlaps.append(dict(
                    a=a["name"], b=b["name"],
                    xy_overlap_mm=round(xy_ov * 1000.0, 2),
                    z_overlap_mm=round(z_ov * 1000.0, 2),
                ))

    # Plane alignment check: interior face vertices of each wall vs plan.json plane.
    max_plane_err_mm = 0.0
    for chk in wall_plane_checks:
        pos_g, nrm_g, _, _ = meshes[chk["name"]]
        # Convert glTF back to Blender Z-up: (x, -z, y)
        pos_b = np.column_stack([pos_g[:, 0], -pos_g[:, 2], pos_g[:, 1]])
        nrm_b = np.column_stack([nrm_g[:, 0], -nrm_g[:, 2], nrm_g[:, 1]])
        nv = np.asarray(chk["inward_normal"], dtype=np.float64)
        nv3 = np.array([nv[0], nv[1], 0.0])
        interior = (nrm_b @ nv3) > 0.99
        if interior.any():
            resid = np.abs(pos_b[interior, :2] @ nv - chk["plane_offset_m"])
            max_plane_err_mm = max(max_plane_err_mm, float(resid.max()) * 1000.0)

    # Opening aperture clearance check: perpendicular ray through opening center must hit 0 triangles on host wall.
    blocked_openings = []
    for ochk in opening_aperture_checks:
        pos_g, _, _, idx = meshes[ochk["host_mesh"]]
        pos_b = np.column_stack([pos_g[:, 0], -pos_g[:, 2], pos_g[:, 1]])
        nv = np.asarray(ochk["inward_normal"], dtype=np.float64)
        rd = np.array([-nv[0], -nv[1], 0.0], dtype=np.float64)
        orig = np.asarray(ochk["center_xyz"], dtype=np.float64) - 0.5 * rd
        hits = _ray_hits_mesh_blender(orig, rd, pos_b, idx, max_t=1.0)
        if hits > 0:
            blocked_openings.append(dict(id=ochk["id"], host_mesh=ochk["host_mesh"], hits=hits))

    passed = (
        non_manifold_edges == 0
        and degenerate_tris == 0
        and flipped_normals == 0
        and non_positive_volumes == 0
        and len(overlaps) == 0
        and max_plane_err_mm <= 1.0
        and len(blocked_openings) == 0
    )
    return dict(
        verdict="pass" if passed else "fail",
        glb_nodes=len(doc.get("nodes", [])),
        glb_meshes=len(meshes),
        total_triangles=total_tris,
        total_vertices=total_verts,
        non_manifold_edges=non_manifold_edges,
        degenerate_triangles=degenerate_tris,
        flipped_normals=flipped_normals,
        non_positive_volumes=non_positive_volumes,
        solid_overlaps=overlaps,
        max_interior_plane_error_mm=round(max_plane_err_mm, 3),
        openings_aperture_checked=len(opening_aperture_checks),
        blocked_openings=blocked_openings,
        meshes=mesh_reports,
    )


def _rasterize_zbuf(panel_rgb, zbuf, p0, p1, p2, d0, d1, d2, fill_rgb, edge_rgb, skip_edge=None):
    """Exact per-pixel barycentric Z-buffer triangle rasterizer with crisp Z-buffered outer edges."""
    ph, pw = zbuf.shape
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(area) < 0.5:
        return
    if area < 0:
        x1, y1, d1, x2, y2, d2 = x2, y2, d2, x1, y1, d1
        area = -area
        if skip_edge == 1:
            skip_edge = 2
        elif skip_edge == 2:
            skip_edge = 1
    xmin = max(0, int(math.floor(min(x0, x1, x2))))
    xmax = min(pw - 1, int(math.ceil(max(x0, x1, x2))))
    ymin = max(0, int(math.floor(min(y0, y1, y2))))
    ymax = min(ph - 1, int(math.ceil(max(y0, y1, y2))))
    if xmin > xmax or ymin > ymax:
        return
    xs = np.arange(xmin, xmax + 1, dtype=np.float32) + 0.5
    ys = np.arange(ymin, ymax + 1, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    # Edge functions (positive inside CCW screen triangle; note image Y is down).
    e0 = (x2 - x1) * (gy - y1) - (y2 - y1) * (gx - x1)  # opposite v0 (edge v1-v2)
    e1 = (x0 - x2) * (gy - y2) - (y0 - y2) * (gx - x2)  # opposite v1 (edge v2-v0)
    e2 = (x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)  # opposite v2 (edge v0-v1)
    inside = (e0 >= -1e-4) & (e1 >= -1e-4) & (e2 >= -1e-4)
    if not inside.any():
        return
    inv_a = 1.0 / area
    z_pix = (e0 * d0 + e1 * d1 + e2 * d2) * inv_a
    sub_z = zbuf[ymin:ymax + 1, xmin:xmax + 1]
    vis = inside & (z_pix > sub_z)
    if not vis.any():
        return
    sub_z[vis] = z_pix[vis]
    sub_img = panel_rgb[ymin:ymax + 1, xmin:xmax + 1]
    sub_img[vis] = fill_rgb
    # Draw crisp 1.1px Z-buffered outline on non-diagonal edges.
    l0 = max(math.hypot(x2 - x1, y2 - y1), 1.0)
    l1 = max(math.hypot(x0 - x2, y0 - y2), 1.0)
    l2 = max(math.hypot(x1 - x0, y1 - y0), 1.0)
    on_edge = np.zeros_like(vis)
    if skip_edge != 0:
        on_edge |= (e0 / l0) < 1.1
    if skip_edge != 1:
        on_edge |= (e1 / l1) < 1.1
    if skip_edge != 2:
        on_edge |= (e2 / l2) < 1.1
    sub_img[vis & on_edge] = edge_rgb


def render_shell_preview_png(out_path, floor_id, floor_poly, wall_solids, cabinet_solids,
                             corners, openings_cut, mesh_specs, z_floor, z_ceiling):
    """Render an Okabe-Ito 2-panel preview PNG: Left = Top-Down Plan, Right = Z-Buffered 3D Isometric Cutaway."""
    W, H = 1600, 840
    im = Image.new("RGB", (W, H), (248, 249, 251))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 12)
        title_font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    except OSError:
        font = title_font = ImageFont.load_default()

    # --- Left Panel: Top-Down Plan (x in [0, 790], y in [55, 810]) ---
    all_xy = []
    if floor_poly is not None and len(floor_poly):
        all_xy.append(np.asarray(floor_poly, dtype=np.float64))
    for rec in wall_solids + cabinet_solids:
        all_xy.append(np.asarray(rec["poly_xy"], dtype=np.float64))
    cat = np.vstack(all_xy) if all_xy else np.array([[-2.0, -2.0], [2.0, 2.0]])
    xmin, ymin = cat.min(axis=0) - 0.8
    xmax, ymax = cat.max(axis=0) + 0.8
    span = max(float(xmax - xmin), float(ymax - ymin), 2.0)
    pad = 58
    panel_w, panel_h = 780, 760
    scale = min(panel_w - 2 * pad, panel_h - 2 * pad) / span
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ox_l, oy_l = 395.0, 445.0

    def to_plan(xy):
        return (int(round(ox_l + (xy[0] - cx) * scale)), int(round(oy_l - (xy[1] - cy) * scale)))

    def put_plan_label(px, py, text, col):
        tw = len(text) * 7 + 6
        lx = px - tw - 4 if px + tw > 785 else px + 6
        draw.text((max(12, min(lx, 785 - tw)), max(56, min(py, 780))), text, fill=col, font=font)

    # 1 m grid on plan
    for gx in range(int(math.floor(xmin)), int(math.ceil(xmax)) + 1):
        p0, p1 = to_plan((gx, ymin)), to_plan((gx, ymax))
        if 20 <= p0[0] <= 775:
            draw.line([p0, p1], fill=(228, 232, 238), width=1)
            draw.text((p0[0] + 2, 792), f"{gx}m", fill=(110, 118, 130), font=font)
    for gy in range(int(math.floor(ymin)), int(math.ceil(ymax)) + 1):
        p0, p1 = to_plan((xmin, gy)), to_plan((xmax, gy))
        if 65 <= p0[1] <= 785:
            draw.line([p0, p1], fill=(228, 232, 238), width=1)
            draw.text((8, p0[1] - 7), f"{gy}m", fill=(110, 118, 130), font=font)

    if floor_poly is not None and len(floor_poly) >= 3:
        draw.polygon([to_plan(p) for p in floor_poly], fill=(235, 240, 246), outline=(170, 182, 198))

    for rec in wall_solids:
        pts_px = [to_plan(p) for p in rec["poly_xy"]]
        draw.polygon(pts_px, fill=(190, 218, 238), outline=OI_DARK_BLUE)
        mid = np.mean(np.asarray(rec["poly_xy"]), axis=0)
        mp = to_plan(mid)
        put_plan_label(mp[0] - 24, mp[1] - 6, rec["short_id"], (10, 62, 102))

    for rec in cabinet_solids:
        pts_px = [to_plan(p) for p in rec["poly_xy"]]
        draw.polygon(pts_px, fill=(247, 219, 165), outline=OI_ORANGE)
        mid = np.mean(np.asarray(rec["poly_xy"]), axis=0)
        mp = to_plan(mid)
        put_plan_label(mp[0] - 24, mp[1] - 6, rec["short_id"], (138, 86, 0))

    for op in openings_cut:
        col = OI_VERMILION if op["kind"] == "door" else OI_GREEN
        p0, p1 = to_plan(op["span_xy"][0]), to_plan(op["span_xy"][1])
        draw.line([p0, p1], fill=col, width=7)
        pc = to_plan(op["center_xy"])
        put_plan_label(pc[0], pc[1] - 6, f"{op['id']} ({op['width_m']:.2f}m)", col)

    for c in corners:
        pc = to_plan(c["xy_m"])
        draw.ellipse([pc[0] - 4, pc[1] - 4, pc[0] + 4, pc[1] + 4], outline=OI_PURPLE, width=2)

    # --- Right Panel: Exact Z-Buffered 3D Isometric Cutaway (x in [806, 1590], y in [54, 796]) ---
    az = math.radians(-38.0)
    el = math.radians(30.0)
    cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    right = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
    up = np.cross(cam_dir, right)
    up = up / np.linalg.norm(up)
    light_dir = np.array([0.42, -0.52, 0.74], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    center3 = np.array([cx, cy, 0.5 * (z_floor + z_ceiling)], dtype=np.float64)
    palette_by_mat = {
        0: (np.array([155.0, 198.0, 228.0]), np.array([34, 74, 108], dtype=np.uint8)),
        1: (np.array([235.0, 182.0, 92.0]), np.array([136, 86, 12], dtype=np.uint8)),
        2: (np.array([212.0, 218.0, 226.0]), np.array([156, 164, 174], dtype=np.uint8)),
        3: (np.array([230.0, 232.0, 236.0]), np.array([170, 174, 180], dtype=np.uint8)),
    }

    rx0, ry0, rw, rh = 806, 54, 784, 742
    all_proj_u, all_proj_v = [], []
    mesh_proj = []
    for ms in mesh_specs:
        if ms["name"] == "part:shell-ceiling":
            continue
        pos_b, nrm_b, _, idx = ms["arrays"]
        rel = pos_b - center3[None, :]
        pu = rel @ right
        pv = rel @ up
        pd = rel @ cam_dir
        all_proj_u.append(pu)
        all_proj_v.append(pv)
        mesh_proj.append((ms, pu, pv, pd, nrm_b, idx))

    if all_proj_u:
        ua = np.concatenate(all_proj_u)
        va = np.concatenate(all_proj_v)
        umin, umax = float(ua.min()), float(ua.max())
        vmin, vmax = float(va.min()), float(va.max())
        iso_span = max(umax - umin, vmax - vmin, 2.0)
        iso_scale = min(rw - 56, rh - 56) / iso_span
        uc, vc = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
        panel_rgb = np.full((rh, rw, 3), [248, 249, 251], dtype=np.uint8)
        zbuf = np.full((rh, rw), -1e9, dtype=np.float32)

        for ms, pu, pv, pd, nrm_b, idx in mesh_proj:
            base_col, edge_rgb = palette_by_mat.get(
                ms["material_idx"], (np.array([180.0, 190.0, 200.0]), np.array([90, 95, 105], dtype=np.uint8)),
            )
            sx = rw * 0.5 + (pu - uc) * iso_scale
            sy = rh * 0.5 - (pv - vc) * iso_scale
            tris = idx.reshape(-1, 3)
            is_slab = ms["name"] in ("part:shell-floor", "part:shell-ceiling")
            for ti, (a, b, c) in enumerate(tris):
                n = nrm_b[a]
                if float(n @ cam_dir) <= -0.05:
                    continue
                shade = 0.44 + 0.56 * max(0.0, float(n @ light_dir))
                fill_rgb = np.array([int(np.clip(round(ch * shade), 0, 255)) for ch in base_col], dtype=np.uint8)
                # Suppress quad internal diagonal (edge a-c = opposite b = skip_edge 1 on even tri,
                # edge a-b = opposite c = skip_edge 2 on odd tri in [0,1,2],[0,2,3] quads).
                if is_slab and abs(n[2]) > 0.9:
                    skip_e = None
                    e_col = fill_rgb  # clean flat floor without triangulation lines
                else:
                    skip_e = 1 if (ti % 2 == 0) else 2
                    e_col = edge_rgb
                _rasterize_zbuf(
                    panel_rgb, zbuf,
                    (float(sx[a]), float(sy[a])), (float(sx[b]), float(sy[b])), (float(sx[c]), float(sy[c])),
                    float(pd[a]), float(pd[b]), float(pd[c]),
                    fill_rgb, e_col, skip_edge=skip_e,
                )
        im.paste(Image.fromarray(panel_rgb), (rx0, ry0))

    # Divider line, headers, and legend
    draw.line([(795, 48), (795, H - 16)], fill=(205, 212, 222), width=2)
    draw.text(
        (16, 16),
        f"Starter Shell Plan: {floor_id}  |  North up  |  {len(wall_solids)} walls, {len(cabinet_solids)} cab, {len(openings_cut)} cutouts",
        fill=(25, 30, 38), font=title_font,
    )
    draw.text(
        (812, 16),
        f"3D Isometric Cutaway (Z-buffered, ceiling hidden; z = [{z_floor:.2f}, {z_ceiling:.2f}] m)",
        fill=(25, 30, 38), font=title_font,
    )
    leg_y = H - 28
    for lx, col, txt in (
        (816, OI_DARK_BLUE, "Boundary walls"),
        (976, OI_ORANGE, "Cabinet fronts"),
        (1136, OI_VERMILION, "Cut doors"),
        (1262, OI_GREEN, "Cut windows"),
        (1402, OI_PURPLE, "Corners"),
    ):
        draw.rectangle([lx, leg_y + 2, lx + 14, leg_y + 14], fill=col)
        draw.text((lx + 20, leg_y + 1), txt, fill=(40, 48, 58), font=font)

    im.save(out_path)


def _latest_geometry_plan(work, floor_id):
    candidates = sorted((work / "geometry" / floor_id).glob("run-*/plan.json"),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    if not candidates:
        raise ValueError(f"No geometry plan.json found for '{floor_id}'; run `geometry --floor {floor_id}` first")
    return candidates[0]


def run_shell_stage(cfg, root, work, floor_id, input_path=None, plan_path=None, overrides=None):
    """Build a watertight, zero-clash glTF 2.0 starter 3D room shell from a fitted `geometry` plan.json."""
    t0 = time.monotonic()
    project_dir = work.parent
    spec_path = None
    fcfg = {}
    if input_path is not None:
        spec_path = Path(input_path).resolve(strict=True)
    elif (project_dir / "shell.json").is_file():
        spec_path = (project_dir / "shell.json").resolve()
    if spec_path is not None:
        spec_doc = json.loads(spec_path.read_text())
        fcfg = dict(spec_doc.get("floors", {}).get(floor_id, spec_doc.get("defaults", {})))

    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    spec_dir = spec_path.parent if spec_path else project_dir

    # Locate fitted plan.json.
    if plan_path is not None:
        p_path = Path(plan_path).resolve(strict=True)
    elif fcfg.get("plan"):
        p_path = (spec_dir / fcfg["plan"]).resolve(strict=True)
    else:
        p_path = _latest_geometry_plan(work, floor_id)
    plan = json.loads(p_path.read_text())
    if plan.get("schema") != "capture-wall-plan-v1":
        raise ValueError(f"{p_path.name}: expected schema 'capture-wall-plan-v1', got {plan.get('schema')}")

    # Metric-certification guard on every track clip referenced by the plan.
    for tr in plan.get("tracks", []):
        if tr.get("clip"):
            check_metric_certified(work, tr["clip"], segment_id=tr.get("segment"), floor_id=floor_id)

    # Resolve parameters (CLI overrides > shell.json > defaults).
    z_floor = float(ov.get("z_floor_m", fcfg.get("z_floor_m", plan.get("z_floor_m", 0.0))))
    wall_t = float(ov.get("wall_thickness_m", fcfg.get("wall_thickness_m", 0.16)))
    slab_t = float(ov.get("slab_thickness_m", fcfg.get("slab_thickness_m", 0.14)))
    span_mode = str(ov.get("span_mode", fcfg.get("span_mode", "corner-clamped")))
    max_ext = float(ov.get("max_extrapolation_m", fcfg.get("max_extrapolation_m", 1.50)))
    max_op_resid = float(ov.get("max_opening_residual_cm", fcfg.get("max_opening_residual_cm", 25.0)))
    min_op_width = float(fcfg.get("min_opening_width_m", 0.25))
    door_h = float(fcfg.get("door_height_m", 2.05))
    win_sill = float(fcfg.get("window_sill_m", 0.95))
    win_head = float(fcfg.get("window_head_m", 2.00))
    include_cabinets = bool(ov.get("include_cabinets", fcfg.get("include_cabinets", True)))
    include_floor = bool(ov.get("include_floor", fcfg.get("include_floor", True)))
    include_ceiling = bool(ov.get("include_ceiling", fcfg.get("include_ceiling", True)))
    clearance_m = float(fcfg.get("clearance_m", 0.002))
    z_gap_m = 0.001
    min_seg_m = float(fcfg.get("min_segment_m", 0.15))

    if wall_t <= 0.01 or slab_t <= 0.01:
        raise ValueError("wall_thickness_m and slab_thickness_m must be > 0.01 m")

    plan_walls = [w for w in plan.get("walls", []) if w["id"] not in set(fcfg.get("exclude_walls", []))]
    if not plan_walls:
        raise ValueError(f"{p_path.name}: no walls available to build starter shell")

    max_obs_z = max((float(w["z_range_m"][1]) for w in plan_walls if w.get("z_range_m")), default=z_floor + 2.4)
    if "ceiling_height_m" in ov:
        ceiling_h = float(ov["ceiling_height_m"])
    elif "ceiling_height_m" in fcfg:
        ceiling_h = float(fcfg["ceiling_height_m"])
    else:
        ceiling_h = max(2.80, round((max_obs_z - z_floor + 0.25) * 20.0) / 20.0)
    if ceiling_h <= 0.5:
        raise ValueError("ceiling_height_m must be > 0.5 m")
    z_ceiling = z_floor + ceiling_h
    z_wall_bot = z_floor + z_gap_m
    z_wall_top = z_ceiling - z_gap_m

    # Prepare normalized wall frames (exact orthogonal (td, nv) anchored on fitted plane_offset_m).
    wall_by_id = {}
    for w in plan_walls:
        oe0 = np.asarray(w["observed_endpoints_xy"][0], dtype=np.float64)
        oe1 = np.asarray(w["observed_endpoints_xy"][1], dtype=np.float64)
        L = float(np.linalg.norm(oe1 - oe0))
        if L < 1e-3:
            continue
        td = (oe1 - oe0) / L
        nv_raw = np.asarray(w["inward_normal"], dtype=np.float64)
        nv = nv_raw - float(nv_raw @ td) * td
        nv /= np.linalg.norm(nv)
        # Anchor e0 strictly on fitted plane_offset_m along nv.
        d_target = float(w.get("plane_offset_m", float(nv @ oe0)))
        e0 = oe0 + (d_target - float(nv @ oe0)) * nv
        wall_by_id[w["id"]] = dict(
            raw=w, id=w["id"], role=w.get("role", "boundary"),
            e0=e0, td=td, nv=nv, length_m=L, plane_offset_m=d_target,
        )

    # Filter placed openings cleanly and associate with host walls.
    op_overrides = fcfg.get("opening_overrides") or {}
    openings_by_wall = {}
    openings_skipped = []
    for op in plan.get("openings", []):
        oid = op["id"]
        if op.get("status") != "placed":
            openings_skipped.append(dict(id=oid, kind=op.get("kind"), reason=op.get("reason", "unplaced")))
            continue
        wid = op.get("wall_id")
        if wid not in wall_by_id or wall_by_id[wid]["role"] == "cabinet-front":
            openings_skipped.append(dict(id=oid, kind=op.get("kind"), reason=f"host wall '{wid}' not a boundary wall"))
            continue
        resid = float(op.get("wall_residual_cm", 0.0))
        if resid > max_op_resid and oid not in op_overrides:
            openings_skipped.append(dict(
                id=oid, kind=op.get("kind"), wall_id=wid, wall_residual_cm=resid,
                reason=f"wall_residual_cm ({resid:.1f}) > max_opening_residual_cm ({max_op_resid:.1f})",
            ))
            continue
        s0_op, s1_op = sorted(float(v) for v in op["along_wall_m"])
        ov_op = op_overrides.get(oid) or {}
        if "along_wall_m" in ov_op:
            s0_op, s1_op = sorted(float(v) for v in ov_op["along_wall_m"])
        width_m = s1_op - s0_op
        if width_m < min_op_width:
            openings_skipped.append(dict(
                id=oid, kind=op.get("kind"), wall_id=wid, width_m=round(width_m, 3),
                reason=f"width_m ({width_m:.3f}) < min_opening_width_m ({min_op_width:.2f})",
            ))
            continue

        # Determine vertical span [z0, z1].
        obs_zr = op.get("z_range_m")
        if "z_range_m" in ov_op:
            oz0, oz1 = float(ov_op["z_range_m"][0]), float(ov_op["z_range_m"][1])
            h_src = "override"
        elif obs_zr and (float(obs_zr[1]) - float(obs_zr[0])) >= 0.35:
            oz0, oz1 = float(obs_zr[0]), float(obs_zr[1])
            if op["kind"] == "door" and (oz0 - z_floor) < 0.35:
                oz0 = z_floor
            h_src = "measured_z_range"
        elif op["kind"] == "door":
            oz0 = z_floor
            oz1 = min(z_floor + door_h, z_ceiling - 0.15)
            h_src = "default_door_height"
        else:
            oz0 = z_floor + win_sill
            oz1 = min(z_floor + win_head, z_ceiling - 0.15)
            h_src = "default_window_band"
        oz0 = max(z_floor, min(oz0, z_ceiling - 0.25))
        oz1 = max(oz0 + 0.20, min(oz1, z_ceiling - 0.08))

        openings_by_wall.setdefault(wid, []).append(dict(
            id=oid, kind=op["kind"], wall_id=wid, s0=s0_op, s1=s1_op, width_m=round(width_m, 3),
            z0=round(oz0, 3), z1=round(oz1, 3), height_source=h_src,
            wall_residual_cm=resid, width_status=op.get("width_status", "measured_span"),
            width_note=op.get("width_note"),
        ))

    # Order walls: boundary walls first (highest inliers first), then optional cabinet fronts.
    boundary_ids = sorted(
        [wid for wid, w in wall_by_id.items() if w["role"] != "cabinet-front"],
        key=lambda wid: (-int(wall_by_id[wid]["raw"].get("inliers", 0)), -wall_by_id[wid]["length_m"], wid),
    )
    cabinet_ids = sorted(
        [wid for wid, w in wall_by_id.items() if w["role"] == "cabinet-front"],
        key=lambda wid: (-int(wall_by_id[wid]["raw"].get("inliers", 0)), -wall_by_id[wid]["length_m"], wid),
    ) if include_cabinets else []

    # Compute initial spans [s_min, s_max] per boundary wall.
    corners = plan.get("corners", [])
    wall_spans = {}
    wall_overrides = fcfg.get("wall_overrides") or {}
    for wid in boundary_ids:
        w = wall_by_id[wid]
        s_lo, s_hi = 0.0, w["length_m"]
        if wid in wall_overrides and "span_m" in wall_overrides[wid]:
            s_lo, s_hi = sorted(float(v) for v in wall_overrides[wid]["span_m"])
        elif span_mode == "extended":
            es = w["raw"].get("extended_span_m") or [0.0, w["length_m"]]
            s_lo, s_hi = float(es[0]), float(es[1])
        elif span_mode == "corner-clamped":
            for c in corners:
                if wid not in c.get("walls", []):
                    continue
                xy_c = np.asarray(c["xy_m"], dtype=np.float64)
                sc = float((xy_c - w["e0"]) @ w["td"])
                ext = max(0.0, -sc, sc - w["length_m"])
                if ext <= max_ext:
                    s_lo = min(s_lo, sc)
                    s_hi = max(s_hi, sc)
            # Always extend to embrace any verified placed opening on this wall (with >= 0.18 m jamb margin).
            for op in openings_by_wall.get(wid, []):
                ext_op = max(0.0, -op["s0"], op["s1"] - w["length_m"])
                if ext_op <= max(max_ext, 5.5):
                    s_lo = min(s_lo, op["s0"] - 0.18)
                    s_hi = max(s_hi, op["s1"] + 0.18)
        wall_spans[wid] = [s_lo, s_hi]

    # Seal convex exterior corners: if wall A (higher priority) meets wall B at an endpoint corner within 0.03 m,
    # extend wall A past the corner by wall_t so the outer corner block is closed (zero hollow notch).
    rank = {wid: i for i, wid in enumerate(boundary_ids)}
    for c in corners:
        cw = c.get("walls", [])
        if len(cw) != 2 or cw[0] not in wall_spans or cw[1] not in wall_spans:
            continue
        ang = float(c.get("angle_deg", 90.0))
        if not (55.0 <= ang <= 125.0):
            continue
        wa_id, wb_id = (cw[0], cw[1]) if rank[cw[0]] < rank[cw[1]] else (cw[1], cw[0])
        wa, wb = wall_by_id[wa_id], wall_by_id[wb_id]
        xy_c = np.asarray(c["xy_m"], dtype=np.float64)
        sa = float((xy_c - wa["e0"]) @ wa["td"])
        sb = float((xy_c - wb["e0"]) @ wb["td"])
        # Both walls must actually reach this corner.
        if not (wall_spans[wa_id][0] - 0.03 <= sa <= wall_spans[wa_id][1] + 0.03):
            continue
        if not (wall_spans[wb_id][0] - 0.03 <= sb <= wall_spans[wb_id][1] + 0.03):
            continue
        # Direction into wall B's outward thickness projected along wall A's tangent.
        out_dir_a = float((-wb["nv"]) @ wa["td"])
        ext_cap = wall_t / max(abs(out_dir_a), 0.7)
        if abs(sa - wall_spans[wa_id][0]) <= 0.04 and out_dir_a < -0.5:
            wall_spans[wa_id][0] = min(wall_spans[wa_id][0], sa - ext_cap)
        elif abs(sa - wall_spans[wa_id][1]) <= 0.04 and out_dir_a > 0.5:
            wall_spans[wa_id][1] = max(wall_spans[wa_id][1], sa + ext_cap)

    # Subtract overlaps sequentially so NO two solid prisms can ever interpenetrate.
    accepted_solids = []  # list of dicts: {name, short_id, role, poly_xy, z_bot, z_top}
    mesh_specs = []
    wall_reports = []
    wall_plane_checks = []
    opening_aperture_checks = []
    openings_cut_report = []
    cut_opening_ids = set()

    def clip_against_accepted(w, init_span, thick):
        intervals = [(init_span[0], init_span[1])]
        trimmed_by = []
        for prev in accepted_solids:
            # Transform prev's exact 2D footprint into w's local (s, n) coordinates and pad once by clearance_m.
            poly_sn = [
                (float((np.array(p) - w["e0"]) @ w["td"]), float((np.array(p) - w["e0"]) @ w["nv"]))
                for p in prev["poly_xy"]
            ]
            # Clip against w's slab strip n in [-thick - clearance_m, +clearance_m].
            clipped = _clip_poly_halfplane(poly_sn, 0.0, 1.0, thick + clearance_m)
            clipped = _clip_poly_halfplane(clipped, 0.0, -1.0, clearance_m)
            if len(clipped) >= 3:
                s_vals = [p[0] for p in clipped]
                f0, f1 = min(s_vals) - clearance_m, max(s_vals) + clearance_m
                new_int = _subtract_interval(intervals, f0, f1)
                if new_int != intervals:
                    trimmed_by.append(prev["name"])
                    intervals = new_int
        kept = [(a, b) for a, b in intervals if (b - a) >= min_seg_m]
        return kept, sorted(set(trimmed_by))

    # Build boundary wall meshes.
    for wid in boundary_ids:
        w = wall_by_id[wid]
        kept_segs, trimmed_by = clip_against_accepted(w, wall_spans[wid], wall_t)
        if not kept_segs:
            continue
        w_ops = openings_by_wall.get(wid, [])
        seg_entries = []
        for seg_i, (sa, sb) in enumerate(kept_segs):
            seg_ops = []
            for op in w_ops:
                # Require opening to sit substantially inside this solid segment.
                ov0 = max(sa + 0.02, op["s0"])
                ov1 = min(sb - 0.02, op["s1"])
                if ov1 - ov0 >= min_op_width:
                    seg_ops.append(dict(op, s0=ov0, s1=ov1))
            mb = build_wall_segment_mesh(
                w["e0"], w["td"], w["nv"], sa, sb, wall_t, z_wall_bot, z_wall_top, seg_ops, z_ceiling_ref=z_ceiling,
            )
            arrs = mb.to_arrays_blender()
            if len(arrs[3]) == 0:
                continue
            node_name = f"obj:shell-{wid}" if len(kept_segs) == 1 else f"obj:shell-{wid}-seg{seg_i + 1}"
            short_id = wid if len(kept_segs) == 1 else f"{wid}.{seg_i + 1}"
            poly_xy = _rect_poly_2d(w["e0"], w["td"], w["nv"], sa, sb, -wall_t, 0.0)
            poly_pad = _rect_poly_2d(w["e0"], w["td"], w["nv"], sa - clearance_m, sb + clearance_m,
                                     -wall_t - clearance_m, clearance_m)
            rec = dict(
                name=node_name, short_id=short_id, role=w["role"],
                poly_xy=poly_xy, poly_xy_padded=poly_pad, z_bot=z_wall_bot, z_top=z_wall_top,
            )
            accepted_solids.append(rec)
            mesh_specs.append(dict(
                name=node_name, material_idx=0, arrays=arrs,
                extras=dict(
                    source_wall_id=wid, role=w["role"],
                    source=w["raw"].get("source", "cloud_hough"),
                    rms_cm=w["raw"].get("rms_cm"), p90_cm=w["raw"].get("p90_cm"),
                    inliers=w["raw"].get("inliers"),
                    thickness_m=wall_t, span_m=[round(sa, 3), round(sb, 3)],
                    openings_cut=[op["id"] for op in seg_ops],
                ),
            ))
            wall_plane_checks.append(dict(name=node_name, inward_normal=w["nv"], plane_offset_m=w["plane_offset_m"]))
            seg_entries.append([round(sa, 3), round(sb, 3)])

            for op in seg_ops:
                cut_opening_ids.add(op["id"])
                p0 = w["e0"] + op["s0"] * w["td"]
                p1 = w["e0"] + op["s1"] * w["td"]
                c_xy = 0.5 * (p0 + p1)
                c_z = 0.5 * (op["z0"] + op["z1"])
                opening_aperture_checks.append(dict(
                    id=op["id"], host_mesh=node_name, inward_normal=w["nv"],
                    center_xyz=[float(c_xy[0]), float(c_xy[1]), float(c_z)],
                ))
                openings_cut_report.append(dict(
                    id=op["id"], kind=op["kind"], wall_id=wid, host_mesh=node_name,
                    along_wall_m=[round(op["s0"], 3), round(op["s1"], 3)],
                    width_m=round(op["s1"] - op["s0"], 3),
                    z_range_m=[op["z0"], op["z1"]],
                    height_source=op["height_source"],
                    span_xy=[[round(float(p0[0]), 3), round(float(p0[1]), 3)],
                             [round(float(p1[0]), 3), round(float(p1[1]), 3)]],
                    center_xy=[round(float(c_xy[0]), 3), round(float(c_xy[1]), 3)],
                    wall_residual_cm=op["wall_residual_cm"],
                    width_status=op["width_status"],
                    **({"width_note": op["width_note"]} if op.get("width_note") else {}),
                ))

        wall_reports.append(dict(
            id=wid, role=w["role"], length_observed_m=round(w["length_m"], 3),
            segments_m=seg_entries, trimmed_against=trimmed_by,
            rms_cm=w["raw"].get("rms_cm"), p90_cm=w["raw"].get("p90_cm"),
            openings_cut=[op["id"] for op in openings_cut_report if op["wall_id"] == wid],
        ))

    # Any placed openings that passed residual filter but fell outside the trimmed wall segments get logged honestly.
    for wid, ops in openings_by_wall.items():
        for op in ops:
            if op["id"] not in cut_opening_ids:
                openings_skipped.append(dict(
                    id=op["id"], kind=op["kind"], wall_id=wid,
                    reason="opening span fell outside trimmed wall segments",
                ))

    # Build optional cabinet-front solids (sitting proud of host wall with >= 4 mm clearance).
    cabinet_solids = []
    for cid in cabinet_ids:
        w = wall_by_id[cid]
        proud = float(w["raw"].get("proud_m", 0.35))
        cab_depth = max(0.12, proud - 0.004)
        obs_top = float(w["raw"].get("z_range_m", [z_floor, z_floor + 2.0])[1])
        cab_h = min(ceiling_h - 0.02, max(obs_top - z_floor, 1.80))
        z_cab_bot = z_wall_bot
        z_cab_top = z_floor + cab_h
        kept_segs, trimmed_by = clip_against_accepted(w, [0.0, w["length_m"]], cab_depth)
        for seg_i, (sa, sb) in enumerate(kept_segs):
            mb = build_wall_segment_mesh(
                w["e0"], w["td"], w["nv"], sa, sb, cab_depth, z_cab_bot, z_cab_top, [], z_ceiling_ref=z_cab_top,
            )
            arrs = mb.to_arrays_blender()
            if len(arrs[3]) == 0:
                continue
            node_name = f"obj:shell-cabinet-{cid}" if len(kept_segs) == 1 else f"obj:shell-cabinet-{cid}-seg{seg_i + 1}"
            short_id = f"cab-{cid}" if len(kept_segs) == 1 else f"cab-{cid}.{seg_i + 1}"
            poly_xy = _rect_poly_2d(w["e0"], w["td"], w["nv"], sa, sb, -cab_depth, 0.0)
            poly_pad = _rect_poly_2d(w["e0"], w["td"], w["nv"], sa - clearance_m, sb + clearance_m,
                                     -cab_depth - clearance_m, clearance_m)
            rec = dict(
                name=node_name, short_id=short_id, role="cabinet-front",
                poly_xy=poly_xy, poly_xy_padded=poly_pad, z_bot=z_cab_bot, z_top=z_cab_top,
            )
            accepted_solids.append(rec)
            cabinet_solids.append(rec)
            mesh_specs.append(dict(
                name=node_name, material_idx=1, arrays=arrs,
                extras=dict(
                    source_wall_id=cid, role="cabinet-front",
                    host_wall=w["raw"].get("host_wall"), proud_m=proud, depth_m=round(cab_depth, 3),
                    rms_cm=w["raw"].get("rms_cm"), span_m=[round(sa, 3), round(sb, 3)],
                ),
            ))
            wall_plane_checks.append(dict(name=node_name, inward_normal=w["nv"], plane_offset_m=w["plane_offset_m"]))
        wall_reports.append(dict(
            id=cid, role="cabinet-front", host_wall=w["raw"].get("host_wall"),
            depth_m=round(cab_depth, 3), segments_m=[[round(a, 3), round(b, 3)] for a, b in kept_segs],
            trimmed_against=trimmed_by,
        ))

    wall_solids = [r for r in accepted_solids if r["role"] != "cabinet-front"]
    if not wall_solids:
        raise ValueError(f"{p_path.name}: no non-empty boundary wall segments remained after overlap trimming")

    # Build floor & ceiling footprint polygon (explicit override OR convex hull of all boundary walls).
    if fcfg.get("floor_polygon_xy"):
        floor_poly = _ensure_ccw(np.asarray(fcfg["floor_polygon_xy"], dtype=np.float64))
        footprint_source = "shell_config_polygon"
    else:
        hull_pts = [p for rec in wall_solids for p in rec["poly_xy"]]
        floor_poly = _convex_hull_2d(hull_pts)
        footprint_source = "boundary_walls_convex_hull"
    footprint_area_m2 = round(abs(_signed_area_2d(floor_poly)), 2)

    all_verify_solids = list(accepted_solids)
    if include_floor:
        mb_fl = build_extruded_slab_mesh(floor_poly, z_floor - slab_t, z_floor)
        mesh_specs.append(dict(
            name="part:shell-floor", material_idx=2, arrays=mb_fl.to_arrays_blender(),
            extras=dict(role="floor-slab", z_top_m=z_floor, thickness_m=slab_t, area_m2=footprint_area_m2,
                        footprint_source=footprint_source),
        ))
        all_verify_solids.append(dict(
            name="part:shell-floor", poly_xy=[(float(p[0]), float(p[1])) for p in floor_poly],
            z_bot=z_floor - slab_t, z_top=z_floor,
        ))

    if include_ceiling:
        mb_cl = build_extruded_slab_mesh(floor_poly, z_ceiling, z_ceiling + slab_t)
        mesh_specs.append(dict(
            name="part:shell-ceiling", material_idx=3, arrays=mb_cl.to_arrays_blender(),
            extras=dict(role="ceiling-slab", z_bottom_m=z_ceiling, thickness_m=slab_t, area_m2=footprint_area_m2,
                        footprint_source=footprint_source),
        ))
        all_verify_solids.append(dict(
            name="part:shell-ceiling", poly_xy=[(float(p[0]), float(p[1])) for p in floor_poly],
            z_bot=z_ceiling, z_top=z_ceiling + slab_t,
        ))

    # Anchor nodes for fitted corners and cut openings (Blender/Three.js scene-tree markers).
    anchor_nodes = []
    for c in corners:
        anchor_nodes.append(dict(
            name=f"anchor:shell-{c['id']}",
            pos_blender=[float(c["xy_m"][0]), float(c["xy_m"][1]), z_floor],
            extras=dict(role="corner", walls=c["walls"], angle_deg=c["angle_deg"],
                        extrapolation_m=c["extrapolation_m"]),
        ))
    for op in openings_cut_report:
        anchor_nodes.append(dict(
            name=f"anchor:shell-opening-{op['id']}",
            pos_blender=[float(op["center_xy"][0]), float(op["center_xy"][1]),
                         0.5 * (float(op["z_range_m"][0]) + float(op["z_range_m"][1]))],
            extras=dict(role="opening", kind=op["kind"], wall_id=op["wall_id"], width_m=op["width_m"],
                        z_range_m=op["z_range_m"], height_source=op["height_source"],
                        width_status=op["width_status"]),
        ))

    materials = [
        {"name": "shell-wall", "pbrMetallicRoughness": {"baseColorFactor": [0.84, 0.82, 0.78, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88}, "doubleSided": False},
        {"name": "shell-cabinet", "pbrMetallicRoughness": {"baseColorFactor": [0.66, 0.52, 0.36, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.78}, "doubleSided": False},
        {"name": "shell-floor", "pbrMetallicRoughness": {"baseColorFactor": [0.46, 0.48, 0.50, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}, "doubleSided": False},
        {"name": "shell-ceiling", "pbrMetallicRoughness": {"baseColorFactor": [0.90, 0.90, 0.88, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}, "doubleSided": False},
    ]

    plan_sha = digest(p_path)
    asset_extras = dict(
        schema="capture-starter-shell-v1",
        project=cfg["id"],
        floor=floor_id,
        plan_sha256=plan_sha,
        z_floor_m=z_floor,
        z_ceiling_m=z_ceiling,
        wall_thickness_m=wall_t,
        span_mode=span_mode,
    )

    base = work / "shell" / floor_id
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as td:
        out = Path(td) / "bundle"
        out.mkdir()
        glb_path = out / "shell.glb"
        glb_bytes = write_glb(glb_path, mesh_specs, anchor_nodes, materials, asset_extras)
        verify = verify_shell_glb(glb_path, all_verify_solids, wall_plane_checks, opening_aperture_checks)
        render_shell_preview_png(
            out / "shell-preview.png", floor_id, floor_poly, wall_solids, cabinet_solids,
            corners, openings_cut_report, mesh_specs, z_floor, z_ceiling,
        )
        report = dict(
            schema="capture-starter-shell-v1",
            project=cfg["id"],
            floor=floor_id,
            config_sha256=config_digest(cfg),
            plan_path=str(p_path),
            plan_sha256=plan_sha,
            spec_sha256=digest(spec_path) if spec_path else None,
            glb_file="shell.glb",
            glb_sha256=digest(glb_path),
            glb_bytes=glb_bytes,
            preview_file="shell-preview.png",
            elapsed_s=round(time.monotonic() - t0, 3),
            parameters=dict(
                z_floor_m=z_floor,
                z_ceiling_m=z_ceiling,
                ceiling_height_m=round(z_ceiling - z_floor, 3),
                wall_thickness_m=wall_t,
                slab_thickness_m=slab_t,
                span_mode=span_mode,
                max_extrapolation_m=max_ext,
                max_opening_residual_cm=max_op_resid,
                include_cabinets=include_cabinets,
                include_floor=include_floor,
                include_ceiling=include_ceiling,
                footprint_source=footprint_source,
                footprint_area_m2=footprint_area_m2,
            ),
            summary=dict(
                boundary_wall_meshes=len(wall_solids),
                cabinet_meshes=len(cabinet_solids),
                openings_cut=len(openings_cut_report),
                openings_skipped=len(openings_skipped),
                corners_marked=len(corners),
                total_triangles=verify["total_triangles"],
                solid_overlaps=len(verify["solid_overlaps"]),
                max_interior_plane_error_mm=verify["max_interior_plane_error_mm"],
            ),
            walls=wall_reports,
            openings_cut=openings_cut_report,
            openings_skipped=openings_skipped,
            verification=verify,
            verdict=verify["verdict"],
        )
        write_report(out / "shell.json", report)
        final = base / ("run-" + uuid4().hex[:12])
        out.rename(final)

    print(
        f"shell ({floor_id}): {report['verdict']}; {len(wall_solids)} wall meshes, {len(cabinet_solids)} cabinets, "
        f"{len(openings_cut_report)}/{len(openings_cut_report) + len(openings_skipped)} openings cut, "
        f"{verify['total_triangles']} tris, {len(verify['solid_overlaps'])} overlaps, "
        f"plane err {verify['max_interior_plane_error_mm']} mm; {final / 'shell.glb'}",
        flush=True,
    )
    if report["verdict"] != "pass":
        raise ValueError(f"Starter shell verification failed for {floor_id}: {final / 'shell.json'}")
    return final / "shell.json"
