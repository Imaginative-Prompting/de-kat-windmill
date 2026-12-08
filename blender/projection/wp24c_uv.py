"""Object-space non-overlapping projection charts (`UVMap_Footage`) for WP-24c Exterior:
  - shed-walls   (part:shed slots 2 tarred-boarding + 4 shed-door): 4 exterior wall quadrants (W, S, E, N)
  - shed-roof    (part:shed slot 1 red-pantiles): 2 large half-atlas roof slopes (W slope, E slope)
  - thatch-body  (part:thatch slots 0 netted + 2 mossy): 360 deg cylindrical (azimuth, z) over z=[7.95, 16.05]
  - stage-deck   (part:stage slot 0 chevron-wet): top-down planar disc (x, y) over r <= 8.35 m
  - stage-skirt  (part:weeg slot 0 skirt-green): 360 deg cylindrical (azimuth, z) over z=[7.10, 8.30]
  - drying-shed  (part:drying-shed slots 0 walls + 1 racks + 2 roof): 3 clean non-overlapping atlas panels

UV0 (`UVMap`) remains untouched for underlying tiled PBR materials when projecting; build_mill.py can
transfer these exact [0,1] charts onto TEXCOORD_0 for each projected slot.
"""
from __future__ import annotations

import math
import numpy as np

LAYER = "UVMap_Footage"

# Shed long-axis (156.4 deg SSE) and cross-axis (66.4 deg ENE) from blender/dimensions.json
SHED_BRG_RAD = math.radians(156.4)
SHED_AX = np.array([math.sin(SHED_BRG_RAD), math.cos(SHED_BRG_RAD)], dtype=np.float64)  # (+0.4003, -0.9164) SSE
SHED_NN = np.array([-SHED_AX[1], SHED_AX[0]], dtype=np.float64)
if SHED_NN[0] < 0:
    SHED_NN = -SHED_NN  # (+0.9164, +0.4003) ENE

TARGETS = (
    "shed-walls",
    "shed-roof",
    "thatch-body",
    "stage-deck",
    "stage-skirt",
    "drying-shed",
)

# Map each WP-24c variant ID -> (source mesh object name, allowed material slot indices)
TARGET_SPEC = {
    "shed-walls": ("part:shed", (2, 4)),
    "shed-roof": ("part:shed", (1,)),
    "thatch-body": ("part:thatch", (0, 2)),
    "stage-deck": ("part:stage", (0,)),
    "stage-skirt": ("part:weeg", (0,)),
    "drying-shed": ("part:drying-shed", (0, 1, 2)),
}

GROUP = {
    "shed-wall-w": 1,
    "shed-wall-s": 2,
    "shed-wall-e": 3,
    "shed-wall-n": 4,
    "shed-door-w": 5,
    "shed-roof-w": 6,
    "shed-roof-e": 7,
    "thatch-netted": 8,
    "thatch-mossy": 9,
    "stage-deck-top": 10,
    "weeg-skirt": 11,
    "dry-racks": 12,
    "dry-wall-w": 13,
    "dry-wall-s": 14,
    "dry-wall-e": 15,
    "dry-wall-n": 16,
    "dry-roof-w": 17,
    "dry-roof-e": 18,
}


def _cyl_uv(xy: np.ndarray, z: np.ndarray, z_lo: float, z_hi: float, v_band: tuple[float, float]) -> np.ndarray:
    """Seam-safe cylindrical UV with bearing 0 = +Y north, increasing CW (u in [0.015, 0.985])."""
    ang = (np.arctan2(xy[:, 0], xy[:, 1]) / (2.0 * math.pi)) % 1.0
    if np.ptp(ang) > 0.5:
        ang[ang < 0.5] += 1.0
    u = np.clip(0.015 + 0.97 * (ang % 1.0), 0.01, 0.99)
    tz = np.clip((z - z_lo) / max(z_hi - z_lo, 1e-4), 0.0, 1.0)
    v = v_band[0] + tz * (v_band[1] - v_band[0])
    return np.column_stack((u, v))


def chart(
    target_id: str,
    local: np.ndarray,
    world: np.ndarray,
    lnorm: np.ndarray,
    wnorm: np.ndarray,
    slot_idx: int,
) -> tuple[str, np.ndarray] | None:
    s = world[:, :2] @ SHED_AX
    o = world[:, :2] @ SHED_NN
    z = world[:, 2]
    ns = float(wnorm[0] * SHED_AX[0] + wnorm[1] * SHED_AX[1])
    no = float(wnorm[0] * SHED_NN[0] + wnorm[1] * SHED_NN[1])
    nz = float(wnorm[2])

    if target_id == "shed-walls":
        if slot_idx not in (2, 4):
            return None
        if abs(nz) > 0.85:
            return None  # horizontal soffits/undersides
        # Normalized shed wall coordinates: s in [-4.2, 17.3], o in [-6.1, 9.4], z in [0.0, 8.6]
        ts = np.clip((s - (-4.2)) / (17.3 - (-4.2)), 0.0, 1.0)
        to = np.clip((o - (-6.1)) / (9.4 - (-6.1)), 0.0, 1.0)
        tz = np.clip(z / 8.6, 0.0, 1.0)
        if abs(no) >= abs(ns):
            if no < 0:
                # West/WSW wall (water side, IMG_2065): bottom-left quadrant
                u = 0.02 + 0.46 * ts
                v = 0.02 + 0.46 * tz
                gkey = "shed-door-w" if slot_idx == 4 else "shed-wall-w"
                return gkey, np.column_stack((u, v))
            else:
                # East/ENE wall (road side, IMG_2058): top-left quadrant
                u = 0.02 + 0.46 * (1.0 - ts)
                v = 0.52 + 0.46 * tz
                return "shed-wall-e", np.column_stack((u, v))
        else:
            if ns > 0:
                # South/SSE gable wall (water side, IMG_2065): bottom-right quadrant
                u = 0.52 + 0.46 * to
                v = 0.02 + 0.46 * tz
                return "shed-wall-s", np.column_stack((u, v))
            else:
                # North/NNW gable wall (IMG_2058): top-right quadrant
                u = 0.52 + 0.46 * (1.0 - to)
                v = 0.52 + 0.46 * tz
                return "shed-wall-n", np.column_stack((u, v))

    if target_id == "shed-roof":
        if slot_idx != 1:
            return None
        if nz < -0.25:
            return None  # underside of roof
        # Split into west roof slope (o <= ridge ~+1.4m or no < 0) and east roof slope (no >= 0)
        ts = np.clip((s - (-4.2)) / (17.3 - (-4.2)), 0.0, 1.0)
        # Use cross-axis distance from eave to ridge for clean non-overlapping slope coords!
        o_mid = float(o.mean())
        is_west = (no < -0.05) or (abs(no) <= 0.05 and o_mid < 1.3)
        if is_west:
            # West slope (o in [-6.1, 1.6], z in [2.5, 8.6]): bottom half
            tw = np.clip((o - (-6.1)) / (1.6 - (-6.1)), 0.0, 1.0)
            u = 0.02 + 0.96 * ts
            v = 0.02 + 0.46 * tw
            return "shed-roof-w", np.column_stack((u, v))
        else:
            # East slope (o in [1.1, 9.4], z in [2.5, 8.6]): top half
            te = np.clip((9.4 - o) / (9.4 - 1.1), 0.0, 1.0)
            u = 0.02 + 0.96 * (1.0 - ts)
            v = 0.52 + 0.46 * te
            return "shed-roof-e", np.column_stack((u, v))

    if target_id == "thatch-body":
        if slot_idx not in (0, 2):
            return None
        # Outward-facing check (radial dot product > -0.15; keep tucked eave-roll underside z < 8.26 continuous on UV0!)
        rad = world[:, :2].mean(axis=0)
        if float(z.mean()) >= 8.26 and (float(rad[0] * wnorm[0] + rad[1] * wnorm[1]) < -0.15 or nz < -0.65):
            return None
        uv = _cyl_uv(world[:, :2], z, 7.94, 16.06, (0.02, 0.98))
        gkey = "thatch-netted" if slot_idx == 0 else "thatch-mossy"
        return gkey, uv

    if target_id == "stage-deck":
        if slot_idx != 0:
            return None
        if nz < 0.70:
            return None  # underside/edges of deck planks
        u = np.clip(0.50 + 0.47 * (world[:, 0] / 8.35), 0.02, 0.98)
        v = np.clip(0.50 + 0.47 * (world[:, 1] / 8.35), 0.02, 0.98)
        return "stage-deck-top", np.column_stack((u, v))

    if target_id == "stage-skirt":
        if slot_idx != 0:
            return None
        rad = world[:, :2].mean(axis=0)
        if float(rad[0] * wnorm[0] + rad[1] * wnorm[1]) < 0.0 or abs(nz) > 0.75:
            return None
        uv = _cyl_uv(world[:, :2], z, 7.09, 8.32, (0.04, 0.96))
        return "weeg-skirt", uv

    if target_id == "drying-shed":
        if slot_idx not in (0, 1, 2):
            return None
        # Drying shed spans s in [12.2, 19.8], o in [-12.6, -8.7], z in [0.0, 4.15]
        ts = np.clip((s - 12.2) / (19.8 - 12.2), 0.0, 1.0)
        to = np.clip((o - (-12.6)) / (-8.7 - (-12.6)), 0.0, 1.0)
        tz = np.clip(z / 4.15, 0.0, 1.0)
        if slot_idx == 1:
            # Chalk drying racks: bottom-left quadrant; map both front (+ns) and back (-ns) cleanly
            # Only keep outward/south-facing or horizontal shelf faces so -ns back faces don't overwrite +ns!
            if ns < -0.35:
                return None
            tz_r = np.clip((z - 0.10) / 2.60, 0.0, 1.0)
            if abs(no) >= abs(ns):
                u = 0.02 + 0.46 * ts
            else:
                u = 0.02 + 0.46 * to
            v = 0.02 + 0.46 * tz_r
            return "dry-racks", np.column_stack((u, v))
        if slot_idx == 0:
            if abs(nz) > 0.85:
                return None
            # 4 drying-shed walls packed as 2x2 sub-tiles inside bottom-right quadrant u=[0.52,0.98], v=[0.02,0.48]
            if abs(no) >= abs(ns):
                if no < 0:
                    return "dry-wall-w", np.column_stack((0.52 + 0.22 * ts, 0.02 + 0.22 * tz))
                else:
                    return "dry-wall-e", np.column_stack((0.76 + 0.22 * (1.0 - ts), 0.02 + 0.22 * tz))
            else:
                if ns > 0:
                    return "dry-wall-s", np.column_stack((0.52 + 0.22 * to, 0.26 + 0.22 * tz))
                else:
                    return "dry-wall-n", np.column_stack((0.76 + 0.22 * (1.0 - to), 0.26 + 0.22 * tz))
        if slot_idx == 2:
            if nz < -0.25:
                return None
            # Drying-shed roof slopes: top half u=[0.02, 0.98], v=[0.52, 0.98]
            o_mid = float(o.mean())
            is_west = (no < -0.05) or (abs(no) <= 0.05 and o_mid < -10.65)
            if is_west:
                tw = np.clip((o - (-12.6)) / (-10.65 - (-12.6)), 0.0, 1.0)
                return "dry-roof-w", np.column_stack((0.02 + 0.46 * ts, 0.52 + 0.46 * tw))
            else:
                te = np.clip((-8.7 - o) / (-8.7 - (-10.65)), 0.0, 1.0)
                return "dry-roof-e", np.column_stack((0.52 + 0.46 * (1.0 - ts), 0.52 + 0.46 * te))

    return None


def assign(obj, target_id: str):
    """Assign non-overlapping UVMap_Footage on `obj` for `target_id`.
    Returns (loop_local_xyz, uv_array, poly_group_ids).
    """
    mesh = obj.data
    layer = mesh.uv_layers.get(LAYER) or mesh.uv_layers.new(name=LAYER)
    mx = np.array(obj.matrix_world)
    rot = mx[:3, :3]
    inv_rot_t = np.linalg.inv(rot).T
    verts = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    wverts = verts @ rot.T + mx[:3, 3]
    uv = np.zeros((len(mesh.loops), 2), dtype=np.float64)
    groups = np.zeros(len(mesh.polygons), dtype=np.uint8)
    for poly in mesh.polygons:
        loops = np.fromiter(poly.loop_indices, dtype=np.int32)
        vids = np.fromiter(poly.vertices, dtype=np.int32)
        ln = np.array(tuple(poly.normal), dtype=np.float64)
        wn = inv_rot_t @ ln
        nrm = float(np.linalg.norm(wn))
        if nrm > 1e-12:
            wn /= nrm
        out = chart(target_id, verts[vids], wverts[vids], ln, wn, poly.material_index)
        if out is None:
            continue
        gkey, poly_uv = out
        groups[poly.index] = GROUP[gkey]
        uv[loops] = poly_uv
    layer.data.foreach_set("uv", uv.ravel().tolist())
    loop_verts = np.fromiter((l.vertex_index for l in mesh.loops), dtype=np.int32)
    return verts[loop_verts], uv, groups


def samples(mesh, points: np.ndarray, uv: np.ndarray, groups: np.ndarray, size: int, obj_matrix: np.ndarray | None = None):
    """Rasterize chart triangles onto a `size x size` texel grid, returning
    (flat_texel_indices, local_xyz, local_normals, group_ids).

    When multiple polygons overlap a texel (e.g. stepped shed walls / window reveals), keep the
    outermost exterior polygon along the chart's outward normal direction so inner faces never
    overwrite the visible outer facade.
    """
    mesh.calc_loop_triangles()
    chosen = np.zeros((size, size), np.uint8)
    best_depth = np.full((size, size), -1e9, np.float32)
    local_xyz = np.zeros((size, size, 3), np.float32)
    local_nrm = np.zeros((size, size, 3), np.float32)
    rot = obj_matrix[:3, :3] if obj_matrix is not None else np.eye(3)
    trn = obj_matrix[:3, 3] if obj_matrix is not None else np.zeros(3)
    g_w, g_s, g_e, g_n, g_dw = (
        GROUP["shed-wall-w"], GROUP["shed-wall-s"], GROUP["shed-wall-e"], GROUP["shed-wall-n"], GROUP["shed-door-w"]
    )
    for tri in mesh.loop_triangles:
        g = int(groups[tri.polygon_index])
        if g == 0:
            continue
        loops = np.asarray(tri.loops, dtype=np.int32)
        tuv = uv[loops] * size
        x0 = max(0, int(math.floor(tuv[:, 0].min())))
        x1 = min(size - 1, int(math.ceil(tuv[:, 0].max())))
        y0 = max(0, int(math.floor(tuv[:, 1].min())))
        y1 = min(size - 1, int(math.ceil(tuv[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        a, b, c = tuv
        v0 = b - a
        v1 = c - a
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-9:
            continue
        dx = gx - a[0]
        dy = gy - a[1]
        u_b = (dx * v1[1] - dy * v1[0]) / den
        v_b = (v0[0] * dy - v0[1] * dx) / den
        w_b = 1.0 - u_b - v_b
        inside = (u_b >= -1e-4) & (v_b >= -1e-4) & (w_b >= -1e-4)
        if not np.any(inside):
            continue
        rows, cols = np.where(inside)
        rr = size - 1 - (y0 + rows)  # image row 0 = v=1 (top)
        cc = x0 + cols
        pa, pb, pc = points[loops]
        wb, ub, vb = w_b[rows, cols][:, None], u_b[rows, cols][:, None], v_b[rows, cols][:, None]
        xyz = wb * pa + ub * pb + vb * pc
        wxyz = xyz @ rot.T + trn
        # Outward priority score: outermost facade always wins over recessed/inner walls
        if g in (g_w, g_dw):
            depth = -(wxyz[:, 0] * SHED_NN[0] + wxyz[:, 1] * SHED_NN[1])
            if g == g_dw:
                depth = depth + 0.05  # doors sit cleanly in front of wall plane
        elif g == g_e:
            depth = +(wxyz[:, 0] * SHED_NN[0] + wxyz[:, 1] * SHED_NN[1])
        elif g == g_s:
            depth = +(wxyz[:, 0] * SHED_AX[0] + wxyz[:, 1] * SHED_AX[1])
        elif g == g_n:
            depth = -(wxyz[:, 0] * SHED_AX[0] + wxyz[:, 1] * SHED_AX[1])
        else:
            depth = wxyz[:, 2]  # highest Z wins on roofs / stage deck
        depth = depth.astype(np.float32)
        better = depth >= best_depth[rr, cc]
        if not np.any(better):
            continue
        rr_b, cc_b = rr[better], cc[better]
        n = np.array(tuple(mesh.polygons[tri.polygon_index].normal), dtype=np.float32)
        chosen[rr_b, cc_b] = g
        best_depth[rr_b, cc_b] = depth[better]
        local_xyz[rr_b, cc_b] = xyz[better].astype(np.float32)
        local_nrm[rr_b, cc_b] = n
    idx = np.flatnonzero(chosen.ravel())
    return (
        idx.astype(np.int32),
        local_xyz.reshape(-1, 3)[idx],
        local_nrm.reshape(-1, 3)[idx],
        chosen.ravel()[idx],
    )
