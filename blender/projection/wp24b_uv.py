"""Object-space non-overlapping projection charts (`UVMap_Footage`) for WP-24b:
  - Area (a) Drive Floor (IMG_2037): stone-wheel-n, stone-wheel-s, lantern, lower-wallower, cam-wheel, upright-shaft, floor-1
  - Area (b) Kapperij & Red Room (IMG_2053): tub, kapperij-frame, stamperpotten, runner-s-1, runner-s-2, bed-s

UV0 (`UVMap`) remains completely untouched for underlying tiled PBR materials.
"""
from __future__ import annotations

import math
import numpy as np

LAYER = "UVMap_Footage"

DRIVE_TARGETS = (
    "stone-wheel-n",
    "stone-wheel-s",
    "lantern",
    "lower-wallower",
    "cam-wheel",
    "upright-shaft",
    "floor-1",
)

KAPPERIJ_TARGETS = (
    "tub",
    "kapperij-frame",
    "stamperpotten",
    "runner-s-1",
    "runner-s-2",
    "bed-s",
)

GROUP = {
    "wheel-pos-z": 1,
    "wheel-neg-z": 2,
    "wheel-rim": 3,
    "shaft-body": 4,
    "floor-top": 5,
    "tub-outer": 6,
    "tub-inner": 7,
    "tub-rim": 8,
    "box-px": 9,
    "box-nx": 10,
    "box-py": 11,
    "box-ny": 12,
    "box-pz": 13,
    "runner-face": 14,
    "runner-rim": 15,
    "bed-top": 16,
    "bed-wall": 17,
}


def _cyl_uv(xy: np.ndarray, z: np.ndarray, z_lo: float, z_hi: float, v_band: tuple[float, float]) -> np.ndarray:
    ang = (np.arctan2(xy[:, 1], xy[:, 0]) / (2.0 * math.pi)) % 1.0
    if np.ptp(ang) > 0.5:
        ang[ang < 0.5] += 1.0
    u = np.clip(0.015 + 0.97 * (ang % 1.0), 0.01, 0.99)
    tz = np.clip((z - z_lo) / max(z_hi - z_lo, 1e-4), 0.0, 1.0)
    v = v_band[0] + tz * (v_band[1] - v_band[0])
    return np.column_stack((u, v))


def _box6_uv(pts: np.ndarray, normal: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[str, np.ndarray] | None:
    """Pack a timber frame / mortar chest cleanly into 5 non-overlapping tiles (+X, -X, +Y, -Y, +Z)."""
    span = np.maximum(bmax - bmin, 1e-4)
    rel = np.clip((pts - bmin) / span, 0.01, 0.99)
    ax = int(np.argmax(np.abs(normal)))
    sgn = 1 if normal[ax] >= 0 else -1
    if ax == 2 and sgn < 0:
        return None  # underside never seen
    # 3x2 tile grid (cell size 0.31 x 0.46 with generous margins)
    if ax == 0 and sgn > 0:
        key, cx, cy, u, v = "box-px", 0, 0, rel[:, 1], rel[:, 2]
    elif ax == 0 and sgn < 0:
        key, cx, cy, u, v = "box-nx", 1, 0, 1.0 - rel[:, 1], rel[:, 2]
    elif ax == 1 and sgn > 0:
        key, cx, cy, u, v = "box-py", 2, 0, 1.0 - rel[:, 0], rel[:, 2]
    elif ax == 1 and sgn < 0:
        key, cx, cy, u, v = "box-ny", 0, 1, rel[:, 0], rel[:, 2]
    else:
        key, cx, cy, u, v = "box-pz", 1, 1, rel[:, 0], rel[:, 1]
    u0 = cx * (1.0 / 3.0) + 0.015 + u * 0.30
    v0 = cy * 0.5 + 0.02 + v * 0.46
    return key, np.column_stack((u0, v0))


def chart(name: str, local: np.ndarray, world: np.ndarray, lnorm: np.ndarray, wnorm: np.ndarray, mat: str, g: dict) -> tuple[str, np.ndarray] | None:
    if name in ("stone-wheel-n", "stone-wheel-s", "lantern", "lower-wallower", "cam-wheel"):
        rmax = g["rmax"]
        zmin, zmax = g["zmin"], g["zmax"]
        if abs(lnorm[2]) > 0.55:
            # Split +Z and -Z faces cleanly into top-left & top-right quadrants!
            if lnorm[2] > 0:
                uv = np.column_stack((0.25 + 0.23 * local[:, 0] / rmax, 0.75 + 0.23 * local[:, 1] / rmax))
                return "wheel-pos-z", np.clip(uv, 0.01, 0.99)
            else:
                uv = np.column_stack((0.75 + 0.23 * local[:, 0] / rmax, 0.75 + 0.23 * local[:, 1] / rmax))
                return "wheel-neg-z", np.clip(uv, 0.01, 0.99)
        return "wheel-rim", _cyl_uv(local[:, :2], local[:, 2], zmin, zmax, (0.02, 0.48))

    if name == "upright-shaft":
        # Project drive-floor segment of upright shaft (world Z in [4.5, 7.8] m)
        z_w = world[:, 2]
        if z_w.max() < 4.4 or z_w.min() > 8.0:
            return None
        if abs(lnorm[2]) > 0.8:
            return None
        return "shaft-body", _cyl_uv(local[:, :2], z_w, 4.5, 7.8, (0.02, 0.98))

    if name == "floor-1":
        if wnorm[2] < 0.85:
            return None
        uv = 0.5 + world[:, :2] / 8.6
        if (uv < 0.01).any() or (uv > 0.99).any():
            return None
        return "floor-top", uv

    if name == "tub":
        rmax = g["rmax"]
        zmin, zmax = g["zmin"], g["zmax"]
        if lnorm[2] > 0.75:
            uv = np.column_stack((0.25 + 0.22 * local[:, 0] / rmax, 0.75 + 0.22 * local[:, 1] / rmax))
            return "tub-rim", np.clip(uv, 0.01, 0.99)
        if lnorm[2] < -0.75:
            return None
        # Distinguish outer staves vs inner red-stained wall by radial dot product!
        rad = local[:, :2].mean(axis=0)
        rad_dot = float(rad[0] * lnorm[0] + rad[1] * lnorm[1])
        if rad_dot >= 0.0:
            return "tub-outer", _cyl_uv(local[:, :2], local[:, 2], zmin, zmax, (0.02, 0.46))
        return "tub-inner", _cyl_uv(local[:, :2], local[:, 2], zmin, zmax, (0.50, 0.96))

    if name in ("kapperij-frame", "stamperpotten"):
        return _box6_uv(world, wnorm, g["bmin"], g["bmax"])

    if name in ("runner-s-1", "runner-s-2", "runner-n-1", "runner-n-2"):
        rmax = g["rmax"]
        zmin, zmax = g["zmin"], g["zmax"]
        if abs(lnorm[2]) > 0.75:
            if lnorm[2] > 0:
                uv = np.column_stack((0.25 + 0.23 * local[:, 0] / rmax, 0.75 + 0.23 * local[:, 1] / rmax))
                return "runner-face", np.clip(uv, 0.01, 0.99)
            else:
                uv = np.column_stack((0.75 + 0.23 * local[:, 0] / rmax, 0.75 + 0.23 * local[:, 1] / rmax))
                return "runner-face", np.clip(uv, 0.01, 0.99)
        return "runner-rim", _cyl_uv(local[:, :2], local[:, 2], zmin, zmax, (0.02, 0.48))

    if name in ("bed-s", "bed-n"):
        cxy = g["cxy"]
        rmax = g["rmax"]
        zmin, zmax = g["zmin"], g["zmax"]
        xy = world[:, :2] - cxy
        if wnorm[2] > 0.75:
            uv = np.column_stack((0.50 + 0.46 * xy[:, 0] / rmax, 0.74 + 0.24 * xy[:, 1] / rmax))
            return "bed-top", np.clip(uv, 0.01, 0.99)
        if wnorm[2] < -0.5:
            return None
        return "bed-wall", _cyl_uv(xy, world[:, 2], zmin, zmax, (0.02, 0.46))

    raise ValueError(f"Unknown WP-24b chart target: {name}")


def assign(obj, name: str):
    mesh = obj.data
    layer = mesh.uv_layers.get(LAYER) or mesh.uv_layers.new(name=LAYER, do_init=False)
    local = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    mx = np.array(obj.matrix_world, dtype=np.float64)
    world = local @ mx[:3, :3].T + mx[:3, 3]
    n_mx = np.linalg.inv(mx[:3, :3]).T

    cxy = world[:, :2].mean(axis=0)
    g = {
        "rmax": max(float(np.linalg.norm(local[:, :2], axis=1).max()), 0.05),
        "zmin": float(local[:, 2].min()),
        "zmax": float(local[:, 2].max()),
        "bmin": world.min(axis=0),
        "bmax": world.max(axis=0),
        "cxy": cxy,
    }
    if name in ("bed-s", "bed-n"):
        g["rmax"] = max(float(np.linalg.norm(world[:, :2] - cxy, axis=1).max()), 0.1)
        g["zmin"] = float(world[:, 2].min())
        g["zmax"] = float(world[:, 2].max())

    uv = np.zeros((len(mesh.loops), 2), np.float32)
    groups = np.zeros(len(mesh.polygons), np.uint8)
    for poly in mesh.polygons:
        ids = list(poly.vertices)
        ln = np.array(poly.normal, dtype=np.float64)
        wn = n_mx @ ln
        wn /= max(float(np.linalg.norm(wn)), 1e-8)
        mat = mesh.materials[poly.material_index].name if poly.material_index < len(mesh.materials) and mesh.materials[poly.material_index] else ""
        item = chart(name, local[ids], world[ids], ln, wn, mat, g)
        if item:
            kind, coords = item
            uv[list(poly.loop_indices)] = coords.astype(np.float32)
            groups[poly.index] = GROUP[kind]
    layer.data.foreach_set("uv", uv.ravel())
    mesh.update()
    return local, uv, groups


def samples(mesh, local: np.ndarray, uv: np.ndarray, groups: np.ndarray, size: int):
    """Interpolate local texel centres on the original triangulation, retaining physical face normals."""
    mesh.calc_loop_triangles()
    pixels, positions, normals, labels = [], [], [], []
    seen = np.zeros(size * size, bool)
    for tri in mesh.loop_triangles:
        group = groups[tri.polygon_index]
        if not group:
            continue
        coords = uv[np.array(tri.loops)].astype(float)
        coords[:, 1] = 1.0 - coords[:, 1]
        t = size * coords - 0.5
        lo = np.maximum(0, np.ceil(t.min(axis=0)).astype(int))
        hi = np.minimum(size - 1, np.floor(t.max(axis=0)).astype(int))
        if np.any(lo > hi):
            continue
        M = (t[1:] - t[0]).T
        if abs(np.linalg.det(M)) < 1e-8:
            continue
        yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        v = (np.column_stack((xx.ravel(), yy.ravel())) - t[0]) @ np.linalg.inv(M).T
        inside = (v[:, 0] >= -1e-7) & (v[:, 1] >= -1e-7) & (v.sum(axis=1) <= 1.0 + 1e-7)
        idx = yy.ravel() * size + xx.ravel()
        inside &= ~seen[idx]
        idx = idx[inside]
        if not len(idx):
            continue
        seen[idx] = True
        vv = v[inside]
        vertices = local[np.array(tri.vertices)]
        pixels.append(idx)
        positions.append(vertices[0] + vv @ (vertices[1:] - vertices[0]))
        normals.append(np.tile(np.array(tri.normal), (len(idx), 1)))
        labels.append(np.full(len(idx), group, np.uint8))
    if not pixels:
        raise ValueError(f"No valid triangles on {mesh.name}")
    return tuple(np.concatenate(a) for a in (pixels, positions, normals, labels))
