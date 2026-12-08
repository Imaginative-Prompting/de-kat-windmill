#!/usr/bin/env python3
"""WP-24c Exterior Camera Projection (per-texel BVH visibility against ALL 84 meshes in 952d695 mill-grey.glb).

Projects the exterior photos (IMG_2065 water-side, IMG_2058 north-east, IMG_2051 f195 & IMG_2042 f93
stage close-ups) onto the non-overlapping [0,1] UV charts defined in wp24c_uv.py:
  - shed-walls   (part:shed slots 2+4)
  - shed-roof    (part:shed slot 1)
  - thatch-body  (part:thatch slots 0+2)
  - stage-deck   (part:stage slot 0)
  - stage-skirt  (part:weeg slot 0)
  - drying-shed  (part:drying-shed slots 0+1+2)

Applies per-frame validity masks (people, sky, reeds, water, reflections, wire gate, tail/rope/phone)
and per-target silhouette erosion so zero sky/background bleed enters the atlas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "blender"))

import wp24c_uv  # noqa: E402
from camera_match import cam_R_from_ypr, project_points  # noqa: E402

# Which cameras contribute to each exterior target and with what base sharpness/proximity weight
CAM_TARGETS = {
    "2065": {
        "targets": ("shed-walls", "shed-roof", "thatch-body", "drying-shed"),
        "weight": 1.0,
        "erode_px": 5,
    },
    "2058": {
        "targets": ("shed-walls", "shed-roof", "thatch-body"),
        "weight": 1.4,
        "erode_px": 5,
    },
    "i2051_f0195": {
        "targets": ("stage-deck", "stage-skirt", "thatch-body"),
        "weight": 3.0,
        "erode_px": 8,
    },
    "i2042_f0093": {
        "targets": ("stage-deck", "stage-skirt", "thatch-body"),
        "weight": 2.4,
        "erode_px": 8,
    },
}


def build_world_bvh(cached, cam_pos: np.ndarray, R_wc: np.ndarray, f_mm: float, W: int, H: int):
    """Build first-hit BVH over ALL visible meshes in the posed scene (sails, cap, tail, crane, stage, etc.)."""
    verts = []
    faces = []
    names = []
    offset = 0
    fx = f_mm * (W / 36.0)
    for obj, pts_local, tris in cached:
        mx = np.array(obj.matrix_world)
        wpts = pts_local @ mx[:3, :3].T + mx[:3, 3]
        pc = (wpts - cam_pos[None, :]) @ R_wc.T
        z = -pc[:, 2]
        # Keep triangles that could intersect the camera frustum (in front of camera)
        in_front = ~(z[tris] < 0.05).all(axis=1)
        if not np.any(in_front):
            continue
        tri = tris[in_front]
        # Frustum screen-bounds prune (with generous margin)
        z_safe = np.maximum(z, 0.05)
        u = W * 0.5 + fx * (pc[:, 0] / z_safe)
        v = H * 0.5 - fx * (pc[:, 1] / z_safe)
        margin = 120.0
        out_l = (u[tri] < -margin).all(axis=1)
        out_r = (u[tri] > W + margin).all(axis=1)
        out_t = (v[tri] < -margin).all(axis=1)
        out_b = (v[tri] > H + margin).all(axis=1)
        tri = tri[~(out_l | out_r | out_t | out_b)]
        if not len(tri):
            continue
        ids, inv = np.unique(tri, return_inverse=True)
        verts.extend(wpts[ids].tolist())
        faces.extend((offset + inv.reshape(-1, 3)).tolist())
        names.extend([obj.name] * len(tri))
        offset += len(ids)
    return BVHTree.FromPolygons(verts, faces, all_triangles=True), names


def erode_mask_np(mask: np.ndarray, r: int) -> np.ndarray:
    """Fast pure-numpy binary erosion (no cv2 required inside Blender Python)."""
    if r <= 0:
        return mask
    out = mask.copy()
    for _ in range(r):
        out = (
            out
            & np.roll(out, 1, 0) & np.roll(out, -1, 0)
            & np.roll(out, 1, 1) & np.roll(out, -1, 1)
        )
    out[:r, :] = False
    out[-r:, :] = False
    out[:, :r] = False
    out[:, -r:] = False
    return out


def project_target_in_cam(
    obj,
    target_id: str,
    texels,
    cam_cfg: dict,
    valid_mask: np.ndarray,
    bvh: BVHTree,
    bvh_names: list[str],
    base_weight: float,
    erode_px: int,
    obs_dir: Path,
    cam_key: str,
) -> int:
    idx, local, normals, groups = texels
    if len(idx) == 0:
        return 0
    W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
    cam_pos = np.array(cam_cfg["pos"], dtype=np.float64)
    R_wc = cam_R_from_ypr(*cam_cfg["ypr"])
    f_mm = float(cam_cfg["f_mm"])

    mx = np.array(obj.matrix_world)
    world = local.astype(np.float64) @ mx[:3, :3].T + mx[:3, 3]
    inv_rot = np.linalg.inv(mx[:3, :3])
    world_n = normals.astype(np.float64) @ inv_rot
    world_n /= np.maximum(np.linalg.norm(world_n, axis=1, keepdims=True), 1e-8)

    ray = world - cam_pos[None, :]
    dist = np.linalg.norm(ray, axis=1)
    cosine = np.einsum("ij,ij->i", world_n, -ray) / np.maximum(dist, 1e-6)
    pix, z = project_points(world, cam_pos, R_wc, f_mm, W, H)

    ix = np.floor(pix[:, 0]).astype(np.int64)
    iy = np.floor(pix[:, 1]).astype(np.int64)
    # Require positive facing angle appropriate to viewing geometry:
    # grazing roof slopes & stage deck at low eye height have cosine ~0.04..0.11; vertical thatch/weeg need steeper angle
    if target_id in ("shed-roof", "drying-shed"):
        min_cos = 0.03
    elif target_id == "stage-deck":
        min_cos = 0.06
    elif target_id in ("thatch-body", "stage-skirt"):
        min_cos = 0.18
    else:
        min_cos = 0.10
    # For thin double-sided drying racks, accept abs(cosine) if front-facing ray hits part:drying-shed
    cos_eff = np.abs(cosine) if target_id == "drying-shed" else cosine
    ok = (
        (z > 0.25)
        & (cos_eff > min_cos)
        & (ix >= erode_px) & (ix < W - erode_px)
        & (iy >= erode_px) & (iy < H - erode_px)
    )
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return 0
    ok_mask = valid_mask[iy[cand], ix[cand]]
    cand = cand[ok_mask]
    if len(cand) == 0:
        return 0

    # Erode only the coarse silhouette mask (never fine glare speckles on wet deck planks!)
    if erode_px > 0 and target_id != "stage-deck":
        eroded = erode_mask_np(valid_mask, erode_px)
        cand = cand[eroded[iy[cand], ix[cand]]]
    if len(cand) == 0:
        return 0

    # BVH first-hit visibility against ALL 84 scene objects (including sails, cap, tail, stage, crane, drying-shed!)
    source = Vector(cam_pos.tolist())
    # Tolerance: 0.03 m on large exterior meshes (shed roof tiles have 2-3 cm relief; thatch/walls smooth)
    tol_sq = 0.035 ** 2
    seen = []
    for i in cand:
        target = Vector(world[i].tolist())
        direction = target - source
        d_len = float(dist[i])
        hit_pt, _, face_i, _ = bvh.ray_cast(source, direction, d_len + 0.04)
        if hit_pt is not None and bvh_names[face_i] == obj.name:
            if (hit_pt - target).length_squared <= tol_sq:
                seen.append(i)

    seen_arr = np.asarray(seen, dtype=np.int32)
    if len(seen_arr) == 0:
        print(f"  {target_id:12s} @ {cam_key:11s}: 0 visible of {len(cand)} candidates", flush=True)
        return 0

    # Weight favors sharper incidence angle (cosine^2) and closer camera proximity (1 / dist^0.5)
    wt = (base_weight * (cosine[seen_arr] ** 2) / np.sqrt(np.maximum(dist[seen_arr], 1.0))).astype(np.float32)
    np.savez_compressed(
        obs_dir / f"{target_id}-{cam_key}.npz",
        idx=idx[seen_arr].astype(np.int32),
        uv=pix[seen_arr].astype(np.float32),
        weight=wt,
        group=groups[seen_arr].astype(np.uint8),
    )
    print(f"  {target_id:12s} @ {cam_key:11s}: {len(seen_arr):6d} visible of {len(cand):6d} candidates", flush=True)
    return int(len(seen_arr))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, default=ROOT / "blender/out/mill-grey.glb")
    ap.add_argument("--cams", type=Path, default=ROOT / "local/projection/exterior/cameras.json")
    ap.add_argument("--masks", type=Path, default=ROOT / "local/projection/exterior/masks")
    ap.add_argument("--out", type=Path, default=ROOT / "local/projection/exterior/baked")
    ap.add_argument("--size", type=int, default=1024)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    t0 = time.time()
    digest = hashlib.sha256(args.glb.read_bytes()).hexdigest()
    cams = json.loads(args.cams.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    obs_dir = args.out / "observations"
    obs_dir.mkdir(exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    bpy.context.view_layer.update()

    # Cache all scene meshes (excluding distant backdrop/water/ground & procedural 3D reeds, since
    # real reeds in IMG_2058/IMG_2065 are masked pixel-accurately by masks/*_valid.npy)
    skip_bvh = {"part:skyline-backdrop", "part:water", "part:ground", "part:reeds-north", "part:reeds-south"}
    cached = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render or obj.name in skip_bvh:
            continue
        me = obj.data
        me.calc_loop_triangles()
        pts = np.array([tuple(v.co) for v in me.vertices], dtype=np.float64)
        tris = np.array([tuple(t.vertices) for t in me.loop_triangles], dtype=np.int32)
        if len(tris):
            cached.append((obj, pts, tris))

    # Build UV charts & texel samples for all 6 exterior targets
    maps = {}
    addressable = {}
    for target_id in wp24c_uv.TARGETS:
        obj_name, _ = wp24c_uv.TARGET_SPEC[target_id]
        obj = bpy.data.objects[obj_name]
        pts, uv, groups = wp24c_uv.assign(obj, target_id)
        texels = wp24c_uv.samples(obj.data, pts, uv, groups, args.size, obj_matrix=np.array(obj.matrix_world))
        maps[target_id] = (obj, texels)
        addressable[target_id] = int(len(texels[0]))
        np.savez_compressed(
            args.out / f"{target_id}-uv.npz",
            uv=uv.astype(np.float32),
            groups=groups.astype(np.uint8),
            obj_name=obj_name,
        )
        print(f"[uv] {target_id:12s} ({obj_name:16s}): {addressable[target_id]:6d} addressable texels @ {args.size}x{args.size}", flush=True)

    # Pose cap & windshaft per camera and cast BVH visibility rays
    cap = bpy.data.objects.get("part:cap")
    ws = bpy.data.objects.get("part:windshaft")
    cap_rest = cap.matrix_basis.copy() if cap else None
    ws_rest = ws.matrix_basis.copy() if ws else None

    sample_counts: dict[str, dict[str, int]] = {}
    for cam_key, cspec in CAM_TARGETS.items():
        if cam_key not in cams:
            continue
        cam_cfg = cams[cam_key]
        if cap and cap_rest:
            cap.matrix_basis = cap_rest @ Matrix.Rotation(math.radians(float(cam_cfg.get("cap_yaw_deg", 0.0))), 4, "Z")
        if ws and ws_rest:
            ws.matrix_basis = ws_rest @ Matrix.Rotation(math.radians(float(cam_cfg.get("sail_roll_deg", 0.0))), 4, "Y")
        bpy.context.view_layer.update()

        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        cam_pos = np.array(cam_cfg["pos"], dtype=np.float64)
        R_wc = cam_R_from_ypr(*cam_cfg["ypr"])
        f_mm = float(cam_cfg["f_mm"])
        bvh, bvh_names = build_world_bvh(cached, cam_pos, R_wc, f_mm, W, H)

        valid_std = np.load(args.masks / f"{cam_key}_valid.npy")
        valid_deck = np.load(args.masks / f"{cam_key}_deck_valid.npy")
        print(f"[cam {cam_key}] BVH built ({len(bvh_names)} tris), projecting {cspec['targets']}...", flush=True)
        sample_counts[cam_key] = {}
        for tid in cspec["targets"]:
            obj, texels = maps[tid]
            vm = valid_deck if tid == "stage-deck" else valid_std
            n_vis = project_target_in_cam(
                obj, tid, texels, cam_cfg, vm, bvh, bvh_names,
                base_weight=float(cspec["weight"]),
                erode_px=int(cspec["erode_px"]),
                obs_dir=obs_dir,
                cam_key=cam_key,
            )
            sample_counts[cam_key][tid] = n_vis

    geom = {
        "sourceGlb": str(args.glb.relative_to(ROOT)),
        "sourceGlbSha256": digest,
        "size": args.size,
        "groups": wp24c_uv.GROUP,
        "targets": list(wp24c_uv.TARGETS),
        "addressableTexels": addressable,
        "samples": sample_counts,
        "cameras": {k: {"file_rel": cams[k]["file_rel"], "rms_px": cams[k].get("rms_px")} for k in CAM_TARGETS if k in cams},
        "elapsedSec": round(time.time() - t0, 2),
    }
    (args.out / "geometry.json").write_text(json.dumps(geom, indent=2) + "\n")
    print(f"Done in {geom['elapsedSec']}s -> {args.out / 'geometry.json'}")


if __name__ == "__main__":
    main()
