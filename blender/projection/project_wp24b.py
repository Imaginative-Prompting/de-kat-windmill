#!/usr/bin/env python3
"""Blender BVH-visibility camera projection baker for WP-24b:
  - Area (a) Drive Floor (IMG_2037): stone-wheel-n, stone-wheel-s, lantern, lower-wallower, cam-wheel, upright-shaft, floor-1
  - Area (b) Kapperij & Red Room (IMG_2053): tub, kapperij-frame, stamperpotten, runner-s-1, runner-s-2, bed-s

Follows the grind work's exact visibility & UV sidecar contract (blender/projection/project.py):
  - Full-scene BVH first-hit raycast against ALL meshes in mill.glb (2 mm tolerance, cos(incidence) > 0.16)
  - Per-frame conservative exclusion masks for visitors, ropes, yellow cloth apron, green model windmill,
    Red Room window mullion, blue glass reflections, and clipped highlights
  - Saves rest-pose `<area>-uv.blend` carrying `UVMap_Footage` (preserving UV0 untouched) + per-object `*-uv.npz`
    + `observations/*.npz` + `geometry.json` (with source GLB SHA-256).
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from wp24b_uv import DRIVE_TARGETS, KAPPERIJ_TARGETS, GROUP, LAYER, assign, samples


def _rotation(rvec: list[float] | np.ndarray) -> np.ndarray:
    v = np.asarray(rvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    return np.array(Matrix.Rotation(theta, 3, Vector(v).normalized()), dtype=np.float64)


def _world_bvh(cached: list, eye: np.ndarray, R: np.ndarray, K: np.ndarray, w: int, h: int, exclude_names: set[str] | None = None):
    verts, faces, names = [], [], []
    offset = 0
    excl = exclude_names or set()
    for obj, points, triangles in cached:
        if obj.name in excl:
            continue
        mx = np.array(obj.matrix_world, dtype=np.float64)
        world = points @ mx[:3, :3].T + mx[:3, 3]
        q = (world - eye) @ R.T
        nx = q[:, 0] * K[0, 0] + q[:, 2] * K[0, 2]
        ny = q[:, 1] * K[1, 1] + q[:, 2] * K[1, 2]
        good = np.ones(len(triangles), bool)
        for signed in (q[:, 2] - 0.005, nx, w * q[:, 2] - nx, ny, h * q[:, 2] - ny):
            good &= ~(signed[triangles] < 0).all(axis=1)
        tri = triangles[good]
        if not len(tri):
            continue
        ids, idx = np.unique(tri, return_inverse=True)
        verts.extend(world[ids].tolist())
        faces.extend((offset + idx.reshape(-1, 3)).tolist())
        names.extend([obj.name] * len(tri))
        offset += len(ids)
    return BVHTree.FromPolygons(verts, faces, all_triangles=True), names


def _poly_mask_norm(size_wh: tuple[int, int], norm_polys: list[list[list[float]]]) -> np.ndarray:
    w, h = size_wh
    yy, xx = np.mgrid[:h, :w] + 0.5
    mask = np.zeros((h, w), bool)
    for poly in norm_polys:
        pts = [(x * w, y * h) for x, y in poly]
        hit = np.zeros((h, w), bool)
        for (x, y), (a, b) in zip(pts, pts[1:] + pts[:1]):
            if y != b:
                hit ^= ((y > yy) != (b > yy)) & (xx < (a - x) * (yy - y) / (b - y) + x)
        mask |= hit
    return mask


def _frame_exclusion_mask(area: str, fkey: str, img_rgb: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Return boolean mask (H_m, W_m) where True = EXCLUDED (visitor, rope, cloth apron, mullion, glare, model windmill)."""
    w, h = size_wh
    excl = np.zeros((h, w), bool)

    # Downscale image to mask resolution (480x270) for fast colour/glare/rope masking
    # Pure numpy stride-sample (no PIL/cv2 required inside Blender!)
    ih, iw = img_rgb.shape[:2]
    sy = np.linspace(0, ih - 1, h).astype(int)
    sx = np.linspace(0, iw - 1, w).astype(int)
    small = img_rgb[np.ix_(sy, sx)].astype(np.float32) / 255.0
    r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    if area == "drive-floor":
        # Exclude visitors & yellow/grey spindle dust cloth apron!
        if fkey in ("ref2037", "f00213", "f00246", "f00276", "f00303"):
            excl |= _poly_mask_norm(
                (w, h),
                [
                    [[0.02, 0.54], [0.14, 0.54], [0.14, 0.72], [0.02, 0.72]],  # bald visitor left
                    [[0.33, 0.60], [0.43, 0.60], [0.43, 0.75], [0.33, 0.75]],  # blue-jacket visitor center-left
                    [[0.36, 0.66], [0.78, 0.66], [0.78, 1.00], [0.36, 1.00]],  # unmodeled wooden railing slats + spindle cloth apron
                    [[0.92, 0.48], [1.00, 0.48], [1.00, 0.60], [0.92, 0.60]],  # glowing green EXIT box
                ],
            )
        else:
            # Tilted floor frames (f354, f363): exclude upper visitors, railing pickets & yellow/grey spindle apron!
            excl |= _poly_mask_norm(
                (w, h),
                [
                    [[0.00, 0.00], [0.42, 0.00], [0.42, 0.30], [0.00, 0.30]],  # two upper visitors
                    [[0.44, 0.05], [0.66, 0.05], [0.66, 0.60], [0.44, 0.60]],  # yellow/grey apron + shaft collar
                    [[0.22, 0.25], [0.54, 0.25], [0.54, 0.52], [0.22, 0.52]],  # wooden railing pickets
                ],
            )
        # Also mask vivid yellow cloth & vivid blue visitor jacket pixels anywhere!
        excl |= (r > 0.55) & (g > 0.42) & (b < 0.22)  # yellow apron
        excl |= (b > 0.32) & (b > 1.35 * r) & (g < 0.45)  # blue visitor jacket
        excl |= (lum > 0.94)  # blown exterior window panes

    elif area == "kapperij-redroom":
        if fkey.startswith("rr_"):
            # Red Room viewing-window frames: exclude vertical dark glass mullion, Christmas garland,
            # upper-right blue sky window reflections, dark wall/ceiling outside stone+bed silhouette!
            if fkey == "rr_t10.5":
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.00, 0.00], [0.36, 0.00], [0.36, 1.00], [0.00, 1.00]],  # foreground Christmas garland
                        [[0.55, 0.00], [1.00, 0.00], [1.00, 1.00], [0.55, 1.00]],  # pale mullion casing + black mullion + right glass glare
                    ],
                )
            elif fkey == "rr_t11.0":
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.50, 0.00], [1.00, 0.00], [1.00, 1.00], [0.50, 1.00]],  # pale mullion casing + black mullion + right glass glare
                        [[0.00, 0.00], [0.34, 0.00], [0.34, 0.60], [0.00, 0.60]],  # left background wall/hoist chain
                    ],
                )
            else:  # rr_t11.5 (ref_2053_redroom)
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.49, 0.00], [1.00, 0.00], [1.00, 1.00], [0.49, 1.00]],  # pale mullion casing + black mullion + right glass glare
                        [[0.00, 0.00], [0.34, 0.00], [0.34, 0.60], [0.00, 0.60]],  # left background wall/hoist chain
                    ],
                )
            # Exclude top ceiling shadow, ALL cool/blue sky reflections on glass, and dark room background!
            excl |= _poly_mask_norm((w, h), [[[0.00, 0.00], [1.00, 0.00], [1.00, 0.16], [0.00, 0.16]]])
            excl |= (b > 0.85 * r) & (b > 0.20)  # cool/blue glass glare
            excl |= (lum < 0.20)  # dark background wall/ceiling/mullion fringes
        else:
            # Kapperij frames (ref2053_kap, kap_f02220, kap_f02595):
            # Exclude hanging white hoist ropes (schorttouwen), open chisel-slot background window, & green model windmill!
            if fkey == "ref2053_kap":
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.58, 0.00], [1.00, 0.00], [1.00, 0.64], [0.58, 0.64]],  # foreground white hoist ropes + chisel slot
                        [[0.00, 0.22], [0.46, 0.22], [0.46, 1.00], [0.00, 1.00]],  # windows & far wall
                    ],
                )
            elif fkey == "kap_f02220":
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.26, 0.00], [0.52, 0.00], [0.52, 0.48], [0.26, 0.48]],  # white hoist ropes
                        [[0.39, 0.24], [0.62, 0.20], [0.62, 0.50], [0.39, 0.50]],  # open chisel slot + rear bright window
                        [[0.83, 0.00], [1.00, 0.00], [1.00, 1.00], [0.83, 1.00]],  # green model windmill pole on far right
                        [[0.75, 0.00], [1.00, 0.00], [1.00, 0.46], [0.75, 0.46]],  # green model windmill upper canopy
                    ],
                )
            elif fkey in ("kap_f02595", "kap_f02670"):
                excl |= _poly_mask_norm(
                    (w, h),
                    [
                        [[0.22, 0.00], [0.50, 0.00], [0.50, 0.36], [0.22, 0.36]],  # white hoist ropes
                        [[0.39, 0.10], [0.63, 0.08], [0.63, 0.42], [0.39, 0.42]],  # open chisel slot + rear bright window
                        [[0.82, 0.00], [1.00, 0.00], [1.00, 1.00], [0.82, 1.00]],  # green model windmill pole on far right
                        [[0.78, 0.00], [1.00, 0.00], [1.00, 0.38], [0.78, 0.38]],  # green model windmill upper canopy
                    ],
                )
            # Also exclude bright pale rope strands / rear window panes (high lum + low saturation) & green model windmill!
            sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            excl |= (lum > 0.62) & (sat < 0.22)  # bright white/cream hanging ropes & blown windows
            excl |= (g > 1.15 * r) & (g > 1.10 * b) & (g > 0.22)  # green miniature model windmill

    # Dilate exclusion mask conservatively by 3 pixels so rope/visitor fringes NEVER bleed onto geometry!
    for _ in range(3):
        excl |= (np.roll(excl, 1, 0) | np.roll(excl, -1, 0) | np.roll(excl, 1, 1) | np.roll(excl, -1, 1))
    return excl


def _load_image_rgb_blender(path: Path) -> np.ndarray:
    im = bpy.data.images.load(str(path.resolve()), check_existing=True)
    w, h = im.size[0], im.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    rgba = buf.reshape(h, w, 4)[::-1, :, :3]  # flip Blender bottom-up -> OpenCV top-down!
    bpy.data.images.remove(im)
    return np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)


def export_static_xyz(args) -> None:
    anchor_doc = json.loads(args.anchor.read_text())
    f0 = anchor_doc["frames"][0]
    K = np.array(anchor_doc["K"], dtype=np.float64)
    W, H = int(anchor_doc["width"]), int(anchor_doc["height"])
    sw, sh = 960, 540
    scale = W / float(sw)
    K_s = K.copy()
    K_s[:2] /= scale
    K_inv = np.linalg.inv(K_s)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    bpy.context.view_layer.update()

    # Exclude rotating gears/runners so static XYZ map lands strictly on walls, floors, frames, ceilings, and static beds!
    moving = {
        "part:stone-wheel-n", "part:stone-wheel-s", "part:lantern", "part:lower-wallower",
        "part:cam-wheel", "part:camshaft", "part:upright-shaft", "part:spindle-n", "part:spindle-s",
        "part:runner-n-1", "part:runner-n-2", "part:runner-s-1", "part:runner-s-2",
        "part:chisel-1", "part:chisel-2", "part:chisel-3", "part:chisel-4",
        "part:pestle-1", "part:pestle-2",
    }
    cached = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        pts = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
        tris = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        if len(tris):
            cached.append((obj, pts, tris))

    R = _rotation(f0["rvec"])
    t = np.array(f0["tvec"], dtype=np.float64)
    eye = -R.T @ t
    bvh, _ = _world_bvh(cached, eye, R, K, W, H, exclude_names=moving)

    xyz = np.full((sh, sw, 3), np.nan, dtype=np.float32)
    src = Vector(eye)
    Rt = R.T
    for y in range(sh):
        for x in range(sw):
            ray_c = K_inv @ np.array([x + 0.5, y + 0.5, 1.0])
            ray_w = Rt @ ray_c
            ray_w /= np.linalg.norm(ray_w)
            hit, _, _, _ = bvh.ray_cast(src, Vector(ray_w), 40.0)
            if hit is not None:
                xyz[y, x] = (hit.x, hit.y, hit.z)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "anchor_static_xyz.npy", xyz)
    valid_pct = 100.0 * float(np.isfinite(xyz[:, :, 0]).mean())
    print(f"Exported {args.out / 'anchor_static_xyz.npy'} ({sw}x{sh}, {valid_pct:.1f}% static hit coverage)")


def run_project(args) -> None:
    targets = DRIVE_TARGETS if args.area == "drive-floor" else KAPPERIJ_TARGETS
    digest = hashlib.sha256(args.glb.read_bytes()).hexdigest()
    cameras = json.loads((args.out / "cameras.json").read_text())
    K = np.array(cameras["K"], dtype=np.float64)
    W, H = int(cameras["width"]), int(cameras["height"])
    frame_size = np.array([W, H], dtype=np.float64)
    mask_size = (480, 270)

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "observations"
    cache.mkdir(exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    bpy.context.view_layer.update()

    parts = {name: bpy.data.objects["part:" + name] for name in targets}

    # Cache ALL meshes in mill.glb for exact first-hit occlusion testing!
    meshes = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        pts = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
        tris = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        if len(tris):
            meshes.append((obj, pts, tris))

    maps = {}
    for name, obj in parts.items():
        local, uv, groups = assign(obj, name)
        maps[name] = samples(obj.data, local, uv, groups, args.size)
        np.savez_compressed(
            args.out / f"{name}-uv.npz",
            uv=uv,
            loopVertices=np.array([l.vertex_index for l in obj.data.loops], np.int32),
            vertexPositions=local.astype(np.float32),
        )
        print(f"chart {name:16s}: {len(maps[name][0]):7d} addressable texels", flush=True)

    # Save rest-pose UV blend carrying UVMap_Footage alongside original UV0!
    blend_name = "drive-uv.blend" if args.area == "drive-floor" else "kapperij-uv.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str((args.out / blend_name).resolve()), copy=True, compress=True)

    spindle_s = bpy.data.objects.get("part:spindle-s")
    spindle_s_basis = spindle_s.matrix_basis.copy() if spindle_s else None

    counts = {}
    for f in cameras["frames"]:
        t0 = time.monotonic()
        fkey = str(f["key"])
        if spindle_s is not None and spindle_s_basis is not None:
            yaw_deg = float(f.get("spindle_s_yaw_deg", 0.0))
            spindle_s.matrix_basis = spindle_s_basis @ Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
            bpy.context.view_layer.update()
        R = _rotation(f["rvec"])
        tvec = np.array(f["tvec"], dtype=np.float64)
        eye = -R.T @ tvec
        # Note: for Red Room viewing-window frames (rr_*), exclude part:red-room glass partition from occluders so rays pass cleanly through the window!
        excl_objs = {"part:red-room"} if fkey.startswith("rr_") else set()
        bvh, bvh_names = _world_bvh(meshes, eye, R, K, W, H, exclude_names=excl_objs)

        img_rgb = _load_image_rgb_blender(ROOT / f["file_rel"])
        excl_mask = _frame_exclusion_mask(args.area, fkey, img_rgb, mask_size)

        counts[fkey] = {}
        allowed_targets = set(f.get("targets", targets))
        for name in targets:
            if name not in allowed_targets:
                continue
            obj = parts[name]
            idx, local, normals, groups = maps[name]
            mx = np.array(obj.matrix_world, dtype=np.float64)
            world = local @ mx[:3, :3].T + mx[:3, 3]
            world_n = normals @ np.linalg.inv(mx[:3, :3])
            world_n /= np.maximum(np.linalg.norm(world_n, axis=1)[:, None], 1e-8)

            ray = world - eye
            dist = np.linalg.norm(ray, axis=1)
            cos_inc = np.einsum("ij,ij->i", world_n, -ray) / np.maximum(dist, 1e-6)
            cam = world @ R.T + tvec
            near = cam[:, 2] > 0.05
            pix = (cam @ K.T)[:, :2] / np.where(near, cam[:, 2], 1.0)[:, None]

            mxy = np.floor(pix * np.array(mask_size) / frame_size).astype(np.int64)
            mw, mh = mask_size
            in_bounds = near & (cos_inc > 0.16) & (mxy[:, 0] >= 0) & (mxy[:, 0] < mw) & (mxy[:, 1] >= 0) & (mxy[:, 1] < mh)
            cands = np.flatnonzero(in_bounds)
            # Apply conservative visitor / rope / cloth / mullion / glare exclusion mask!
            not_excl = ~excl_mask[mxy[cands, 1], mxy[cands, 0]]
            cands = cands[not_excl]

            visible = []
            src = Vector(eye)
            obj_name = obj.name
            for i in cands:
                tgt = Vector(world[i])
                hit, _, face, _ = bvh.ray_cast(src, tgt - src, float(dist[i] + 0.003))
                if hit is not None and bvh_names[face] == obj_name and (hit - tgt).length_squared < (0.004 ** 2):
                    visible.append(i)
            seen = np.asarray(visible, dtype=np.int64)
            np.savez_compressed(
                cache / f"{name}-{fkey}.npz",
                idx=idx[seen].astype(np.int32),
                uv=pix[seen].astype(np.float32),
                weight=(cos_inc[seen] ** 2 * float(f["sharpness"])).astype(np.float32),
                group=groups[seen],
            )
            counts[fkey][name] = int(len(seen))
            print(f"  [{fkey:10s}] {name:16s}: {len(seen):6d} visible / {len(cands):6d} unmasked", flush=True)
        print(f"  frame {fkey} done in {time.monotonic() - t0:.1f}s", flush=True)

    geom_doc = {
        "area": args.area,
        "clip": cameras["clip"],
        "sourceGlb": str(args.glb),
        "sourceSha256": digest,
        "uvLayer": LAYER,
        "size": args.size,
        "frames": cameras["frames"],
        "samples": counts,
        "groups": GROUP,
        "targets": list(targets),
        "addressableTexels": {k: int(len(v[0])) for k, v in maps.items()},
    }
    (args.out / "geometry.json").write_text(json.dumps(geom_doc, indent=2) + "\n")
    print(f"Wrote {args.out / 'geometry.json'}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("export-static-xyz", "project"), required=True)
    ap.add_argument("--area", choices=("drive-floor", "kapperij-redroom"), required=True)
    ap.add_argument("--glb", type=Path, default=ROOT / "blender/out/mill.glb")
    ap.add_argument("--anchor", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args(argv)
    if args.mode == "export-static-xyz":
        export_static_xyz(args)
    else:
        run_project(args)


if __name__ == "__main__":
    main()
