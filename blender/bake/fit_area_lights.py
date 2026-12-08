#!/usr/bin/env python3
"""Linear-basis real-light solver for WP-22 6x6 grid calibration.

Because Cycles path tracing is strictly linear in every light's wattage and RGB color,
we render one fast low-sample linear EXR basis image per REAL light source (sky/portals,
each window, each festoon, each bulb/lantern/fixture), then solve globally in Python
(scipy.optimize) under exact Khronos PBR Neutral tone mapping to minimize 6x6 grid
luminance & R/B error + p10/p50/p90 error subject to clip <= his + 0.5%.

Usage:
  # 1. Render basis inside Blender (via gpu.py):
  Blender -b --python blender/bake/fit_area_lights.py -- --mode render-basis --area ground-floor-rest
  # 2. Solve optimal real-light intensities & colors in system Python:
  python3 blender/bake/fit_area_lights.py --mode solve --area ground-floor-rest
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]


def khronos_pbr_neutral_to_srgb(lin_rgb: np.ndarray) -> np.ndarray:
    """Exact Khronos PBR Neutral tone mapper (matching Three.js NeutralToneMapping) + sRGB."""
    c = np.maximum(lin_rgb, 0.0)
    start_comp = 0.8 - 0.04
    desat = 0.15

    x = np.min(c, axis=-1, keepdims=True)
    offset = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = np.maximum(c - offset, 0.0)

    peak = np.max(c, axis=-1, keepdims=True)
    d = 1.0 - start_comp
    new_peak = 1.0 - d * d / np.maximum(peak + d - start_comp, 1e-6)
    scale = new_peak / np.maximum(peak, 1e-6)
    comp = c * scale
    g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0)
    comp = comp * (1.0 - g) + new_peak * g

    tm = np.where(peak < start_comp, c, comp)
    tm = np.clip(tm, 0.0, 1.0)
    srgb = np.where(tm <= 0.0031308, tm * 12.92, 1.055 * np.power(np.maximum(tm, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def run_render_basis(args: argparse.Namespace) -> None:
    import bpy
    from mathutils import Matrix

    sys.path.insert(0, str(SCRIPT_DIR))
    import bake_area as ba

    cfg_all = ba.load_areas(args.config)
    area_cfg = cfg_all["areas"][args.area]
    glb_in = Path(args.glb).resolve()
    suffix = f"_{args.out_suffix}" if args.out_suffix else ""
    out_dir = (REPO_ROOT / "local/bake" / f"basis_{args.area}{suffix}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_in))
    sc = bpy.context.scene
    ba.configure_cycles_metal(sc, samples=args.samples, max_bounces=8)
    sc.cycles.use_denoising = True

    lighting_json = REPO_ROOT / cfg_all["lighting_preset_file"]
    preset_id = cfg_all["default_preset"]
    preset = ba.setup_world_hdri(sc, lighting_json, preset_id)
    base_tm_exp = float(preset.get("threejs", {}).get("toneMappingExposure", 1.0))

    # Build area + neighbor lights exactly like bake_area.py
    lights_info = ba.setup_area_lights(sc, area_cfg, all_areas=cfg_all["areas"])

    # Camera + rig pose (with optional override for secondary cameras such as rr_t11.5)
    rcfg = dict(area_cfg["reference_camera"])
    if args.cam_file:
        rcfg = {
            "source": "match_cameras",
            "match_cameras_file": args.cam_file,
            "key": args.cam_key,
            "width": 1280,
            "clip_start": 0.05,
        }
    if args.spindle_part:
        rcfg["runner_spindle_part"] = args.spindle_part
    if args.spindle_deg is not None:
        rcfg["runner_spindle_deg"] = float(args.spindle_deg)
    cam_data = bpy.data.cameras.new("WP22_BasisCam")
    cam_obj = bpy.data.objects.new("WP22_BasisCam", cam_data)
    sc.collection.objects.link(cam_obj)
    rw_full, rh_full, solved_ref_img, _, pose_meta = ba.configure_reference_camera(cam_obj, cam_data, rcfg)
    sc.camera = cam_obj

    # Apply rig pose for open chalk / Red Room runners (identical to bake_area.py)
    if "runner_spindle_deg" in pose_meta:
        sp_part = pose_meta.get("runner_spindle_part", rcfg.get("runner_spindle_part", "part:spindle-s"))
        sp = bpy.data.objects.get(sp_part)
        if sp is not None:
            sp.matrix_basis = sp.matrix_basis @ Matrix.Rotation(math.radians(pose_meta["runner_spindle_deg"]), 4, "Z")
            bpy.context.view_layer.update()
            print(f"[basis] Posed {sp_part} by {pose_meta['runner_spindle_deg']:+.2f} deg")

    # Hydrate stripped (0-image) GLB materials from assets/materials PNGs via library.json, and neutralize clear window glass
    lib_materials = ba.load_material_library(ba.REPO_ROOT)
    img_cache: dict = {}
    hydr_n = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        uv0_name = obj.data.uv_layers[0].name if len(obj.data.uv_layers) > 0 else None
        for slot in obj.material_slots:
            if ba.is_transparent_window_glass(slot.material):
                ba.make_pure_transparent_bake_shader(slot.material)
            elif slot.material is not None and ba.hydrate_stripped_library_material(
                slot.material, uv0_name, lib_materials, ba.REPO_ROOT, img_cache
            ):
                hydr_n += 1
    if hydr_n:
        print(f"[basis] Hydrated {hydr_n} stripped material slots with {len(img_cache)} library PNG textures")

    # Apply chalk dust bounce shader if configured for this area (same as bake_area.py)
    bake_cfg = area_cfg["bake"]
    chalk_albedo = bake_cfg.get("chalk_bounce_floor_albedo")
    if chalk_albedo is not None:
        chalk_radius = float(bake_cfg.get("chalk_bounce_radius_m", 4.0))
        chalk_center = bake_cfg.get("chalk_bounce_center_b", [0.73, -1.66, 0.0])
        cp = str(bake_cfg.get("chalk_pair", "s"))
        chalk_runners = (f"part:runner-{cp}-1", f"part:runner-{cp}-2")
        chalk_bed = f"part:bed-{cp}"
        chalk_frame = (f"part:runner-frame-{cp}", f"part:sweeps-{cp}")
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if obj.name in ("part:floor-0", chalk_bed, *chalk_runners, *chalk_frame):
                all_over = 0.0
                if obj.name in chalk_runners:
                    all_over = 0.78
                elif obj.name == chalk_bed:
                    all_over = 0.55
                elif obj.name in chalk_frame:
                    all_over = 0.45
                for slot in obj.material_slots:
                    if slot.material:
                        ba.apply_chalk_dust_bounce_shader(slot.material, chalk_center, chalk_radius, chalk_albedo, all_over_strength=all_over)

    rw = args.width
    rh = int(round(rw * (rh_full / rw_full)))
    sc.render.resolution_x = rw
    sc.render.resolution_y = rh
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "32"

    world_bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
    orig_world_strength = float(world_bg.inputs["Strength"].default_value)

    light_col = bpy.data.collections.get("WP22_BakeLights")
    all_light_objs = list(light_col.objects) if light_col else []
    non_portal = [lo for lo in all_light_objs if not (lo.data.type == "AREA" and getattr(lo.data.cycles, "is_portal", False))]
    orig_states = {lo.name: (float(lo.data.energy), tuple(lo.data.color)) for lo in non_portal}

    def render_exr_np(tag: str) -> np.ndarray:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "out.exr"
            sc.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(fp))
            buf = np.empty(rw * rh * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            bpy.data.images.remove(img)
        arr = buf.reshape(rh, rw, 4)[::-1, :, :3].copy()
        arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=0.0)
        print(f"[basis] {tag:34s}: mean={arr.mean():.4f} p95={np.percentile(arr, 95):.4f} ({time.time()-t0:.1f}s)")
        return arr

    # Turn all non-portal lights off first
    for lo in non_portal:
        lo.data.energy = 0.0

    # 1. World sky HDRI basis (through all real cutouts/portals)
    world_bg.inputs["Strength"].default_value = orig_world_strength
    sky_arr = render_exr_np("world_sky")
    np.save(out_dir / "world_sky.npy", sky_arr)

    # 2. Each individual real light at unit white (1.0, 1.0, 1.0) and REF_POWER = 100 W
    world_bg.inputs["Strength"].default_value = 0.0
    ref_power = 100.0
    basis_entries = []
    for lo in non_portal:
        for other in non_portal:
            other.data.energy = 0.0
        lo.data.energy = ref_power
        lo.data.color = (1.0, 1.0, 1.0)
        lid = lo.name.removeprefix("light_")
        arr = render_exr_np(lid)
        np.save(out_dir / f"{lid}.npy", arr)
        e0, c0 = orig_states[lo.name]
        is_window = ("win" in lid.lower()) or ("door" in lid.lower()) or ("glass" in lid.lower())
        is_lantern = "lantern" in lid.lower()
        basis_entries.append({
            "id": lid,
            "is_neighbor": lid.startswith("nb_"),
            "kind": "window" if is_window else ("lantern" if is_lantern else "lamp"),
            "ref_power_w": ref_power,
            "orig_power_w": e0,
            "orig_color": [round(float(x), 4) for x in c0],
            "mean_lin": round(float(arr.mean()), 6),
        })

    meta = {
        "area": args.area,
        "width": rw,
        "height": rh,
        "samples": args.samples,
        "base_tm_exp": base_tm_exp,
        "orig_exposure_scale": float(bake_cfg.get("exposure_scale", 1.0)),
        "ref_image": solved_ref_img,
        "basis": basis_entries,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[basis] Saved {len(basis_entries)+1} basis tensors -> {out_dir}")


def run_solve(args: argparse.Namespace) -> None:
    from PIL import Image
    from scipy.optimize import minimize

    sys.path.insert(0, str(SCRIPT_DIR))
    import grid_diff as gd

    suffix = f"_{args.out_suffix}" if args.out_suffix else ""
    bdir = (REPO_ROOT / "local/bake" / f"basis_{args.area}{suffix}").resolve()
    meta = json.loads((bdir / "meta.json").read_text())
    W, H = meta["width"], meta["height"]
    base_tm_exp = float(meta["base_tm_exp"])
    ref_path = Path(meta["ref_image"])

    his_im = Image.open(ref_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    his_arr = np.asarray(his_im, dtype=np.float32) / 255.0
    his_Y = (0.2126 * his_arr[..., 0] + 0.7152 * his_arr[..., 1] + 0.0722 * his_arr[..., 2]) * 255.0
    his_p10, his_p50, his_p90 = [float(x) for x in np.percentile(his_Y, [10, 50, 90])]
    his_clip = float(np.mean(np.max(his_arr, axis=-1) >= 0.992) * 100.0)

    grid = 6
    ch, cw = H // grid, W // grid
    his_lum = np.zeros((grid, grid), dtype=np.float64)
    his_rb = np.zeros((grid, grid), dtype=np.float64)
    for r in range(grid):
        for c in range(grid):
            sy = his_Y[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            sr = his_arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            his_lum[r, c] = float(sy.mean())
            m = sr.mean(axis=(0, 1))
            his_rb[r, c] = float(m[0] / max(float(m[2]), 1e-3))

    # Stream emissive baseline one basis file at a time in float32 (never hold a full float64 stack in RAM;
    # peak memory budget <= 256 MB RSS for width <= 640, single-threaded BLAS/OpenMP via gpu.py).
    sky_raw = np.load(bdir / "world_sky.npy").astype(np.float32)
    emissive_est = sky_raw.copy()
    for e in meta["basis"]:
        arr_tmp = np.load(bdir / f"{e['id']}.npy").astype(np.float32)
        np.minimum(emissive_est, arr_tmp, out=emissive_est)
        del arr_tmp
    sky = np.maximum(sky_raw - emissive_est, 0.0)
    del sky_raw

    orig_exp = float(meta["orig_exposure_scale"])
    only_ids = {s.strip() for s in args.only_ids.split(",") if s.strip()} if args.only_ids else None
    entries = []
    bases = []
    fixed_const_lin = np.zeros_like(sky, dtype=np.float32)
    before_lin = (sky + emissive_est) * np.float32(orig_exp)
    for e in meta["basis"]:
        arr = np.maximum(np.load(bdir / f"{e['id']}.npy").astype(np.float32) - emissive_est, 0.0)
        col0 = np.array(e["orig_color"], dtype=np.float32)
        contrib0 = arr * np.float32(orig_exp * (e["orig_power_w"] / e["ref_power_w"])) * col0[None, None, :]
        before_lin += contrib0
        if e["mean_lin"] <= 1e-5:
            del arr, contrib0
            continue
        is_fixed = (args.fix_neighbors and e.get("is_neighbor", False)) or (only_ids is not None and e["id"] not in only_ids)
        if is_fixed:
            fixed_const_lin += contrib0
            del arr, contrib0
        else:
            entries.append(e)
            bases.append(arr)
            del contrib0

    # Optional 6x6 cell weight matrix (defaults to uniform 1.0)
    W_cell = np.ones((grid, grid), dtype=np.float64)
    if args.large_area_weights == "runners-n":
        # Weight large-area framing cells: big right post (c5), walls (r0..r2 c0, r0..r1 c1..c4), floor edges (r4..r5)
        W_cell[:, 5] = 2.8
        W_cell[0:3, 0] = 2.5
        W_cell[0:2, 1:5] = 2.0
        W_cell[4, [0, 1, 4]] = 2.5
        W_cell[5, 0:5] = 2.8
    W_norm = W_cell / W_cell.mean()

    # Color temperature interpolation helper: t in [0, 1] -> physical RGB
    def color_for(kind: str, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        if kind == "window":
            # Cool overcast 8500K -> neutral overcast 5500K
            c0 = np.array([0.55, 0.80, 1.00], dtype=np.float64)
            c1 = np.array([0.96, 0.98, 1.00], dtype=np.float64)
        elif kind == "lantern":
            # Deep tungsten amber 2000K -> warm bulb 3200K
            c0 = np.array([1.00, 0.50, 0.14], dtype=np.float64)
            c1 = np.array([1.00, 0.82, 0.54], dtype=np.float64)
        else:
            # Warm festoon 2500K -> warm-neutral 4200K
            c0 = np.array([1.00, 0.72, 0.40], dtype=np.float64)
            c1 = np.array([1.00, 0.96, 0.88], dtype=np.float64)
        return c0 * (1.0 - t) + c1 * t

    # Normalized variables u in [0, 1]: u[0] -> exposure_scale, u[1+2i] -> power_w / max_w, u[2+2i] -> temp_t
    max_ws = [args.max_win_w if e["kind"] == "window" else args.max_lamp_w for e in entries]
    exp_lo = orig_exp if args.fix_exposure else args.exp_min
    exp_hi = orig_exp if args.fix_exposure else args.exp_max
    u0_exp = 0.5 if args.fix_exposure else float(np.clip((orig_exp - exp_lo) / max(exp_hi - exp_lo, 1e-4), 0.0, 1.0))
    u0 = [u0_exp]
    for e, mw in zip(entries, max_ws):
        u0.append(min(max(e["orig_power_w"] / mw, 0.02), 0.95))
        u0.append(0.5)
    bounds = [(0.5, 0.5) if args.fix_exposure else (0.0, 1.0)] + [(0.0, 1.0)] * (len(u0) - 1)

    def unpack(u: np.ndarray) -> tuple[float, list[tuple[float, float]]]:
        exp = orig_exp if args.fix_exposure else (exp_lo + float(u[0]) * (exp_hi - exp_lo))
        pairs = []
        for i, mw in enumerate(max_ws):
            pw = float(u[1 + 2 * i]) * mw
            tt = float(u[2 + 2 * i])
            pairs.append((pw, tt))
        return exp, pairs

    # Optional pixel-level face mask scaling (if runner-n-2 currently has hand boost)
    face_scale_img = None
    if args.face_mask and args.face_albedo_scale != 1.0:
        fm = Image.open(args.face_mask).convert("L").resize((W, H), Image.Resampling.NEAREST)
        mask = (np.asarray(fm, dtype=np.float64) > 127)[..., None]
        face_scale_img = np.where(mask, float(args.face_albedo_scale), 1.0)
        print(f"[solve] Applying runner face albedo scale {args.face_albedo_scale:.3f} on {int(mask.sum())} masked pixels")

    def synth(u: np.ndarray) -> np.ndarray:
        exp, pairs = unpack(u)
        lin = (sky + emissive_est) * exp + fixed_const_lin
        for i, (e, (pw, tt)) in enumerate(zip(entries, pairs)):
            col = color_for(e["kind"], tt)
            lin = lin + bases[i] * (exp * (pw / e["ref_power_w"])) * col[None, None, :]
        if face_scale_img is not None:
            lin = lin * face_scale_img
        return khronos_pbr_neutral_to_srgb(lin * base_tm_exp)

    def loss(u: np.ndarray) -> float:
        srgb = synth(u)
        Y = (0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]) * 255.0
        Yb = Y[: ch * grid, : cw * grid].reshape(grid, ch, grid, cw).mean(axis=(1, 3))
        Rb = srgb[: ch * grid, : cw * grid, 0].reshape(grid, ch, grid, cw).mean(axis=(1, 3))
        Bb = srgb[: ch * grid, : cw * grid, 2].reshape(grid, ch, grid, cw).mean(axis=(1, 3))
        rb = Rb / np.maximum(Bb, 1e-3)

        rel = (Yb - his_lum) / np.maximum(his_lum, 15.0)
        excess15 = np.maximum(np.abs(rel) - 0.15, 0.0)
        l_grid = float(np.mean(W_norm * (rel * rel + 4.0 * excess15 * excess15)))
        l_rb = float(np.mean(W_norm * np.minimum((rb - his_rb) ** 2, 4.0)))

        p10, p50, p90 = np.percentile(Y, [10, 50, 90])
        l_pct = (
            ((p10 - his_p10) / max(his_p10, 15.0)) ** 2
            + ((p50 - his_p50) / max(his_p50, 15.0)) ** 2
            + ((p90 - his_p90) / max(his_p90, 15.0)) ** 2
        ) / 3.0

        clip_pct = float(np.mean(np.max(srgb, axis=-1) >= 0.992) * 100.0)
        clip_over = max(clip_pct - (his_clip + 0.35), 0.0)
        l_clip = 2.0 * (clip_over ** 2)

        return l_grid + 0.08 * l_rb + 0.45 * l_pct + l_clip

    res = minimize(
        loss,
        np.array(u0, dtype=np.float64),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 200, "eps": 1e-3, "ftol": 1e-8},
    )
    uf = res.x
    exp_f, pairs_f = unpack(uf)
    tag = f"{args.area}{suffix}"
    print(f"\n=== LINEAR-BASIS FIT FOR {tag} (success={res.success}, loss={res.fun:.4f}, nit={res.nit}) ===")
    print(f"  exposure_scale = {exp_f:.3f} (was {meta['orig_exposure_scale']:.3f})")
    fitted_lights = {}
    for e, (pw, tt) in zip(entries, pairs_f):
        col = [round(float(v), 3) for v in color_for(e["kind"], tt)]
        fitted_lights[e["id"]] = {"power_w": round(pw, 1), "color": col, "kind": e["kind"], "is_neighbor": e["is_neighbor"]}
        print(f"  {e['id']:36s} [{e['kind']:7s}]: power_w = {pw:6.1f} (was {e['orig_power_w']:5.1f})  color = {col}")

    before_srgb = khronos_pbr_neutral_to_srgb(
        (before_lin * face_scale_img if face_scale_img is not None else before_lin) * base_tm_exp
    )
    before_png = bdir / "before_fit.png"
    Image.fromarray((before_srgb * 255.0 + 0.5).astype(np.uint8)).save(before_png)

    srgb_f = synth(uf)
    pred_png = bdir / "predicted_fit.png"
    Image.fromarray((srgb_f * 255.0 + 0.5).astype(np.uint8)).save(pred_png)

    his_g = gd.compute_grid(ref_path, grid=6, resize_to=(W, H))
    before_g = gd.compute_grid(before_png, grid=6)
    pred_g = gd.compute_grid(pred_png, grid=6)
    before_diff = gd.summarize_diff(his_g, before_g)
    diff = gd.summarize_diff(his_g, pred_g)

    gd.print_report(tag, f"BEFORE-{tag}", his_g, before_g, before_diff, label="BEFORE")
    gd.print_report(tag, f"AFTER-{tag}", his_g, pred_g, diff, label="AFTER")

    # Compact 6x6 BEFORE -> AFTER per-cell luminance & R/B summary table
    print(f"\n=== 6x6 PER-CELL BEFORE -> AFTER SUMMARY ({tag}) ===")
    print("cell   |  REF Y |  BEF Y (err%) ->  AFT Y (err%) | REF RB | BEF RB -> AFT RB")
    for r in range(6):
        for c in range(6):
            hr = his_g["lum"][r][c]
            by = before_g["lum"][r][c]
            ay = pred_g["lum"][r][c]
            b_err = (by - hr) / max(hr, 1.0) * 100.0
            a_err = (ay - hr) / max(hr, 1.0) * 100.0
            hrb = his_g["rb"][r][c]
            brb = before_g["rb"][r][c]
            arb = pred_g["rb"][r][c]
            print(
                f"r{r}c{c}  | {hr:6.1f} | {by:6.1f} ({b_err:+5.1f}%) -> {ay:6.1f} ({a_err:+5.1f}%) | "
                f"{hrb:6.2f} | {brb:6.2f} -> {arb:6.2f}"
            )

    (bdir / "fit_result.json").write_text(
        json.dumps(
            {
                "area": args.area,
                "tag": tag,
                "exposure_scale": round(exp_f, 3),
                "orig_exposure_scale": round(orig_exp, 3),
                "lights": fitted_lights,
                "his": his_g,
                "before": before_g,
                "before_diff": before_diff,
                "pred": pred_g,
                "diff": diff,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved before ({before_png}) and predicted fit ({pred_png})")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["render-basis", "solve"], required=True)
    ap.add_argument("--area", required=True)
    ap.add_argument("--glb", default=str(REPO_ROOT / "blender/out/mill.glb"))
    ap.add_argument("--config", default=str(SCRIPT_DIR / "areas.json"))
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--exp-min", type=float, default=0.35)
    ap.add_argument("--exp-max", type=float, default=3.20)
    ap.add_argument("--max-win-w", type=float, default=350.0)
    ap.add_argument("--max-lamp-w", type=float, default=200.0)
    ap.add_argument("--face-mask", default="")
    ap.add_argument("--face-albedo-scale", type=float, default=1.0)
    ap.add_argument("--fix-neighbors", action="store_true", help="Lock nb_* lights to their fixed physical neighbor-area power/color")
    ap.add_argument("--fix-exposure", action="store_true", help="Lock exposure_scale to orig_exposure_scale (for secondary-camera room fits)")
    ap.add_argument("--only-ids", default="", help="Comma-separated light IDs to fit; all other lights stay fixed at orig power/color")
    ap.add_argument("--cam-file", default="", help="Optional match_cameras JSON override (e.g. local/bake/cameras_2042_rr_solve.json)")
    ap.add_argument("--cam-key", default="", help="Optional key inside --cam-file (e.g. rr_t11.5)")
    ap.add_argument("--spindle-part", default="", help="Optional spindle part override (e.g. part:spindle-n)")
    ap.add_argument("--spindle-deg", type=float, default=None, help="Optional spindle rotation override in degrees")
    ap.add_argument("--out-suffix", default="", help="Optional suffix for basis_<area>_<suffix> directory")
    ap.add_argument("--large-area-weights", default="", help="Optional large-area 6x6 cell weight profile (e.g. 'runners-n')")
    args = ap.parse_args(argv)
    if args.mode == "render-basis":
        run_render_basis(args)
    else:
        run_solve(args)


if __name__ == "__main__":
    main()
