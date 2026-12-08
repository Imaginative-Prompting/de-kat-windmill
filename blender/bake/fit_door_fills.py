#!/usr/bin/env python3
"""Fill lamps measured against the frames, before the one whole-mill bake: first the drive floor's two doorway fills,
re-measured after the window double count came out (docs/decisions.md#release-13-light, decision 1: the fills' earlier region
fit "needs re-measuring"); any other lamps and room with --free / --keys / --room.

Cycles is linear in each lamp's power and colour, so a few renders per camera give every combination: nothing but glowing
surfaces, the sky alone, each split lamp at 100 W white, and all other lamps as configured. The solve picks those lamps'
powers and ONE room exposure (the app's per-room eye, room_exposures) that bring the renders nearest the frames over all
cameras: CIELAB of a 6 x 6 grid (lightness, and colour at half weight), lightness percentiles, and no more clipping than
the footage's. CIELAB, not relative luminance: that measure punished too bright far harder than too dark, so every fit drifted dark.
The fills' colour stays the sky's through each opening. Cameras: the solved views (the drive floor's by default).

  Blender -b --factory-startup -P blender/bake/fit_door_fills.py -- render --out DIR --config AREAS --glb MILL \
      --cameras CAMERAS_COVERAGE [--bake-dir OTHER_CHECKOUT/blender/bake] [--all-only]
  python blender/bake/fit_door_fills.py solve DIR --baseline R12DIR --images PROJECT_ROOT [--asis ID=W,...]
      [--power-max W] [--eye LO:HI]   (--asis: what each split lamp gives in the config now, 0 for a bare opening)

--all-only renders each camera once with every light as configured (the baseline of another lane's bake_area.py);
--free names other lamps to split into their own passes instead of the doors (a lantern's share of a view, say).
--keys renders other cameras of the cameras file, --room takes that room's eye (room_exposures) for the record: any
room can be checked before the one whole-mill bake, which is what ships (a single area's bake lights it differently).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOORS = ("drive_door_wnw", "drive_door_ese")
CAMERAS = ("df-2037-camshaft", "df-2052-fence-nw", "df-2052-fence-ne", "df-2052-cam-w", "df-2052-wrap-s", "df-2052-barrels")
WIDTH = 384


def render(args: argparse.Namespace) -> None:
    import bpy

    sys.path.insert(0, str(Path(args.bake_dir).resolve()))
    import bake_area as ba

    # floor-keyed heights ("above": a floor) resolve as in the bake; an older lane's bake_area has no loader
    cfg = ba.load_areas(args.config) if hasattr(ba, "load_areas") else json.loads(Path(args.config).read_text())
    area = cfg["areas"][args.area]
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(args.glb).resolve()))
    scene = bpy.context.scene
    ba.configure_cycles_metal(scene, samples=args.samples, max_bounces=8)
    scene.cycles.use_denoising = True
    turn = area.get("world_rotation_z_deg") if args.turn is None else args.turn
    preset = ba.setup_world_hdri(scene, ba.REPO_ROOT / cfg["lighting_preset_file"], cfg["default_preset"], rot_z_override_deg=turn)
    turn = next(n for n in scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeMapping").inputs["Rotation"].default_value[2]
    turn = round(float(np.degrees(turn)), 3)  # what the sky is really turned by, override or preset
    ba.setup_area_lights(scene, area, all_areas=cfg["areas"])

    library = ba.load_material_library(ba.REPO_ROOT)
    images: dict = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        uv0 = obj.data.uv_layers[0].name if len(obj.data.uv_layers) > 0 else None
        for slot in obj.material_slots:
            if ba.is_transparent_window_glass(slot.material):
                ba.make_pure_transparent_bake_shader(slot.material)
            elif slot.material is not None:
                ba.hydrate_stripped_library_material(slot.material, uv0, library, ba.REPO_ROOT, images)

    lamps = [o for o in bpy.data.collections["WP22_BakeLights"].objects
             if not (o.data.type == "AREA" and o.data.cycles.is_portal)]
    set_ = {o.name.removeprefix("light_"): (float(o.data.energy), tuple(o.data.color)) for o in lamps}
    background = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    sky = float(background.inputs["Strength"].default_value)

    def light(world: bool, which: dict) -> None:
        background.inputs["Strength"].default_value = sky if world else 0.0
        for o in lamps:
            energy, colour = which.get(o.name.removeprefix("light_"), (0.0, (1.0, 1.0, 1.0)))
            o.data.energy, o.data.color = energy, colour

    free = [k for k in (args.free.split(",") if args.free else DOORS)]
    missing = [k for k in free if k not in set_]
    if missing and not args.all_only:
        raise SystemExit(f"no such lamps: {missing} (have {sorted(set_)})")
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    cameras = json.loads(Path(args.cameras).read_text())
    camera = bpy.data.cameras.new("FitCam")
    camera_obj = bpy.data.objects.new("FitCam", camera)
    scene.collection.objects.link(camera_obj)
    scene.camera = camera_obj
    views = {}
    for key in (args.keys.split(",") if args.keys else CAMERAS):
        w, h, _, _, _ = ba.configure_reference_camera(camera_obj, camera, {
            "source": "match_cameras", "match_cameras_file": str(Path(args.cameras).resolve()), "key": key, "width": args.width,
            "clip_start": 0.05})
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
        bpy.context.view_layer.update()
        passes = {"all": (True, set_)} if args.all_only else {
            "emit": (False, {}), "sky": (True, {}),
            **{d: (False, {d: (100.0, (1.0, 1.0, 1.0))}) for d in free},
            "rest": (False, {k: v for k, v in set_.items() if k not in free})}
        for name, (world, which) in passes.items():
            light(world, which)
            with tempfile.TemporaryDirectory() as td:
                scene.render.filepath = str(Path(td) / "r.exr")
                bpy.ops.render.render(write_still=True)
                image = bpy.data.images.load(scene.render.filepath)
                pixels = np.empty(w * h * 4, dtype=np.float32)
                image.pixels.foreach_get(pixels)
                bpy.data.images.remove(image)
            arr = np.nan_to_num(pixels.reshape(h, w, 4)[::-1, :, :3], nan=0.0, posinf=100.0, neginf=0.0)
            np.save(out / f"{key}--{name}.npy", arr)
            print(f"[fit-doors] {key} {name}: mean {arr.mean():.4f}")
        views[key] = {"image": cameras[key]["file_rel"], "width": w, "height": h}
    (out / "meta.json").write_text(json.dumps({
        "views": views, "turn_deg": turn, "exposure": float(preset.get("threejs", {}).get("toneMappingExposure", 1.0)),
        "doors": {d: {"power_w": set_[d][0], "colour": list(set_[d][1])} for d in free if d in set_},
        "room_exposure": next((r["exposure_scale"] for r in area.get("room_exposures", []) if r["id"] == args.room),
                              area["bake"].get("exposure_scale", 1.0)),
        "glb": str(Path(args.glb).resolve()), "config": str(Path(args.config).resolve())}, indent=1) + "\n")


def solve(args: argparse.Namespace) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from scipy.optimize import minimize

    sys.path.insert(0, str(HERE))
    from fit_area_lights import khronos_pbr_neutral_to_srgb as tone

    d, base = Path(args.dir), Path(args.baseline)
    meta = json.loads((d / "meta.json").read_text())
    old = json.loads((base / "meta.json").read_text())
    lamps = list(meta["doors"])  # the split lamps, whatever they are
    colour = {k: np.array(v["colour"], np.float32) for k, v in meta["doors"].items()}
    asis = dict(item.split("=") for item in args.asis.split(",")) if args.asis else {}
    now = [float(asis.get(k, meta["doors"][k]["power_w"])) for k in lamps]
    lo, hi = (float(v) for v in args.eye.split(":"))
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
    views = []
    for key, v in meta["views"].items():
        load = lambda folder, name: np.load(folder / f"{key}--{name}.npy").astype(np.float32)
        emit = load(d, "emit")
        part = {n: np.maximum(load(d, n) - emit, 0.0) for n in ("sky", "rest", *lamps)}
        his = np.asarray(Image.open(Path(args.images) / v["image"]).convert("RGB").resize(
            (v["width"], v["height"]), Image.Resampling.LANCZOS), np.float32) / 255.0
        views.append({"key": key, "const": emit + part["sky"] + part["rest"],
                      "door": [part[k] * colour[k] / 100.0 for k in lamps], "old": load(base, "all"), "his": his})

    def lab(srgb: np.ndarray) -> np.ndarray:
        """CIELAB (D65) of display sRGB values in 0..1."""
        lin = np.where(srgb <= 0.04045, srgb / 12.92, ((np.clip(srgb, 0, 1) + 0.055) / 1.055) ** 2.4)
        xyz = lin @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
        f = xyz / np.array([0.9505, 1.0, 1.089], np.float32)
        f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
        return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)

    def grid(srgb: np.ndarray) -> np.ndarray:
        h, w = srgb.shape[0] // 6, srgb.shape[1] // 6
        return lab(srgb[: h * 6, : w * 6].reshape(6, h, 6, w, 3).mean(axis=(1, 3)))

    def spread(srgb: np.ndarray) -> np.ndarray:
        return np.percentile(lab(srgb[::3, ::3])[..., 0], [10, 50, 90])

    for v in views:
        v["his_grid"] = grid(v["his"])
        v["his_pct"] = spread(v["his"])
        v["his_clip"] = float(np.mean(v["his"].max(-1) >= 0.992) * 100.0)

    def error(v: dict, srgb: np.ndarray) -> float:
        """(Delta L*)^2 + a quarter of (Delta a*^2 + Delta b*^2) over the grid, the L* percentiles, extra clipping."""
        d = grid(srgb) - v["his_grid"]
        clip = max(float(np.mean(srgb.max(-1) >= 0.992) * 100.0) - (v["his_clip"] + 0.35), 0.0)
        return float(np.mean(d[..., 0] ** 2 + 0.25 * (d[..., 1] ** 2 + d[..., 2] ** 2)) / 100.0
                     + np.mean((spread(srgb) - v["his_pct"]) ** 2) / 100.0 + 2.0 * clip**2)

    def picture(v: dict, watts, e: float) -> np.ndarray:
        return tone((v["const"] + sum(w * part for w, part in zip(watts, v["door"]))) * (e * meta["exposure"]))

    def old_picture(v: dict, e: float) -> np.ndarray:
        return tone(v["old"] * (e * old["exposure"]))

    def best(loss, starts, bounds):
        runs = [minimize(loss, s, method="L-BFGS-B", bounds=bounds, options={"eps": 1e-3, "ftol": 1e-10}) for s in starts]
        return min(runs, key=lambda r: r.fun)

    # the variables are scaled so one step means about the same for each: power / 500 W, exposure
    n, top = len(lamps), args.power_max / 500.0
    bounds = [(0, top)] * n + [(lo, hi)]
    mid = float(np.clip(meta["room_exposure"], lo, hi))
    starts = [[min(w / 500, top) for w in now] + [mid], [0.3 * top] * n + [mid], [0.05 * top] * n + [(lo + hi) / 2]]
    loss = lambda vs: (lambda u: np.mean([error(v, picture(v, 500 * u[:n], u[n])) for v in vs]))
    fit = best(loss(views), starts, bounds)
    watts, e = 500 * fit.x[:n], float(fit.x[n])
    e_asis = best(lambda u: np.mean([error(v, picture(v, now, u[0])) for v in views]), [[mid], [(lo + hi) / 2]], [(lo, hi)]).x[0]
    e_old = best(lambda u: np.mean([error(v, old_picture(v, u[0])) for v in views]), [[mid], [(lo + hi) / 2]], [(lo, hi)]).x[0]
    short = " ".join(f"{k.rsplit('_', 1)[-1]} {w:.0f}" for k, w in zip(lamps, watts))
    setups = [
        ("R12 as shipped", lambda v: old_picture(v, old["room_exposure"])),
        (f"R13 as configured, fills {'/'.join(f'{w:.0f}' for w in now)} W", lambda v: picture(v, now, meta["room_exposure"])),
        (f"R13 refit: {short} W, eye {e:.2f}", lambda v: picture(v, watts, e)),
    ]
    print(f"cameras {len(views)}; sky turn {meta['turn_deg']} deg (R12 {old['turn_deg']}); lamp colours "
          + ", ".join(f"{k} {[round(float(c), 3) for c in colour[k]]}" for k in lamps))
    for label, make in setups:
        rows = []
        for v in views:
            srgb = make(v)
            rows.append((error(v, srgb), float((srgb @ luma).mean()), float(srgb[..., 0].mean() / srgb[..., 2].mean())))
        err, y, rb = np.array(rows).mean(0)
        print(f"{label:52s} error {err:.3f}  mean Y {y:.3f}  R/B {rb:.2f}")
    his_y = np.mean([float((v['his'] @ luma).mean()) for v in views])
    his_rb = np.mean([float(v['his'][..., 0].mean() / v['his'][..., 2].mean()) for v in views])
    print(f"{'the frames':52s}              mean Y {his_y:.3f}  R/B {his_rb:.2f}")
    print(f"each with its own best exposure only: R12 {np.mean([error(v, old_picture(v, e_old)) for v in views]):.3f} at {e_old:.2f}, "
          f"R13 as configured {np.mean([error(v, picture(v, now, e_asis)) for v in views]):.3f} at {e_asis:.2f}")
    loo = []
    for drop in range(len(views)):
        keep = [v for i, v in enumerate(views) if i != drop]
        r = best(loss(keep), [fit.x], bounds)
        loo.append(tuple(500 * r.x[:n]) + (r.x[n],))
    loo = np.array(loo)
    print("fit " + ", ".join(f"{k} {w:.0f} W (leaving one view out {loo[:, i].min():.0f}..{loo[:, i].max():.0f})"
                           for i, (k, w) in enumerate(zip(lamps, watts)))
          + f", eye {e:.2f} ({loo[:, n].min():.2f}..{loo[:, n].max():.2f})")
    (d / "fit.json").write_text(json.dumps({**{k: round(float(w), 1) for k, w in zip(lamps, watts)},
                                            "room_exposure": round(e, 3), "leave_one_out": loo.round(2).tolist()}, indent=1) + "\n")

    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    w, h = views[0]["his"].shape[1], views[0]["his"].shape[0]
    labels = ["the frame"] + [s[0] for s in setups]
    sheet = Image.new("RGB", (w * 4 + 18, (h + 28) * len(views)), (60, 60, 60))
    for row, v in enumerate(views):
        shots = [v["his"]] + [make(v) for _, make in setups]
        for col, (label, shot) in enumerate(zip(labels, shots)):
            tile = Image.new("RGB", (w, h + 28), (20, 20, 20))
            tile.paste(Image.fromarray((np.clip(shot, 0, 1) * 255 + 0.5).astype(np.uint8)), (0, 28))
            ImageDraw.Draw(tile).text((6, 4), f"{v['key']}: {label}" if col == 0 else label, font=font, fill=(240, 240, 240))
            sheet.paste(tile, (col * (w + 6), row * (h + 28)))
    sheet.save(d / "doors-sheet.png")
    print("sheet", d / "doors-sheet.png")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--out", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--glb", required=True)
    r.add_argument("--cameras", required=True)
    r.add_argument("--area", default="whole-mill")
    r.add_argument("--bake-dir", default=str(HERE))
    r.add_argument("--turn", type=float, default=None, help="sky rotation (default: the area's own)")
    r.add_argument("--samples", type=int, default=32)
    r.add_argument("--all-only", action="store_true")
    r.add_argument("--free", default="", help="lamp ids to split out instead of the two doors")
    r.add_argument("--keys", default="", help="camera keys to render (default: the six drive-floor views)")
    r.add_argument("--room", default="drive-floor", help="whose room_exposures eye the record keeps")
    r.add_argument("--width", type=int, default=WIDTH)
    s = sub.add_parser("solve")
    s.add_argument("dir")
    s.add_argument("--baseline", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--asis", default="", help="ID=W,... the split lamps' power in the config now")
    s.add_argument("--power-max", type=float, default=1500.0)
    s.add_argument("--eye", default="0.3:4.0", help="room exposure bounds LO:HI")
    args = ap.parse_args(argv)
    {"render": render, "solve": solve}[args.cmd](args)


if __name__ == "__main__":
    main()
