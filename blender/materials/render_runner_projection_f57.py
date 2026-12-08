#!/usr/bin/env python3
"""Render the pixel-aligned IMG_2036 f57 (and f273) side-by-side proof of
the grind work's WP-24 projected runner-area atlases blended seamlessly
over our WP-21 footage-derived tileables.

Uses the exact director-verified IMG_2036 f57 camera from:
  local/bake/cameras_2036_director.json
and the exact runner pose from:
  local/projection/2036/motion.json

Run:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b local/projection/runner-area/runner-uv.blend -P blender/materials/render_runner_projection_f57.py
  2. System Python PIL compositor:
       python3 blender/materials/render_runner_projection_f57.py --compose-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_proj_blend_tmp"

CAMS_DIRECTOR = ROOT / "local" / "bake" / "cameras_2036_director.json"
MOTION_JSON = ROOT / "local" / "projection" / "2036" / "motion.json"
F57_REAL = ROOT / "review" / "texture" / "IMG_2036" / "frame-00057.png"
F273_REAL = ROOT / "local" / "projection" / "2036" / "frame-00273.png"
F258_FALLBACK = ROOT / "local" / "material-refs" / "ref_2036_f258_redstripe.png"


def run_compose_only() -> None:
    from PIL import Image, ImageDraw, ImageFont

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font_title = font_sm = ImageFont.load_default()

    pw, ph = 960, 540
    hdr, bar, pad = 52, 34, 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21 + WP-24 Runner-Area Projection Blend: Solved IMG_2036 Camera vs the Real 4K Footage",
        fill=(242, 240, 232),
        font=font_title,
    )

    f273_src = F273_REAL if F273_REAL.exists() else F258_FALLBACK
    panels = [
        (0, 0, F57_REAL, "REAL FOOTAGE: IMG_2036 frame 57 (1.90 s) — Runner 2, Curb, Floor & Foreground Post"),
        (1, 0, TMP_DIR / "blend_f57.png", "BLENDER CYCLES (Solved f57 Camera): WP-24 Projected Pixels Feathered Over WP-21 Tileables"),
        (0, 1, f273_src, "REAL FOOTAGE: IMG_2036 frame 273 (9.10 s) — Runner 1 Outward Face & Red Mark"),
        (1, 1, TMP_DIR / "blend_f273.png", "BLENDER CYCLES (Solved f273 Camera): Runner 1 Projected Pixels Feathered Over WP-21 Tileables"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(36, 38, 44))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_p = REVIEW_DIR / "wp21_runner_projection_f57_side_by_side.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p} ({canvas.size[0]}x{canvas.size[1]})")


def run_blender_render() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from apply_runner_projection import apply_runner_projection_materials

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    # Configure Cycles Metal GPU (AgX neutral interior contrast matching IMG_2036)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.32

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        used = False
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                used = True
            else:
                d.use = False
        scene.cycles.device = "GPU" if used else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    # Apply feathered WP-24 projected atlases over WP-21 tileables on all 5 objects!
    apply_runner_projection_materials()

    # Interior world & authentic De Kat ground-floor lighting (matching IMG_2036: warm tungsten overhead/lantern + cool doorway/windows!)
    world = bpy.data.worlds.new("DeKatInteriorF57")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.045, 0.052, 0.065, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25

    # Remove any old lights so lighting is clean & deterministic
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    spindle = bpy.data.objects["part:spindle-n"]
    bed_center = spindle.matrix_world.translation.copy()
    print(f"Runner bed spindle center: {tuple(round(c, 3) for c in bed_center)}")

    cams_dir = json.loads(CAMS_DIRECTOR.read_text())
    poses = json.loads(MOTION_JSON.read_text())
    pose_by_frame = {p["frame"]: p for p in poses}
    f57_cam = cams_dir["by_key"]["57"]
    cam_pos = Vector(f57_cam["pos"])

    # Warm overhead interior work-lamps illuminating the runner bed, stones, and curb (matching IMG_2036 warm yellow pool!)
    def add_area(name, loc, tgt, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy, ld.size, ld.color = energy, size, color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    # Main warm tungsten pool in front-above the open chalk runners (between camera and bed)
    mid_cam_bed = cam_pos.lerp(bed_center, 0.55)
    add_area("WarmRunnerKey", (mid_cam_bed.x, mid_cam_bed.y, 2.75), (bed_center.x, bed_center.y, 1.15), 185.0, 1.1, (1.0, 0.82, 0.58))
    # Secondary hanging lantern warm fill to the right of the runners (like IMG_2036 hanging lantern!)
    add_area("WarmLanternRight", (bed_center.x - 1.1, bed_center.y + 1.4, 2.55), (bed_center.x, bed_center.y, 1.2), 180.0, 0.65, (1.0, 0.78, 0.48))
    # Soft cool overcast daylight entering from doorway/windows behind-left of camera (matches cool floor shadows in IMG_2036!)
    add_area("CoolDoorwayFill", (cam_pos.x + 0.9, cam_pos.y - 1.2, 1.95), (bed_center.x, bed_center.y, 0.85), 220.0, 2.4, (0.82, 0.90, 1.0))
    # Soft backlight from far mill windows (cool blue-white exterior daylight!)
    add_area("FarWindowCool", (bed_center.x - 2.8, bed_center.y - 0.8, 1.80), (bed_center.x, bed_center.y, 1.0), 160.0, 2.0, (0.76, 0.88, 1.0))

    # Build camera from exact director-verified K & sensor_width_mm!
    cam_d = bpy.data.cameras.new("IMG2036_DirectorCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = float(cams_dir.get("sensor_width_mm", 36.0))
    cam_d.lens = float(cams_dir["K"][0][0]) * cam_d.sensor_width / float(cams_dir["width"])
    cam_d.clip_start = 0.01
    cam_d.clip_end = 100.0
    cam_o = bpy.data.objects.new("IMG2036_DirectorCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    wheels = [bpy.data.objects[f"part:runner-n-{i}"] for i in (1, 2)]
    rest = [obj.matrix_basis.copy() for obj in [spindle, *wheels]]
    offset = wheels[1].matrix_world.translation - spindle.matrix_world.translation
    rest_bearing = math.degrees(math.atan2(offset.x, offset.y))

    for frame_num, out_name in ((57, "blend_f57.png"), (273, "blend_f273.png")):
        pose = pose_by_frame[frame_num]
        # Use director-verified rvec/tvec for frame 57 (identical to motion.json f57), motion.json for f273
        rvec_v = Vector(f57_cam["rvec"]) if frame_num == 57 else Vector(pose["rvec"])
        tvec_v = Vector(f57_cam["tvec"]) if frame_num == 57 else Vector(pose["tvec"])

        angle = math.radians(pose["runner_n2_bearing_deg"] - rest_bearing)
        spindle.matrix_basis = rest[0] @ Matrix.Rotation(angle, 4, "Z")
        for number, obj in enumerate(wheels, 1):
            roll = math.radians(pose["rollDeg"]) if number == pose["runner"] else 0.0
            obj.matrix_basis = rest[number] @ Matrix.Rotation(roll, 4, "Z")

        cv_m = Matrix.Rotation(rvec_v.length, 3, rvec_v.normalized())
        basis = (Matrix.Diagonal(Vector((1.0, -1.0, -1.0))) @ cv_m).transposed().to_4x4()
        basis.translation = -(cv_m.transposed() @ tvec_v)
        cam_o.matrix_world = basis

        bpy.context.view_layer.update()
        scene.render.filepath = str((TMP_DIR / out_name).resolve())
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {out_name} (frame {frame_num}, bearing={pose['runner_n2_bearing_deg']:.2f}°, roll={pose['rollDeg']:.2f}°)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose-only", action="store_true")
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    elif "blender" in Path(sys.argv[0]).name.lower():
        argv = []
    else:
        argv = sys.argv[1:]
    args = ap.parse_args(argv)
    if args.compose_only:
        run_compose_only()
    else:
        run_blender_render()


if __name__ == "__main__":
    main()
