"""The colour of the daylight coming in at an opening: the sky HDR the bake uses as its world, cosine-weighted over the
hemisphere around the opening's outward direction, the HDR's own lower half (water and land) included. It replaces the
hand-picked "sky blue" of the window fills (docs/decisions.md#release-13-light, decision 1c, approved 5 Dec).

  bake_area.py calls sky_chroma() for every fill light it makes, from the world it is baking with.
  `blender -b --factory-startup -P blender/bake/sky_light.py -- --write` puts the same colour into areas.json's
  window_portals[].sky_color, which the app's light shafts draw (app/src/render/shafts.ts).

Both keep the entry's own luminance (its brightness is part of the fitted fill power): only the hue changes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
LUMA = np.array([0.2126, 0.7152, 0.0722])


def luma(rgb) -> float:
    return float(np.dot(LUMA, np.asarray(rgb, np.float64)[:3]))


def load_equirect(image) -> np.ndarray:
    """A Blender float image as (H, W, 3) linear RGB, rows top-down (zenith first)."""
    w, h = image.size
    buf = np.empty(w * h * image.channels, np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(h, w, image.channels)[::-1, :, :3].astype(np.float64)


def irradiance(rgb: np.ndarray, normal_tex) -> np.ndarray:
    """Cosine-weighted integral of an equirectangular map over the hemisphere around `normal_tex` (a texture-space
    direction). Blender's lookup: row / H = acos(z) / pi from the top, column / W = 0.5 - atan2(y, x) / (2 pi)."""
    h, w, _ = rgb.shape
    theta = (np.arange(h) + 0.5) * (math.pi / h)
    phi = math.pi - (np.arange(w) + 0.5) * (2.0 * math.pi / w)
    nx, ny, nz = normal_tex
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    cos = np.clip(sin_t[:, None] * (nx * np.cos(phi) + ny * np.sin(phi))[None, :] + nz * cos_t[:, None], 0.0, None)
    weight = cos * (sin_t * (math.pi / h) * (2.0 * math.pi / w))[:, None]
    return np.einsum("hw,hwc->c", weight, rgb)


def world_sky(world) -> tuple[np.ndarray, float, np.ndarray]:
    """(map, turn about Z in radians, tint) read from the world node tree bake_area.setup_world_hdri builds."""
    nodes = world.node_tree.nodes
    env = next(n for n in nodes if n.bl_idname == "ShaderNodeTexEnvironment")
    mapping = next(n for n in nodes if n.bl_idname == "ShaderNodeMapping")
    mix = next(n for n in nodes if n.bl_idname == "ShaderNodeMix")
    rot = mapping.inputs["Rotation"].default_value
    if abs(rot[0]) > 1e-9 or abs(rot[1]) > 1e-9:
        raise ValueError("sky_light only knows a sky turned about Z")
    return load_equirect(env.image), float(rot[2]), np.array(mix.inputs[7].default_value[:3], np.float64)


def sky_chroma(sky: tuple[np.ndarray, float, np.ndarray], outward) -> np.ndarray:
    """The sky's colour through an opening facing `outward` (world, Z up), at luminance 1."""
    rgb, turn, tint = sky
    x, y, z = (float(v) for v in outward)
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    c, s = math.cos(turn), math.sin(turn)  # the Mapping node turns the lookup direction by +turn
    e = irradiance(rgb, (c * x - s * y, s * x + c * y, z)) * tint
    return e / luma(e)


def outward_of(portal: dict) -> list[float]:
    return [p - t for p, t in zip(portal["position_b"], portal["target_b"])]


def write_areas(areas_path: Path, write: bool) -> None:
    """Put each window portal's sky colour (at its present luminance) into areas.json, changing nothing else."""
    text = areas_path.read_text()
    doc = json.loads(text)
    preset_doc = json.loads((REPO_ROOT / doc["lighting_preset_file"]).read_text())
    preset = next(p for p in preset_doc["presets"] if p["id"] == doc["default_preset"])["blender"]
    image = bpy.data.images.load(str((REPO_ROOT / preset["hdri_path"]).resolve()), check_existing=True)
    rgb = load_equirect(image)
    tint = np.array(preset.get("tint_rgb", [1.0, 1.0, 1.0]), np.float64)
    new_colours: list[list[float]] = []
    for area_id, area in doc["areas"].items():
        turn = math.radians(float(area.get("world_rotation_z_deg", preset.get("rotation_z_deg", 0.0))))
        for portal in area.get("window_portals", []):
            old = portal["sky_color"]
            new = [round(float(v), 4) for v in sky_chroma((rgb, turn, tint), outward_of(portal)) * luma(old)]
            new_colours.append(new)
            print(f"[sky] {area_id:18s} {portal['id']:22s} B/R {old[2] / old[0]:.3f} -> {new[2] / new[0]:.3f}  "
                  f"G/R {old[1] / old[0]:.3f} -> {new[1] / new[0]:.3f}  Y {luma(old):.4f} -> {luma(new):.4f}  {old} -> {new}")
    if not write:
        return
    blocks = list(re.finditer(r'"sky_color": \[[^\]]*\]', text))
    if len(blocks) != len(new_colours):
        raise SystemExit(f"{len(blocks)} sky_color arrays in the file, {len(new_colours)} window portals")
    out, at = [], 0
    for m, colour in zip(blocks, new_colours):
        indent = text[text.rfind("\n", 0, m.start()) + 1 : m.start()]
        body = ",".join(f"\n{indent}  {v}" for v in colour)
        out.append(text[at : m.start()] + f'"sky_color": [{body}\n{indent}]')
        at = m.end()
    out.append(text[at:])
    result = "".join(out)

    def strip(d):
        for area in d["areas"].values():
            for portal in area.get("window_portals", []):
                portal.pop("sky_color")
        return d

    if strip(json.loads(result)) != strip(json.loads(text)):
        raise SystemExit("rewriting changed something besides sky_color; nothing written")
    areas_path.write_text(result)
    print(f"[sky] wrote {len(new_colours)} colours to {areas_path}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Sky colour through each window portal (see the module note)")
    ap.add_argument("--areas", default=str(SCRIPT_DIR / "areas.json"))
    ap.add_argument("--write", action="store_true", help="write the colours into areas.json (default: only print them)")
    args = ap.parse_args(argv)
    write_areas(Path(args.areas), args.write)


if __name__ == "__main__":
    main()
