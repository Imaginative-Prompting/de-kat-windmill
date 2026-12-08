#!/usr/bin/env python3
"""Fetch CC0 overcast (30 Nov) & clearer-day HDRIs from Poly Haven and write assets/env/lighting.json.

Sources (100% CC0 1.0 Universal, Pure Skies — no foreign horizon geometry):
  - overcast_30nov: Poly Haven 'kloofendal_misty_morning_puresky'
  - clearer_day:    Poly Haven 'kloofendal_48d_partly_cloudy_puresky'

Outputs:
  - assets/env/hdri/overcast_30nov_2k.exr       (Blender Cycles/EEVEE, out of git)
  - assets/env/hdri/clearer_day_2k.exr          (Blender Cycles/EEVEE, out of git)
  - app/public/env/hdri/overcast_30nov_1k.hdr   (Three.js RGBELoader, out of git)
  - app/public/env/hdri/clearer_day_1k.hdr      (Three.js RGBELoader, out of git)
  - assets/env/lighting.json                    (tracked manifest + Blender/Three.js params)
  - app/public/env/lighting.json                (runtime copy for web app, out of git)
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ENV_ASSETS = ROOT / "assets" / "env"
ENV_WEB = ROOT / "app" / "public" / "env"
IMG_2065 = ROOT / "data" / "capture-2026-11-30" / "IMG_2065.jpeg"

UA = {"User-Agent": "DeKatWindmillEnvPipeline/1.0"}

PRESETS = [
    {
        "id": "overcast_30nov",
        "label": "30 Nov 2026 Overcast (Zaanse Schans)",
        "polyhaven_id": "kloofendal_misty_morning_puresky",
        "blender": {
            "hdri_path": "assets/env/hdri/overcast_30nov_2k.exr",
            "strength": 1.15,
            "rotation_z_deg": 25.0,
            "tint_rgb": [0.91, 0.97, 1.08],
            "exposure": 0.0,
            "sun_enabled": False,
        },
        "threejs": {
            "hdri_url": "/env/hdri/overcast_30nov_1k.hdr",
            "environmentIntensity": 1.0,
            "backgroundIntensity": 1.05,
            "backgroundBlurriness": 0.04,
            "environmentRotationY_rad": 0.436,
            "toneMapping": "AgX",
            "toneMappingExposure": 0.92,
            "fog": {"color": "#bfc5cb", "near": 160, "far": 950},
            "sun": {
                "enabled": True,
                "color": "#dfe5ec",
                "intensity": 0.35,
                "position": [-60, 85, 70],
                "castShadow": True,
                "shadowSoftness": "soft",
                "note": "Very soft diffuse overcast sky key for gentle grounding shadow",
            },
            "hemisphere": {
                "skyColor": "#cdd5dd",
                "groundColor": "#3e4238",
                "intensity": 0.25,
            },
        },
        "notes": "Soft, featureless cool-grey overcast sky with minimal shadow contrast matching the 30 Nov 2026 11:47-12:22 CET capture.",
    },
    {
        "id": "clearer_day",
        "label": "Clearer Dutch Day (Partly Cloudy)",
        "polyhaven_id": "kloofendal_48d_partly_cloudy_puresky",
        "blender": {
            "hdri_path": "assets/env/hdri/clearer_day_2k.exr",
            "strength": 1.05,
            "rotation_z_deg": 220.0,
            "tint_rgb": [1.0, 1.0, 1.0],
            "exposure": -0.35,
            "sun_enabled": False,
        },
        "threejs": {
            "hdri_url": "/env/hdri/clearer_day_1k.hdr",
            "environmentIntensity": 0.90,
            "backgroundIntensity": 0.95,
            "backgroundBlurriness": 0.0,
            "environmentRotationY_rad": 2.531,
            "toneMapping": "AgX",
            "toneMappingExposure": 0.85,
            "fog": {"color": "#c9d6e4", "near": 280, "far": 1600},
            "sun": {
                "enabled": True,
                "color": "#fff4e0",
                "intensity": 2.1,
                "position": [85, 95, 110],
                "castShadow": True,
                "shadowSoftness": "crisp",
                "note": "Sun from SSE at ~38 deg elevation (Dutch bright day) aligned with HDRI sun lobe",
            },
            "hemisphere": {
                "skyColor": "#9cc2e8",
                "groundColor": "#4c523c",
                "intensity": 0.18,
            },
        },
        "notes": "Bright partly cloudy Dutch day with gentle cumulus clouds, blue zenith, and crisp-but-natural sunlight for showcasing mill relief and Zaan reflections.",
    },
]


def http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dst)
    return dst


def sample_img2065_sky() -> dict[str, Any]:
    im = ImageOps.exif_transpose(Image.open(IMG_2065)).convert("RGB")
    w, h = im.size
    arr = np.asarray(im, dtype=np.float32) / 255.0

    def stats(box: tuple[float, float, float, float]) -> dict[str, Any]:
        x0, y0, x1, y1 = [int(round(v)) for v in (box[0] * w, box[1] * h, box[2] * w, box[3] * h)]
        patch = arr[y0:y1, x0:x1].reshape(-1, 3)
        med = np.median(patch, axis=0)
        rgb255 = [int(round(float(c) * 255)) for c in med]
        return {
            "crop_norm": list(box),
            "srgb_hex": "#{:02x}{:02x}{:02x}".format(*rgb255),
            "srgb_255": rgb255,
            "std_srgb": [round(float(c), 4) for c in np.std(patch, axis=0)],
        }

    return {
        "source_file": "IMG_2065.jpeg",
        "upper_sky": stats((0.60, 0.04, 0.95, 0.22)),
        "horizon_sky": stats((0.62, 0.35, 0.96, 0.48)),
        "note": "Very low vertical contrast (nearly uniform cool pale grey overcast canopy).",
    }


def main() -> None:
    (ENV_ASSETS / "hdri").mkdir(parents=True, exist_ok=True)
    (ENV_WEB / "hdri").mkdir(parents=True, exist_ok=True)

    sky_ref = sample_img2065_sky()
    print(f"IMG_2065 sky ref: upper={sky_ref['upper_sky']['srgb_hex']}, horizon={sky_ref['horizon_sky']['srgb_hex']}")

    out_presets = []
    for p in PRESETS:
        ph_id = p["polyhaven_id"]
        info = http_json(f"https://api.polyhaven.com/info/{ph_id}")
        files = http_json(f"https://api.polyhaven.com/files/{ph_id}")
        hdri = files["hdri"]

        # 2K EXR for Blender
        exr_url = hdri["2k"]["exr"]["url"]
        exr_dst = ENV_ASSETS / "hdri" / f"{p['id']}_2k.exr"
        download_file(exr_url, exr_dst)
        print(f"Downloaded {exr_dst.relative_to(ROOT)} ({exr_dst.stat().st_size / 1e6:.2f} MB)")

        # 1K HDR (RGBE) for Three.js web & phone
        hdr_url = hdri["1k"]["hdr"]["url"]
        hdr_dst = ENV_WEB / "hdri" / f"{p['id']}_1k.hdr"
        download_file(hdr_url, hdr_dst)
        print(f"Downloaded {hdr_dst.relative_to(ROOT)} ({hdr_dst.stat().st_size / 1e6:.2f} MB)")

        out_presets.append({
            "id": p["id"],
            "label": p["label"],
            "source": {
                "provider": "Poly Haven",
                "asset_id": ph_id,
                "url": f"https://polyhaven.com/a/{ph_id}",
                "license": "CC0 1.0 Universal",
                "authors": list(info.get("authors", {}).keys()),
                "files": {
                    "blender_2k_exr": str(exr_dst.relative_to(ROOT)),
                    "web_1k_hdr": str(hdr_dst.relative_to(ROOT)),
                    "web_1k_hdr_bytes": hdr_dst.stat().st_size,
                },
            },
            "blender": p["blender"],
            "threejs": p["threejs"],
            "notes": p["notes"],
        })

    manifest = {
        "project": "De Kat (Zaanse Schans) — WP-15 Lighting & Sky HDRIs",
        "default_preset": "overcast_30nov",
        "footage_sky_reference": sky_ref,
        "presets": out_presets,
    }
    (ENV_ASSETS / "lighting.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ENV_WEB / "lighting.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote assets/env/lighting.json and app/public/env/lighting.json")


if __name__ == "__main__":
    main()
