"""Encode the cap soffit's painted timber from the measured blue and the mill's painted grain.

The untracked PNG and KTX2 products stay in this checkout.
The reviewed cap swatch supplies the delit colour. The fine brushwork and grain
come from the existing rail-white painted-timber master at the same metre scale.
"""
import argparse
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from register_projected_catalog import box_downscale_linear, box_downscale_srgb, encode_ktx2, lin_to_srgb, srgb_to_lin

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "ext-mill-paint"
ID = "cap-blue"
DEPTH_M = 0.0006


def source_fields(source_root, target):
    master = source_root / "assets/materials" / FAMILY / "rail-white_basecolor_2k.png"
    with Image.open(master) as image:
        if image.size != (2048, 2048):
            raise ValueError(f"Expected the 2K painted-grain master at {master}")
        grain = np.asarray(image.convert("L"), dtype=np.float32) / 255
    # Remove broad illumination from the shared paint master. Preserve its
    # directional ridges and checks, with cavities on the low side of the relief.
    grain -= gaussian_filter(grain, sigma=25, mode="wrap")
    lo, mid, hi = np.quantile(grain, (0.015, 0.5, 0.985))
    grain = np.clip((grain - mid) / max(hi - lo, 0.015), -0.6, 0.6)
    height = np.clip(0.5 + grain, 0, 1).astype(np.float32)
    base = lin_to_srgb(srgb_to_lin(target / 255) * (1 + 0.19 * grain[..., None]))
    roughness = np.clip(0.635 - 0.17 * grain, 0.55, 0.72)
    cavity = 1 - 0.3 * np.maximum(0, gaussian_filter(height, 6, mode="wrap") - height)
    return base, height, roughness, cavity


def image_of(field):
    return Image.fromarray(np.uint8(np.clip(field, 0, 1) * 255 + 0.5))


def maps_at(source, size):
    base, depth, rough, cavity = source
    h = box_downscale_linear(depth, size)
    # One full repeat spans a metre. PNG rows run opposite to tangent +Y.
    scale = 0.5 * size * DEPTH_M
    tx = -scale * (np.roll(h, -1, 1) - np.roll(h, 1, 1))
    ty = scale * (np.roll(h, -1, 0) - np.roll(h, 1, 0))
    normal = np.stack((tx, ty, np.ones_like(h)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    r, ao = [box_downscale_linear(field, size) for field in (rough, cavity)]
    # The wood has zero metallic response. Carry the actual height in the
    # otherwise-unused B channel of its runtime ORM at every tier.
    roughness, occlusion, height = image_of(r), image_of(ao), image_of(h)
    return dict(basecolor=image_of(box_downscale_srgb(base, size)),
                normal=image_of(normal * 0.5 + 0.5), roughness=roughness,
                ao=occlusion, height=height, orm=Image.merge("RGB", (occlusion, roughness, height)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args()
    variant = next(v for v in json.loads((ROOT / "assets/materials" / FAMILY / "material.json").read_text())["variants"] if v["id"] == ID)
    target = np.frombuffer(bytes.fromhex(variant["target_srgb_hex"][1:]), dtype=np.uint8).astype(np.float32)
    source = source_fields(args.source_root, target)
    manifest = variant["files"]
    # Publish the set after every encoded container has passed basisu validation.
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        outputs = []
        for tier, size in [("preview", 128), ("phone", 512), ("1k", 1024), ("2k", 2048)]:
            fields = maps_at(source, size)
            if tier == "2k":
                median = np.median(np.asarray(fields["basecolor"]), axis=(0, 1)).astype(int)
                if max(abs(median - target)) > 1:
                    raise ValueError(f"Blue paint median {median} missed the reviewed albedo")
            for ch, img in fields.items():
                dest = manifest.get("png_" + tier, {}).get(ch)
                png = work / f"{tier}-{ch}.png"
                img.save(png)
                if dest:
                    outputs.append((png, ROOT / dest))
                url = manifest["ktx2_" + tier].get(ch)
                if not url:
                    continue
                ktx = png.with_suffix(".ktx2")
                mode = ("phone_normal" if ch == "normal" and tier == "phone" else
                        "desktop_normal" if ch == "normal" else
                        "phone_color" if ch == "basecolor" else "phone_orm")
                encode_ktx2(png, ktx, mode, max_threads=4)
                with ktx.open("rb") as stream:
                    header = stream.read(48)
                if struct.unpack_from("<II", header, 20) != (size, size) or struct.unpack_from("<I", header, 40)[0] != size.bit_length():
                    raise ValueError(f"Incomplete mip chain in {ktx.name}")
                outputs.append((ktx, ROOT / url))
        for src, destination in outputs:
            if destination.resolve() != destination:
                raise ValueError(f"Output leaves this lane: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            # The authoring workspace and its temporary volume may differ.
            tmp = destination.with_name(destination.name + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, destination)
            print(destination.relative_to(ROOT), destination.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
