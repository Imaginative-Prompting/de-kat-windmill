"""Rectify one footage patch described by JSON. Input paths are relative to the recipe."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from rectify import camera_frame, metric_rectangle, raster_size, read_rgb, rectify_pixels, rectify_world


def sample_patch(recipe, output):
    spec = json.loads(recipe.read_text())
    if not isinstance(spec["clip"], str) or not spec["clip"].strip():
        raise ValueError("give the source clip name")
    if type(spec["frame"]) is not int or spec["frame"] < 0:
        raise ValueError("give a zero-based frame number")
    if not np.isfinite(spec["seconds"]) or spec["seconds"] < 0:
        raise ValueError("give the source timestamp in seconds")
    image = read_rgb(recipe.parent / spec["image"])
    pitch = spec["metres_per_pixel"]
    if ("world_quad_m" in spec) == ("quad_px" in spec):
        raise ValueError("give exactly one of world_quad_m and quad_px")
    record = dict(spec)
    if "world_quad_m" in spec:
        camera, row, k, dist = camera_frame(recipe.parent / spec["camera"], spec["frame"])
        if Path(camera["clip"]).name != Path(spec["clip"]).name:
            raise ValueError("camera belongs to a different clip")
        if "seconds" in row and abs(spec["seconds"] - row["seconds"]) > 0.0001:
            raise ValueError("source time differs from selected camera frame")
        rectangle, size_m = metric_rectangle(spec["world_quad_m"])
        size_px = raster_size(size_m, pitch)
        patch, corners = rectify_world(image, rectangle, size_px, camera, row, k, dist)
        record.update(sampled_world_quad_m=rectangle.tolist(), quad_px=corners.tolist(),
                      camera_status=row.get("status"), camera_rms_px=row.get("rms_px_4k"))
    else:
        size_m = spec["size_m"]
        size_px = raster_size(size_m, pitch)
        patch = rectify_pixels(image, spec["quad_px"], size_px)
    record.update(size_m=list(size_m), size_px=[int(n) for n in size_px],
                  actual_metres_per_pixel=(np.asarray(size_m) / size_px).tolist())
    for key in ("image", "camera"):
        if key in spec:
            record[key] = str((recipe.parent / spec[key]).resolve())
    record["recipe"] = str(recipe.resolve())
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "patch"
        bundle.mkdir()
        if not cv2.imwrite(str(bundle / "rectified.png"), cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)):
            raise OSError("could not write rectified.png")
        (bundle / "provenance.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    sample_patch(args.recipe, args.output)
