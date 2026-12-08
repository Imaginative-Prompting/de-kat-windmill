"""Combine Blender's visible observations into masked sRGB estimates of surface colour."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def encode(linear_rgb):
    x = np.clip(linear_rgb, 0, 1)
    srgb = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    return np.uint8(np.rint(255 * srgb))


def read_pixel(rgb, uv):
    """Bilinear read in linear light at OpenCV pixel centres."""
    x, y = uv.T
    ix, iy = np.floor(uv).astype(int).T
    fx, fy = (x - ix)[:, None], (y - iy)[:, None]
    result = np.zeros((len(x), 3), np.float32)
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            row = np.clip(iy + dy, 0, rgb.shape[0] - 1)
            col = np.clip(ix + dx, 0, rgb.shape[1] - 1)
            result += wx * wy * linear(rgb[row, col].astype(np.float32) / 255)
    return result


def weighted_median(rgb, weights):
    """Per-channel weighted median. Average the middle pair for an exact half-weight tie."""
    order = np.argsort(rgb, axis=0, kind="stable")
    colors = np.take_along_axis(rgb, order, axis=0)
    sorted_weights = np.take_along_axis(weights[:, :, None], order, axis=0)
    accumulated = np.cumsum(sorted_weights, axis=0)
    half = .5 * accumulated[-1]
    lo = np.argmax(accumulated >= half, axis=0)
    hi = np.argmax(accumulated > half, axis=0)
    a = np.take_along_axis(colors, lo[None], axis=0)[0]
    b = np.take_along_axis(colors, hi[None], axis=0)[0]
    return .5 * (a + b)


def even_illumination(rgb, groups):
    """Estimate broad illumination within each chart while retaining paint and fine grain."""
    result = rgb.copy()
    luminance = np.maximum(rgb @ np.array([.2126, .7152, .0722], np.float32), .003)
    values = np.log(luminance)
    sigma = groups.shape[0] * .045
    for kind in np.unique(groups[groups > 0]):
        area = groups == kind
        valid = area.copy()
        if kind == 1:  # Exclude red strokes from the granite illumination estimate.
            valid &= rgb[:, :, 0] < 1.62 * rgb[:, :, 1]
        if not valid.any():
            continue
        low, high = np.percentile(values[valid], [8, 92])
        field = np.clip(values, low, high)
        # Normalized convolution avoids dark fringes from UV holes.
        weights = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
        sums = cv2.GaussianBlur(field * valid, (0, 0), sigma)
        centre = float(np.median(values[valid]))
        local = np.divide(sums, weights, out=np.full_like(sums, centre), where=weights > 1e-6)
        gain = np.exp(np.clip(centre - local, np.log(.68), np.log(1.65)))
        result[area] = rgb[area] * gain[area, None]
    return result


def write(path, arr):
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(path), arr):
        raise OSError(path)


def fuse_object(out, name, geometry, images):
    size = geometry["size"]
    total = size * size
    observations = []
    groups = np.zeros(total, np.uint8)
    for frame, image in images.items():
        if name not in geometry["samples"][str(frame)]:
            continue
        with np.load(out / "observations" / f"{name}-{frame}.npz") as observation:
            indices = observation["idx"]
            if len(indices):
                rgb = read_pixel(image, observation["uv"])
                observations.append((indices, rgb, observation["weight"]))
                groups[indices] = observation["group"]
    if not observations:
        raise ValueError(f"No confirmed visible texels on {name}")

    # Compact the sparse atlas so a full image per source frame is unnecessary.
    active = np.flatnonzero(groups)
    colors = np.zeros((len(observations), len(active), 3), np.float32)
    weights = np.zeros((len(observations), len(active)), np.float32)
    for view, (indices, rgb, weight) in enumerate(observations):
        dest = np.searchsorted(active, indices)
        colors[view, dest] = rgb
        weights[view, dest] = weight
    mixed = np.zeros((total, 3), np.float32)
    mixed[active] = weighted_median(colors, weights)
    raw = mixed.reshape(size, size, 3)
    groups = groups.reshape(size, size)
    mask = np.uint8(groups > 0) * 255
    counts = np.zeros(total, np.uint8)
    counts[active] = (weights > 0).sum(axis=0)
    albedo = encode(even_illumination(raw, groups))
    entry = dict(
        albedo=f"{name}-albedo.png", coverage=f"{name}-coverage.png",
        observed=f"{name}-observed.png", viewCount=f"{name}-views.png", uv=f"{name}-uv.npz",
        coveredTexels=len(active), addressableTexels=geometry["addressableTexels"][name],
        multipleViewTexels=int((counts >= 2).sum()), maxViews=int(counts.max()),
        observedTexelsBySurface={
            key: int((groups == value).sum()) for key, value in geometry["groups"].items()
            if (groups == value).any()
        },
    )
    write(out / entry["albedo"], np.dstack((albedo, mask)))
    write(out / entry["coverage"], mask)
    write(out / entry["observed"], np.dstack((encode(raw), mask)))
    write(out / entry["viewCount"], counts.reshape(size, size))
    if name == "bed-n":
        surfaces = {"curb": ("curb-top", "curb-outer", "curb-inner"),
                    "stone": ("bed-top", "bed-wall"), "pedestal": ("pedestal",)}
        entry["surfaceMasks"] = {}
        for surface, keys in surfaces.items():
            filename = f"{name}-{surface}-coverage.png"
            entry["surfaceMasks"][surface] = filename
            labels = [geometry["groups"][k] for k in keys]
            write(out / filename, np.uint8(np.isin(groups, labels)) * 255)
    return entry


def fuse(out, frames):
    geometry = json.loads((out / "geometry.json").read_text())
    manifest = {k: geometry[k] for k in ("sourceGlb", "sourceSha256", "uvLayer", "size")}
    manifest.update(
        clip="IMG_2036.mov", pixelOrigin="top-left in PNG; Blender UV v=0 at bottom",
        colourSpace="sRGB", blend="linear-light channelwise weighted median of visible samples",
        weight="squared incidence cosine times source sharpness; traced and first-hit visibility required",
        albedo="low-frequency illumination estimate per chart; filmed colour under the captured interior light",
        frames=[], objects={},
    )
    images = {}
    for frame in geometry["frames"]:
        path = frames / frame["file"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        images[frame["frame"]] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        info = {k: frame[k] for k in ("frame", "seconds", "file", "sharpness", "runner", "rollDeg", "rimRmsPx")}
        info["sourcePngSha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["frames"].append(info)
    prev_manifest = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    for name in geometry["targets"]:
        try:
            entry = fuse_object(out, name, geometry, images)
            manifest["objects"]["part:" + name] = entry
            print(name, entry["coveredTexels"], "seen;", entry["multipleViewTexels"], "multiview;",
                  entry["observedTexelsBySurface"])
        except ValueError as exc:
            prev_obj = prev_manifest.get("objects", {}).get("part:" + name)
            if prev_obj is not None:
                manifest["objects"]["part:" + name] = prev_obj
                print(f"{name}: {exc} (retained previous atlas entry)")
            else:
                raise
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=Path, default=Path("local/projection/2036"))
    args = parser.parse_args()
    fuse(args.out, args.frames)
