#!/usr/bin/env python3
"""Multi-view linear-light weighted-median fusion for WP-24c Exterior Camera Projections.

Reads observations from `local/projection/exterior/baked/observations/*.npz` and `geometry.json`,
fuses multi-view observations in linear light with gentle per-chart illumination leveling and
specular/shadow outlier rejection, and writes:
  - `<target>-albedo.png` (straight-alpha RGBA)
  - `<target>-coverage.png`
  - `<target>-views.png`
  - `manifest.json`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def encode(linear_rgb: np.ndarray) -> np.ndarray:
    x = np.clip(linear_rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
    return np.uint8(np.rint(255.0 * srgb))


def read_pixel(rgb: np.ndarray, uv: np.ndarray) -> np.ndarray:
    x, y = uv.T
    ix, iy = np.floor(uv).astype(int).T
    fx, fy = (x - ix)[:, None], (y - iy)[:, None]
    result = np.zeros((len(x), 3), np.float32)
    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            row = np.clip(iy + dy, 0, rgb.shape[0] - 1)
            col = np.clip(ix + dx, 0, rgb.shape[1] - 1)
            result += wx * wy * linear(rgb[row, col].astype(np.float32) / 255.0)
    return result


def weighted_median(rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(rgb, axis=0, kind="stable")
    colors = np.take_along_axis(rgb, order, axis=0)
    sorted_weights = np.take_along_axis(weights[:, :, None], order, axis=0)
    accumulated = np.cumsum(sorted_weights, axis=0)
    half = 0.5 * accumulated[-1]
    lo = np.argmax(accumulated >= half, axis=0)
    hi = np.argmax(accumulated > half, axis=0)
    a = np.take_along_axis(colors, lo[None], axis=0)[0]
    b = np.take_along_axis(colors, hi[None], axis=0)[0]
    return 0.5 * (a + b)


def even_illumination(rgb: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Very gentle broad illumination leveling on overcast exterior surfaces (preserves moss, tar & doors!)."""
    result = rgb.copy()
    luminance = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0.003)
    values = np.log(luminance)
    sigma = groups.shape[0] * 0.08
    for kind in np.unique(groups[groups > 0]):
        area = groups == kind
        if area.sum() < 128:
            continue
        low, high = np.percentile(values[area], [10, 90])
        field = np.clip(values, low, high)
        weights = cv2.GaussianBlur(area.astype(np.float32), (0, 0), sigma)
        sums = cv2.GaussianBlur(field * area, (0, 0), sigma)
        centre = float(np.median(values[area]))
        local = np.divide(sums, weights, out=np.full_like(sums, centre), where=weights > 1e-6)
        # Tight clamp [0.82..1.22] on overcast exterior so real paint/doors/moss/weathering stay authentic!
        gain = np.exp(np.clip(centre - local, np.log(0.82), np.log(1.22)))
        result[area] = rgb[area] * gain[area, None]
    return result


def write_rgba(path: Path, rgba: np.ndarray) -> None:
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(path), bgra):
        raise OSError(path)


def fuse_target(baked_dir: Path, name: str, geom: dict, images: dict[str, np.ndarray]) -> dict | None:
    size = int(geom["size"])
    total = size * size
    observations = []
    groups = np.zeros(total, np.uint8)

    for cam_key, img_rgb in images.items():
        obs_p = baked_dir / "observations" / f"{name}-{cam_key}.npz"
        if not obs_p.exists():
            continue
        with np.load(obs_p) as obs:
            idx = obs["idx"]
            if len(idx) == 0:
                continue
            rgb = read_pixel(img_rgb, obs["uv"])
            lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            # Keep dark tarred boarding (can be ~0.005 linear!) while rejecting blown sky (>0.65 linear except racks/doors)
            lum_hi = 0.92 if name in ("drying-shed", "shed-walls", "stage-skirt") else 0.62
            keep = (lum > 0.002) & (lum < lum_hi)
            if np.any(keep):
                observations.append((idx[keep], rgb[keep], obs["weight"][keep]))
                groups[idx[keep]] = obs["group"][keep]

    if not observations:
        print(f"  [skip] {name}: 0 valid texels")
        return None

    active = np.flatnonzero(groups)
    colors = np.zeros((len(observations), len(active), 3), np.float32)
    weights = np.zeros((len(observations), len(active)), np.float32)
    for vi, (idx, rgb, wt) in enumerate(observations):
        dest = np.searchsorted(active, idx)
        colors[vi, dest] = rgb
        weights[vi, dest] = wt

    mixed = np.zeros((total, 3), np.float32)
    mixed[active] = weighted_median(colors, weights)
    raw = mixed.reshape(size, size, 3)
    groups_2d = groups.reshape(size, size)
    mask = np.uint8(groups_2d > 0) * 255
    counts = np.zeros(total, np.uint8)
    counts[active] = (weights > 0).sum(axis=0)

    # Gently level only thatch-body & shed-roof (keep shed-walls doors/shutters & drying-shed racks un-leveled!)
    if name in ("thatch-body", "shed-roof", "stage-deck", "stage-skirt"):
        leveled = even_illumination(raw, groups_2d)
    else:
        leveled = raw
    albedo = encode(leveled)

    write_rgba(baked_dir / f"{name}-albedo.png", np.dstack((albedo, mask)))
    cv2.imwrite(str(baked_dir / f"{name}-coverage.png"), mask)
    views_vis = np.clip(counts.reshape(size, size) * 85, 0, 255).astype(np.uint8)
    cv2.imwrite(str(baked_dir / f"{name}-views.png"), views_vis)

    addr = int(geom["addressableTexels"][name])
    cov = int(len(active))
    mv = int((counts >= 2).sum())
    pct = 100.0 * cov / max(addr, 1)
    by_surf = {
        k: int((groups_2d == v).sum())
        for k, v in geom["groups"].items()
        if (groups_2d == v).any()
    }
    print(f"  [fused] {name:12s}: {cov:6d}/{addr:6d} ({pct:5.1f}%), multiview={mv:6d}, maxViews={int(counts.max())}, surfaces={by_surf}")
    return {
        "albedo": f"{name}-albedo.png",
        "coverage": f"{name}-coverage.png",
        "viewCount": f"{name}-views.png",
        "uv": f"{name}-uv.npz",
        "coveredTexels": cov,
        "addressableTexels": addr,
        "coveragePct": round(pct, 2),
        "multipleViewTexels": mv,
        "maxViews": int(counts.max()),
        "observedTexelsBySurface": by_surf,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baked", type=Path, default=ROOT / "local/projection/exterior/baked")
    args = ap.parse_args()

    geom = json.loads((args.baked / "geometry.json").read_text())
    images = {}
    for cam_key, cmeta in geom["cameras"].items():
        bgr = cv2.imread(str(ROOT / cmeta["file_rel"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(cmeta["file_rel"])
        images[cam_key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    entries = {}
    for name in geom["targets"]:
        res = fuse_target(args.baked, name, geom, images)
        if res is not None:
            entries[name] = res

    manifest = {
        "area": "exterior",
        "sourceGlb": geom["sourceGlb"],
        "sourceGlbSha256": geom["sourceGlbSha256"],
        "size": geom["size"],
        "cameras": geom["cameras"],
        "objects": entries,
    }
    out_p = args.baked / "manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
