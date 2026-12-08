#!/usr/bin/env python3
"""Generalized multi-frame linear-light weighted-median fusion for WP-24b camera projections
(Drive Floor IMG_2037 and Kapperij/Red Room IMG_2053), following tools/projection/fuse.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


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
    """Gentle broad illumination leveling within each chart while retaining real surface grain & pigment."""
    result = rgb.copy()
    luminance = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0.004)
    values = np.log(luminance)
    sigma = groups.shape[0] * 0.055
    for kind in np.unique(groups[groups > 0]):
        area = groups == kind
        if area.sum() < 64:
            continue
        low, high = np.percentile(values[area], [10, 90])
        field = np.clip(values, low, high)
        weights = cv2.GaussianBlur(area.astype(np.float32), (0, 0), sigma)
        sums = cv2.GaussianBlur(field * area, (0, 0), sigma)
        centre = float(np.median(values[area]))
        local = np.divide(sums, weights, out=np.full_like(sums, centre), where=weights > 1e-6)
        # Conservative leveling clamp [0.72..1.45] preserves authentic grime & pigment contrast!
        gain = np.exp(np.clip(centre - local, np.log(0.72), np.log(1.45)))
        result[area] = rgb[area] * gain[area, None]
    return result


def write_img(path: Path, arr: np.ndarray) -> None:
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(path), arr):
        raise OSError(path)


# Anti-ghosting & residual-misregistration policy (WP-24b Release 2):
# - Rotating/moving parts NEVER fuse multiple unposed timestamps (which doubled/smeared bolts & cogs!).
# - Parts whose 3D-to-photo silhouette residual exceeds 25 px at 4K (verified visually on IMG_2037 f00246
#   and IMG_2053 f02220: all 6 rotating drive gears have 45-200 px geometric/phase offset, and stamperpotten
#   has right-side background misalignment) reject projection and fall back cleanly to footage-derived
#   tileables + 3D-baked AO crevice grime, upward dust, and edge wear.
# - Tightly registered rotating parts (tub on kap_f02220, runner-s-1 on rr_t11.0) use ONLY the SINGLE
#   sharpest, best-registered frame (zero multi-frame ghosting!).
# - Static parts (floor-1, kapperij-frame, bed-s) fuse only low-RMS frames and reject per-texel outliers
#   where |frame_i - best_frame| exceeds MAX_RESIDUAL_RGB (moving shadows/chisels/ropes).
PART_POLICY: dict[str, dict] = {
    # Drive floor (IMG_2037): rotating gears exceed 25 px geometric/phase residual on f00246 -> tileable fallback
    "cam-wheel":      {"mode": "fallback", "reason": "rotating + ~180 px silhouette/bolt phase residual on f00246"},
    "stone-wheel-s":  {"mode": "fallback", "reason": "rotating + ~140 px silhouette/rim residual on f00246"},
    "stone-wheel-n":  {"mode": "fallback", "reason": "rotating + ~130 px silhouette/rim residual on f00246"},
    "lantern":        {"mode": "fallback", "reason": "rotating + ~110 px stave/flange residual on f00246"},
    "lower-wallower": {"mode": "fallback", "reason": "rotating + ~45 px cog/rim phase residual on f00246"},
    "upright-shaft":  {"mode": "fallback", "reason": "rotating + ~60 px collar/shadow residual on f00246"},
    "floor-1":        {"mode": "static_gated", "primary": "f00246", "frames": ["f00246", "f00213"], "max_diff": 18.0},
    # Kapperij & Red Room (IMG_2053): drop rms=80 px ref2053_kap; single sharpest frame for rotating/close parts
    "tub":            {"mode": "single", "primary": "kap_f02220", "reason": "ratchet-rotating tub; single tightest frame"},
    "kapperij-frame": {"mode": "single", "primary": "kap_f02220", "reason": "single sharpest frame avoids moving chisel/rope shadow doubling"},
    "stamperpotten":  {"mode": "fallback", "reason": "moving cams/chisels + right-side background residual on kap_f02220"},
    "runner-s-1":     {"mode": "single", "primary": "rr_t11.0", "reason": "rolling south runner stone; single sharpest frame"},
    "bed-s":          {"mode": "static_gated", "primary": "rr_t11.0", "frames": ["rr_t11.0", "rr_t11.5"], "max_diff": 18.0},
}


def fuse_object(out: Path, name: str, geometry: dict, images: dict[str, np.ndarray]) -> dict | None:
    size = int(geometry["size"])
    total = size * size
    policy = PART_POLICY.get(name, {"mode": "multi"})
    mode = policy["mode"]

    if mode == "fallback":
        # Zero projected texels -> stage_release2_projections.py fills 100% with footage-derived tileable
        # + 3D-baked AO crevice grime, upward-facing mill dust, and edge wear!
        empty_rgba = np.zeros((size, size, 4), np.uint8)
        empty_u8 = np.zeros((size, size), np.uint8)
        entry = dict(
            albedo=f"{name}-albedo.png",
            coverage=f"{name}-coverage.png",
            observed=f"{name}-observed.png",
            viewCount=f"{name}-views.png",
            uv=f"{name}-uv.npz",
            coveredTexels=0,
            addressableTexels=int(geometry["addressableTexels"][name]),
            multipleViewTexels=0,
            maxViews=0,
            observedTexelsBySurface={},
            policy="fallback",
            policyReason=policy.get("reason", ""),
        )
        write_img(out / entry["albedo"], empty_rgba)
        write_img(out / entry["coverage"], empty_u8)
        write_img(out / entry["observed"], empty_rgba)
        write_img(out / entry["viewCount"], empty_u8)
        return entry

    if mode == "single":
        allowed_frames = [policy["primary"]]
    elif mode == "static_gated":
        allowed_frames = list(policy["frames"])
    else:
        allowed_frames = list(images.keys())

    observations = []
    obs_by_key: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for fkey in allowed_frames:
        if fkey not in images or name not in geometry["samples"].get(fkey, {}):
            continue
        obs_p = out / "observations" / f"{name}-{fkey}.npz"
        if not obs_p.exists():
            continue
        with np.load(obs_p) as obs:
            indices = obs["idx"]
            if len(indices):
                rgb = read_pixel(images[fkey], obs["uv"])
                lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                w = obs["weight"].copy()
                keep = (lum > 0.008) & (lum < 0.94)
                if np.any(keep):
                    obs_by_key[fkey] = (indices[keep], rgb[keep], w[keep], obs["group"][keep])

    if not obs_by_key:
        print(f"  [skip] {name}: 0 confirmed visible texels")
        return None

    groups = np.zeros(total, np.uint8)
    if mode == "static_gated" and policy["primary"] in obs_by_key:
        # Gate secondary frames against primary frame: reject any texel whose sRGB disagreement > max_diff
        max_diff_lin = float(policy.get("max_diff", 18.0)) / 255.0
        p_idx, p_rgb, p_w, p_grp = obs_by_key[policy["primary"]]
        observations.append((p_idx, p_rgb, p_w))
        groups[p_idx] = p_grp
        p_srgb = encode(p_rgb).astype(np.float32) / 255.0
        p_map = {int(i): k for k, i in enumerate(p_idx)}
        for fkey, (s_idx, s_rgb, s_w, s_grp) in obs_by_key.items():
            if fkey == policy["primary"]:
                continue
            s_srgb = encode(s_rgb).astype(np.float32) / 255.0
            keep_s = np.ones(len(s_idx), dtype=bool)
            for j, idx_val in enumerate(s_idx):
                pk = p_map.get(int(idx_val))
                if pk is not None:
                    if float(np.abs(s_srgb[j] - p_srgb[pk]).mean()) > max_diff_lin:
                        keep_s[j] = False
            if np.any(keep_s):
                observations.append((s_idx[keep_s], s_rgb[keep_s], s_w[keep_s]))
                groups[s_idx[keep_s]] = s_grp[keep_s]
    else:
        for fkey, (indices, rgb, w, grp) in obs_by_key.items():
            observations.append((indices, rgb, w))
            groups[indices] = grp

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
    groups_2d = groups.reshape(size, size)
    mask = np.uint8(groups_2d > 0) * 255
    counts = np.zeros(total, np.uint8)
    counts[active] = (weights > 0).sum(axis=0)
    albedo = encode(even_illumination(raw, groups_2d))

    entry = dict(
        albedo=f"{name}-albedo.png",
        coverage=f"{name}-coverage.png",
        observed=f"{name}-observed.png",
        viewCount=f"{name}-views.png",
        uv=f"{name}-uv.npz",
        coveredTexels=int(len(active)),
        addressableTexels=int(geometry["addressableTexels"][name]),
        multipleViewTexels=int((counts >= 2).sum()),
        maxViews=int(counts.max()),
        observedTexelsBySurface={
            key: int((groups_2d == value).sum())
            for key, value in geometry["groups"].items()
            if (groups_2d == value).any()
        },
        policy=mode,
        policyReason=policy.get("reason", f"frames={allowed_frames}"),
    )
    write_img(out / entry["albedo"], np.dstack((albedo, mask)))
    write_img(out / entry["coverage"], mask)
    write_img(out / entry["observed"], np.dstack((encode(raw), mask)))
    write_img(out / entry["viewCount"], counts.reshape(size, size))
    return entry


def fuse(out: Path) -> None:
    geometry = json.loads((out / "geometry.json").read_text())
    root = Path(__file__).resolve().parents[2]
    manifest = {k: geometry[k] for k in ("area", "clip", "sourceGlb", "sourceSha256", "uvLayer", "size")}
    manifest.update(
        pixelOrigin="top-left in PNG; Blender UV v=0 at bottom",
        colourSpace="sRGB",
        blend="linear-light channelwise weighted median of visible samples",
        weight="squared incidence cosine times source sharpness; full-scene BVH visibility + shadow/visitor/rope/mullion exclusion masks",
        frames=[],
        objects={},
    )
    images: dict[str, np.ndarray] = {}
    for frame in geometry["frames"]:
        fkey = str(frame["key"])
        path = root / frame["file_rel"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        images[fkey] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        info = dict(frame)
        info["sourcePngSha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["frames"].append(info)

    for name in geometry["targets"]:
        entry = fuse_object(out, name, geometry, images)
        if entry is not None:
            manifest["objects"]["part:" + name] = entry
            print(f"  fused {name:16s}: {entry['coveredTexels']:7d} texels ({entry['multipleViewTexels']:6d} multiview, max {entry['maxViews']} views)")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    fuse(args.out)
