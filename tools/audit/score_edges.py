"""CPU visibility and image measurements for reproject.mjs. Geometry is in Blender world metres."""

import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from numba import njit

from diagnose import diagnose
from orientation import contour_angles, oriented_distances
from PIL import Image, ImageDraw, ImageFont

NEAR_M = 0.05
CREASE_COS = math.cos(math.radians(35))
MIN_EDGE_PIXELS = 32
P90_CM = 10.0
P90_PX_1080 = 12.0
TRACK_METRIC_NOISE_NOTE = (
    "Held-out 3D rim controls on IMG_2053 measure p90 = 10.7-11.1 cm at 1.5-6 m "
    "(capture-tool-2 0d9fcc2, floor.json); treat borderline ~10.0-11.5 cm object "
    "medians as within track metric noise rather than clear model faults."
)


def crossover_distance_m(fx, limit_px):
    """Distance (m) where P90_CM equals limit_px: d* = fx * (P90_CM/100) / limit_px."""
    return float(fx * (P90_CM / 100.0) / limit_px)


def object_ratio(m, limit_px, legacy_px_gate=False):
    cm_ratio = m["p90_cm"] / P90_CM
    if legacy_px_gate or m.get("px_gated"):
        return max(cm_ratio, m["p90_px"] / limit_px)
    return cm_ratio


@njit
def draw_triangle(a, b, c, fx, fy, cx, cy, depth, face, number):
    # Pixel-centre coordinates in the pinhole image. Interpolate inverse camera Z.
    x0, y0 = fx * a[0] / a[2] + cx, fy * a[1] / a[2] + cy
    x1, y1 = fx * b[0] / b[2] + cx, fy * b[1] / b[2] + cy
    x2, y2 = fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy
    area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(area) < 1e-10:
        return
    h, w = depth.shape
    xlo, xhi = max(0, math.ceil(min(x0, x1, x2))), min(w - 1, math.floor(max(x0, x1, x2)))
    ylo, yhi = max(0, math.ceil(min(y0, y1, y2))), min(h - 1, math.floor(max(y0, y1, y2)))
    for y in range(ylo, yhi + 1):
        for x in range(xlo, xhi + 1):
            u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / area
            v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / area
            t = 1 - u - v
            if min(u, v, t) < -1e-7:
                continue
            z = 1 / (u / a[2] + v / b[2] + t / c[2])
            if z < depth[y, x]:
                depth[y, x] = z
                face[y, x] = number


@njit
def raster(cam, width, height, fx, fy, cx, cy):
    depth = np.full((height, width), np.inf, np.float32)
    face = np.full((height, width), -1, np.int32)
    clipped = np.empty((4, 3), np.float64)
    for number, tri in enumerate(cam):
        n = 0
        for j in range(3):
            a, b = tri[(j + 2) % 3], tri[j]
            if (a[2] >= NEAR_M) != (b[2] >= NEAR_M):
                clipped[n] = a + (b - a) * ((NEAR_M - a[2]) / (b[2] - a[2]))
                n += 1
            if b[2] >= NEAR_M:
                clipped[n] = b
                n += 1
        for j in range(1, n - 1):
            draw_triangle(clipped[0], clipped[j], clipped[j + 1], fx, fy, cx, cy, depth, face, number)
    return depth, face


@njit
def architectural_edges(face, depth, owners, normals, fx):
    # When another object covers a wall, the silhouette belongs to the nearer object.
    # Equal-depth boundaries of adjacent objects and >35 degree creases also count.
    out = np.zeros(face.shape, np.int32)
    h, w = face.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            a = face[y, x]
            if a < 0 or owners[a] == 0:
                continue
            z = depth[y, x]
            for yy, xx in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)):
                b = face[yy, xx]
                if a == b:
                    continue
                if b < 0:
                    out[y, x] = owners[a]
                    break
                dz = depth[yy, xx] - z
                tol = max(0.001, 2 * z / fx)
                if dz < -tol:
                    continue
                if (
                    owners[b] != owners[a]
                    or dz > max(0.025, 4 * z / fx)
                    or abs(normals[a] @ normals[b]) < CREASE_COS
                ):
                    out[y, x] = owners[a]
                    break
    return out


def geometry(pose):
    tri = np.fromfile(pose["path"], dtype=np.float32).reshape(-1, 3, 3)
    owners = np.repeat(
        [group[1] for group in pose["groups"]], [group[0] for group in pose["groups"]]
    ).astype(np.int32)
    if len(tri) != len(owners):
        raise ValueError("Truncated triangle stream")
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1))[:, None]
    return tri, owners, normals


def decode(frame, maps):
    im = cv2.imread(frame["path"], cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Unreadable keyframe " + frame["path"])
    h, w = im.shape[:2]
    scale = w / frame["width"]
    if abs(scale - h / frame["height"]) > 1e-6:
        raise ValueError(f"{frame['id']}: calibration {frame['width']}x{frame['height']}, image {w}x{h}")
    f = frame["f_mm"] * frame["width"] / 36
    K = np.array(
        frame.get("K", [[f, 0, frame["width"] / 2], [0, f, frame["height"] / 2], [0, 0, 1]]), dtype=float
    )
    K[:2] *= scale
    # Tracker uses COLMAP's top-left pixel centre (0.5,0.5); OpenCV uses (0,0).
    if frame.get("track_clip"):
        K[:2, 2] -= 0.5
    dist = frame.get("distCoeffs", [])
    key = (w, h, tuple(K.ravel()), tuple(dist))
    if any(dist):
        if key not in maps:
            mx, my = cv2.initUndistortRectifyMap(
                K, np.asarray(dist, float), None, K, (w, h), cv2.CV_32FC1
            )
            valid = (mx >= 2) & (my >= 2) & (mx < w - 3) & (my < h - 3)
            maps[key] = (
                mx,
                my,
                cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool),
            )
        mx, my, valid = maps[key]
        im = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
    else:
        valid = None
    return im, K, valid


def load_person_mask(frame, w, h, K, dist, maps, explicit_mask=None):
    """Load, resize, undistort, and slightly dilate a person mask to exclude visitor edges."""
    if explicit_mask is not None:
        raw = np.asarray(explicit_mask)
        if raw.dtype != np.uint8:
            raw = (raw.astype(bool).astype(np.uint8)) * 255
    else:
        pm_path = frame.get("person_mask_path")
        if not pm_path or not Path(pm_path).exists():
            return None
        raw = cv2.imread(str(pm_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            return None
    if raw.shape[:2] != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
    if any(dist):
        key = (w, h, tuple(K.ravel()), tuple(dist))
        if key in maps:
            mx, my, _ = maps[key]
            raw = cv2.remap(raw, mx, my, cv2.INTER_NEAREST)
    pm = (raw >= 128).astype(np.uint8)
    if not pm.any():
        return np.zeros((h, w), dtype=bool)
    # Dilate by ~8 px at 1080p (16 px at 4K) so visitor clothing silhouette edges never leak into Canny.
    rad = max(3, int(round(8 * h / 1080.0)))
    k = 2 * rad + 1
    pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return pm > 0


def _score_edge_set(
    x, y, model_angle, obj, canny, dx, dy, depth, targets, c, fx, fy, cx, cy, w, h,
    limit_px, crossover_m, scale_1080, raw_counts, legacy_px_gate,
):
    groups = {}
    if len(x) and np.any(canny):
        dt = cv2.distanceTransform(255 - canny, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        cy_img, cx_img = np.nonzero(canny)
        photo_angle = (np.degrees(np.arctan2(dy[cy_img, cx_img], dx[cy_img, cx_img])) + 90) % 180
        d, missing = oriented_distances(
            np.column_stack([x, y]),
            model_angle,
            np.column_stack([cx_img, cy_img]),
            photo_angle,
            np.hypot(w, h),
        )
        cm = d * depth[y, x] * 100 / fx
        rot = (
            cv2.Rodrigues(np.asarray(c["rvec"], float))[0]
            if "rvec" in c
            else np.asarray(c["basis"], float)
        )
        for oid in np.unique(obj):
            take = obj == oid
            m = metrics(d[take], cm[take])
            m["p50_px_1080"] = float(m["p50_px"] * scale_1080)
            m["p90_px_1080"] = float(m["p90_px"] * scale_1080)
            m["no_compatible_image_direction"] = int(missing[take].sum())
            m["unoriented_p90_px"] = float(np.percentile(dt[y[take], x[take]], 90))
            depths = depth[y[take], x[take]]
            m["median_depth_m"] = float(np.median(depths))
            m["px_gated"] = bool(legacy_px_gate or m["median_depth_m"] >= crossover_m)
            local = np.array(
                [
                    np.mean((x[take] - cx) * depths / fx),
                    np.mean((y[take] - cy) * depths / fy),
                    np.mean(depths),
                ]
            )
            toward = -rot.T @ local
            m["view_direction"] = (toward / np.linalg.norm(toward)).tolist()
            if m["samples"] < MIN_EDGE_PIXELS:
                m["legacy_verdict"] = "insufficient samples"
                m["verdict"] = "insufficient samples"
            else:
                m["legacy_verdict"] = (
                    "fail" if m["p90_cm"] > P90_CM or m["p90_px"] > limit_px else "pass"
                )
                px_fail = m["px_gated"] and m["p90_px"] > limit_px
                m["verdict"] = "fail" if m["p90_cm"] > P90_CM or px_fail else "pass"
            groups[targets[oid - 1]] = m
        pooled = metrics(d, cm)
        pooled["p50_px_1080"] = float(pooled["p50_px"] * scale_1080)
        pooled["p90_px_1080"] = float(pooled["p90_px"] * scale_1080)
        eligible = [(name, g) for name, g in groups.items() if g["samples"] >= MIN_EDGE_PIXELS]
        worst = max(
            eligible, key=lambda v: object_ratio(v[1], limit_px, legacy_px_gate), default=None
        )
        ratio = object_ratio(worst[1], limit_px, legacy_px_gate) if worst else 0
        verdict = "unscorable" if worst is None else "fail" if ratio > 1 else "pass"
        legacy_ratio = (
            max((object_ratio(g, limit_px, True) for _, g in eligible), default=0) if eligible else 0
        )
        legacy_verdict = "unscorable" if worst is None else "fail" if legacy_ratio > 1 else "pass"
    else:
        pooled, worst, ratio, verdict, legacy_verdict = None, None, 0, "unscorable", "unscorable"
        d = cm = np.zeros(len(x))
    for oid in np.flatnonzero(raw_counts):
        m = groups.setdefault(
            targets[oid - 1],
            {"verdict": "insufficient samples", "legacy_verdict": "insufficient samples", "samples": 0},
        )
        m["visible_edge_pixels"] = int(raw_counts[oid])
        if raw_counts[oid] >= MIN_EDGE_PIXELS and m["samples"] < MIN_EDGE_PIXELS:
            m["verdict"] = "unscorable"
            m["legacy_verdict"] = "unscorable"
            if verdict == "pass":
                verdict = "unscorable"
            if legacy_verdict == "pass":
                legacy_verdict = "unscorable"
    return groups, pooled, worst, ratio, verdict, legacy_verdict, d, cm


def metrics(dist, cm):
    return dict(
        samples=int(len(dist)),
        mean_px=float(dist.mean()),
        p50_px=float(np.median(dist)),
        p90_px=float(np.percentile(dist, 90)),
        mean_cm=float(cm.mean()),
        p50_cm=float(np.median(cm)),
        p90_cm=float(np.percentile(cm, 90)),
    )


def frame_score(c, geom, targets, maps, legacy_px_gate=False, person_mask=None, min_sharpness=None):
    tri, owners, normals = geom
    im, K, valid = decode(c, maps)
    h, w = im.shape[:2]
    if "rvec" in c and "tvec" in c:
        R = cv2.Rodrigues(np.asarray(c["rvec"], float))[0]
        cam = tri @ R.T + np.asarray(c["tvec"], float)
    else:
        cam = (tri - np.asarray(c["pos"], float)) @ np.asarray(c["basis"], float).T
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if abs(fx / fy - 1) > 1e-5:
        raise ValueError("Centimetre conversion needs square-pixel intrinsics")
    depth, face = raster(cam, w, h, fx, fy, cx, cy)
    edges = architectural_edges(face, depth, owners, normals, fx)
    grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(grey, (5, 5), 1.2)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(dx[::4, ::4], dy[::4, ::4])
    high = float(np.clip(np.percentile(grad, 95), 15, 80))
    canny = cv2.Canny(smooth, high / 3, high, L2gradient=True)
    if valid is not None:
        canny[~valid] = 0
        edges[~valid] = 0
    y, x = np.nonzero(edges)
    raw_count = len(x)
    raw_counts = np.bincount(edges[y, x], minlength=len(targets) + 1)
    model_angle = contour_angles(edges, y, x)
    measurable = np.isfinite(model_angle)
    y, x, model_angle = y[measurable], x[measurable], model_angle[measurable]
    obj = edges[y, x]
    limit_px = P90_PX_1080 * h / 1080
    crossover_m = crossover_distance_m(fx, limit_px)
    scale_1080 = 1080.0 / h

    # 1. Canonical UNMASKED scoring (always computed and reported).
    groups, pooled, worst, ratio, verdict, legacy_verdict, d, cm = _score_edge_set(
        x, y, model_angle, obj, canny, dx, dy, depth, targets, c, fx, fy, cx, cy, w, h,
        limit_px, crossover_m, scale_1080, raw_counts, legacy_px_gate,
    )

    # 2. Companion MASKED + DEBLURRED scoring (person mask excluded from both image edges & model edges).
    pm = load_person_mask(c, w, h, K, c.get("distCoeffs", []), maps, explicit_mask=person_mask)
    pm_frac = float(pm.mean()) if pm is not None else 0.0
    sharpness = c.get("sharpness")
    blurred_flag = bool(c.get("blurred", False))
    blur_dropped = blurred_flag or (
        min_sharpness is not None and sharpness is not None and float(sharpness) < float(min_sharpness)
    )
    if blur_dropped:
        masked_info = dict(
            verdict="dropped_blur",
            dropped_reason="blur",
            sharpness=sharpness,
            blurred=blurred_flag,
            person_mask_fraction=pm_frac,
            edges_excluded_by_person_mask=0,
            objects={},
        )
    elif pm is None or not pm.any():
        masked_info = dict(
            verdict=verdict,
            legacy_verdict=legacy_verdict,
            dropped_reason=None,
            sharpness=sharpness,
            blurred=blurred_flag,
            person_mask_fraction=0.0,
            edges_excluded_by_person_mask=0,
            all_edges=pooled,
            objects=groups,
        )
    else:
        canny_m = canny.copy()
        canny_m[pm] = 0
        keep_e = ~pm[y, x]
        excluded_e = int((~keep_e).sum())
        raw_edges_m = edges.copy()
        raw_edges_m[pm] = 0
        ry_m, rx_m = np.nonzero(raw_edges_m)
        raw_counts_m = np.bincount(raw_edges_m[ry_m, rx_m], minlength=len(targets) + 1)
        m_groups, m_pooled, _, _, m_verdict, m_legacy_verdict, _, _ = _score_edge_set(
            x[keep_e], y[keep_e], model_angle[keep_e], obj[keep_e], canny_m, dx, dy, depth,
            targets, c, fx, fy, cx, cy, w, h, limit_px, crossover_m, scale_1080,
            raw_counts_m, legacy_px_gate,
        )
        masked_info = dict(
            verdict=m_verdict,
            legacy_verdict=m_legacy_verdict,
            dropped_reason=None,
            sharpness=sharpness,
            blurred=blurred_flag,
            person_mask_fraction=pm_frac,
            edges_excluded_by_person_mask=excluded_e,
            all_edges=m_pooled,
            objects=m_groups,
        )

    result = dict(
        camera=c["id"],
        frame=c.get("frame"),
        pts=c.get("pts"),
        time_s=c.get("pts_s") if c.get("pts_s") is not None else c.get("time_s"),
        image=c["frame_file"],
        sharpness=sharpness,
        blurred=blurred_flag,
        unoriented_junction_pixels=raw_count - len(x),
        image_size=[w, h],
        canny_high=high,
        canny_edge_fraction=float(np.count_nonzero(canny) / canny.size),
        p90_threshold_px=limit_px,
        crossover_distance_m=crossover_m,
        verdict=verdict,
        legacy_verdict=legacy_verdict,
        worst_object=worst[0] if worst else None,
        worst_ratio=ratio,
        all_edges=pooled,
        objects=groups,
        masked=masked_info,
    )
    bad = (
        (d > limit_px) | (cm > P90_CM)
        if legacy_px_gate
        else (cm > P90_CM) | ((depth[y, x] >= crossover_m) & (d > limit_px))
    )
    return result, (im, canny, y, x, bad)


def thumbnail(arrays):
    im, canny, y, x, bad = arrays
    small = cv2.resize(im, (520, round(im.shape[0] * 520 / im.shape[1])), interpolation=cv2.INTER_AREA)
    overlay = (small.astype(np.float32) * 0.52).astype(np.uint8)
    sx, sy = 520 / im.shape[1], len(small) / len(im)
    # Pool thin image edges rather than lose them to decimation.
    shown = cv2.resize(canny, (520, len(small)), interpolation=cv2.INTER_AREA) > 40
    overlay[shown] = (165, 165, 165)
    for mask, color in ((~bad, (178, 114, 0)), (bad, (0, 94, 213))):
        m = np.zeros(overlay.shape[:2], np.uint8)
        m[(y[mask] * sy).astype(int), (x[mask] * sx).astype(int)] = 255
        overlay[cv2.dilate(m, np.ones((2, 2), np.uint8)) > 0] = color
    return cv2.cvtColor(np.hstack([small, overlay]), cv2.COLOR_BGR2RGB)


def worst_sheet(worst):
    f = ImageFont.load_default(size=17)
    rowh = worst[0][2].shape[0] + 55 if worst else 0
    im = Image.new("RGB", (1080, 76 + rowh * len(worst)), "white")
    draw = ImageDraw.Draw(im)
    draw.text(
        (20, 9),
        "De Kat   /   Worst architectural edge matches",
        font=ImageFont.load_default(size=25),
        fill="#202020",
    )
    draw.text(
        (20, 45),
        "Footage at left. At right: grey Canny edges, blue model within tolerance, vermilion above tolerance.",
        font=f,
        fill="#333333",
    )
    for i, (_, r, thumb) in enumerate(worst):
        top = 72 + i * rowh
        name = r["worst_object"]
        numbers = (
            f"{r['objects'][name]['p90_px']:.1f} px, {r['objects'][name]['p90_cm']:.1f} cm (p90)"
            if name
            else "no measurable architecture"
        )
        draw.text(
            (20, top), f"{r['camera']}   {r['verdict']}   {name or ''}   {numbers}", font=f, fill="black"
        )
        im.paste(Image.fromarray(thumb), (20, top + 29))
    return im


def summarize_objects(targets, frames, legacy_px_gate=False):
    crossovers = [r["crossover_distance_m"] for r in frames if r.get("crossover_distance_m") is not None]
    med_crossover = float(np.median(crossovers)) if crossovers else None
    objects = {}
    for target in targets:
        seen = [(r, r["objects"][target]) for r in frames if target in r["objects"]]
        tested = [(r, o) for r, o in seen if o["verdict"] in ("pass", "fail")]
        worst_obj = max(
            tested,
            key=lambda v: object_ratio(v[1], v[0]["p90_threshold_px"], legacy_px_gate),
            default=None,
        )
        n_scored = len(tested)
        frames_le_10cm = sum(o["p90_cm"] <= P90_CM for _, o in tested)
        share_le_10cm = round(frames_le_10cm / n_scored, 4) if n_scored else None
        med_p50_cm = float(np.median([o["p50_cm"] for _, o in tested])) if n_scored else None
        med_p90_cm = float(np.median([o["p90_cm"] for _, o in tested])) if n_scored else None
        med_p50_px_1080 = (
            float(np.median([o.get("p50_px_1080", o["p50_px"] * 1080.0 / r["image_size"][1]) for r, o in tested]))
            if n_scored
            else None
        )
        med_p90_px_1080 = (
            float(np.median([o.get("p90_px_1080", o["p90_px"] * 1080.0 / r["image_size"][1]) for r, o in tested]))
            if n_scored
            else None
        )
        depths = [o["median_depth_m"] for _, o in tested if o.get("median_depth_m") is not None]
        med_depth = float(np.median(depths)) if depths else None
        failed_kf = sum(o["verdict"] == "fail" for _, o in tested)
        legacy_failed_kf = sum(o.get("legacy_verdict", o["verdict"]) == "fail" for _, o in tested)
        if not n_scored:
            obj_verdict = "unscored"
            legacy_obj_verdict = "unscored"
        else:
            legacy_obj_verdict = "fail" if legacy_failed_kf else "pass"
            if legacy_px_gate:
                obj_verdict = legacy_obj_verdict
            else:
                px_beyond_fail = (
                    med_depth is not None
                    and med_crossover is not None
                    and med_depth >= med_crossover
                    and med_p90_px_1080 is not None
                    and med_p90_px_1080 > P90_PX_1080
                )
                obj_verdict = "pass" if (med_p90_cm <= P90_CM and not px_beyond_fail) else "fail"
        if obj_verdict == "fail" and med_p50_cm is not None:
            failure_class = "geometry" if med_p50_cm >= P90_CM else "tail"
        else:
            failure_class = None
        objects[target] = dict(
            verdict=obj_verdict,
            failure_class=failure_class,
            legacy_verdict=legacy_obj_verdict,
            frames_visible=len(seen),
            frames_scored=n_scored,
            frames_le_10cm=frames_le_10cm,
            share_le_10cm=share_le_10cm,
            failed=failed_kf,
            median_p50_cm=med_p50_cm,
            median_p90_cm=med_p90_cm,
            median_p50_px_1080=med_p50_px_1080,
            median_p90_px_1080=med_p90_px_1080,
            median_depth_m=med_depth,
            worst_camera=worst_obj[0]["camera"] if worst_obj else None,
            worst_metrics=worst_obj[1] if worst_obj else None,
        )
    return objects, med_crossover


def build_object_summary(objects):
    def row(name, o):
        return dict(
            object=name,
            frames_scored=o["frames_scored"],
            frames_le_10cm=o["frames_le_10cm"],
            share_le_10cm=o["share_le_10cm"],
            median_p50_cm=round(o["median_p50_cm"], 2),
            median_p90_cm=round(o["median_p90_cm"], 2),
            median_p50_px_1080=round(o["median_p50_px_1080"], 2),
            median_p90_px_1080=round(o["median_p90_px_1080"], 2),
            median_depth_m=round(o["median_depth_m"], 2) if o["median_depth_m"] is not None else None,
        )

    passed = sorted(
        (row(k, o) for k, o in objects.items() if o["verdict"] == "pass"),
        key=lambda r: r["median_p90_cm"],
    )
    fail_geom = sorted(
        (row(k, o) for k, o in objects.items() if o["verdict"] == "fail" and o.get("failure_class") == "geometry"),
        key=lambda r: (-r["median_p50_cm"], -r["median_p90_cm"]),
    )
    fail_tail = sorted(
        (row(k, o) for k, o in objects.items() if o["verdict"] == "fail" and o.get("failure_class") == "tail"),
        key=lambda r: -r["median_p90_cm"],
    )
    unscored = sum(1 for o in objects.values() if o["verdict"] == "unscored")
    return {
        "counts": {
            "pass": len(passed),
            "fail_geometry_p50_ge_10cm": len(fail_geom),
            "fail_tail_p50_lt_10cm": len(fail_tail),
            "unscored": unscored,
        },
        "pass": passed,
        "fail_geometry_p50_ge_10cm": fail_geom,
        "fail_tail_p50_lt_10cm": fail_tail,
    }


def evaluate(manifest):
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    out = Path(manifest["out"])
    targets = manifest["targets"]
    legacy_px_gate = bool(manifest.get("legacy_px_gate", False))
    min_sharpness = manifest.get("min_sharpness")
    person_mask_backend = manifest.get("person_mask_backend", "none")
    frames, worst = [], []
    maps, cache = {}, {}
    for c in manifest["frames"]:
        if c.get("unscorable_reason"):
            frames.append(
                dict(
                    camera=c["id"],
                    frame=c.get("frame"),
                    pts=c.get("pts"),
                    time_s=c.get("time_s"),
                    image=c.get("frame_file"),
                    verdict="unscorable",
                    legacy_verdict="unscorable",
                    reason=c["unscorable_reason"],
                    objects={},
                    masked=dict(verdict="unscorable", dropped_reason=None, objects={}),
                    worst_ratio=0,
                    worst_object=None,
                )
            )
            continue
        if c["pose"] not in cache:
            cache[c["pose"]] = geometry(manifest["poses"][c["pose"]])
        r, images = frame_score(
            c, cache[c["pose"]], targets, maps,
            legacy_px_gate=legacy_px_gate,
            min_sharpness=min_sharpness,
        )
        frames.append(r)
        # Unscorable frames must be inspectable even when their visible edge count is zero.
        priority = r["worst_ratio"] if r["verdict"] != "unscorable" else float("inf")
        if len(worst) < 6 or priority > worst[-1][0]:
            worst.append((priority, r, thumbnail(images)))
            worst.sort(key=lambda a: -a[0])
            worst = worst[:6]
    objects, med_crossover = summarize_objects(targets, frames, legacy_px_gate=legacy_px_gate)
    object_summary = build_object_summary(objects)

    # Summarize masked + deblurred companion pass (always reported alongside unmasked).
    masked_frame_views = []
    blur_dropped_frames = []
    frames_with_people = 0
    pm_fracs = []
    total_edges_excl = 0
    for r in frames:
        mi = r.get("masked") or {}
        pm_f = float(mi.get("person_mask_fraction") or 0.0)
        if pm_f > 1e-5:
            frames_with_people += 1
        pm_fracs.append(pm_f)
        total_edges_excl += int(mi.get("edges_excluded_by_person_mask") or 0)
        if mi.get("dropped_reason") == "blur":
            blur_dropped_frames.append(dict(camera=r["camera"], frame=r.get("frame"), sharpness=mi.get("sharpness")))
            continue
        masked_frame_views.append(
            dict(
                camera=r["camera"],
                frame=r.get("frame"),
                image_size=r.get("image_size"),
                p90_threshold_px=r.get("p90_threshold_px"),
                crossover_distance_m=r.get("crossover_distance_m"),
                verdict=mi.get("verdict", r["verdict"]),
                legacy_verdict=mi.get("legacy_verdict", r.get("legacy_verdict", r["verdict"])),
                objects=mi.get("objects", {}),
            )
        )
    masked_objects, _ = summarize_objects(targets, masked_frame_views, legacy_px_gate=legacy_px_gate)
    for k, mo in masked_objects.items():
        uo = objects[k]
        if mo["median_p50_cm"] is not None and uo["median_p50_cm"] is not None:
            mo["delta_p50_cm_vs_unmasked"] = round(mo["median_p50_cm"] - uo["median_p50_cm"], 2)
            mo["delta_p90_cm_vs_unmasked"] = round(mo["median_p90_cm"] - uo["median_p90_cm"], 2)
    masked_object_summary = build_object_summary(masked_objects)
    masked_counts = {
        k: sum(r["verdict"] == k for r in masked_frame_views)
        for k in ("pass", "fail", "unscorable")
    }
    masked_counts["dropped_blur"] = len(blur_dropped_frames)
    masked_object_counts = {
        k: sum(o["verdict"] == k for o in masked_objects.values()) for k in ("pass", "fail", "unscored")
    }
    masked_verdict = (
        "fail"
        if masked_object_counts["fail"]
        else "incomplete"
        if masked_counts["unscorable"] or manifest["missing"] or not masked_object_counts["pass"]
        else "pass"
    )

    counts = {k: sum(r["verdict"] == k for r in frames) for k in ("pass", "fail", "unscorable")}
    legacy_counts = {
        k: sum(r.get("legacy_verdict", r["verdict"]) == k for r in frames)
        for k in ("pass", "fail", "unscorable")
    }
    object_counts = {
        k: sum(o["verdict"] == k for o in objects.values()) for k in ("pass", "fail", "unscored")
    }
    legacy_verdict = (
        "fail"
        if legacy_counts["fail"]
        else "incomplete"
        if legacy_counts["unscorable"] or manifest["missing"]
        else "pass"
    )
    if legacy_px_gate:
        verdict = legacy_verdict
    else:
        verdict = (
            "fail"
            if object_counts["fail"]
            else "incomplete"
            if counts["unscorable"] or manifest["missing"] or not object_counts["pass"]
            else "pass"
        )
    report = dict(
        clip=manifest["clip"],
        mode=manifest["mode"],
        model_sha256=manifest["model_sha256"],
        verdict=verdict,
        legacy_verdict=legacy_verdict,
        counts=counts,
        legacy_counts=legacy_counts,
        object_counts=object_counts,
        object_summary=object_summary,
        masked=dict(
            verdict=masked_verdict,
            counts=masked_counts,
            object_counts=masked_object_counts,
            object_summary=masked_object_summary,
            blur_filter=dict(
                min_sharpness=min_sharpness,
                use_track_blurred_flag=True,
                frames_dropped=len(blur_dropped_frames),
                frames_kept=len(masked_frame_views),
                dropped_frames=blur_dropped_frames,
            ),
            person_mask=dict(
                backend=person_mask_backend,
                frames_with_people=frames_with_people,
                mean_masked_area_pct=round(100.0 * float(np.mean(pm_fracs)) if pm_fracs else 0.0, 2),
                total_model_edges_excluded=total_edges_excl,
            ),
            objects=masked_objects,
        ),
        track_coverage=manifest.get("track_coverage"),
        diagnosis=diagnose(frames),
        threshold=dict(
            status="approved",
            gate_mode="legacy_px_and_cm" if legacy_px_gate else "cm_with_crossover_px",
            per_object_p90_cm=P90_CM,
            per_object_p90_px_at_1080p=P90_PX_1080,
            px_gated_only_beyond_crossover=not legacy_px_gate,
            crossover_formula="d* = f_px * 0.10 / 12",
            crossover_distance_m=round(med_crossover, 2) if med_crossover is not None else None,
            object_pass_rule=(
                "every scored keyframe p90 <= 10 cm and <= 12 px at 1080p"
                if legacy_px_gate
                else "median p90 <= 10 cm (px rule reported, gated only beyond d* = f_px * 0.10 / 12)"
            ),
            track_metric_noise_floor_note=TRACK_METRIC_NOISE_NOTE,
            minimum_visible_pixels=MIN_EDGE_PIXELS,
            orientation_tolerance_deg=15,
        ),
        method="One-way distance, visible model silhouettes and 35-degree creases to Canny (Gaussian sigma 1.2, high = p95 gradient clamped to [15,80], low = high/3). Exact Euclidean distance to image edges within 15 degrees of the visible contour tangent. Junctions without a resolved tangent excluded; no compatible direction is censored at the image diagonal. Rectified pixels at each saved image resolution; cm = px * optical Z * 100 / focal_px. Projected geometry cannot score an absent model edge.",
        missing_in_inventory_model=manifest["missing"],
        objects=objects,
        frames=frames,
        worst_sheet="worst.png",
        worst_cameras=[r["camera"] for _, r, _ in worst],
    )
    tmp = out / f".worst-{os.getpid()}.png"
    worst_sheet(worst).save(tmp)
    tmp.replace(out / "worst.png")
    tmp = out / f".report-{os.getpid()}.json"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "report.json")
    print(
        dict(
            unmasked_frames=counts,
            unmasked_objects=object_summary["counts"],
            masked_frames=masked_counts,
            masked_objects=masked_object_summary["counts"],
            gate=report["threshold"]["gate_mode"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    evaluate(json.loads(Path(sys.argv[1]).read_text()))
