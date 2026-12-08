"""Metric sampling of a planar surface, in source-image or Blender world coordinates."""
import json
from pathlib import Path

import cv2
import numpy as np


def points(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite array of shape {shape}")
    return a


def convex(quad):
    if not cv2.isContourConvex(quad.astype(np.float32)) or abs(cv2.contourArea(quad.astype(np.float32))) < 1e-10:
        raise ValueError("quad must be convex, nondegenerate and in perimeter order")


def metric_rectangle(raw):
    """Inscribed physical rectangle aligned to edge 0→1; rectangular input is preserved."""
    q = points(raw, (4, 3), "world_quad_m")
    u = q[1] - q[0]
    if np.linalg.norm(u) < 1e-8:
        raise ValueError("zero-length first edge")
    u /= np.linalg.norm(u)
    normal = np.cross(u, q[3] - q[0])
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("degenerate world quad")
    v = np.cross(normal / np.linalg.norm(normal), u)
    local = (q - q[0]) @ np.stack((u, v)).T
    if np.max(np.abs((q - q[0]) @ np.cross(u, v))) > max(1e-6, np.ptp(local, axis=0).max() * 1e-5):
        raise ValueError("world quad is not planar")
    convex(local)
    centre = local.mean(axis=0)
    lo, hi = local.min(axis=0), local.max(axis=0)
    box = np.array([[lo[0], lo[1]], [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    scale = 1.
    for a, b in zip(local, np.roll(local, -1, axis=0)):
        edge = b - a
        inward = np.array([-edge[1], edge[0]])
        distance = (centre - a) @ inward
        approach = -((box - centre) @ inward).min()
        if approach > 0:
            scale = min(scale, distance / approach)
    box = centre + scale * (box - centre)
    return q[0] + box[:, :1] * u + box[:, 1:] * v, (hi - lo) * scale


def raster_size(size_m, requested):
    size = points(size_m, (2,), "size_m")
    if np.any(size <= 0) or not np.isfinite(requested) or requested <= 0:
        raise ValueError("size and metres_per_pixel must be positive")
    count = np.rint(size / requested)
    if np.any(count < 8) or np.any(count > 8192) or np.prod(count) > 16_777_216:
        raise ValueError("choose a pitch giving 8–8192 pixels per edge and at most 16 megapixels")
    return tuple(count.astype(int))


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"could not decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sample(image, x, y):
    h, w = image.shape[:2]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or x.min() < 0 or y.min() < 0 or x.max() > w-1 or y.max() > h-1:
        raise ValueError("patch leaves the source frame; choose a common, fully visible region")
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def rectify_pixels(image, quad, size):
    """Corners bound the patch (TL, TR, BR, BL); sample its pixel centres."""
    q = points(quad, (4, 2), "quad_px")
    convex(q)
    w, h = size
    dest = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    inverse = cv2.getPerspectiveTransform(dest, q.astype(np.float32))
    yy, xx = np.indices((h, w), dtype=np.float32)
    uv = cv2.perspectiveTransform(np.stack((xx+.5, yy+.5), axis=-1), inverse)
    return sample(image, uv[..., 0], uv[..., 1])


def camera_frame(path, ordinal):
    camera = json.loads(Path(path).read_text())
    rows = [r for r in camera["frames"] if r["frame"] == ordinal]
    if len(rows) != 1:
        raise ValueError(f"expected one camera for frame {ordinal}")
    row = rows[0]
    k = points(camera["K"], (3, 3), "K")
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("camera focal lengths must be positive")
    return camera, row, k, points(np.ravel(camera["distCoeffs"]), (5,), "distCoeffs")


def rectify_world(image, rectangle, size, camera, row, k, dist):
    """Project each texel through the distorted camera once, in bounded row blocks."""
    if image.shape[:2] != (camera["height"], camera["width"]):
        raise ValueError("camera and original image dimensions differ")
    rvec = points(np.ravel(row["rvec"]), (3,), "rvec")
    tvec = points(np.ravel(row["tvec"]), (3,), "tvec")
    rotation = cv2.Rodrigues(rvec)[0]
    if np.any((rectangle @ rotation.T + tvec)[:, 2] <= 0):
        raise ValueError("surface behind camera")
    w, h = size
    u = (np.arange(w) + .5) / w
    top = rectangle[0] + u[:, None] * (rectangle[1] - rectangle[0])
    down = rectangle[3] - rectangle[0]
    result = np.empty((h, w, 3), np.uint8)
    for start in range(0, h, 64):
        end = min(h, start + 64)
        v = (np.arange(start, end) + .5) / h
        xyz = top[None, :, :] + v[:, None, None] * down
        uv = cv2.projectPoints(xyz.reshape(-1, 3), rvec, tvec, k, dist)[0].reshape(end-start, w, 2)
        result[start:end] = sample(image, uv[..., 0], uv[..., 1])
    corners = cv2.projectPoints(rectangle, rvec, tvec, k, dist)[0].reshape(4, 2)
    return result, corners
