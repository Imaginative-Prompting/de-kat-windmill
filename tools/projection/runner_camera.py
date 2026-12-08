"""Extend the review's two wireframe-checked IMG_2036 cameras using static-surface tracks."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender/bake"))
from solve_2036_camera import build_model_geometry, load_dims, solve_cameras

REFERENCE = Path(__file__).with_name("runner_reference.json")


def world_hits(pixels, surfaces, K, R, t, geometry, bed_radius):
    """Unproject floor, drum side and timber rim pixels into Blender world metres."""
    camera = -R.T @ t
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(K).T @ R
    points = np.full((len(pixels), 3), np.nan)
    for i, (ray, surface) in enumerate(zip(rays, surfaces)):
        if surface == 1:
            depth = -camera[2] / ray[2]
        else:
            radius = geometry["curb_r"] if surface == 3 else bed_radius
            delta = camera[:2] - geometry["S_xy"]
            a, b = ray[:2] @ ray[:2], delta @ ray[:2]
            disc = b*b - a*(delta@delta - radius*radius)
            if disc < 0:
                continue
            depth = (-b - np.sqrt(disc))/a
        if depth > 0:
            points[i] = camera + depth*ray
    return points


def track_frame(im, other, points, world, rv, t, K, scale):
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(im, other, points, None)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(other, im, dst, None)
    good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(points-back, axis=1) < .8)
    xyz, uv = world[good], dst[good]
    if len(xyz) < 16:
        return None
    # Hold one in five valid tracks out of the camera fit.
    held = np.arange(len(xyz)) % 5 == 0
    def residual(p, selected):
        pred = cv2.projectPoints(xyz[selected], p[:3], p[3:], K, None)[0].reshape(-1, 2)
        return (pred - uv[selected]).ravel()

    train = ~held
    start = np.concatenate((rv, t))
    fit = least_squares(residual, start, args=(train,), loss="soft_l1", f_scale=.7)
    errors = np.linalg.norm(residual(fit.x, train).reshape(-1, 2), axis=1)
    inliers = np.flatnonzero(train)[errors < 1.5]
    if len(inliers) < 12:
        return None
    fit = least_squares(residual, fit.x, args=(inliers,), loss="soft_l1", f_scale=.7)
    errors = scale*np.linalg.norm(residual(fit.x, slice(None)).reshape(-1, 2), axis=1)
    if not np.isfinite(errors).all() or np.median(errors[held]) > 6:
        return None
    return dict(rvec=fit.x[:3].tolist(), tvec=fit.x[3:].tolist(), staticInliers=len(inliers),
                rmsPx=float(np.sqrt(np.mean(errors[inliers]**2))),
                heldMedianPx=float(np.median(errors[held])))


def solve(directory, anchors_path):
    ref = json.loads(REFERENCE.read_text())
    manifest = json.loads((directory / "frames.json").read_text())
    anchors = (json.loads(anchors_path.read_text()) if anchors_path.is_file()
               else solve_cameras(directory / "landmark-anchors.json"))
    if anchors["clip"] != manifest["clip"] or manifest["clip"] != ref["clip"]:
        raise ValueError("observations and both anchors must belong to IMG_2036")
    anchored = {f["frame"]: f for f in anchors["frames"]}
    base = anchored[ref["frame"]]
    dims = tuple(ref["annotation_size"])
    scale = manifest["width"]/dims[0]
    K = np.array(anchors["K"]); K[:2] /= scale
    rv, t = np.array(base["rvec"]), np.array(base["tvec"])
    R = cv2.Rodrigues(rv)[0]
    v = load_dims()
    geometry = build_model_geometry(v)

    def gray(frame):
        image = cv2.imread(str(directory/frame["file"]), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(image, dims, interpolation=cv2.INTER_AREA)

    im = gray(base)
    mask = np.zeros(im.shape, np.uint8)
    for poly in ref["static_floor_polygons"]:
        cv2.fillPoly(mask, [np.int32(poly)], 1)
    cv2.fillPoly(mask, [np.int32(ref["static_drum_polygon"])], 2)
    cv2.fillPoly(mask, [np.int32(ref["static_rim_polygon"])], 3)
    points = cv2.goodFeaturesToTrack(im, 500, .0005, 4, mask=mask).reshape(-1, 2)
    world = world_hits(points, mask[np.int32(points[:, 1]), np.int32(points[:, 0])], K, R, t,
                       geometry, v["beds.diameter"]/2)
    keep = np.isfinite(world).all(axis=1)
    out = {k: anchors[k] for k in ("width", "height", "K", "distCoeffs", "clip")}
    out.update(referenceFrame=ref["frame"], anchors=sorted(anchored), frames=[])
    # Orbital inclination is fixed by the two physically identified visible faces.
    a, b = sorted(anchored.values(), key=lambda f: f["seconds"])
    deg_s = (b["runner_n2_bearing_deg"] - a["runner_n2_bearing_deg"])/(b["seconds"]-a["seconds"])
    for frame in manifest["frames"]:
        item = {k: frame[k] for k in ("frame", "seconds", "file", "sharpness")}
        item["runner_n2_bearing_deg"] = a["runner_n2_bearing_deg"] + deg_s*(frame["seconds"]-a["seconds"])
        fitted = track_frame(im, gray(frame), points[keep], world[keep], rv, t, K, scale)
        if frame["frame"] in anchored:
            anchor = anchored[frame["frame"]]
            item.update(status="director-landmark-solved", rvec=anchor["rvec"], tvec=anchor["tvec"],
                        rmsPx=anchor["rms_px_4k"], runner_n2_bearing_deg=anchor["runner_n2_bearing_deg"])
            if fitted:
                rfit = cv2.Rodrigues(np.array(fitted["rvec"]))[0]
                fit_pos = -rfit.T @ fitted["tvec"]
                item["trackingAnchorDeltaM"] = float(np.linalg.norm(fit_pos - anchor["pos"]))
        elif fitted:
            item.update(fitted, status="static-tracked")
        else:
            item.update(status="insufficient-static-tracks")
        out["frames"].append(item)
    (directory/"cameras.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    for f in out["frames"]:
        print(f["frame"], f["status"], "rms", f.get("rmsPx"), "held median", f.get("heldMedianPx"),
              "anchor delta m", f.get("trackingAnchorDeltaM"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--anchors", type=Path, default=ROOT / "local/bake/cameras_2036_director.json")
    args = p.parse_args()
    solve(args.directory, args.anchors)
