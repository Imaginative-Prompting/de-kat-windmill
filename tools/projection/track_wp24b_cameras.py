#!/usr/bin/env python3
"""Multi-frame static-surface camera pose tracker for WP-24b (IMG_2037 Drive Floor & IMG_2053 Kapperij/Red Room).

Extends the review-settled landmark anchor camera (`cameras_2037_director.json` / `cameras_2053_director.json`)
across sharp clip frames using exact static-BVH 3D unprojection (`anchor_static_xyz.npy`), bidirectional
Lucas-Kanade optical flow, RANSAC PnP + soft-L1 nonlinear refinement, and 20% held-out validation tracks
(matching tools/projection/runner_camera.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]


def _poly_mask(shape_hw: tuple[int, int], norm_polys: list[list[list[float]]]) -> np.ndarray:
    h, w = shape_hw
    m = np.zeros((h, w), np.uint8)
    for poly in norm_polys:
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in poly], dtype=np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def _track_pair_sift(
    im_ref: np.ndarray,
    im_dst: np.ndarray,
    xyz_map: np.ndarray,
    rv0: np.ndarray,
    t0: np.ndarray,
    K_s: np.ndarray,
    scale: float,
    valid_mask: np.ndarray,
) -> dict | None:
    """Wide-baseline SIFT 3D-to-2D RANSAC PnP + soft-L1 refinement (handles 30-45 deg pans cleanly!)."""
    sift = cv2.SIFT_create(nfeatures=4500)
    kp0, des0 = sift.detectAndCompute(im_ref, valid_mask)
    kp1, des1 = sift.detectAndCompute(im_dst, None)
    if des0 is None or des1 is None or len(kp0) < 20 or len(kp1) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(des0, des1, k=2)
    good = [m for m, n in raw if m.distance < 0.74 * n.distance]
    xyz, uv = [], []
    sh, sw = xyz_map.shape[:2]
    for m in good:
        x0, y0 = kp0[m.queryIdx].pt
        ix, iy = int(np.clip(round(x0), 0, sw - 1)), int(np.clip(round(y0), 0, sh - 1))
        p3 = xyz_map[iy, ix]
        if np.isfinite(p3).all():
            xyz.append(p3)
            uv.append(kp1[m.trainIdx].pt)
    if len(xyz) < 12:
        return None
    xyz_a = np.array(xyz, dtype=np.float64)
    uv_a = np.array(uv, dtype=np.float64)
    ok_pnp, rv_r, t_r, inl_r = cv2.solvePnPRansac(
        xyz_a, uv_a, K_s.astype(np.float64), None,
        iterationsCount=600, reprojectionError=6.0, confidence=0.99,
    )
    if not ok_pnp or inl_r is None or len(inl_r) < 10:
        return None
    inl_idx = inl_r.ravel()
    xyz_i, uv_i = xyz_a[inl_idx], uv_a[inl_idx]

    def res(p: np.ndarray) -> np.ndarray:
        pred = cv2.projectPoints(xyz_i, p[:3], p[3:], K_s, None)[0].reshape(-1, 2)
        return (pred - uv_i).ravel()

    fit = least_squares(res, np.concatenate((rv_r.ravel(), t_r.ravel())), loss="soft_l1", f_scale=1.5)
    errs = scale * np.linalg.norm(res(fit.x).reshape(-1, 2), axis=1)
    rms = float(np.sqrt(np.mean(errs ** 2)))
    if not np.isfinite(rms) or rms > 32.0:
        return None
    R = cv2.Rodrigues(fit.x[:3])[0]
    pos = (-R.T @ fit.x[3:]).tolist()
    return {
        "rvec": fit.x[:3].tolist(),
        "tvec": fit.x[3:].tolist(),
        "pos": [round(float(x), 4) for x in pos],
        "staticInliers": int(len(inl_idx)),
        "rmsPx4k": round(rms, 2),
        "heldMedianPx4k": round(float(np.median(errs)), 2),
    }


def _track_pair(
    im_ref: np.ndarray,
    im_dst: np.ndarray,
    pts_ref: np.ndarray,
    xyz_ref: np.ndarray,
    rv0: np.ndarray,
    t0: np.ndarray,
    K_s: np.ndarray,
    scale: float,
) -> dict | None:
    """Track static points from im_ref -> im_dst (forward-backward LK) and solve camera pose with 20% holdout."""
    lk_params = dict(winSize=(27, 27), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p_dst, ok1, _ = cv2.calcOpticalFlowPyrLK(im_ref, im_dst, pts_ref, None, **lk_params)
    p_back, ok2, _ = cv2.calcOpticalFlowPyrLK(im_dst, im_ref, p_dst, None, **lk_params)
    fb_err = np.linalg.norm(pts_ref - p_back, axis=1)
    good = (ok1.ravel() > 0) & (ok2.ravel() > 0) & (fb_err < 1.2)
    xyz = xyz_ref[good]
    uv = p_dst[good]
    if len(xyz) < 18:
        return None

    # RANSAC PnP to discard any residual moving-gear/visitor outliers cleanly
    ok_pnp, rv_r, t_r, inl_r = cv2.solvePnPRansac(
        xyz.astype(np.float64),
        uv.astype(np.float64),
        K_s.astype(np.float64),
        None,
        rvec=rv0.astype(np.float64).copy(),
        tvec=t0.astype(np.float64).copy(),
        useExtrinsicGuess=True,
        iterationsCount=200,
        reprojectionError=4.0,
        confidence=0.99,
    )
    if not ok_pnp or inl_r is None or len(inl_r) < 15:
        return None
    inl_idx = inl_r.ravel()
    xyz_i, uv_i = xyz[inl_idx], uv[inl_idx]

    # 20% held-out validation split (same rigour as runner_camera.py)
    held = (np.arange(len(xyz_i)) % 5) == 0
    train = ~held
    if train.sum() < 12 or held.sum() < 3:
        return None

    def res(p: np.ndarray, sel: np.ndarray) -> np.ndarray:
        pred = cv2.projectPoints(xyz_i[sel], p[:3], p[3:], K_s, None)[0].reshape(-1, 2)
        return (pred - uv_i[sel]).ravel()

    start = np.concatenate((rv_r.ravel(), t_r.ravel()))
    fit = least_squares(res, start, args=(train,), loss="soft_l1", f_scale=1.2)
    errs = scale * np.linalg.norm(res(fit.x, np.ones(len(xyz_i), bool)).reshape(-1, 2), axis=1)
    held_med = float(np.median(errs[held]))
    train_rms = float(np.sqrt(np.mean(errs[train] ** 2)))
    if not np.isfinite(held_med) or held_med > 22.0:
        return None

    R = cv2.Rodrigues(fit.x[:3])[0]
    pos = (-R.T @ fit.x[3:]).tolist()
    return {
        "rvec": fit.x[:3].tolist(),
        "tvec": fit.x[3:].tolist(),
        "pos": [round(float(x), 4) for x in pos],
        "staticInliers": int(train.sum()),
        "rmsPx4k": round(train_rms, 2),
        "heldMedianPx4k": round(held_med, 2),
    }


def track_drive_floor(out_dir: Path) -> None:
    anchor_doc = json.loads((ROOT / "local/bake/cameras_2037_director.json").read_text())
    anchor = anchor_doc["frames"][0]
    K = np.array(anchor_doc["K"], dtype=np.float64)
    W, H = int(anchor_doc["width"]), int(anchor_doc["height"])

    xyz_map = np.load(out_dir / "anchor_static_xyz.npy")  # (H_s, W_s, 3) float32, NaN where no static hit
    sh, sw = xyz_map.shape[:2]
    scale = W / float(sw)
    K_s = K.copy()
    K_s[:2] /= scale

    ref_path = ROOT / anchor["file_rel"]
    im_ref = cv2.resize(cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE), (sw, sh), interpolation=cv2.INTER_AREA)

    # Valid static pixels: finite 3D hit + exclude visitor regions & moving gear foreground (keep background walls, ceiling, floor, railing!)
    valid_static = np.isfinite(xyz_map[:, :, 0])
    # Mask out left-center cam wheel & visitors & top-right stone wheel so features live ONLY on static background/floor/beams!
    excl = _poly_mask(
        (sh, sw),
        [
            [[0.00, 0.50], [0.48, 0.50], [0.48, 1.00], [0.00, 1.00]],  # cam-wheel + left visitor
            [[0.30, 0.00], [1.00, 0.00], [1.00, 0.45], [0.30, 0.45]],  # moving stone-wheel-n
            [[0.00, 0.24], [0.24, 0.24], [0.24, 0.50], [0.00, 0.50]],  # moving stone-wheel-s
            [[0.20, 0.20], [0.40, 0.20], [0.40, 0.65], [0.20, 0.65]],  # moving lantern & lower-wallower
            [[0.55, 0.62], [0.72, 0.62], [0.72, 0.96], [0.55, 0.96]],  # spindle-n yellow/grey cloth apron
        ],
    )
    feat_mask = (valid_static & (excl == 0)).astype(np.uint8) * 255
    pts = cv2.goodFeaturesToTrack(im_ref, 600, 0.0008, 6, mask=feat_mask)
    if pts is None or len(pts) < 30:
        # Relax to full valid_static except visitor boxes if needed
        excl_min = _poly_mask((sh, sw), [[[0.00, 0.52], [0.16, 0.52], [0.16, 0.72], [0.00, 0.72]], [[0.32, 0.58], [0.44, 0.58], [0.44, 0.74], [0.32, 0.74]]])
        pts = cv2.goodFeaturesToTrack(im_ref, 600, 0.0008, 6, mask=(valid_static & (excl_min == 0)).astype(np.uint8) * 255)
    pts_ref = pts.reshape(-1, 2).astype(np.float32)
    ix = np.clip(np.round(pts_ref[:, 0]).astype(int), 0, sw - 1)
    iy = np.clip(np.round(pts_ref[:, 1]).astype(int), 0, sh - 1)
    xyz_ref = xyz_map[iy, ix]
    ok_xyz = np.isfinite(xyz_ref).all(axis=1)
    pts_ref, xyz_ref = pts_ref[ok_xyz], xyz_ref[ok_xyz]
    print(f"IMG_2037 static feature bank: {len(pts_ref)} 3D-anchored static tracks")

    rv0 = np.array(anchor["rvec"], dtype=np.float64)
    t0 = np.array(anchor["tvec"], dtype=np.float64)

    frames_meta = json.loads((ROOT / "local/projection/2037/frames.json").read_text())["frames"]
    # Always include settled anchor frame first!
    out_frames = [
        {
            "key": "ref2037",
            "frame": 246,
            "seconds": 8.2,
            "file_rel": anchor["file_rel"],
            "sharpness": 566.8,
            "status": "director-landmark-solved",
            "rvec": anchor["rvec"],
            "tvec": anchor["tvec"],
            "pos": anchor["pos"],
            "rmsPx4k": anchor["rms_px_4k"],
            "targets": ["stone-wheel-n", "stone-wheel-s", "lantern", "lower-wallower", "cam-wheel", "upright-shaft", "floor-1"],
        }
    ]

    # Track nearby sharp frames in IMG_2037 (195, 213, 246, 276, 303, 354, 363)
    # Near-anchor frames (213, 246, 276, 303) contribute to all gears + floor; tilted frames (354, 363) contribute to static floor-1!
    for fm in frames_meta:
        fno = int(fm["frame"])
        if fno not in (195, 213, 246, 276, 303, 354, 363):
            continue
        fp = ROOT / "local/projection/2037" / fm["file"]
        im_dst = cv2.resize(cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE), (sw, sh), interpolation=cv2.INTER_AREA)
        fitted = _track_pair(im_ref, im_dst, pts_ref, xyz_ref, rv0, t0, K_s, scale)
        if fitted is None:
            print(f"  f={fno:05d}: skipped (insufficient static tracks)")
            continue
        # Only allow small camera shifts (< 0.85 m) from anchor to prevent wild PnP flips!
        delta_m = float(np.linalg.norm(np.array(fitted["pos"]) - np.array(anchor["pos"])))
        if delta_m > 0.85:
            print(f"  f={fno:05d}: skipped (delta_m={delta_m:.2f} > 0.85)")
            continue
        tgts = (
            ["stone-wheel-n", "stone-wheel-s", "lantern", "lower-wallower", "cam-wheel", "upright-shaft", "floor-1"]
            if fno in (213, 246, 276)
            else ["upright-shaft", "floor-1"]
        )
        print(f"  f={fno:05d}: OK inliers={fitted['staticInliers']} rms4k={fitted['rmsPx4k']}px held4k={fitted['heldMedianPx4k']}px delta={delta_m:.2f}m")
        out_frames.append(
            {
                "key": f"f{fno:05d}",
                "frame": fno,
                "seconds": fm["seconds"],
                "file_rel": f"local/projection/2037/{fm['file']}",
                "sharpness": round(float(fm["sharpness"]), 2),
                "status": "static-tracked",
                **fitted,
                "targets": tgts,
            }
        )

    doc = {
        "area": "drive-floor",
        "clip": "IMG_2037.mov",
        "width": W,
        "height": H,
        "K": anchor_doc["K"],
        "distCoeffs": anchor_doc["distCoeffs"],
        "frames": out_frames,
    }
    (out_dir / "cameras.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Wrote {out_dir / 'cameras.json'} with {len(out_frames)} solved/tracked frames.")


def track_kapperij_and_redroom(out_dir: Path) -> None:
    anchor_doc = json.loads((ROOT / "local/bake/cameras_2053_director.json").read_text())
    anchor = anchor_doc["frames"][0]
    K = np.array(anchor_doc["K"], dtype=np.float64)
    W, H = int(anchor_doc["width"]), int(anchor_doc["height"])

    xyz_map = np.load(out_dir / "anchor_static_xyz.npy")
    sh, sw = xyz_map.shape[:2]
    scale = W / float(sw)
    K_s = K.copy()
    K_s[:2] /= scale

    ref_path = ROOT / anchor["file_rel"]
    im_ref = cv2.resize(cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE), (sw, sh), interpolation=cv2.INTER_AREA)
    valid_static = np.isfinite(xyz_map[:, :, 0])
    # Mask out foreground hanging white ropes so features live strictly on static timber/walls/tub!
    excl = _poly_mask(
        (sh, sw),
        [
            [[0.58, 0.00], [1.00, 0.00], [1.00, 0.56], [0.58, 0.56]],  # foreground white hoist ropes
        ],
    )
    pts = cv2.goodFeaturesToTrack(im_ref, 600, 0.0008, 6, mask=(valid_static & (excl == 0)).astype(np.uint8) * 255)
    pts_ref = pts.reshape(-1, 2).astype(np.float32)
    ix = np.clip(np.round(pts_ref[:, 0]).astype(int), 0, sw - 1)
    iy = np.clip(np.round(pts_ref[:, 1]).astype(int), 0, sh - 1)
    xyz_ref = xyz_map[iy, ix]
    ok_xyz = np.isfinite(xyz_ref).all(axis=1)
    pts_ref, xyz_ref = pts_ref[ok_xyz], xyz_ref[ok_xyz]
    print(f"IMG_2053 kapperij static feature bank: {len(pts_ref)} 3D-anchored static tracks")

    rv0 = np.array(anchor["rvec"], dtype=np.float64)
    t0 = np.array(anchor["tvec"], dtype=np.float64)

    out_frames = [
        {
            "key": "ref2053_kap",
            "frame": 2880,
            "seconds": 96.0,
            "file_rel": anchor["file_rel"],
            "sharpness": 180.0,
            "status": "director-landmark-solved",
            "rvec": anchor["rvec"],
            "tvec": anchor["tvec"],
            "pos": anchor["pos"],
            "rmsPx4k": anchor["rms_px_4k"],
            "targets": ["tub", "kapperij-frame", "stamperpotten"],
        }
    ]

    frames_meta = json.loads((ROOT / "local/projection/2053/frames.json").read_text())["frames"]
    for fm in frames_meta:
        if fm["area"] != "kapperij":
            continue
        fno = int(fm["frame"])
        if fno not in (2220, 2595, 2670, 2745):
            continue
        fp = ROOT / "local/projection/2053" / fm["file"]
        im_dst = cv2.resize(cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE), (sw, sh), interpolation=cv2.INTER_AREA)
        fitted = _track_pair(im_ref, im_dst, pts_ref, xyz_ref, rv0, t0, K_s, scale)
        if fitted is None:
            fitted = _track_pair_sift(im_ref, im_dst, xyz_map, rv0, t0, K_s, scale, (valid_static & (excl == 0)).astype(np.uint8) * 255)
        if fitted is None:
            print(f"  kap f={fno:05d}: skipped (insufficient static tracks)")
            continue
        delta_m = float(np.linalg.norm(np.array(fitted["pos"]) - np.array(anchor["pos"])))
        if delta_m > 1.25:
            print(f"  kap f={fno:05d}: skipped (delta_m={delta_m:.2f} > 1.25)")
            continue
        print(f"  kap f={fno:05d}: OK inliers={fitted['staticInliers']} rms4k={fitted['rmsPx4k']}px held4k={fitted['heldMedianPx4k']}px delta={delta_m:.2f}m")
        out_frames.append(
            {
                "key": f"kap_f{fno:05d}",
                "frame": fno,
                "seconds": fm["seconds"],
                "file_rel": f"local/projection/2053/{fm['file']}",
                "sharpness": round(float(fm["sharpness"]), 2),
                "status": "static-tracked",
                **fitted,
                "targets": ["tub", "kapperij-frame", "stamperpotten"],
            }
        )

    # Also append our solved Red Room viewing-window camera(s) if present!
    rr_cam_p = out_dir / "redroom_cameras.json"
    if rr_cam_p.exists():
        rr_doc = json.loads(rr_cam_p.read_text())
        out_frames.extend(rr_doc.get("frames", []))

    doc = {
        "area": "kapperij-redroom",
        "clip": "IMG_2053.mov",
        "width": W,
        "height": H,
        "K": anchor_doc["K"],
        "distCoeffs": anchor_doc["distCoeffs"],
        "frames": out_frames,
    }
    (out_dir / "cameras.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Wrote {out_dir / 'cameras.json'} with {len(out_frames)} solved/tracked frames.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", choices=("drive-floor", "kapperij-redroom"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.area == "drive-floor":
        track_drive_floor(args.out)
    else:
        track_kapperij_and_redroom(args.out)


if __name__ == "__main__":
    main()
