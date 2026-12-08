"""Measure a track's held-out cm and 1080p-pixel error floor across camera distance bands.

Used to separate track pose/alignment noise from model geometry errors when calibrating
reprojection gate thresholds (e.g. 'p90 <= 10 cm, and <= 12 px only beyond X m').
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BANDS: list[tuple[str, float, float]] = [
    ("< 1.5 m", 0.0, 1.5),
    ("1.5-3 m", 1.5, 3.0),
    ("3-6 m", 3.0, 6.0),
    ("> 6 m", 6.0, float("inf")),
]


def band_for_distance(d_m: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= d_m < hi:
            return name
    return BANDS[-1][0]


def crossover_distance_m(f_1080_px: float, cm_limit: float = 10.0, px_limit: float = 12.0) -> float:
    """Distance (m) where cm_limit equals px_limit at 1080p: d* = f_1080 * (cm/100) / px."""
    if f_1080_px <= 0 or px_limit <= 0:
        raise ValueError("Focal length and pixel limit must be positive")
    return float(f_1080_px * (cm_limit / 100.0) / px_limit)


def summarize_by_band(rows: list[dict[str, float]], cm_limit: float = 10.0, px_limit: float = 12.0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, _, _ in BANDS:
        sub = [r for r in rows if band_for_distance(r["d"]) == name]
        if not sub:
            out[name] = {"n": 0}
            continue
        ds = np.array([r["d"] for r in sub], dtype=np.float64)
        cms = np.array([r["cm"] for r in sub], dtype=np.float64)
        pxs = np.array([r["px"] for r in sub], dtype=np.float64)
        out[name] = {
            "n": int(len(sub)),
            "d_med_m": round(float(np.median(ds)), 2),
            "cm_p50": round(float(np.percentile(cms, 50)), 2),
            "cm_p90": round(float(np.percentile(cms, 90)), 2),
            "px50_1080": round(float(np.percentile(pxs, 50)), 2),
            "px90_1080": round(float(np.percentile(pxs, 90)), 2),
            "pct_le_cm": round(float(100.0 * np.mean(cms <= cm_limit)), 1),
            "pct_le_px": round(float(100.0 * np.mean(pxs <= px_limit)), 1),
        }
    return out


def _project_1080p(pts_w: np.ndarray, cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    K = np.asarray(cam["K"], dtype=np.float64)
    dist = np.asarray(cam["distCoeffs"], dtype=np.float64)
    rvec = np.asarray(cam["rvec"], dtype=np.float64)
    tvec = np.asarray(cam["tvec"], dtype=np.float64)
    R = cv2.Rodrigues(rvec)[0]
    C = np.asarray(cam["pos"], dtype=np.float64)
    pts_w = np.atleast_2d(np.asarray(pts_w, dtype=np.float64))
    p_cam = (pts_w - C) @ R.T
    uv, _ = cv2.projectPoints(pts_w, rvec, tvec, K, dist)
    uv_1080 = uv.reshape(-1, 2) * np.array([1920.0 / cam["width"], 1080.0 / cam["height"]])
    return uv_1080, p_cam


def _nearest_ring_point(p: np.ndarray, center: np.ndarray, radius_m: float) -> np.ndarray:
    dxy = p[:2] - center[:2]
    norm = float(np.linalg.norm(dxy))
    xy = center[:2] + (dxy / norm) * radius_m if norm > 1e-9 else center[:2] + np.array([radius_m, 0.0])
    return np.array([xy[0], xy[1], center[2]], dtype=np.float64)


def _nearest_plane_point(p: np.ndarray, normal: np.ndarray, offset_m: float) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return p - float(p @ n - offset_m) * n


def evaluate_heldout_world_controls(
    world_in_path: Path,
    world_out_path: Path,
    keyframes_path: Path,
    clip: str,
) -> dict[str, Any]:
    """Project held-out role='control' rings and planes across all reliable keyframes."""
    w_in = json.loads(world_in_path.read_text())
    w_out = json.loads(world_out_path.read_text())
    comp_in = next(c for c in w_in["components"] if c["clip"] == clip)
    comp_out = next(c for c in w_out["components"] if c["clip"] == clip)
    s1 = float(comp_out["scale"])
    R1 = np.asarray(comp_out["rotation"], dtype=np.float64)
    t1 = np.asarray(comp_out["translation_m"], dtype=np.float64)
    keys = json.loads(keyframes_path.read_text())["frames"]

    groups: dict[str, list[dict[str, float]]] = {}
    all_rows: list[dict[str, float]] = []

    def _collect(gid: str, pairs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        rows: list[dict[str, float]] = []
        for p_w, p_m in pairs:
            cm_err = float(np.linalg.norm(p_w - p_m) * 100.0)
            for cam in keys:
                uv, p_cam = _project_1080p(np.vstack([p_w, p_m]), cam)
                if p_cam[0, 2] <= 0.3 or p_cam[1, 2] <= 0.3:
                    continue
                if not (0.0 <= uv[1, 0] < 1920.0 and 0.0 <= uv[1, 1] < 1080.0):
                    continue
                if float(np.hypot(p_cam[1, 0], p_cam[1, 1]) / p_cam[1, 2]) > 1.35:
                    continue
                d_m = float(np.linalg.norm(p_m - np.asarray(cam["pos"], dtype=np.float64)))
                px_err = float(np.linalg.norm(uv[0] - uv[1]))
                rows.append({"d": d_m, "cm": cm_err, "px": px_err})
        groups[gid] = rows
        all_rows.extend(rows)

    for ring in comp_in.get("rings", []):
        if ring.get("role") != "control":
            continue
        ctr = np.asarray(ring["center"], dtype=np.float64)
        rad = float(ring["radiusM"])
        pairs = []
        for pt in ring["samples"]:
            p_w = s1 * (R1 @ np.asarray(pt, dtype=np.float64)) + t1
            pairs.append((p_w, _nearest_ring_point(p_w, ctr, rad)))
        _collect(ring["id"], pairs)

    for plane in comp_in.get("planes", []):
        if plane.get("role") != "control":
            continue
        nrm = np.asarray(plane["normal"], dtype=np.float64)
        off = float(plane["offsetM"])
        pairs = []
        for pt in plane["samples"]:
            p_w = s1 * (R1 @ np.asarray(pt, dtype=np.float64)) + t1
            pairs.append((p_w, _nearest_plane_point(p_w, nrm, off)))
        _collect(plane["id"], pairs)

    return {
        "combined": summarize_by_band(all_rows),
        "by_control": {gid: summarize_by_band(rows) for gid, rows in sorted(groups.items())},
    }


def evaluate_rim_checks_2d(
    rim_checks_path: Path,
    cameras_path: Path,
    center: tuple[float, float, float] = (0.72638, -1.66262, 1.008),
    radius_m: float = 1.365,
    target_name: str = "chalk_lip",
) -> dict[str, Any]:
    """Measure direct 2D pixel & metric residuals on hand-picked held-out rim observations."""
    rc = json.loads(rim_checks_path.read_text())
    rc_w, rc_h = rc["image_size"]
    cams = {r["frame"]: r for r in json.loads(cameras_path.read_text())["frames"]}
    ctr = np.asarray(center, dtype=np.float64)
    th = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    ring_pts = np.column_stack([ctr[0] + radius_m * np.cos(th), ctr[1] + radius_m * np.sin(th), np.full_like(th, ctr[2])])

    rows: list[dict[str, float]] = []
    frames_used: set[int] = set()
    for frame_id, target, pixels in rc["observations"]:
        if target != target_name:
            continue
        cam = cams.get(frame_id)
        if not cam or not cam.get("reliable"):
            continue
        frames_used.add(int(frame_id))
        uv_ring, p_cam = _project_1080p(ring_pts, cam)
        vis = (
            (p_cam[:, 2] > 0.2)
            & (uv_ring[:, 0] >= -50.0) & (uv_ring[:, 0] <= 1970.0)
            & (uv_ring[:, 1] >= -50.0) & (uv_ring[:, 1] <= 1130.0)
        )
        uv_vis = uv_ring[vis]
        pts_vis = ring_pts[vis]
        C = np.asarray(cam["pos"], dtype=np.float64)
        f_1080 = float(cam["params"][0] * (1920.0 / cam["width"]))
        for px_x, px_y in pixels:
            obs = np.array([(px_x + 0.5) * (1920.0 / rc_w) - 0.5, (px_y + 0.5) * (1080.0 / rc_h) - 0.5])
            dists = np.linalg.norm(uv_vis - obs, axis=1)
            idx = int(np.argmin(dists))
            err_px = float(dists[idx])
            d_m = float(np.linalg.norm(pts_vis[idx] - C))
            rows.append({"d": d_m, "px": err_px, "cm": err_px * d_m * 100.0 / f_1080})

    return {
        "frames": sorted(frames_used),
        "observations": len(rows),
        "bands": summarize_by_band(rows),
    }


def evaluate_reprojection_report(
    report_path: Path,
    keyframes_path: Path,
    cm_limit: float = 10.0,
    px_limit: float = 12.0,
    cutoffs_m: tuple[float, ...] = (0.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
) -> dict[str, Any]:
    """Stratify a scored reprojection report by true effective object distance and sweep X cutoffs."""
    rep = json.loads(report_path.read_text())
    keys = {r["frame"]: r for r in json.loads(keyframes_path.read_text())["frames"]}

    all_rows: list[dict[str, Any]] = []
    le_cm_rows: list[dict[str, float]] = []
    base_rows: list[dict[str, float]] = []
    verdict_split = {"pass_both": 0, "fail_px_only": 0, "fail_cm_only": 0, "fail_both": 0}
    f_1080_samples: list[float] = []

    for fr in rep["frames"]:
        cam = keys[fr["frame"]]
        w = fr["image_size"][0]
        s1080 = 1920.0 / w
        f_native = float(cam["params"][0] * (w / cam["width"]))
        f_1080_samples.append(f_native * s1080)
        for oid, m in (fr.get("objects") or {}).items():
            if not m or m.get("verdict") not in ("pass", "fail"):
                continue
            p90_cm = float(m["p90_cm"])
            p90_px_1080 = float(m["p90_px"] * s1080)
            d_eff = (p90_cm / 100.0) * f_native / max(float(m["p90_px"]), 1e-9)
            ok_cm = p90_cm <= cm_limit
            ok_px = p90_px_1080 <= px_limit
            if ok_cm and ok_px:
                verdict_split["pass_both"] += 1
            elif ok_cm:
                verdict_split["fail_px_only"] += 1
            elif ok_px:
                verdict_split["fail_cm_only"] += 1
            else:
                verdict_split["fail_both"] += 1
            row = {"frame": fr["frame"], "oid": oid, "d": d_eff, "cm": p90_cm, "px": p90_px_1080}
            all_rows.append(row)
            if ok_cm:
                le_cm_rows.append(row)
            if oid == "part:base":
                base_rows.append(row)

    sensitivity = []
    for cutoff in cutoffs_m:
        frames_pass = 0
        objs_pass = 0
        objs_total = 0
        for fr in rep["frames"]:
            cam = keys[fr["frame"]]
            w = fr["image_size"][0]
            s1080 = 1920.0 / w
            f_native = float(cam["params"][0] * (w / cam["width"]))
            scored = [(oid, m) for oid, m in (fr.get("objects") or {}).items() if m and m.get("verdict") in ("pass", "fail")]
            if not scored:
                continue
            all_ok = True
            for _, m in scored:
                d_eff = (float(m["p90_cm"]) / 100.0) * f_native / max(float(m["p90_px"]), 1e-9)
                ok = (float(m["p90_cm"]) <= cm_limit) and (d_eff < cutoff or float(m["p90_px"]) * s1080 <= px_limit)
                objs_total += 1
                if ok:
                    objs_pass += 1
                else:
                    all_ok = False
            if all_ok:
                frames_pass += 1
        sensitivity.append({
            "px_gate_beyond_m": cutoff,
            "frames_pass": frames_pass,
            "frames_total": len(rep["frames"]),
            "objects_pass": objs_pass,
            "objects_total": objs_total,
        })

    f_1080_med = float(np.median(f_1080_samples)) if f_1080_samples else 0.0
    return {
        "model_sha256": rep.get("model_sha256"),
        "f_1080_px": round(f_1080_med, 2),
        "crossover_distance_m": round(crossover_distance_m(f_1080_med, cm_limit, px_limit), 2) if f_1080_med else None,
        "verdict_split": verdict_split,
        "all_le_cm_bands": summarize_by_band(le_cm_rows, cm_limit, px_limit),
        "part_base_bands": summarize_by_band(base_rows, cm_limit, px_limit),
        "gate_sensitivity": sensitivity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--clip", default="IMG_2053")
    parser.add_argument("--report", type=Path, required=True, help="Path to edges/report.json")
    parser.add_argument("--keyframes", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--rim-checks", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result: dict[str, Any] = {
        "clip": args.clip,
        "heldout_world_controls": evaluate_heldout_world_controls(
            args.project / "world.json",
            args.project / ".capture/world.json",
            args.keyframes,
            args.clip,
        ),
        "reprojection_report": evaluate_reprojection_report(args.report, args.keyframes),
    }
    if args.rim_checks and args.rim_checks.exists():
        result["heldout_rim_checks_2d"] = evaluate_rim_checks_2d(args.rim_checks, args.cameras)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
