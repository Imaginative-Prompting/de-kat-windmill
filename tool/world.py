"""Fit a positive-scale, proper-rotation similarity on settled structure only."""
from itertools import combinations
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.optimize import least_squares

from ingest import digest, write_report


def vec(value, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"{label}: expected three finite coordinates")
    return a


def positive(value, label):
    if type(value) not in (int,float) or not 0 < value < math.inf:
        raise ValueError(f"{label} must be positive and finite")
    return value


def _rodrigues(rvec):
    """Pure-NumPy Rodrigues axis-angle to 3x3 proper rotation matrix."""
    v = np.asarray(rvec, dtype=float)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _align_structural(cfg, entry, label):
    """Joint Sim(3) solver over settled 3D points, horizontal rings, and architectural shell/floor planes."""
    anchors = {a["id"]: a for a in cfg.get("anchors", [])}
    coords = entry.get("points") or []
    planes_in = entry.get("planes") or []
    rings_in = entry.get("rings") or []
    if not planes_in and not rings_in:
        return _align_points(cfg, entry, label)

    pt_src, pt_dst, pt_roles, pt_ids = [], [], [], []
    for row in coords:
        key = row["anchor"]
        a = anchors.get(key)
        if key in pt_ids or not a or a["role"] not in ("fit", "bearing", "control") or "worldXYZm" not in a:
            raise ValueError(f"{label}/{key}: expected unique surveyed fit, bearing or control anchor")
        pt_ids.append(key)
        pt_dst.append(vec(a["worldXYZm"], key))
        pt_src.append(vec(row["xyz"], key))
        pt_roles.append(a["role"])

    planes = []
    for p in planes_in:
        pid = p["id"]
        role = p.get("role", "fit")
        if role not in ("fit", "control"):
            raise ValueError(f"{label}/{pid}: plane role must be 'fit' or 'control'")
        n = vec(p["normal"], f"{label}/{pid}.normal")
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-10:
            raise ValueError(f"{label}/{pid}: plane normal must be non-zero")
        n = n / n_norm
        free_off = bool(p.get("freeOffset", False))
        off = float(p["offsetM"]) if not free_off else float(p.get("offsetM", 0.0))
        tol = positive(p["toleranceM"], f"{label}/{pid}.toleranceM")
        ntol = positive(p["normalToleranceDeg"], f"{label}/{pid}.normalToleranceDeg") if p.get("normalToleranceDeg") is not None else None
        wt = float(p.get("weight", 1.0))
        pts = np.asarray([vec(s, f"{label}/{pid}.sample") for s in p["samples"]], dtype=float)
        if len(pts) < 3:
            raise ValueError(f"{label}/{pid}: plane needs at least 3 samples")
        planes.append(dict(id=pid, role=role, normal=n, offset_m=off, free_offset=free_off, tol=tol, normal_tol_deg=ntol, weight=wt, samples=pts))

    rings = []
    for r in rings_in:
        rid = r["id"]
        role = r.get("role", "fit")
        if role not in ("fit", "control"):
            raise ValueError(f"{label}/{rid}: ring role must be 'fit' or 'control'")
        c = vec(r["center"], f"{label}/{rid}.center")
        rad = positive(r["radiusM"], f"{label}/{rid}.radiusM")
        tol = positive(r["toleranceM"], f"{label}/{rid}.toleranceM")
        wt = float(r.get("weight", 1.0))
        pts = np.asarray([vec(s, f"{label}/{rid}.sample") for s in r["samples"]], dtype=float)
        if len(pts) < 3:
            raise ValueError(f"{label}/{rid}: ring needs at least 3 samples")
        rings.append(dict(id=rid, role=role, center=c, radius_m=rad, tol=tol, weight=wt, samples=pts))

    # Build initial Sim(3) seed: explicit initialTransform OR Umeyama on >=3 fit points OR gravity+ring/point seed.
    init = entry.get("initialTransform")
    if init:
        s_init = positive(init["scale"], f"{label}.initialTransform.scale")
        R_init = np.asarray(init["rotation"], dtype=float)
        if R_init.shape != (3, 3) or abs(float(np.linalg.det(R_init)) - 1.0) > 1e-3:
            raise ValueError(f"{label}.initialTransform.rotation: expected 3x3 proper rotation")
        t_init = vec(init["translation"], f"{label}.initialTransform.translation")
    else:
        fit_pts_mask = [role != "control" for role in pt_roles]
        if sum(fit_pts_mask) >= 3:
            x_f = np.array([p for p, m in zip(pt_src, fit_pts_mask) if m])
            y_f = np.array([p for p, m in zip(pt_dst, fit_pts_mask) if m])
            tol_p = positive(entry.get("inlierToleranceM", 0.15), f"{label}.inlierToleranceM")
            s_init, R_init, t_init = ransac(x_f, y_f, tol_p)
        else:
            # Align measured up vector to +Z and estimate scale/translation from first fit ring or point.
            up_v = vec(entry["up"]["direction"], f"{label}.up.direction")
            up_u = up_v / max(float(np.linalg.norm(up_v)), 1e-10)
            z_ax = np.array([0.0, 0.0, 1.0])
            axis = np.cross(up_u, z_ax)
            sin_a = float(np.linalg.norm(axis))
            cos_a = float(np.clip(up_u @ z_ax, -1.0, 1.0))
            if sin_a < 1e-8:
                R_init = np.eye(3) if cos_a > 0 else np.diag([1.0, -1.0, -1.0])
            else:
                R_init = _rodrigues((axis / sin_a) * math.atan2(sin_a, cos_a))
            fit_rings = [r for r in rings if r["role"] == "fit"]
            if fit_rings:
                fr = fit_rings[0]
                rx = fr["samples"] @ R_init.T
                A = np.c_[2 * rx[:, 0], 2 * rx[:, 1], np.ones(len(rx))]
                cx, cy, c0 = np.linalg.lstsq(A, rx[:, 0] ** 2 + rx[:, 1] ** 2, rcond=None)[0]
                r_sfm = math.sqrt(max(cx * cx + cy * cy + c0, 1e-8))
                s_init = fr["radius_m"] / r_sfm
                t_init = fr["center"] - s_init * np.array([cx, cy, float(np.mean(rx[:, 2]))])
            else:
                s_init = 1.0
                t_init = np.zeros(3)

    pt_fit_idx = [i for i, r in enumerate(pt_roles) if r != "control"]
    pt_x = np.array(pt_src, dtype=float) if pt_src else np.zeros((0, 3))
    pt_y = np.array(pt_dst, dtype=float) if pt_dst else np.zeros((0, 3))
    fit_planes = [p for p in planes if p["role"] == "fit"]
    fit_rings = [r for r in rings if r["role"] == "fit"]
    if not pt_fit_idx and not fit_planes and not fit_rings:
        raise ValueError(f"{label}: structural alignment requires fit constraints")

    def transform(params, X):
        s = s_init * math.exp(float(params[0]))
        R = _rodrigues(params[1:4]) @ R_init
        t = t_init + np.asarray(params[4:7], dtype=float)
        return s * (X @ R.T) + t[None, :], s, R, t

    pt_weight = float(entry.get("pointsWeight", 1.0))

    def residuals(params):
        parts = []
        if pt_fit_idx:
            pw, _, _, _ = transform(params, pt_x[pt_fit_idx])
            parts.append(((pw - pt_y[pt_fit_idx]).ravel()) * (pt_weight / math.sqrt(len(pt_fit_idx))))
        for r in fit_rings:
            rw, _, _, _ = transform(params, r["samples"])
            dr = np.linalg.norm(rw[:, :2] - r["center"][:2], axis=1) - r["radius_m"]
            dz = rw[:, 2] - r["center"][2]
            w = r["weight"] / math.sqrt(len(rw))
            parts.append(dr * w)
            parts.append(dz * w)
        for p in fit_planes:
            pw, s, _, _ = transform(params, p["samples"])
            proj = pw @ p["normal"]
            if p["free_offset"]:
                # Scale-invariant orientation-only plane constraint (refines yaw/tilt without biasing scale or origin).
                dp = (proj - float(np.mean(proj))) * (s_init / s)
            else:
                dp = proj - p["offset_m"]
            parts.append(dp * (p["weight"] / math.sqrt(len(pw))))
        return np.concatenate(parts)

    # Multi-start over yaw if no explicit initialTransform was supplied (breaks local minima on wall planes).
    starts = [np.zeros(7)] if init else [np.array([0.0, 0.0, 0.0, math.radians(a), 0.0, 0.0, 0.0]) for a in range(0, 360, 30)]
    best_sol = None
    for st in starts:
        sol = least_squares(residuals, st, method="lm", max_nfev=4000)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    _, scale, R, t = transform(best_sol.x, np.zeros((1, 3)))

    tol_p = positive(entry.get("inlierToleranceM", 0.15), f"{label}.inlierToleranceM")
    lim_p = positive(entry.get("controlToleranceM", 0.15), f"{label}.controlToleranceM")
    points_rep = []
    if len(pt_x):
        pw = scale * (pt_x @ R.T) + t[None, :]
        errs = np.linalg.norm(pw - pt_y, axis=1)
        for k, role, err in zip(pt_ids, pt_roles, errs):
            lim = lim_p if role == "control" else tol_p
            points_rep.append(dict(anchor=k, role=role, residual_cm=round(float(err * 100), 3),
                                   within_tolerance=bool(err <= lim)))

    rings_rep = []
    for r in rings:
        rw = scale * (r["samples"] @ R.T) + t[None, :]
        dr = np.linalg.norm(rw[:, :2] - r["center"][:2], axis=1) - r["radius_m"]
        dz = rw[:, 2] - r["center"][2]
        d3 = np.sqrt(dr * dr + dz * dz)
        rms3 = float(np.sqrt(np.mean(d3 * d3)))
        A = np.c_[2 * rw[:, 0], 2 * rw[:, 1], np.ones(len(rw))]
        cx, cy, c0 = np.linalg.lstsq(A, rw[:, 0] ** 2 + rw[:, 1] ** 2, rcond=None)[0]
        r_meas = math.sqrt(max(cx * cx + cy * cy + c0, 0.0))
        rings_rep.append(dict(
            id=r["id"], role=r["role"], samples=len(rw),
            fitted_radius_m=round(r_meas, 4), recorded_radius_m=r["radius_m"],
            radial_mean_cm=round(float(np.mean(dr) * 100), 2),
            radial_rms_cm=round(float(np.sqrt(np.mean(dr * dr)) * 100), 2),
            z_mean_cm=round(float(np.mean(dz) * 100), 2),
            z_rms_cm=round(float(np.sqrt(np.mean(dz * dz)) * 100), 2),
            rms_3d_cm=round(rms3 * 100, 2),
            within_tolerance=bool(rms3 <= r["tol"]),
        ))

    planes_rep = []
    for p in planes:
        pw = scale * (p["samples"] @ R.T) + t[None, :]
        proj = pw @ p["normal"]
        fitted_off = float(np.mean(proj))
        dp = (proj - fitted_off) if p["free_offset"] else (proj - p["offset_m"])
        rms = float(np.sqrt(np.mean(dp * dp)))
        med = float(np.median(dp))
        # Estimate plane normal angle error via PCA when samples span >= 2 non-degenerate directions.
        ang_err = None
        if len(pw) >= 4:
            _, sv, vt = np.linalg.svd(pw - pw.mean(axis=0))
            if sv[1] > 0.15:
                nf = vt[2]
                if float(nf @ p["normal"]) < 0:
                    nf = -nf
                ang_err = round(float(math.degrees(math.acos(np.clip(float(nf @ p["normal"]), -1.0, 1.0)))), 2)
        ok_p = bool(rms <= p["tol"])
        if p["normal_tol_deg"] is not None:
            ok_p = ok_p and (ang_err is not None and ang_err <= p["normal_tol_deg"])
        rec = dict(
            id=p["id"], role=p["role"], samples=len(pw),
            signed_median_cm=round(med * 100, 2),
            rms_cm=round(rms * 100, 2),
            normal_angle_deg=ang_err,
            within_tolerance=ok_p,
        )
        if p["free_offset"]:
            rec["free_offset"] = True
            rec["fitted_offset_m"] = round(fitted_off, 4)
        planes_rep.append(rec)

    issues = []
    # Check bearing constraint: either a surveyed bearing point or a non-horizontal fit plane.
    has_bearing = any(p["role"] == "bearing" and p["within_tolerance"] for p in points_rep) or any(
        abs(p["normal"][2]) < 0.5 for p in fit_planes
    )
    if not has_bearing:
        issues.append("No asymmetric bearing landmark or vertical shell plane in fit constraints")
    fit_checks = ([p["within_tolerance"] for p in points_rep if p["role"] != "control"] +
                  [r["within_tolerance"] for r in rings_rep if r["role"] != "control"] +
                  [p["within_tolerance"] for p in planes_rep if p["role"] != "control"])
    ctrl_checks = ([p["within_tolerance"] for p in points_rep if p["role"] == "control"] +
                   [r["within_tolerance"] for r in rings_rep if r["role"] == "control"] +
                   [p["within_tolerance"] for p in planes_rep if p["role"] == "control"])
    if not fit_checks or not all(fit_checks):
        bad = ([p["anchor"] for p in points_rep if p["role"] != "control" and not p["within_tolerance"]] +
               [r["id"] for r in rings_rep if r["role"] != "control" and not r["within_tolerance"]] +
               [p["id"] for p in planes_rep if p["role"] != "control" and not p["within_tolerance"]])
        issues.append(f"Fit constraints outside tolerance: {', '.join(bad)}")
    if not ctrl_checks or not all(ctrl_checks):
        bad_c = ([p["anchor"] for p in points_rep if p["role"] == "control" and not p["within_tolerance"]] +
                 [r["id"] for r in rings_rep if r["role"] == "control" and not r["within_tolerance"]] +
                 [p["id"] for p in planes_rep if p["role"] == "control" and not p["within_tolerance"]])
        issues.append(f"Held-out controls absent or outside tolerance{': ' + ', '.join(bad_c) if bad_c else ''}")

    gravity = entry["up"]
    up = vec(gravity["direction"], f"{label}.up.direction")
    if np.linalg.norm(up) < 1e-10 or not gravity["source"].strip():
        raise ValueError(f"{label}: supply measured up in reconstruction coordinates and its source")
    tilt = float(np.degrees(np.arccos(np.clip((R @ up)[2] / np.linalg.norm(up), -1, 1))))
    if tilt > positive(gravity["toleranceDeg"], f"{label}.up.toleranceDeg"):
        issues.append("Gravity tilt exceeds tolerance")
    check = entry["scaleCheck"]
    dim = next((d for d in cfg["knownDimensions"] if d["id"] == check["dimension"]), None)
    if not dim or len(check["endpoints"]) != 2:
        raise ValueError(f"{label}: scale check needs a known dimension and two source endpoints")
    a, b = [vec(v, "scale endpoint") for v in check["endpoints"]]
    length = float(scale * np.linalg.norm(a - b))
    if abs(length - dim["metres"]) > positive(check["toleranceM"], f"{label}.scaleCheck.toleranceM"):
        issues.append("Scale check outside tolerance")

    return dict(
        method="joint-structural-sim3",
        scale=float(scale), rotation=R.tolist(), translation_m=t.tolist(),
        points=points_rep, rings=rings_rep, planes=planes_rep,
        inliers=sum(1 for ok in fit_checks if ok), fit_points=len(fit_checks),
        gravity_error_deg=tilt,
        scale_check=dict(dimension=dim["id"], measured_m=length, recorded_m=dim["metres"],
                         residual_cm=100 * (length - dim["metres"])),
        verdict="review" if issues else "pass", issues=issues,
    )


def estimate(x, y):
    """Umeyama least-squares Sim(3), mapping row x to s * (R @ x) + t."""
    a, b = x - x.mean(axis=0), y - y.mean(axis=0)
    u, s, vt = np.linalg.svd(b.T @ a)
    if s[0] == 0 or s[1] < s[0]*1e-8:
        return None
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    R = (u * sign) @ vt
    scale = float(s @ sign / np.sum(a*a))
    return scale, R, y.mean(axis=0) - scale * R @ x.mean(axis=0)


def ransac(x, y, tolerance):
    n = len(x)
    if n < 3:
        raise ValueError("At least three non-collinear fit points are required")
    if math.comb(n,3) <= 2000:
        triples = combinations(range(n),3)
    else:
        rng = random.Random(17)
        candidates = set()
        while len(candidates) < 2000:
            candidates.add(tuple(sorted(rng.sample(range(n),3))))
        triples = sorted(candidates)
    best, best_score = None, (0, -math.inf)
    for ii in triples:
        transform = estimate(x[list(ii)], y[list(ii)])
        if transform is None:
            continue
        s, R, t = transform
        d = np.linalg.norm(s * (x @ R.T) + t - y, axis=1)
        mask = d <= tolerance
        if mask.sum() < 3:
            continue
        score = (int(mask.sum()), -float(np.mean(d[mask]**2)))
        if score > best_score:
            best, best_score = mask, score
    if best is None:
        raise ValueError("No non-collinear similarity consensus")
    # Refit only within the RANSAC consensus; controls never participate.
    transform = estimate(x[best], y[best])
    if transform is None:
        raise ValueError("Degenerate similarity consensus")
    return transform


def _align_points(cfg, entry, label):
    anchors = {a["id"]: a for a in cfg["anchors"]}
    coords = entry["points"]
    target, source, roles, ids = [], [], [], []
    for row in coords:
        key = row["anchor"]
        a = anchors.get(key)
        if key in ids or not a or a["role"] not in ("fit", "bearing", "control") or "worldXYZm" not in a:
            raise ValueError(f"{label}/{key}: expected unique surveyed fit, bearing or control anchor")
        ids.append(key)
        target.append(vec(a["worldXYZm"], key))
        source.append(vec(row["xyz"], key))
        roles.append(a["role"])
    x, y = np.array(source), np.array(target)
    if len({tuple(p) for p in x}) != len(x) or len({tuple(p) for p in y}) != len(y):
        raise ValueError(f"{label}: duplicate physical points in fit/control set")
    fit = np.array([role != "control" for role in roles], dtype=bool)
    tol = positive(entry["inlierToleranceM"], f"{label}.inlierToleranceM")
    limit = positive(entry["controlToleranceM"], f"{label}.controlToleranceM")
    (scale, R, t) = ransac(x[fit], y[fit], tol)
    errors = np.linalg.norm(scale * (x @ R.T) + t - y, axis=1)
    points = [dict(anchor=k, role=role, residual_cm=float(err * 100),
                   within_tolerance=bool(err <= (limit if role == "control" else tol)))
              for k, role, err in zip(ids, roles, errors)]
    issues = []
    inliers = fit & (errors <= tol)
    if inliers.sum() < 3 or inliers.sum() * 2 <= fit.sum():
        issues.append("Fit consensus lacks a non-collinear majority")
    if not any(inside and role == "bearing" for inside, role in zip(inliers, roles)):
        issues.append("No surveyed asymmetric bearing landmark in the fit consensus")
    if not (~fit).any() or np.any(errors[~fit] > limit):
        issues.append("Held-out controls absent or outside tolerance")
    gravity = entry["up"]
    up = vec(gravity["direction"], f"{label}.up.direction")
    if np.linalg.norm(up) < 1e-10 or not gravity["source"].strip():
        raise ValueError(f"{label}: supply measured up in reconstruction coordinates and its source")
    tilt = float(np.degrees(np.arccos(np.clip((R @ up)[2] / np.linalg.norm(up), -1, 1))))
    if tilt > positive(gravity["toleranceDeg"], f"{label}.up.toleranceDeg"):
        issues.append("Gravity tilt exceeds tolerance")
    check = entry["scaleCheck"]
    dim = next((d for d in cfg["knownDimensions"] if d["id"] == check["dimension"]), None)
    if not dim or len(check["endpoints"]) != 2:
        raise ValueError(f"{label}: scale check needs a known dimension and two source endpoints")
    a, b = [vec(v, "scale endpoint") for v in check["endpoints"]]
    length = float(scale * np.linalg.norm(a - b))
    if abs(length - dim["metres"]) > positive(check["toleranceM"], f"{label}.scaleCheck.toleranceM"):
        issues.append("Scale check outside tolerance")
    return dict(scale=scale, rotation=R.tolist(), translation_m=t.tolist(), points=points,
                inliers=int(inliers.sum()), fit_points=int(fit.sum()), gravity_error_deg=tilt,
                scale_check=dict(dimension=dim["id"], measured_m=length, recorded_m=dim["metres"],
                                 residual_cm=100 * (length - dim["metres"])),
                verdict="review" if issues else "pass", issues=issues)


def _check_frame_pair(pair, label):
    if (not isinstance(pair, list) or len(pair) != 2 or
            any(type(v) is not int or v < 0 for v in pair) or pair[0] > pair[1]):
        raise ValueError(f"{label}: expected [first, last] non-negative integer frame bounds")
    return tuple(pair)


def _align_entry(cfg, entry, label):
    if entry.get("planes") or entry.get("rings"):
        return _align_structural(cfg, entry, label)
    return _align_points(cfg, entry, label)


def align_component(cfg, component, directory):
    reconstruction = (directory / component["reconstruction"]).resolve(strict=True)
    if digest(reconstruction) != component["sha256"]:
        raise ValueError(f"{reconstruction.name}: reconstruction hash changed")
    clip_id = component.get("clip") or component["id"].split("-")[0]
    if "segments" not in component:
        result = _align_entry(cfg, component, component["id"])
        out = dict(id=component["id"], clip=clip_id, reconstruction_sha256=component["sha256"], **result)
        if component.get("note"):
            out["note"] = component["note"]
        return out
    segments = component["segments"]
    if not segments or len({s["id"] for s in segments}) != len(segments):
        raise ValueError(f"{component['id']}: list one or more uniquely named segments")
    joins = []
    for idx, j in enumerate(component.get("maskedJoins") or []):
        f0, f1 = _check_frame_pair(j.get("frames"), f"{component['id']}.maskedJoins[{idx}]")
        if not isinstance(j.get("reason"), str) or not j["reason"].strip():
            raise ValueError(f"{component['id']}.maskedJoins[{idx}]: supply reason for masked join")
        joins.append(dict(frames=[f0, f1], reason=j["reason"].strip()))
    reliable_spans = []
    seg_reports = []
    for seg in segments:
        sid = seg["id"]
        f0, f1 = _check_frame_pair(seg.get("frames"), f"{component['id']}/{sid}.frames")
        status = seg.get("status", "certified")
        if status not in ("certified", "uncertified"):
            raise ValueError(f"{component['id']}/{sid}: status must be 'certified' or 'uncertified'")
        if status == "uncertified":
            reason = seg.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{component['id']}/{sid}: uncertified segment requires a non-empty reason")
            entry = dict(
                id=sid, frames=[f0, f1], reliable_frames=None,
                status="uncertified", certified=False, metric_use_blocked=True,
                verdict="uncertified", reason=reason.strip(), issues=[],
            )
            if seg.get("floor"):
                entry["floor"] = seg["floor"]
            if seg.get("inspectionOnly"):
                entry["inspection_only"] = seg["inspectionOnly"]
            if seg.get("note"):
                entry["note"] = seg["note"]
            seg_reports.append(entry)
            continue
        rf = _check_frame_pair(seg["reliableFrames"], f"{component['id']}/{sid}.reliableFrames") if "reliableFrames" in seg else (f0, f1)
        if rf[0] < f0 or rf[1] > f1:
            raise ValueError(f"{component['id']}/{sid}: reliableFrames must lie inside frames")
        for prev_id, p0, p1 in reliable_spans:
            if not (rf[1] < p0 or rf[0] > p1):
                raise ValueError(f"{component['id']}: reliableFrames overlap between {prev_id} and {sid}")
        reliable_spans.append((sid, rf[0], rf[1]))
        res = _align_entry(cfg, seg, f"{component['id']}/{sid}")
        entry = dict(id=sid, frames=[f0, f1], reliable_frames=[rf[0], rf[1]],
                     status="certified", certified=True, metric_use_blocked=False, **res)
        if seg.get("floor"):
            entry["floor"] = seg["floor"]
        if seg.get("note"):
            entry["note"] = seg["note"]
        seg_reports.append(entry)
    comp_issues = [f"{s['id']}: {msg}" for s in seg_reports for msg in s["issues"]]
    uncert_ids = [s["id"] for s in seg_reports if not s.get("certified", True)]
    return dict(id=component["id"], clip=clip_id, reconstruction_sha256=component["sha256"], segmented=True,
                masked_joins=joins, segments=seg_reports, uncertified_segments=uncert_ids,
                verdict="review" if comp_issues else "pass", issues=comp_issues)


def check_metric_certified(work, clip_id, frames_used=None, segment_id=None, floor_id=None):
    """Block metric stages (geometry, texture projection) from consuming any uncertified world segment."""
    world_path = Path(work) / "world.json"
    if not world_path.exists():
        return
    doc = json.loads(world_path.read_text())
    for comp in doc.get("components", []):
        if comp.get("clip") != clip_id and not str(comp.get("id", "")).startswith(clip_id):
            continue
        if not comp.get("segmented"):
            if comp.get("status") == "uncertified" or comp.get("metric_use_blocked"):
                raise ValueError(f"Metric use blocked: {comp['id']} is uncertified ({comp.get('reason', 'see world.json')})")
            continue
        segs = comp.get("segments", [])
        if segment_id:
            for s in segs:
                if s["id"] == segment_id and s.get("metric_use_blocked"):
                    raise ValueError(f"Metric use blocked: {comp['id']}/{segment_id} is uncertified ({s.get('reason', '')})")
        if frames_used:
            f_arr = [int(f) for f in frames_used]
            for s in segs:
                if not s.get("metric_use_blocked"):
                    continue
                f0, f1 = s["frames"]
                hit = [f for f in f_arr if f0 <= f <= f1]
                if hit:
                    raise ValueError(
                        f"Metric use blocked: {len(hit)} frames (e.g. f{min(hit)}..f{max(hit)}) fall in "
                        f"uncertified segment {comp['id']}/{s['id']} [f{f0}..f{f1}]: {s.get('reason', '')}"
                    )
        elif floor_id:
            # If no frame list was supplied, block only if every segment on that floor is uncertified.
            on_floor = [s for s in segs if s.get("floor") == floor_id]
            if on_floor and all(s.get("metric_use_blocked") for s in on_floor):
                s = on_floor[0]
                raise ValueError(f"Metric use blocked: floor '{floor_id}' on {comp['id']} has only uncertified segment {s['id']}")


def run_world(cfg, path, work):
    data = json.loads(path.read_text())
    components = data["components"]
    if not components or len({c["id"] for c in components}) != len(components):
        raise ValueError("List one or more uniquely named reconstruction components")
    reports = [align_component(cfg, c, path.parent) for c in components]
    write_report(work / "world.json", dict(project=cfg["id"], input_sha256=digest(path), components=reports))
    for r in reports:
        if r.get("segmented"):
            unc = r.get("uncertified_segments") or []
            u_str = f", {len(unc)} uncertified" if unc else ""
            print(f"{r['id']}: {r['verdict']} ({len(r['segments'])} segments{u_str}, {len(r['masked_joins'])} masked joins)")
            for s in r["segments"]:
                if not s.get("certified", True):
                    print(f"  {r['id']}/{s['id']} [f{s['frames'][0]}..{s['frames'][1]}]: UNCERTIFIED (metric use blocked) — {s['reason']}")
                else:
                    print(f"  {r['id']}/{s['id']} [f{s['reliable_frames'][0]}..{s['reliable_frames'][1]}]: {s['verdict']}, "
                          f"{s['inliers']}/{s['fit_points']} fit inliers, gravity error {s['gravity_error_deg']:.3f}°, "
                          f"scale residual {s['scale_check']['residual_cm']:.2f} cm")
                    for rg in s.get("rings") or []:
                        print(f"    ring {rg['id']} ({rg['role']}): r={rg['fitted_radius_m']:.3f}m (rec {rg['recorded_radius_m']}m), "
                              f"rad_mean={rg['radial_mean_cm']:+.1f}cm, rms3d={rg['rms_3d_cm']:.1f}cm ({'ok' if rg['within_tolerance'] else 'OVER'})")
                    for pl in s.get("planes") or []:
                        ang_s = f", ang={pl['normal_angle_deg']:.2f}°" if pl["normal_angle_deg"] is not None else ""
                        print(f"    plane {pl['id']} ({pl['role']}): med={pl['signed_median_cm']:+.1f}cm, rms={pl['rms_cm']:.1f}cm{ang_s} "
                              f"({'ok' if pl['within_tolerance'] else 'OVER'})")
        else:
            print(f"{r['id']}: {r['verdict']}, {r['inliers']}/{r['fit_points']} fit inliers, "
                  f"gravity error {r['gravity_error_deg']:.3f}°, scale residual {r['scale_check']['residual_cm']:.2f} cm")
            for rg in r.get("rings") or []:
                print(f"  ring {rg['id']} ({rg['role']}): r={rg['fitted_radius_m']:.3f}m (rec {rg['recorded_radius_m']}m), "
                      f"rad_mean={rg['radial_mean_cm']:+.1f}cm, rms3d={rg['rms_3d_cm']:.1f}cm ({'ok' if rg['within_tolerance'] else 'OVER'})")
            for pl in r.get("planes") or []:
                ang_s = f", ang={pl['normal_angle_deg']:.2f}°" if pl["normal_angle_deg"] is not None else ""
                print(f"  plane {pl['id']} ({pl['role']}): med={pl['signed_median_cm']:+.1f}cm, rms={pl['rms_cm']:.1f}cm{ang_s} "
                      f"({'ok' if pl['within_tolerance'] else 'OVER'})")
    if any(r["issues"] for r in reports):
        raise ValueError(f"World alignment requires review: {work / 'world.json'}")
