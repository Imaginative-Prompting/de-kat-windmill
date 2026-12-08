"""Refine the similarity of a drive-floor visit on identified physical structures across its photographs."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from conic import circle_error
from metric import closest


def features(model, images, targets, survey):
    width, height = survey["image_size"]
    items = []
    def add(frame, name, pixels):
        if frame not in images:
            return
        im = images[frame]
        cam = model.cameras[im.camera_id]
        xy = cam.cam_from_img((np.asarray(pixels)+.5)*[cam.width/width, cam.height/height])
        axes = im.cam_from_world().rotation.matrix()
        rays = np.column_stack([xy, np.ones(len(xy))]) @ axes
        target = targets[name]
        items.append((frame, name, target["shape"], np.array(target["center"]), target.get("radius"),
                      im.projection_center(), axes, rays, xy, cam.params[0]*width/cam.width,
                      np.asarray(target.get("normal",[0.,0.,1.]))))
    for name, views in survey.get("axis_observations", {}).items():
        for f, endpoints in views:
            add(f, name, endpoints)
    for name, views in survey.get("point_observations", {}).items():
        for f, xy in views:
            add(f, name, [xy])
    for f, name, pixels in survey.get("observations", []):
        add(f, name, pixels)
    return items


def errors(item, scale, rot, shift):
    _, _, shape, center, radius, station, axes, rays, xy, focal, normal = item
    rel = (center-shift) @ rot / scale - station
    up = rot[2]
    if shape in ("ring","oriented_ring"):
        return circle_error(rel, normal @ rot, radius/scale, rays, axes[0], axes[1], focal)
    p = axes @ rel
    if shape == "vertical":
        line = np.cross(p, axes @ up)
        return focal*(xy @ line[:2]+line[2])/max(np.linalg.norm(line[:2]), 1e-9)
    return (p[:2]/max(.005,p[2])-xy[0])*focal


def refine(model, images, survey, records, seed, priors=None):
    targets = survey["targets"]
    items = features(model, images, targets, survey)
    checks = json.loads(Path(__file__).with_name("drive_checks.json").read_text())
    held = features(model, images, targets, checks)
    if not items or not seed:
        return None
    def unpack(x):
        return np.exp(x[6]),Rotation.from_rotvec(x[:3]).as_matrix(),x[3:6]
    x0 = np.r_[Rotation.from_matrix(seed["rotation"]).as_rotvec(),seed["translation"],np.log(seed["scale"])]
    # Equalize the influence of each photo's curve, axis or point. A long curve has many picks.
    train = [item for item in items if targets[item[1]].get("role")!="check"]
    floor = [r for r in records if targets[r["target"]]["shape"]=="plane"]
    def residual(x):
        s, R, t = unpack(x)
        err = [errors(p,s,R,t)/np.sqrt(len(p[7])) for p in train]
        if floor:
            xyz = np.array([r["sfm_xyz"] for r in floor])
            z = np.array([targets[r["target"]]["center"][2] for r in floor])
            err.append(120*((s*xyz@R.T+t)[:,2]-z)/np.sqrt(len(z)/5))
        structural=np.concatenate(err)
        if priors:
            return np.r_[structural/10.,priors[0](s,R,t)]
        return structural
    fit = least_squares(residual, x0, loss="soft_l1", f_scale=1. if priors else 3., max_nfev=180)
    s,R,t = unpack(fit.x)
    if np.linalg.matrix_rank(fit.jac)<7:
        return None
    def summarize(dataset):
        out=[]
        for p in dataset:
            e=errors(p,s,R,t)
            e=np.array([np.linalg.norm(e)]) if p[2]=="point" else np.abs(e)
            out.append(dict(frame=p[0],target=p[1],median_px_1080p=float(2*np.median(e)),
                            p90_px_1080p=float(2*np.percentile(e,90))))
        return out
    points=np.array([r["sfm_xyz"] for r in records]);labels=np.array([r["target"] for r in records])
    world=s*points@R.T+t;reference=closest(world,labels,targets)
    ds=np.linalg.norm(world-reference,axis=1)
    for row,p,q,d in zip(records,world,reference,ds):
        row.update(fitted_world_xyz=p.tolist(),model_world_xyz=q.tolist(),residual_cm=float(d*100),inlier=bool(d<=.15))
        if "fit_radius_sfm" in row:
            radius=s*row["fit_radius_sfm"];expected=targets[row["source_rim"]]["radius"]
            row.update(fitted_radius_m=float(radius),model_radius_m=expected,radius_residual_cm=float(100*(radius-expected)))
    use=ds<=.15
    if not use.any():return None
    result=dict(scale=float(s),rotation=R.tolist(),translation=t.tolist(),threshold_cm=15,
                method="Triangulated structure initialization and robust multi-view physical landmark, axis and rim refinement",
                points=records,total=len(records),inliers=int(use.sum()),inlier_target_count=len(set(labels[use])),
                inlier_rms_cm=float(100*np.mean(ds[use]**2)**.5),inlier_median_cm=float(100*np.median(ds[use])),
                all_median_cm=float(100*np.median(ds)),training_image_features=summarize(train),held_out_image_features=summarize(held))
    if priors:
        result.update(method="Rigid SfM similarity from gear landmarks, robust orientation priors and photographed verticals",
                      drive_calibration=priors[1](s,R,t))
    return result
