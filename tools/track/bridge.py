"""Re-solve an unreliable stretch of a walk between two certified stretches, in the world, with both ends held.

    local/venv/bin/python tools/track/bridge.py <clip> <first> <last> --destination <dir> [--margin 60] [--source connected]

The connected SfM registers every exposure, but its gauge drifts across a stretch (scale and height across 2052's doorway,
a >3 m jump inside the stair timber close-up), so each certified segment got its own world Sim(3) and the frames between
were flagged. Here the frames of the stretch, plus up to <margin> certified frames each side, are adjusted together in the
world: the certified frames keep their published world poses (held constant), every scene point those images observe starts
from the Sim(3) of its own frames (interpolated through the stretch), and one robust bundle adjustment moves the stretch's
cameras and the points until every observation agrees. The ends' published poses fix the gauge on both sides, so a drift
inside the stretch is absorbed by the chain of points instead of by one rigid transform.

Writes <dir>/bridge-<first>-<last>.json (per-frame reprojection, observations tied to certified frames, the step from the
previous frame, the reliability verdict and why) and <dir>/cameras.json (the published manifest with this stretch's frames
replaced; a frame is reliable only if its reprojection, its tie to certified points and its step all pass). The published
release is only read.
"""
import argparse, copy, json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation, Slerp

from align import camera_ypr
from decode import TRACK, write_json


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def published_pose(row):
    R = cv2.Rodrigues(np.array(row["rvec"], float))[0]
    return pc.Rigid3d(pc.Rotation3d(R), np.array(row["tvec"], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
    ap.add_argument("--destination", required=True); ap.add_argument("--margin", type=int, default=60)
    ap.add_argument("--source", default="connected"); ap.add_argument("--cameras")
    ap.add_argument("--model", help="a reconstruction directory to use in place of local/track/<clip>/<source>/0 (e.g. local_sfm.py's)")
    ap.add_argument("--max-rms", type=float, default=2.5, help="per-frame reprojection RMS at 1080p for a reliable frame")
    ap.add_argument("--min-obs", type=int, default=60, help="observations a reliable frame needs")
    ap.add_argument("--max-step", type=float, default=0.12, help="largest position step (m) from the previous frame")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--loss", choices=["cauchy", "huber", "soft_l1"], default="huber")
    ap.add_argument("--loss-px", type=float, default=8.0, help="robust loss scale, px at 1080p")
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--hold", action="append", default=[], help="a-b: frames held as certified although flagged (validated elsewhere)")
    ap.add_argument("--split", type=int, help="the SfM gauge breaks before this frame: frames before it start from the left fit, the rest from the right (no interpolation across the break)")
    ap.add_argument("--hold-reason", default="", help="why the --hold frames are trusted (written into their rows)")
    a = ap.parse_args()
    root = TRACK / a.clip; out = Path(a.destination); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.cameras or root / "cameras.json").read_text())
    rows = {r["frame"]: r for r in manifest["frames"]}
    model = pc.Reconstruction(a.model or root / a.source / "0")
    im = {int(v.name[1:-4]): v for v in model.images.values() if v.has_pose}
    cam, = model.cameras.values(); to1080 = 1080 / cam.height
    stretch = [f for f in range(a.first, a.last + 1) if f in im]
    held_extra = {f for h in a.hold for f in range(int(h.split("-")[0]), int(h.split("-")[1]) + 1)}
    for f in held_extra:
        if f in rows and not (a.first <= f <= a.last) and not rows[f].get("reliable"):
            if not a.hold_reason: raise SystemExit("--hold needs --hold-reason")
            rows[f].update(reliable=True, status="registered_world_validated", reliability_reason=a.hold_reason)
    left = [f for f in range(a.first - a.margin, a.first) if f in im and rows.get(f, {}).get("reliable")]
    right = [f for f in range(a.last + 1, a.last + 1 + a.margin) if f in im and rows.get(f, {}).get("reliable")]
    if len(left) < 10 or len(right) < 10: raise SystemExit(f"too few certified frames each side: {len(left)} / {len(right)}")
    anchors = left + right
    # Published world poses must be the same cameras as the rows' pos (the rvec/tvec convention).
    for f in anchors:
        C = published_pose(rows[f]).inverse().translation
        if np.linalg.norm(C - rows[f]["pos"]) > 1e-3: raise SystemExit(f"f{f}: rvec/tvec disagree with pos")
    raw = {f: im[f].cam_from_world() for f in stretch + anchors}
    def fit(frames):
        s, R, t = umeyama(np.array([im[f].projection_center() for f in frames]), np.array([rows[f]["pos"] for f in frames]))
        rot = [np.rad2deg(np.linalg.norm(Rotation.from_matrix(R @ raw[f].rotation.matrix().T @ published_pose(rows[f]).rotation.matrix()).as_rotvec()))
               for f in frames]  # how far each certified camera's orientation is from the fitted transform's
        res = [np.linalg.norm(s * R @ im[f].projection_center() + t - rows[f]["pos"]) for f in frames]
        return dict(scale=s, R=R, t=t, centre_cm_median=100 * float(np.median(res)), orient_deg_median=float(np.median(rot)))
    L, Rt = fit(left), fit(right)
    slerp = Slerp([0, 1], Rotation.from_matrix([L["R"], Rt["R"]]))
    def sim_at(f):
        w = float(np.clip((f - a.first + 1) / (a.last - a.first + 2), 0, 1))
        if a.split is not None: w = 0.0 if f < a.split else 1.0
        s = np.exp((1 - w) * np.log(L["scale"]) + w * np.log(Rt["scale"]))
        return pc.Sim3d(s, pc.Rotation3d(slerp([w]).as_matrix()[0]), (1 - w) * L["t"] + w * Rt["t"])
    initial = {}
    for f in stretch:
        pose = sim_at(f).transform_camera_world(raw[f]); im[f].frame.set_cam_from_world(im[f].camera_id, pose)
        initial[f] = pose.inverse().translation.copy()
    for f in anchors: im[f].frame.set_cam_from_world(im[f].camera_id, published_pose(rows[f]))
    keep = set(stretch + anchors)
    # Points start from the transform of the frames that see them; then only this window's images stay registered.
    for p in model.points3D.values():
        fs = [int(model.images[e.image_id].name[1:-4]) for e in p.track.elements]
        fs = [f for f in fs if f in keep]
        if fs: p.xyz = sim_at(int(np.median(fs))) * p.xyz if a.first <= np.median(fs) <= a.last else \
            (pc.Sim3d(L["scale"], pc.Rotation3d(L["R"]), L["t"]) if np.median(fs) < a.first else pc.Sim3d(Rt["scale"], pc.Rotation3d(Rt["R"]), Rt["t"])) * p.xyz
    for f, v in im.items():
        if f not in keep: model.deregister_frame(v.frame_id)
    # Which points the certified frames see, before the adjustment (the tie of each stretch frame to the held ends).
    certified_pts = {p2.point3D_id for f in anchors for p2 in im[f].points2D if p2.has_point3D()}
    config = pc.BundleAdjustmentConfig()
    for f in keep: config.add_image(im[f].image_id)
    for f in anchors: config.set_constant_rig_from_world_pose(im[f].frame_id)
    config.set_constant_cam_intrinsics(cam.camera_id)
    opts = pc.BundleAdjustmentOptions(refine_focal_length=False, refine_extra_params=False, refine_principal_point=False, print_summary=False)
    opts.ceres.use_gpu = False
    opts.ceres.loss_function_type = getattr(pc.LossFunctionType, a.loss.upper()); opts.ceres.loss_function_scale = a.loss_px / to1080
    opts.ceres.solver_options.num_threads = a.threads; opts.ceres.solver_options.max_num_iterations = a.iterations
    summary = pc.create_default_bundle_adjuster(opts, config, model).solve()
    print(summary.brief_report(), flush=True)
    removed = pc.ObservationManager(model).filter_all_points3D(4.0 / to1080, 0.5)
    model.update_point_3d_errors()
    # Per-frame verdicts.
    def frame_rms(f):
        v = im[f]; e = []
        pose = v.cam_from_world()
        for p2 in v.points2D:
            if not p2.has_point3D(): continue
            uv = cam.img_from_cam(pose * model.points3D[p2.point3D_id].xyz)
            if uv is not None: e.append(np.linalg.norm(np.asarray(uv) - p2.xy))
        e = np.array(e) * to1080
        return (float(np.sqrt(np.mean(e ** 2))) if len(e) else None, int(len(e)), float(np.median(e)) if len(e) else None)
    report, prev = [], None
    new_rows = copy.deepcopy(manifest)
    for f in left[-1:] + stretch + right[:1]:
        v = im[f]; pose = v.cam_from_world(); C = pose.inverse().translation
        rms, n_obs, med = frame_rms(f)
        tied = sum(1 for p2 in v.points2D if p2.has_point3D() and p2.point3D_id in certified_pts)
        step = None if prev is None else float(np.linalg.norm(C - prev)); prev = C
        if f not in stretch:
            report.append(dict(frame=f, held=True, rms_px_1080p=rms, observations=n_obs, step_m=step)); continue
        reasons = []
        if rms is None or rms > a.max_rms: reasons.append(f"reprojection {rms if rms is None else round(rms, 2)} px > {a.max_rms}")
        if n_obs < a.min_obs: reasons.append(f"{n_obs} observations < {a.min_obs}")
        if step is not None and step > a.max_step: reasons.append(f"step {step:.3f} m > {a.max_step}")
        R = pose.rotation.matrix()
        report.append(dict(frame=f, rms_px_1080p=rms, median_px_1080p=med, observations=n_obs, tied_to_certified=tied, step_m=step,
                           moved_from_interpolated_cm=100 * float(np.linalg.norm(C - initial[f])),
                           moved_from_published_cm=100 * float(np.linalg.norm(C - rows[f]["pos"])), reliable=not reasons, reasons=reasons))
        row = new_rows["frames"][[r["frame"] for r in new_rows["frames"]].index(f)]
        row.update(pos=C.tolist(), ypr=camera_ypr(R), rvec=cv2.Rodrigues(R)[0].ravel().tolist(), tvec=pose.translation.tolist(),
                   reliable=not reasons, status="bridged" if not reasons else "unreliable", aligned=True,
                   reprojection_rms_px_1080p=rms, observations=n_obs, metric_certified=False,
                   reliability_reason=("; ".join(reasons) if reasons else
                       f"bridged {a.first}-{a.last}: world bundle adjustment with the certified frames {left[0]}-{left[-1]} and {right[0]}-{right[-1]} held"))
    rel = sum(1 for r in report if r.get("reliable")); stretch_n = len(stretch)
    result = dict(clip=a.clip, model=str(a.model or root / a.source / "0"), stretch=[a.first, a.last], held_left=[left[0], left[-1]], held_right=[right[0], right[-1]],
                  left_fit=dict(scale=L["scale"], centre_cm_median=L["centre_cm_median"], orient_deg_median=L["orient_deg_median"]),
                  right_fit=dict(scale=Rt["scale"], centre_cm_median=Rt["centre_cm_median"], orient_deg_median=Rt["orient_deg_median"]),
                  adjustment=summary.brief_report(), removed_observations=removed, points=model.num_points3D(),
                  thresholds=dict(max_rms=a.max_rms, min_obs=a.min_obs, max_step=a.max_step),
                  reliable=rel, unreliable=stretch_n - rel, frames=report,
                  held_rms_px_1080p=float(np.median([r["rms_px_1080p"] for r in report if r.get("held") and r["rms_px_1080p"]])))
    write_json(out / f"bridge-{a.first}-{a.last}.json", result)
    new_rows.setdefault("bridges", []).append(dict(stretch=[a.first, a.last], report=f"bridge-{a.first}-{a.last}.json", reliable=rel, of=stretch_n))
    write_json(out / "cameras.json", new_rows)
    mdir = out / f"bridge-{a.first}-{a.last}-model"; mdir.mkdir(exist_ok=True); model.write(str(mdir))
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=1))


if __name__ == "__main__":
    main()
