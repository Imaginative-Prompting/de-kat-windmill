"""Put one SfM model's cameras in the world by holding the certified frames it contains.

    local/venv/bin/python tools/track/hold_solve.py <model dir> <cameras.json> <out.json> [--hold a-b ...] [--export a-b]

Every image of the model whose frame is reliable in <cameras.json> (optionally only within --hold ranges) is a held frame: a Sim(3)
from the model's held centres to their world centres (reported), then one robust bundle adjustment with the held cameras constant
and the intrinsics fixed. Writes <out.json>: the Sim(3) and its residuals, and per exported frame its world pose (pos, ypr, rvec,
tvec), reprojection RMS at 1080p, observations, and how many of its observations are of points a held frame also sees.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

from align import camera_ypr
from bridge import umeyama, published_pose


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model"); ap.add_argument("cameras"); ap.add_argument("out")
    ap.add_argument("--hold", action="append", default=[]); ap.add_argument("--export")
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    rows = {r["frame"]: r for r in json.loads(Path(a.cameras).read_text())["frames"]}
    m = pc.Reconstruction(a.model)
    im = {int(v.name.split("/")[-1][1:-4]): v for v in m.images.values() if v.has_pose}
    ranges = [tuple(map(int, h.split("-"))) for h in a.hold]
    held = [f for f in im if rows.get(f, {}).get("reliable") and rows[f].get("rvec") and (not ranges or any(x <= f <= y for x, y in ranges))]
    if len(held) < 5: raise SystemExit(f"only {len(held)} held frames in the model")
    src = np.array([im[f].projection_center() for f in held]); dst = np.array([rows[f]["pos"] for f in held])
    s, R, t = umeyama(src, dst); res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    sim = dict(scale=s, held=len(held), held_range=[min(held), max(held)], residual_cm_median=100 * float(np.median(res)), residual_cm_max=100 * float(res.max()))
    m.transform(pc.Sim3d(s, pc.Rotation3d(R), t))
    for f in held: im[f].frame.set_cam_from_world(im[f].camera_id, published_pose(rows[f]))
    config = pc.BundleAdjustmentConfig()
    for v in im.values(): config.add_image(v.image_id)
    for f in held: config.set_constant_rig_from_world_pose(im[f].frame_id)
    for cid in m.cameras: config.set_constant_cam_intrinsics(cid)
    opts = pc.BundleAdjustmentOptions(refine_focal_length=False, refine_extra_params=False, refine_principal_point=False)
    opts.ceres.use_gpu = False; opts.ceres.loss_function_type = pc.LossFunctionType.HUBER; opts.ceres.loss_function_scale = 4.0
    opts.ceres.solver_options.num_threads = a.threads; opts.ceres.solver_options.max_num_iterations = 300
    summ = pc.create_default_bundle_adjuster(opts, config, m).solve()
    held_pts = {p.point3D_id for f in held for p in im[f].points2D if p.has_point3D()}
    lo, hi = map(int, a.export.split("-")) if a.export else (min(im), max(im))
    frames = {}
    for f in sorted(im):
        if not lo <= f <= hi: continue
        v = im[f]; pose = v.cam_from_world(); cam = m.cameras[v.camera_id]; e = []; tied = 0
        for p in v.points2D:
            if not p.has_point3D(): continue
            uv = cam.img_from_cam(pose * m.points3D[p.point3D_id].xyz)
            if uv is not None: e.append(np.linalg.norm(np.asarray(uv) - p.xy))
            tied += p.point3D_id in held_pts
        e = np.array(e) * 1080 / cam.height; Rm = pose.rotation.matrix(); C = pose.inverse().translation
        frames[f] = dict(pos=C.tolist(), ypr=camera_ypr(Rm), rvec=cv2.Rodrigues(Rm)[0].ravel().tolist(), tvec=pose.translation.tolist(),
                         rms_px_1080p=float(np.sqrt(np.mean(e ** 2))) if len(e) else None, observations=len(e), tied_to_held=tied, held=f in held)
    Path(a.out).write_text(json.dumps(dict(model=a.model, cameras=a.cameras, sim3=sim, adjustment=summ.brief_report(), frames=frames), indent=1) + "\n")
    print(json.dumps(dict(sim3=sim, adjustment=summ.brief_report()[:90], exported=len(frames))))


if __name__ == "__main__":
    main()
