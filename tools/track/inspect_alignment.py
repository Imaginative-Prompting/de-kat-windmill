"""Evaluate a candidate in isolation before publishing it for downstream use."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap as pc

from align import evaluate_anchors
from anchors import match_anchors
from control_tracks import build_tracks, triangulate
from decode import TRACK, write_json
from metric import closest, ransac
from rims import fit_rims


def prepare_survey(clip, anchors):
    filename = "ground-controls.json" if clip == "2053" else "drive-controls.json"
    survey = json.loads(Path(__file__).with_name(filename).read_text())
    index = {a["id"]: a["frame"] for a in anchors}
    survey["observations"] = [[index[f] if isinstance(f,str) else f, target, pixels]
                              for f,target,pixels in survey["observations"]]
    survey["regions"] = [[index[f] if isinstance(f,str) else f, target, pixels]
                         for f,target,pixels in survey.get("regions",[])]
    return survey


def check(clip, stage):
    root = TRACK / clip
    anchors = match_anchors(clip)
    base_survey = prepare_survey(clip, anchors)
    tracks = build_tracks(clip,base_survey)
    reports = {}
    segment_file=root/f"{stage}-segments.json"
    segments={r["id"]:r for r in json.loads(segment_file.read_text())} if segment_file.exists() else {}
    for path in sorted((root/stage).glob("*/images.bin")):
        model = pc.Reconstruction(path.parent)
        images = {int(im.name[1:-4]): im for im in model.images.values() if im.has_pose}
        survey=base_survey
        local_tracks=tracks
        priors=None
        prior_cfg=None
        if clip=="2052" and path.parent.name in segments:
            prior_cfg=json.loads(Path(__file__).with_name("2052-drive-priors.json").read_text())
            if prior_cfg["segment"]==path.parent.name:
                from drive_priors import held_frame_survey, orientation_constraints
                held=next(a["frame"] for a in anchors if a["id"]==prior_cfg["holdout"])
                survey=held_frame_survey(base_survey,held)
                local_tracks=[r for r in tracks if r["frame"]!=held]
                priors=orientation_constraints(model,images,anchors,prior_cfg)
        records = triangulate(model,images,survey,local_tracks)
        if survey.get("axis_observations") or survey.get("point_observations"):
            from axes import measure
            records.extend(measure(model,images,survey))
        records.extend(fit_rims(model,images,survey,records))
        fitting=[r for r in records if survey["targets"][r["target"]].get("role")!="check"]
        holdout=[r for r in records if survey["targets"][r["target"]].get("role")=="check"]
        alignment = ransac(fitting,survey["targets"])
        if clip=="2052" and path.parent.name in segments:
            from drive_metric import refine
            segment=segments[path.parent.name]
            seed=alignment
            if seed is None:
                full=json.loads((root/f"alignment-{segment['source_stage']}.json").read_text())
                seed=full[segment["source_model"]]["alignment"]
            alignment=refine(model,images,survey,fitting,seed,priors)
        if alignment:
            for r in fitting:
                r["used_for_alignment"]=True
            for r in holdout:
                xyz=alignment["scale"]*np.array(alignment["rotation"])@r["sfm_xyz"]+alignment["translation"]
                q=closest(xyz[None],np.array([r["target"]]),survey["targets"])[0]
                r.update(used_for_alignment=False,inlier=False,fitted_world_xyz=xyz.tolist(),
                         model_world_xyz=q.tolist(),residual_cm=float(100*np.linalg.norm(xyz-q)))
            alignment["check_only_points"]=holdout
        if alignment:
            alignment["anchors"] = evaluate_anchors(model,images,anchors,alignment)
            if priors:
                fit_frames={a["frame"] for a in alignment["drive_calibration"]["orientation_priors"]}
                for a in alignment["anchors"]:
                    a["used_for_track_alignment"]=a["id"] in prior_cfg["fit"]
                    a["exposure_used_for_orientation"]=a["frame"] in fit_frames
            alignment["by_structure"] = {}
            for name in sorted({r["target"] for r in records}):
                group = [r for r in records if r["target"]==name]
                alignment["by_structure"][name] = dict(
                    sampled=len(group), used_for_alignment=any(r["used_for_alignment"] for r in group), accepted=sum(r["inlier"] for r in group),
                    median_residual_cm=float(np.median([r["residual_cm"] for r in group])))
        reports[path.parent.name]=dict(registered=len(images),points=model.num_points3D(),
             images_with_12_observations=sum(im.num_points3D>=12 for im in images.values()),
             mean_point_reprojection_px_1080p=model.compute_mean_reprojection_error(),alignment=alignment,
             measured_observations=len(records))
    write_json(root/f"alignment-{stage}.json",reports)
    return reports


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("stage")
    a=parser.parse_args()
    for key,r in check(a.clip,a.stage).items():
        alignment=r["alignment"]
        print(key,r["registered"],r["points"],r["mean_point_reprojection_px_1080p"],
              (alignment["inliers"],alignment["total"],alignment["inlier_rms_cm"],alignment["by_structure"]) if alignment else "no alignment")
