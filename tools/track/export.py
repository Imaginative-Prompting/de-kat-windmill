"""Export evidence-backed frame poses, inspectable metric alignment, and angle-binned selections."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

from align import camera_ypr
from inspect_alignment import check
from decode import ROOT, TRACK, write_json
from section import draw_plan


def intrinsics(cam, width, height):
    sx, sy = width/cam.width, height/cam.height
    if sx != sy or cam.model.name != "RADIAL":
        raise ValueError("Expected an isotropically resized RADIAL camera")
    f, cx, cy, k1, k2 = cam.params
    return dict(width=width, height=height, f_mm=float(f*36/cam.width),
                camera_model="RADIAL", params=[f*sx,cx*sx,cy*sy,k1,k2],
                K=[[f*sx,0,cx*sx],[0,f*sy,cy*sy],[0,0,1]], distCoeffs=[k1,k2,0,0,0])


def save_ply(path, positions, colors):
    dtype = [(key,"<f4") for key in "xyz"] + [(key,"u1") for key in ["red","green","blue"]]
    data = np.empty(len(positions), dtype=dtype)
    for i,key in enumerate("xyz"):
        data[key] = positions[:,i]
    for i,key in enumerate(["red","green","blue"]):
        data[key] = colors[:,i]
    with path.open("wb") as out:
        out.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n"
                   "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                   "property uchar green\nproperty uchar blue\nend_header\n").encode())
        data.tofile(out)


def extract_selected(clip, frames, meta, destination=None, alternate_dirs=None):
    root = TRACK / clip
    dest = destination or root / "keyframes"
    dest.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / f"data/capture-2026-11-30/IMG_{clip}.mov"), cv2.CAP_FFMPEG,
                         [cv2.CAP_PROP_N_THREADS, 5, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    for row in meta["frames"]:
        if not cap.grab():
            raise ValueError(f"Early EOF at {row['frame']}")
        if row["frame"] in frames:
            ok, img = cap.retrieve()
            if not ok or img.shape[:2] != (meta["source_height"],meta["source_width"]):
                raise ValueError(row["frame"])
            if abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000 - row["time_s"]) > .002:
                raise ValueError(f"Wrong source PTS at {row['frame']}")
            target=(alternate_dirs or {}).get(row["frame"],dest)/row["name"]
            if not cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY,95]):
                raise IOError(target)
    cap.release()


def export(clip, stage="global", yaw_bin=15, pitch_bin=15, cell_m=1.5, extract=True, destination=None,
           unreliable_ranges=(), segments=None, alignment_notes=(), inspection_frames=()):
    root = TRACK / clip
    meta = json.loads((root / "frames.json").read_text())
    dest=Path(destination) if destination else root
    dest.mkdir(exist_ok=True,parents=True)
    staged=check(clip,stage)
    loop_check=None
    if clip=="2053":
        from validate_loop import validate
        loop_check=validate(clip,stage)
    anchors = json.loads((root/"anchors.json").read_text())
    flags={i:g["reason"] for g in unreliable_ranges for i in range(g["first"],g["last"]+1)}
    rows = [dict(clip=meta["clip"], id=f"{clip}-f{r['frame']:06d}", frame=r["frame"], time_s=r["time_s"],
                 pts=r["pts"], sharpness=r["sharpness"], blurred=r["blurred"], registered=False, aligned=False, pos=None, ypr=None,
                 reliable=False, model_id=None, status="unregistered", name=r["name"]) for r in meta["frames"]]
    choices, positions, colors, reports = {}, [], [], []
    accumulated_error, observations = 0., 0

    def consider(key, row):
        old = choices.get(key)
        if old is None or row["sharpness"] > rows[old]["sharpness"]:
            choices[key] = row["frame"]

    for path in sorted((root/stage).glob("*/images.bin")):
        model = pc.Reconstruction(path.parent)
        model_id = path.parent.name
        images = {int(im.name[1:-4]): im for im in model.images.values() if im.has_pose}
        model.update_point_3d_errors()
        a = staged[model_id]["alignment"]
        report = dict(id=model_id, registered=len(images), points=model.num_points3D(),
                      mean_reprojection_px_1080p=model.compute_mean_reprojection_error(), alignment=a)
        reports.append(report)
        segment=next((s for s in segments or [] if s["first"]==min(images)),None)
        if segments and (segment is None or max(images)!=segment["last"]):
            raise ValueError(f"Reconstruction {model_id} does not cover its configured segment")
        if segment:
            report["segment"]=segment
            if "position_limit" in segment:
                report["position_limit"]=segment["position_limit"]
        if a:
            transform = pc.Sim3d(a["scale"],pc.Rotation3d(np.asarray(a["rotation"])),np.asarray(a["translation"]))
            model.transform(transform)
        point_ids = list(model.points3D.keys())
        xyz = np.array([model.points3D[k].xyz for k in point_ids])
        if a:
            good_images = {im.image_id for f, im in images.items() if f not in flags}
            # A point seen only on a drifting visit can create a second copy of a wall.
            keep = [i for i, k in enumerate(point_ids)
                    if sum(e.image_id in good_images for e in model.points3D[k].track.elements) >= 2]
            if keep:
                positions.append(xyz[keep])
                colors.append(np.array([model.points3D[point_ids[i]].color for i in keep]))
            report["world_cloud_points"] = len(keep)
            report["cloud_points_excluded"] = len(point_ids) - len(keep)
        xyz_by_id = dict(zip(point_ids,xyz))
        for i, im in sorted(images.items()):
            row = rows[i]
            cam = model.cameras[im.camera_id]
            n = im.num_points3D
            if row["registered"] and (not a or (row["pos"] is not None and n <= row["observations"])):
                continue
            row.update(registered=True, observations=n, model_id=model_id,
                       **intrinsics(cam,meta["source_width"],meta["source_height"]))
            if not a:
                row["status"] = "registered_without_world_alignment"
                continue
            pose = im.cam_from_world()
            R, C = pose.rotation.matrix(), im.projection_center()
            rot = camera_ypr(R)
            floor = "ground-floor" if clip=="2053" else ("stage" if C[2]>=7.1 else "drive-floor")
            if segment:
                floor=segment["floor"]
                row["segment"]=segment["name"]
                row["metric_certified"]=segment.get("metric_certified",True)
            row.update(status="registered_world", aligned=True, pos=C.tolist(), ypr=rot, floor=floor,
                       rvec=cv2.Rodrigues(R)[0].ravel().tolist(), tvec=pose.translation.tolist())
            row["reliable"]=i not in flags
            if i in flags:
                row.update(status="unreliable",reliability_reason=flags[i])
            tracks = im.get_observation_points2D()
            if not len(tracks):
                continue
            uv = np.array([p.xy for p in tracks])
            local_xyz = np.array([xyz_by_id[p.point3D_id] for p in tracks])
            projected = cam.img_from_cam((local_xyz-C) @ R.T)
            errors = np.linalg.norm(projected-uv,axis=1)
            finite=np.isfinite(errors)
            if not finite.all():
                uv,local_xyz,errors=uv[finite],local_xyz[finite],errors[finite]
            if not len(errors):
                continue
            row["reprojection_rms_px_1080p"] = float(np.mean(errors**2)**.5)
            accumulated_error += np.sum(errors)
            observations += len(errors)
            if not row["reliable"]:
                continue
            angles = (int(rot[0]//yaw_bin), int((rot[1]+90)//pitch_bin))
            # Preserve pitch, including windows, ceiling openings, wheel tops and stair treads.
            camera_cell = tuple(np.floor(C/cell_m).astype(int))
            consider(("camera",floor,*camera_cell,*angles),row)
            # Add the best look at observed surfaces even when several walls share a camera cell.
            for u in (0,1,2):
                for v in (0,1):
                    mask = ((uv[:,0]*3//cam.width==u)&(uv[:,1]*2//cam.height==v)&
                            (np.linalg.norm(local_xyz-C,axis=1)<11)&(errors<3))
                    if mask.sum() < 12:
                        continue
                    cells, counts = np.unique(np.floor(local_xyz[mask]/cell_m).astype(int),axis=0,return_counts=True)
                    idx = np.argmax(counts)
                    if counts[idx]>=8:
                        consider(("surface",floor,*cells[idx],*angles),row)
    if not reports:
        raise ValueError(f"No reconstruction in {root/stage}")
    chosen = defaultdict(list)
    for key,i in sorted(choices.items()):
        chosen[i].append([int(t) if isinstance(t,np.integer) else t for t in key])
    if any(rows[i]["reliable"] or not rows[i]["registered"] for i in inspection_frames):
        raise ValueError("Inspection manifest must refer to registered exposures outside the metric selection")
    if inspection_frames:
        (dest/"inspection").mkdir(exist_ok=True)
    if extract:
        extract_selected(clip,set(chosen)|set(inspection_frames),meta,dest/"keyframes",
                         {i:dest/"inspection" for i in inspection_frames})
    for i in chosen:
        rows[i]["file_rel"] = str((root/"keyframes"/rows[i]["name"]).relative_to(ROOT))
    keyframes = [dict(rows[i], bins=chosen[i]) for i in sorted(chosen)]
    if inspection_frames:
        for i in inspection_frames:
            rows[i]["file_rel"]=str((root/"inspection"/rows[i]["name"]).relative_to(ROOT))
        write_json(dest/"inspection_keyframes.json",dict(purpose="Visual inspection only; world positions uncertified",
                   frames=[rows[i] for i in inspection_frames]))
    write_json(dest/"keyframes.json",dict(yaw_bin_deg=yaw_bin,pitch_bin_deg=pitch_bin,spatial_cell_m=cell_m,
               bin_order=["kind","floor","cell_east","cell_north","cell_up","yaw_bin","pitch_plus_90_bin"],
               frames=keyframes))
    write_json(dest/"cameras.json", dict(clip=meta["clip"],frame_base=0,time_base=meta["time_base"],
               world="metres; X east, Y north, Z up; ypr compass yaw, elevation, roll in degrees",
               image_coordinates="COLMAP pixel centres at half-integers; source resolution",frames=rows))
    plan = None
    if positions:
        xyz = np.concatenate(positions)
        save_ply(dest/"points.ply",xyz,np.concatenate(colors))
        plan = draw_plan(clip,xyz,rows,output=dest/"plan.png" if destination else None)
    stats = dict(clip=meta["clip"],offered=len(rows),registered=sum(r["registered"] for r in rows),
                 world_poses=sum(r["pos"] is not None for r in rows), models=len(reports), solver=stage,
                 model_reports=reports,keyframes=len(chosen),observations=observations,
                 reliable_world_poses=sum(r["reliable"] for r in rows),unreliable_ranges=list(unreliable_ranges),
                 cross_visit=loop_check, aligned_using=("Separate structure-based stage and stair similarities; drive similarity uses robust camera orientations, gear landmarks and photographed verticals."
                     if segments else "triangulated settled structure only; all camera anchors and the revised north bed held out"),
                 minimum_frame_observations=min((r["observations"] for r in rows if r["registered"]),default=None),
                 mean_observation_reprojection_px_1080p=accumulated_error/observations if observations else None,
                 sparse_world_points=sum(len(p) for p in positions),minimum_reliable_views_per_cloud_point=2,plan=plan,
                 unregistered=[r["frame"] for r in rows if not r["registered"]],
                 anchors_without_registration=[a["id"] for a in anchors if not rows[a["frame"]]["registered"]])
    if segments:
        provenance=json.loads((root/f"{stage}-segments.json").read_text())
        parent=provenance[0]["source_stage"]
        reconstruction=pc.Reconstruction(root/parent/provenance[0]["source_model"])
        stats.update(segments=segments,alignment_notes=list(alignment_notes),
                     connected_model=dict(stage=parent,models=len({p["source_model"] for p in provenance}),
                         registered=reconstruction.num_reg_images(),points=reconstruction.num_points3D(),
                         mean_reprojection_px_1080p=reconstruction.compute_mean_reprojection_error()))
        for report in reports:
            segment_rows=[r for r in rows if r["model_id"]==report["id"]]
            report["reliable_world_poses"]=sum(r["reliable"] for r in segment_rows)
            report["selected_keyframes"]=sum(r["frame"] in chosen for r in segment_rows)
    if inspection_frames:
        stats["inspection_keyframes"]=len(inspection_frames)
    write_json(dest/"report.json",stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip",choices=["2053","2052"])
    parser.add_argument("--stage",default="global")
    args = parser.parse_args()
    stats = export(args.clip,args.stage)
    print({k:v for k,v in stats.items() if k not in ("model_reports","unregistered")})
