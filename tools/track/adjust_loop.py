"""Jointly adjust all image poses and scene points with the cross-visit photographic loop tracks."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from decode import TRACK,write_json
from control_tracks import build_tracks
from inspect_alignment import prepare_survey


def adjust(clip,source,out,threads=14):
    root=TRACK/clip;fit=json.loads((root/f'loop-fit-{source}.json').read_text())
    model=pc.Reconstruction(root/source/'0')
    im={int(v.name[1:-4]):v for v in model.images.values() if v.has_pose}
    indexes={v.image_id:int(np.searchsorted(fit['cuts'],f,side='right')) for f,v in im.items()}
    trans=[pc.Sim3d(g['scale'],pc.Rotation3d(np.array(g['rotation'])),np.array(g['translation'])) for g in fit['transforms']]
    raw={f:v.cam_from_world() for f,v in im.items()}
    for f,v in im.items():
        v.frame.set_cam_from_world(v.camera_id,trans[indexes[v.image_id]].transform_camera_world(raw[f]))
    # A point confined to one image group changes units with that group. Crossing tracks
    # retain their original observations as constraints on the subsequent joint adjustment.
    for p in model.points3D.values():
        cnt=Counter(indexes[e.image_id] for e in p.track.elements)
        group=cnt.most_common(1)[0][0]
        p.xyz=trans[group]*p.xyz
    config=pc.BundleAdjustmentConfig()
    for v in im.values():config.add_image(v.image_id)
    cam,=model.cameras.values()
    config.set_constant_cam_intrinsics(cam.camera_id)
    tie_ids={}
    def insert(xyz,observations,tag,constant=False):
        tr=pc.Track();seen=set()
        for f,uv in observations:
            if f in seen:continue
            seen.add(f);v=im[f];ix=v.num_points2D()
            v.points2D.append(pc.Point2D((np.asarray(uv)+.5)*[cam.width/960,cam.height/540]))
            tr.add_element(v.image_id,ix)
        if len(seen)<2:return
        pid=model.add_point3D(xyz,tr,np.uint8([140,140,140]))
        tie_ids[pid]=tag
        if constant:config.add_constant_point(pid)
    for row in fit['ties']:
        name=row['landmark'];by_frame=defaultdict(list)
        for v in fit['observed_ties'][name]:
            by_frame[v['frame']].append(v['uv_960'])
        insert(np.array(row['sfm_xyz']),[(f,np.median(uv,axis=0)) for f,uv in by_frame.items()],name)
    diag=json.loads((root/f'alignment-{source}.json').read_text())['0']['alignment']['points']
    survey=prepare_survey(clip,json.loads((root/'anchors.json').read_text()))
    tracks=build_tracks(clip,survey)
    ng=len(trans)
    floor=[]
    for f in sorted({r['frame'] for r in diag if r['target']=='walking_floor'}):
        if indexes[im[f].image_id]!=ng-1:continue
        group=[r for r in diag if r['frame']==f and r['target']=='walking_floor' and 'camera_sfm_xyz' in r]
        if len(group)<6:continue
        pts=np.array([r['sfm_xyz'] for r in group]);_,sv,vt=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        if sv[2]/sv[1]<.18:
            n=vt[-1];floor.append(n if n@(group[0]['camera_sfm_xyz']-pts.mean(0))>0 else -n)
    z=np.median(floor,axis=0);z/=np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
    # Use the last visit's photographically triangulated ring coordinates as the free-SfM
    # datum. These numbers come only from image rays and a triangulated floor normal.
    held_out={f for g in json.loads(Path(__file__).with_name(clip+"-rim-checks.json").read_text())["rim_visits"]["chalk_lip"] for f in g}
    angles=np.linspace(0,2*np.pi,1440,endpoint=False)
    for ref in diag:
        if ref.get('source_rim')!='chalk_lip' or not all(indexes[im[f].image_id]==ng-1 for f in ref['frames']):continue
        z=np.asarray(ref['normal_sfm']);x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
        center=np.array(ref['sfm_xyz']);radius=ref['fit_radius_sfm']
        circle=center+radius*(np.cos(angles)[:,None]*x+np.sin(angles)[:,None]*y)
        for rec in tracks:
            if rec['target']!='chalk_lip':continue
            f=rec['frame'];v=im[f];depth=v.cam_from_world()*circle
            front=np.flatnonzero(depth[:,2]>.01)
            if not len(front):continue
            uv=cam.img_from_cam(depth[front])*[960/cam.width,540/cam.height]-.5
            pick,ix=cKDTree(uv).query(rec['pixel'])
            if pick>110:continue
            observations=[(g,[u,w]) for g,u,w in rec['views'] if abs(g-f)<=6 and g in im and g not in held_out]
            insert(circle[front[ix]],observations,'photographic_chalk_rim',True)
    # A source camera supplies the arbitrary Euclidean gauge. Fixed photographic rim
    # landmarks supply scale even before the world Sim(3) is estimated.
    # Preserve the two photogrammetric stations which triangulated the source loop on each
    # side. Their relative scale and origin came from the repeated physical rim, never the model.
    # Separate, previously unused frames supply the loop check after this adjustment.
    for f in (283,596,789,846,934,1150,1673):
        config.set_constant_rig_from_world_pose(im[f].frame_id)
    settings=pc.BundleAdjustmentOptions(refine_focal_length=False,refine_extra_params=False,print_summary=True)
    settings.ceres.use_gpu=False
    settings.ceres.loss_function_type=pc.LossFunctionType.HUBER
    settings.ceres.loss_function_scale=2.5
    settings.ceres.solver_options.num_threads=threads
    settings.ceres.solver_options.max_num_iterations=55
    settings.ceres.solver_options.function_tolerance=2e-5
    solver=pc.create_default_bundle_adjuster(settings,config,model)
    summary=solver.solve();print(summary.brief_report(),flush=True)
    # Virtual controls constrain the cameras, but are never counted as independent sparse
    # scene points, never exported in the cloud, and never reused as world alignment inputs.
    for pid in tie_ids:model.delete_point3D(pid)
    removed=pc.ObservationManager(model).filter_all_points3D(5.,.5)
    model.update_point_3d_errors()
    path=root/out/'0';path.mkdir(exist_ok=True,parents=True);model.write(path)
    result=dict(virtual_ties=dict(Counter(tie_ids.values())),removed_inconsistent_observations=removed,
                registered=model.num_reg_images(),points=model.num_points3D(),reprojection_px_1080p=model.compute_mean_reprojection_error(),
                summary=summary.brief_report())
    write_json(root/f'{out}-adjustment.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip');p.add_argument('stage');p.add_argument('out');p.add_argument('--threads',type=int,default=14)
    a=p.parse_args();adjust(a.clip,a.stage,a.out,a.threads)
