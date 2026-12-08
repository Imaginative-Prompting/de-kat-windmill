"""Relocalize blurred exposures using bidirectional measured flow from triangulated scene surfaces."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc

from decode import TRACK,write_json


def repair(clip,stage,dest,config):
    root=TRACK/clip; m=pc.Reconstruction(root/stage/'0');ims={int(i.name[1:-4]):i for i in m.images.values()};cam,=m.cameras.values()
    size=np.array(config['flow_size']);scale=np.array([cam.width,cam.height])/size
    rng=np.random.default_rng(271);cv2.setNumThreads(2)
    @lru_cache(maxsize=60)
    def flow(i,j):
        return np.load(root/'dense-flow'/f'{i}-{j}.npy').astype(np.float32)
    def sample(arr,pts):
        return cv2.remap(arr,pts.astype(np.float32).reshape(-1,1,2),None,cv2.INTER_LINEAR)[:,0]
    @lru_cache(maxsize=24)
    def gray(f):
        return cv2.resize(cv2.imread(str(root/'frames'/ims[f].name),0),tuple(size),interpolation=cv2.INTER_AREA)
    planes=defaultdict(list)
    for f,label,polygon in config['source_planes_960']:
        poly=np.array(polygon,np.float32)*size/np.array([960,540])
        poly=poly.astype(np.float32)
        obs=ims[f].get_observation_points2D()
        pts=np.array([m.points3D[o.point3D_id].xyz for o in obs if cv2.pointPolygonTest(poly,tuple(o.xy/scale-.5),False)>=0
                      and m.points3D[o.point3D_id].error<2.4 and m.points3D[o.point3D_id].track.length()>=4])
        if len(pts)<6:continue
        triples=rng.integers(0,len(pts),(120,3));a,b,c=pts[triples].transpose(1,0,2)
        n=np.cross(b-a,c-a);n/=np.maximum(1.e-8,np.linalg.norm(n,axis=1,keepdims=True))
        dist=np.abs(np.einsum('kpi,ki->kp',pts[None]-a[:,None],n))
        gate=max(.004,.025*np.linalg.norm(np.ptp(pts,axis=0)))
        use=dist[ (dist<gate).sum(axis=1).argmax() ]<gate
        if use.sum()<6 or use.mean()<.55:continue
        P=pts[use].mean(0);_,sv,vt=np.linalg.svd(pts[use]-P,full_matrices=False)
        if sv[1]<.015 or sv[2]/sv[1]>.20:continue
        mask=np.zeros(tuple(size[::-1]),np.uint8);cv2.fillPoly(mask,[poly.astype(int)],255)
        st=cv2.goodFeaturesToTrack(gray(f),190,.004,7,mask=mask,blockSize=5)
        if st is None:continue
        uv=st[:,0,:];rays=np.column_stack([cam.cam_from_img((uv+.5)*scale),np.ones(len(uv))])@ims[f].cam_from_world().rotation.matrix()
        C=ims[f].projection_center();depth=(P-C)@vt[-1]/(rays@vt[-1])
        valid=(depth>.02)&(depth<4*np.linalg.norm(P-C));raw=C+rays*depth[:,None]
        planes[f].extend((v,p,label) for v,p in zip(uv[valid],raw[valid]))
    sources={}
    targets=config['targets']
    for f in range(config['first'],config['last']+1):
        if f in targets or ims[f].num_points3D<15:continue
        src=[]
        for o in ims[f].get_observation_points2D():
            pt=m.points3D[o.point3D_id]
            if pt.error<2.5 and pt.track.length()>=4:
                src.append((o.xy/scale-.5,pt.xyz.copy(),o.point3D_id,'triangulated'))
        for v,p,kind in planes[f]:
            src.append((v,p,None,kind))
        if src:sources[f]=src
    measured=defaultdict(list)
    for f,src in sources.items():
        start=np.float32([s[0] for s in src]);raw=np.array([s[1] for s in src])
        for sign in [-1,1]:
            pts=start.copy();alive=np.arange(len(src));error=np.zeros(len(src));prev=f
            for j in range(f+sign,config['last']+1 if sign>0 else config['first']-1,sign):
                q=pts+sample(flow(prev,j),pts)
                back=q+sample(flow(j,prev),q)
                fb=np.linalg.norm(back-pts,axis=1)
                good=(fb<1.65)&((q>=2)&(q<size-2)).all(1)
                if not good.any():break
                alive=alive[good];error=error[good]+fb[good];pts=q[good];prev=j
                if j in targets:
                    for u,k,e in zip(pts,alive,error):
                        measured[j].append((raw[k],(u+.5)*scale,src[k][2],f,src[k][0],src[k][3],float(e)))
    est_opts=pc.AbsolutePoseEstimationOptions();est_opts.ransac.max_error=5.;est_opts.ransac.min_num_trials=400
    summary={}
    for f in targets:
        rows=measured[f]
        if len(rows)<12:continue
        xyz=np.asarray([r[0] for r in rows]);uv=np.asarray([r[1] for r in rows])
        refs=np.array([r[3] for r in rows]);ranks=np.array([r[6] for r in rows])
        spatial=(uv//[cam.width/10,cam.height/8]).astype(int)
        tiles=spatial[:,0]+10*spatial[:,1]
        candidates=[]
        for which in (np.ones(len(rows),bool),refs<f,refs>f):
            available=np.flatnonzero(which)
            if len(available)<12:continue
            balanced=[];seen=set();by_tile=defaultdict(int)
            for k in available[np.argsort(ranks[available])]:
                pid=rows[k][2]
                key=('sparse',pid) if pid is not None else ('plane',*np.round(xyz[k],3))
                if key in seen or by_tile[tiles[k]]>=15:continue
                seen.add(key);balanced.append(k);by_tile[tiles[k]]+=1
            if len(balanced)<10:continue
            for sample_ix in (available,balanced):
                est=pc.estimate_and_refine_absolute_pose(uv[sample_ix],xyz[sample_ix],cam,est_opts,pc.AbsolutePoseRefinementOptions())
                if est is None:continue
                pose=est['cam_from_world'];local=pose*xyz
                positive=local[:,2]>.01
                errors=np.full(len(xyz),np.inf)
                errors[positive]=np.linalg.norm(cam.img_from_cam(local[positive])-uv[positive],axis=1)
                used=np.flatnonzero(errors<5.)
                if len(used)<8:continue
                # Reward independent evidence across the image, irrespective of how many
                # propagated landmarks crowd a small patch on a nearby person or timber.
                support=np.bincount(np.maximum(0,tiles[used]),minlength=80)
                score=np.minimum(support,8).sum()-.35*np.median(errors[used])
                candidates.append((score,pose,used,errors[used]))
        if not candidates:continue
        _,pose,used,errors=max(candidates,key=lambda v:v[0])
        # Different source exposures sometimes propagate the same observation. Thin to distinct
        # image-space samples and require agreement with independently reconstructed scene support.
        ordered=used[np.argsort(errors)];seen_pixels=set();seen_pids=set();unique=[]
        for k in ordered:
            pix=tuple(np.floor(uv[k]/9).astype(int));pid=rows[k][2]
            if pix in seen_pixels or (pid is not None and pid in seen_pids):continue
            seen_pixels.add(pix);seen_pids.add(pid);unique.append(k)
        bins=len(np.unique((uv[unique]//[cam.width/6,cam.height/4]).astype(int),axis=0))
        counts=defaultdict(int)
        for k in unique:counts[rows[k][5]]+=1
        hull=cv2.contourArea(cv2.convexHull(uv[unique].astype(np.float32)))/(cam.width*cam.height) if len(unique)>2 else 0.
        center=pose.inverse().translation
        neighbour_distance={g:float(np.linalg.norm(center-ims[g].projection_center())) for g in (f-1,f+1) if g in ims}
        result=dict(hull_fraction=hull,neighbor_distances_raw=neighbour_distance,offered=len(rows),inliers=len(used),unique=len(unique),spatial_bins=bins,
                    median_reprojection_px=float(np.median(errors)),source_types=dict(counts),
                    sources=sorted({rows[k][3] for k in unique}))
        summary[f]=result
        if len(unique)<12 or (bins<4 and hull<.018) or len(result['sources'])<2 or counts['triangulated']<3:continue
        im=ims[f];old=im.projection_center();im.frame.set_cam_from_world(im.camera_id,pose)
        for ix in list(im.get_observation_point2D_idxs()):
            o=im.point2D(ix)
            if not o.has_point3D() or not m.exists_point3D(o.point3D_id):continue
            cp=pose*m.points3D[o.point3D_id].xyz;p=cam.img_from_cam(cp)
            if cp[2]<=0 or p is None or np.linalg.norm(p-o.xy)>5:m.delete_observation(im.image_id,ix)
        existing={o.point3D_id for o in im.get_observation_points2D()}
        for k in unique:
            coord,pixel,pid,ref,start,kind,_=rows[k]
            if pid is not None and (pid in existing or not m.exists_point3D(pid)):continue
            ix=im.num_points2D();im.points2D.append(pc.Point2D(pixel))
            if pid is not None:
                m.add_observation(pid,pc.TrackElement(im.image_id,ix))
            else:
                other=ims[ref];jx=other.num_points2D();other.points2D.append(pc.Point2D((start+.5)*scale))
                tr=pc.Track();tr.add_element(im.image_id,ix);tr.add_element(other.image_id,jx)
                m.add_point3D(coord,tr,np.array([128,118,94],np.uint8))
        result.update(accepted=True,observations=im.num_points3D,position_change_raw=float(np.linalg.norm(im.projection_center()-old)))
    out=root/dest/'0';out.mkdir(parents=True,exist_ok=True);m.update_point_3d_errors();m.write(out)
    write_json(root/(dest+'-whip.json'),dict(frames=summary,measured_planes={f:len(v) for f,v in planes.items()}))
    print([(f,v.get('accepted',False),v['unique'],v['spatial_bins'],v['source_types']) for f,v in summary.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip');p.add_argument('stage');p.add_argument('dest');p.add_argument('config',type=Path);p.add_argument('--only',nargs='+',type=int)
    a=p.parse_args();config=json.loads(a.config.read_text())
    if a.only:config['targets']=a.only
    repair(a.clip,a.stage,a.dest,config)
