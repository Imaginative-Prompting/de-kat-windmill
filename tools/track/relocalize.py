"""Recover weak poses from triangulated landmarks tracked into the actual target exposure."""
import argparse
from functools import lru_cache
from collections import defaultdict
import sqlite3
from scipy.spatial import cKDTree

import cv2
import numpy as np
import pycolmap as pc

from decode import TRACK, write_json


def recover(clip, stage, out, min_support=25, database=None):
    root=TRACK/clip
    model=pc.Reconstruction(root/stage/"0")
    images={int(im.name[1:-4]):im for im in model.images.values() if im.has_pose}
    camera,=model.cameras.values()
    cv2.setNumThreads(2)
    dims=(960,540)
    scale=np.array([camera.width/dims[0],camera.height/dims[1]])

    @lru_cache(maxsize=60)
    def gray(i):
        frame=cv2.imread(str(root/"frames"/images[i].name),cv2.IMREAD_GRAYSCALE)
        return cv2.resize(frame,dims,interpolation=cv2.INTER_AREA)

    options=pc.AbsolutePoseEstimationOptions()
    options.ransac.max_error=4.
    options.ransac.min_num_trials=100
    refine=pc.AbsolutePoseRefinementOptions()
    flow=dict(winSize=(25,25),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,35,.02))
    pending={f for f,im in images.items() if im.num_points3D<min_support}
    adjacent=defaultdict(list)
    featurebank={}
    by_id={im.image_id:f for f,im in images.items()}
    if database:
        with sqlite3.connect(root/database) as db:
            for raw,count,blob in db.execute("SELECT pair_id,rows,data FROM two_view_geometries WHERE rows>=12"):
                a,b=raw//2147483647,raw%2147483647
                fa,fb=by_id.get(a),by_id.get(b)
                if fa is None or fb is None or (fa not in pending and fb not in pending):
                    continue
                pairs=np.frombuffer(blob,np.uint32).reshape(count,2)
                if fa in pending:adjacent[fa].append((fb,pairs))
                if fb in pending:adjacent[fb].append((fa,pairs[:,::-1]))
        for f,pairs in adjacent.items():
            for j,_ in pairs:
                if j in featurebank:continue
                obs=images[j].get_observation_points2D()
                if len(obs):
                    featurebank[j]=(cKDTree(np.array([v.xy for v in obs])),np.array([v.point3D_id for v in obs]))
    attempts={}; fixed=set()
    for _ in range(3):
        progress=False
        for f in sorted(pending-fixed):
            im=images[f]
            measured={}
            sources=sorted((i for i in images if 0<abs(i-f)<=15 and images[i].num_points3D>=min_support),
                           key=lambda i:abs(i-f))[:8]
            for i in sources:
                src=images[i]
                pts=src.get_observation_points2D()
                # Cover the image in both dimensions, including the periphery.
                keep=np.linspace(0,len(pts)-1,min(900,len(pts)),dtype=int)
                xy=np.float32([pts[k].xy/scale-.5 for k in keep]).reshape(-1,1,2)
                new,ok,_=cv2.calcOpticalFlowPyrLK(gray(i),gray(f),xy,None,**flow)
                back,back_ok,_=cv2.calcOpticalFlowPyrLK(gray(f),gray(i),new,None,**flow)
                fb=np.linalg.norm(back[:,0]-xy[:,0],axis=1)
                mask=ok.ravel().astype(bool)&back_ok.ravel().astype(bool)&(fb<.8)
                mask&=((new[:,0]>3)&(new[:,0]<np.array(dims)-3)).all(axis=1)
                for ix in np.flatnonzero(mask):
                    pid=pts[keep[ix]].point3D_id
                    if pid not in measured or fb[ix]<measured[pid][0]:
                        measured[pid]=(fb[ix],(new[ix,0]+.5)*scale)
            if database:
                for j,indices in adjacent[f]:
                    src=images[j]
                    if src.num_points3D<min_support or j not in featurebank:continue
                    tree,pids=featurebank[j]
                    valid=(indices[:,0]<im.num_points2D())&(indices[:,1]<src.num_points2D())
                    chosen=indices[valid]
                    if not len(chosen):continue
                    dest_pixels=np.array([im.point2D(k).xy for k in chosen[:,0]])
                    src_pixels=np.array([src.point2D(k).xy for k in chosen[:,1]])
                    ds,ix=tree.query(src_pixels)
                    for k in np.flatnonzero(ds<=4.):
                        pid=int(pids[ix[k]])
                        if not model.exists_point3D(pid):continue
                        # Exact reused features supersede a near-neighbour match.
                        rank=.04+.23*ds[k]
                        if pid not in measured or rank<measured[pid][0]:
                            measured[pid]=(rank,dest_pixels[k])
            ids=list(measured)
            if len(ids)<12:
                continue
            uv=np.array([measured[k][1] for k in ids])
            xyz=np.array([model.points3D[k].xyz for k in ids])
            est=pc.estimate_and_refine_absolute_pose(uv,xyz,camera,options,refine)
            if est is None:
                continue
            use=est["inlier_mask"]
            pose=est["cam_from_world"]
            cells=len(np.unique((uv[use]//[camera.width/6,camera.height/4]).astype(int),axis=0))
            err=np.linalg.norm(camera.img_from_cam(pose*xyz[use])-uv[use],axis=1)
            count=int(use.sum())
            attempts[f]=dict(inliers=count,spatial_bins=cells,median_px=float(np.median(err)))
            if count<12 or cells<4 or np.median(err)>2.5:
                continue
            old_count=im.num_points3D
            # Discard stale links that would project incorrectly under the improved pose.
            for ix in list(im.get_observation_point2D_idxs()):
                p=im.point2D(ix)
                cp=pose*model.points3D[p.point3D_id].xyz
                projected=camera.img_from_cam(cp)
                if cp[2]<=0 or projected is None or np.linalg.norm(projected-p.xy)>5:
                    model.delete_observation(im.image_id,ix)
            model.frame(im.frame_id).set_cam_from_world(im.camera_id,pose)
            existing={p.point3D_id for p in im.get_observation_points2D()}
            for k in np.flatnonzero(use):
                pid=ids[k]
                if pid in existing or not model.exists_point3D(pid):
                    continue
                ix=im.num_points2D()
                im.points2D.append(pc.Point2D(uv[k]))
                model.add_observation(pid,pc.TrackElement(im.image_id,ix))
            attempts[f].update(previous=old_count,total=im.num_points3D)
            fixed.add(f);progress=True
        if not progress:
            break
    path=root/out/"0";path.mkdir(exist_ok=True,parents=True)
    model.update_point_3d_errors();model.write(path)
    unresolved=sorted(pending-fixed)
    report=dict(entered=len(pending),recovered=len(fixed),unresolved=unresolved,measurements=attempts,
                min_observations=min(im.num_points3D for im in images.values()))
    write_json(root/(out+"-relocalization.json"),report)
    print({k:v for k,v in report.items() if k!="measurements"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip");p.add_argument("stage");p.add_argument("out");p.add_argument("--min-support",type=int,default=25);p.add_argument("--database")
    a=p.parse_args();recover(a.clip,a.stage,a.out,a.min_support,a.database)
