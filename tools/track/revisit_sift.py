"""Verify cross-visit SIFT matches at full descriptor density, preserving optical-flow tracks."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pycolmap as pc

from decode import TRACK,write_json


def match(clip,source,dest,schedule):
    root=TRACK/clip;stage=root/(Path(dest).stem+'-building.db')
    subprocess.run(['cp','-c',str(root/source),str(stage)],check=True)
    pairs=sorted({tuple(sorted((a,b))) for u,v in schedule for a,b in product(u,v)})
    cv2.setNumThreads(2)
    stats=[]; bank={}
    with pc.Database.open(stage) as db:
        ids={int(im.name[1:-4]):im.image_id for im in db.read_all_images()}
        cam,=db.read_all_cameras()
        opts=pc.TwoViewGeometryOptions(compute_relative_pose=True)
        opts.ransac.max_error=3.
        for a,b in pairs:
            for f in (a,b):
                if f in bank:continue
                raw=db.read_descriptors(ids[f]).data
                d=np.ascontiguousarray(np.sqrt(raw.astype(np.float32)/np.maximum(1.,raw.sum(axis=1,keepdims=True))),dtype=np.float32)
                bank[f]=(d,cv2.flann_Index(d,dict(algorithm=1,trees=4)),db.read_keypoints(ids[f])[:,:2].astype(float))
            da,ia,xy=bank[a];dc,ic,uv=bank[b]
            idx,dist=ic.knnSearch(da,2,params=dict(checks=64))
            reverse,_=ia.knnSearch(dc,1,params=dict(checks=64))
            keep=(dist[:,0]<.87**2*dist[:,1])&(reverse[idx[:,0],0]==np.arange(len(da)))
            ix=np.flatnonzero(keep)
            m=np.column_stack([ix,idx[ix,0]]).astype(np.uint32)
            if len(m)<16:continue
            i,j=ids[a],ids[b]
            old=db.read_matches(i,j) if db.exists_matches(i,j) else np.empty((0,2),np.uint32)
            m=np.unique(np.vstack([old,m]),axis=0)
            geom=pc.estimate_two_view_geometry(cam,xy,cam,uv,m,opts)
            h=geom.inlier_matches
            prior=db.read_two_view_geometry(i,j) if db.exists_two_view_geometry(i,j) else None
            if len(h)<18 or (prior and len(h)<=len(prior.inlier_matches)):continue
            coverage=[len(np.unique((points//[cam.width/8,cam.height/5]).astype(int),axis=0)) for points in (xy[h[:,0]],uv[h[:,1]])]
            if min(coverage)<3:continue
            if db.exists_matches(i,j):db.delete_matches(i,j)
            db.write_matches(i,j,m)
            if prior:db.update_two_view_geometry(i,j,geom)
            else:db.write_two_view_geometry(i,j,geom)
            stats.append([a,b,len(h),*coverage])
    stage.replace(root/dest);write_json(root/(Path(dest).stem+'-revisits.json'),stats)
    print(len(stats),'accepted cross-visit SIFT pairs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip');p.add_argument('source');p.add_argument('dest');p.add_argument('schedule',type=Path)
    a=p.parse_args();match(a.clip,a.source,a.dest,json.loads(a.schedule.read_text())['episodes'])
