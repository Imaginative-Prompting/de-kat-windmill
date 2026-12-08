"""Add bidirectional multi-frame optical tracks across weak video links. All motion is image-measured."""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from decode import TRACK, write_json


def add_flow(clip, source, dest, spans):
    root=TRACK/clip
    stage=root/(Path(dest).stem+"-building.db")
    subprocess.run(["cp","-c",str(root/source),str(stage)],check=True)
    cv2.setNumThreads(2)
    size=np.array([960,540])
    @lru_cache(maxsize=80)
    def gray(f):
        return cv2.resize(cv2.imread(str(root/"frames"/f"f{f:06d}.jpg"),0),tuple(size),interpolation=cv2.INTER_AREA)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    @lru_cache(maxsize=54)
    def displacement(i,j):
        a=cv2.resize(gray(i),(480,270));b=cv2.resize(gray(j),(480,270))
        flow=dis.calc(a,b,None)
        return cv2.resize(flow,tuple(size))*2
    config=dict(winSize=(19,19),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.025),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    with pc.Database.open(stage) as db:
        ids={int(im.name[1:-4]):im.image_id for im in db.read_all_images()}
        cam,=db.read_all_cameras()
        scale=np.array([cam.width,cam.height])/size
        matches=defaultdict(list)
        stored={}; additions=defaultdict(list);trees={}
        def load(f):
            if f not in stored:
                stored[f]=db.read_keypoints(ids[f])
                trees[f]=cKDTree(stored[f][:,:2])
            return stored[f]
        def indices(f,xy):
            load(f)
            uv=(xy+.5)*scale
            ds,ix=trees[f].query(uv)
            for k in np.flatnonzero(ds>1.5):
                ix[k]=len(stored[f])+len(additions[f])
                additions[f].append(uv[k])
            return ix
        for lo,hi in spans:
            for seed in range(lo,hi+1,4):
                features=load(seed)
                pix=features[:,:2]/scale-.5
                corners=cv2.goodFeaturesToTrack(gray(seed),600,.009,8,blockSize=5)
                if corners is None:
                    continue
                # Fill each tile with both pre-existing SIFT observations and new image corners.
                pts=np.vstack([pix[::max(1,len(pix)//1100)],corners[:,0,:]])
                grid=defaultdict(list)
                for x,y in pts:
                    if 4<x<size[0]-5 and 4<y<size[1]-5:
                        cell=(int(x//70),int(y//60))
                        if len(grid[cell])<10 and all((u-x)**2+(v-y)**2>12 for u,v in grid[cell]):
                            grid[cell].append((x,y))
                xy=np.float32([p for cell in grid.values() for p in cell])
                trajectories={seed:(np.arange(len(xy)),indices(seed,xy))}
                for direction in [-1,1]:
                    p=xy.copy(); alive=np.arange(len(xy));prev=seed
                    for f in range(seed+direction,seed+direction*14,direction):
                        if f<lo or f>hi or len(p)<12:
                            break
                        flow=displacement(prev,f)
                        px=np.rint(p).astype(int)
                        pred=p+flow[px[:,1],px[:,0]]
                        q,g,_=cv2.calcOpticalFlowPyrLK(gray(prev),gray(f),p[:,None],pred[:,None].copy(),**config)
                        back,b,_=cv2.calcOpticalFlowPyrLK(gray(f),gray(prev),q,p[:,None].copy(),**config)
                        q=q[:,0]; fb=np.linalg.norm(back[:,0]-p,axis=1)
                        ok=g.ravel().astype(bool)&b.ravel().astype(bool)&(fb<.75)&((q>4)&(q<size-5)).all(axis=1)
                        if ok.sum()<12:
                            break
                        # Filter independently moving foreground regions with calibrated pair geometry later.
                        p=q[ok];alive=alive[ok];prev=f
                        trajectories[f]=(alive,indices(f,p))
                for a,b in combinations(sorted(trajectories),2):
                    if b-a not in (1,2,4,6,8,12,16,20,24):
                        continue
                    ia,ka=trajectories[a];ib,kb=trajectories[b]
                    _,i,j=np.intersect1d(ia,ib,return_indices=True)
                    if len(i)>=12:
                        matches[a,b].append(np.column_stack([ka[i],kb[j]]))
        coords={}
        for f,kp in stored.items():
            extra=np.zeros((len(additions[f]),kp.shape[1]),dtype=np.float32)
            if len(extra):
                extra[:,:2]=additions[f]
                if extra.shape[1]==6:
                    extra[:,2]=extra[:,5]=1.
                kp=np.vstack([kp,extra])
                db.update_keypoints(ids[f],kp)
            coords[f]=kp[:,:2].astype(float)
        options=pc.TwoViewGeometryOptions(compute_relative_pose=True);options.ransac.max_error=2.8
        good=[]
        for (a,b),parts in matches.items():
            i,j=ids[a],ids[b]
            old=db.read_matches(i,j) if db.exists_matches(i,j) else np.empty((0,2),np.uint32)
            prior=db.read_two_view_geometry(i,j) if db.exists_two_view_geometry(i,j) else None
            merged=np.unique(np.vstack([old,*parts]),axis=0).astype(np.uint32)
            geom=pc.estimate_two_view_geometry(cam,coords[a],cam,coords[b],merged,options)
            n=len(geom.inlier_matches)
            if n<20 or (prior and n<len(prior.inlier_matches)):
                continue
            uv=coords[a][geom.inlier_matches[:,0]]
            if len(np.unique((uv//[cam.width/6,cam.height/4]).astype(int),axis=0))<5:
                continue
            if db.exists_matches(i,j):
                db.delete_matches(i,j)
            db.write_matches(i,j,merged)
            if prior:db.update_two_view_geometry(i,j,geom)
            else:db.write_two_view_geometry(i,j,geom)
            good.append([a,b,n])
    stage.replace(root/dest)
    write_json(root/(Path(dest).stem+"-flow.json"),dict(spans=spans,pairs=good))
    print("Accepted",len(good),"video flow pairs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("clip");p.add_argument("source");p.add_argument("dest")
    p.add_argument("--span",nargs=2,type=int,action="append",required=True)
    a=p.parse_args();add_flow(a.clip,a.source,a.dest,a.span)
