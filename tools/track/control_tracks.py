"""Follow manually identified fixed edges and triangulate them with measured camera baselines."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from decode import TRACK, write_json


def build_tracks(clip, survey):
    root=TRACK/clip
    out=[]
    W,H=survey["image_size"]
    cv2.setNumThreads(1)
    def gray(i):
        im=cv2.imread(str(root/"frames"/f"f{i:06d}.jpg"),cv2.IMREAD_GRAYSCALE)
        return cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
    count=len(json.loads((root/"frames.json").read_text())["frames"])
    for source,target,clicks in survey["observations"]:
        base=gray(source)
        px=np.array(clicks,np.float32).reshape(-1,1,2)
        rows=[dict(frame=source,target=target,pixel=p,views=[[source,*p]]) for p in clicks]
        for direction in [-1,1]:
            last=base; old=px.copy()
            alive=np.ones(len(px),bool)
            for t in range(2,61,2):
                f=source+t*direction
                if f<0 or f>=count:
                    break
                next_img=gray(f)
                config=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
                new,good,_=cv2.calcOpticalFlowPyrLK(last,next_img,old,None,**config)
                back,backgood,_=cv2.calcOpticalFlowPyrLK(next_img,last,new,None,**config)
                alive &= good.ravel().astype(bool)&backgood.ravel().astype(bool)&(np.linalg.norm(back[:,0]-old[:,0],axis=1)<.7)
                alive &= ((new[:,0]>=2)&(new[:,0]<[W-2,H-2])).all(axis=1)
                if not np.any(alive):
                    break
                for k in np.flatnonzero(alive):
                    rows[k]["views"].append([f,*new[k,0].astype(float).tolist()])
                last,old=next_img,new
        out.extend(rows)
    write_json(root/"control-tracks.json",out)
    return out


def triangulate(model, images, survey, tracks):
    W,H=survey["image_size"]
    result=[]
    visible={}
    bank={}
    rng=np.random.default_rng(42)
    for record in tracks:
        f=record["frame"]
        if f not in images:
            continue
        im=images[f]
        cam=model.cameras[im.camera_id]
        uv=np.asarray(record["pixel"],float)
        xyz=None
        if f not in bank:
            pts=list(im.get_observation_points2D())
            if pts:
                proj=np.asarray([p.xy for p in pts])*[W/cam.width,H/cam.height]-.5
                bank[f]=(cKDTree(proj),[p.point3D_id for p in pts])
        if f in bank:
            tree,ids=bank[f]
            dist,idx=tree.query(uv)
            if dist<4.5:
                point=model.points3D[ids[idx]]
                if point.error<2.5 and point.track.length()>=4:
                    xyz=point.xyz.copy()
                    evidence=dict(method="SfM feature",point3D_id=ids[idx],click_offset_px=float(dist),
                                  observations=point.track.length(),track_mean_error_1080p=float(point.error))
        centers=[]; directions=[]; frames=[]
        for frame,x,y in record["views"]:
            if frame not in images:
                continue
            current=images[frame]
            if frame not in visible:
                pose=current.cam_from_world()
                visible[frame]=(current.projection_center(),pose.rotation.matrix().T)
            centre,rotation=visible[frame]
            ray=np.r_[cam.cam_from_img((np.array([x,y])+.5)*[cam.width/W,cam.height/H]),1.]
            centers.append(centre);directions.append(rotation@ray/np.linalg.norm(ray));frames.append(frame)
        c=np.asarray(centers); d=np.asarray(directions)
        if xyz is not None:
            offsets=np.asarray(record['views'],float)
            offsets={int(g):np.array([x,y])-uv for g,x,y in offsets}
            p3=model.points3D[evidence['point3D_id']]
            rays=[]
            for e in p3.track.elements:
                obs=model.images[e.image_id]
                ray=xyz-obs.projection_center()
                rays.append(ray/np.linalg.norm(ray))
            rays=np.asarray(rays)
            angle=float(np.degrees(np.arccos(np.clip(np.min(rays@rays.T),-1,1))))
            # Verify that the sparse feature follows the annotated material across
            # exposures. A feature behind an opening can land near its rim in one view.
            projections=[]
            for g in frames:
                curr=images[g]
                q=curr.cam_from_world()*xyz
                if q[2]>0:
                    projections.append(cam.img_from_cam(q)*[W/cam.width,H/cam.height]-.5-uv-offsets[g])
            dispersion=np.linalg.norm(np.array(projections)-projections[0],axis=1) if projections else []
            if angle<1.8 or len(dispersion)<4 or np.median(dispersion)>2.5:
                xyz=None
            else:
                evidence.update(max_ray_angle_deg=angle,median_relative_motion_error_px_960=float(np.median(dispersion)))
        if len(c)>=5:
            # RANSAC on pairs of source rays. Score angular reprojection and require the annotated exposure.
            pairs=list(itertools.combinations(range(len(c)),2))
            pairs=np.asarray(pairs)[rng.choice(len(pairs),min(90,len(pairs)),replace=False)]
            a,b=pairs.T
            dot=(d[a]*d[b]).sum(axis=1)
            denom=1-dot**2
            dc=c[b]-c[a]
            da=(dc*d[a]).sum(axis=1); db=(dc*d[b]).sum(axis=1)
            ta=(da-dot*db)/np.maximum(denom,1e-12)
            tb=dot*ta-db
            candidates=((c[a]+ta[:,None]*d[a])+(c[b]+tb[:,None]*d[b]))*.5
            disp=candidates[:,None,:]-c
            distance=np.linalg.norm(disp,axis=2)
            cosine=np.einsum('pvi,vi->pv',disp,d)/np.maximum(distance,1e-12)
            err=np.arccos(np.clip(cosine,-1,1))*cam.params[0]*W/cam.width
            support=err<1.8
            valid=(denom>np.sin(np.deg2rad(1.4))**2)&(ta>0)&(tb>0)&support[:,0]
            quality=support.sum(axis=1)-np.median(np.minimum(err,8),axis=1)*.1
            quality[~valid]=-1
            best=quality.argmax()
            mask=support[best]
            if valid[best] and mask.sum()>=max(5,len(c)*.70):
                rot=np.eye(3)[None]-d[mask,:,None]*d[mask,None,:]
                pt=np.linalg.lstsq(rot.sum(axis=0),np.einsum('nij,nj->i',rot,c[mask]),rcond=None)[0]
                angle=float(np.rad2deg(np.arccos(np.clip((d[mask]@d[mask].T).min(),-1,1))))
                if angle>=1.8 and (xyz is None or angle>=3):
                    xyz=pt
                    evidence=dict(method="bidirectional LK + ray RANSAC",observations=int(mask.sum()),
                          base_frame=f,first_inlier=min(np.asarray(frames)[mask]).item(),
                          last_inlier=max(np.asarray(frames)[mask]).item(),max_ray_angle_deg=angle,
                          median_reprojection_px_960=float(np.median(err[best,mask])))
        if xyz is not None:
            result.append(dict(frame=f,pixel=record["pixel"],target=record["target"],sfm_xyz=xyz.tolist(),**evidence))
    for frame,target,vertices in survey.get("regions",[]):
        if frame not in images:
            continue
        im=images[frame]
        cam=model.cameras[im.camera_id]
        polygon=np.array(vertices,np.float32)
        cells={}
        for observation in im.get_observation_points2D():
            uv=observation.xy*[W/cam.width,H/cam.height]-.5
            if cv2.pointPolygonTest(polygon,tuple(uv),False)<0:
                continue
            point=model.points3D[observation.point3D_id]
            if point.error>2 or point.track.length()<4:
                continue
            tile=tuple((uv//36).astype(int))
            if tile not in cells or point.track.length()>cells[tile][0]:
                cells[tile]=(point.track.length(),dict(frame=frame,target=target,pixel=uv.tolist(),
                    method="triangulated feature on surveyed plane",point3D_id=observation.point3D_id,
                    observations=point.track.length(),sfm_xyz=point.xyz.tolist(),camera_sfm_xyz=im.projection_center().tolist()))
        # Spatially distributed measurements, capped so a close inspection gets a fair vote.
        ordered=sorted(cells.values(),key=lambda c:c[1]["pixel"])
        if ordered:
            for k in np.linspace(0,len(ordered)-1,min(18,len(ordered)),dtype=int):
                rec=ordered[k][1]
                pt=model.points3D[rec["point3D_id"]]
                rays=pt.xyz-np.array([model.images[e.image_id].projection_center() for e in pt.track.elements])
                rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-12)
                rec["max_ray_angle_deg"]=float(np.degrees(np.arccos(np.clip(np.min(rays@rays.T),-1,1))))
                result.append(rec)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip");p.add_argument("survey",type=Path)
    a=p.parse_args()
    tracks=build_tracks(a.clip,json.loads(a.survey.read_text()))
    print("Survey observations:",len(tracks))
