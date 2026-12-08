"""Close a photographic revisit in free SfM coordinates, before the metric alignment.

Estimate relative similarities between weakly connected image groups using observations of
the same physical landmarks in the actual frames. Shared rim centres and radii are
independently triangulated for each visit. No model-world positions or camera anchors enter.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pycolmap as pc
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from decode import TRACK,write_json
from control_tracks import build_tracks
from conic import circle_error


def raw_center(C,D):
    ray=np.eye(3)[None]-D[:,:,None]*D[:,None,:]
    return np.linalg.lstsq(ray.sum(axis=0),np.einsum('nij,nj->i',ray,C),rcond=None)[0]


def fit(clip,stage,cuts,visit_file):
    root=TRACK/clip
    model=pc.Reconstruction(root/stage/'0')
    ims={int(im.name[1:-4]):im for im in model.images.values() if im.has_pose}
    indexed={i:int(np.searchsorted(cuts,i,side='right')) for i in ims}
    base=len(cuts)
    measured=json.loads((root/f'alignment-{stage}.json').read_text())['0']['alignment']['points']
    terms=defaultdict(list)
    spec=json.loads(visit_file.read_text())
    observations=spec['tie_observations_960']
    survey=dict(image_size=[960,540],observations=[[f,label,[[x,y]]] for label,rows in observations.items() for f,x,y in rows])
    tracks=build_tracks(clip,survey)
    for record in tracks:
        f=record['frame'];label=record['target']
        for i,x,y in record['views']:
            if abs(i-f)>10 or i not in ims or indexed[i]!=indexed[f]:continue
            im=ims[i];pose=im.cam_from_world();cam=model.cameras[im.camera_id]
            bearing=np.r_[cam.cam_from_img((np.array([x,y])+.5)*[cam.width/960,cam.height/540]),1.]
            bearing=pose.rotation.matrix().T@bearing
            terms[label].append((indexed[i],im.projection_center(),bearing/np.linalg.norm(bearing),i,x,y,f))
    names=[];ray_groups=[];X=[]
    for name,k in terms.items():
        if len({s[6] for s in k})<2:continue
        groups,C,D,fs,xx,yy,seeds=zip(*k);groups=np.array(groups);C=np.array(C);D=np.array(D)
        use=groups==base
        if use.sum()<2:use=np.ones(len(C),bool)
        xyz=raw_center(C[use],D[use])
        # Independent clicks get equal aggregate weight even if one source track lasts longer.
        w=np.array([sum(a==seed for a in seeds)**-.5 for seed in seeds])
        names.append(name);X.extend(xyz);ray_groups.append((groups,C,D,w))
    rim=defaultdict(list)
    for rec in measured:
        if rec['method']=='multi-view rim triangulation' and len({indexed[f] for f in rec['frames']})==1:
            rim[rec['target']].append((indexed[rec['frame']],np.array(rec['sfm_xyz']),rec['fit_radius_sfm'],rec['frames']))
    rim_pairs=[]
    for vals in rim.values():
        for k,v in enumerate(vals):
            for w in vals[k+1:]:
                if v[0]!=w[0]:rim_pairs.append((v,w))
    if not rim_pairs:raise ValueError('No independently triangulated cross-visit rim')
    floor=defaultdict(list)
    for rec in measured:
        if rec['target']=='walking_floor' and 'camera_sfm_xyz' in rec:floor[rec['frame']].append(rec)
    normals=defaultdict(list)
    for f,rows in floor.items():
        if len(rows)<6:continue
        q=np.array([r['sfm_xyz'] for r in rows]);_,sv,vt=np.linalg.svd(q-q.mean(0),full_matrices=False)
        n=vt[-1]
        if sv[2]/sv[1]<.18:normals[indexed[f]].append(n if n@(ims[f].projection_center()-q.mean(0))>0 else -n)
    normal={k:np.median(v,axis=0)/np.linalg.norm(np.median(v,axis=0)) for k,v in normals.items()}
    photo_rim=[]
    if base in normal and 'chalk_lip_center' in rim:
        last=[v for v in rim['chalk_lip_center'] if v[0]==base]
        if last:
            _,ring_center,ring_radius,_=last[-1]
            z=np.array(next(r["normal_sfm"] for r in measured if r.get("source_rim")=="chalk_lip" and r["frames"]==last[-1][3]))
            annotations=json.loads(Path(__file__).with_name('ground-controls.json').read_text())
            for f,target,points in annotations['observations']:
                if target!='chalk_lip' or indexed[f]==base:continue
                v=ims[f];camera=model.cameras[v.camera_id]
                xy=(np.array(points)+.5)*[camera.width/960,camera.height/540]
                nd=camera.cam_from_img(xy)
                rays=np.c_[nd,np.ones(len(nd))]@v.cam_from_world().rotation.matrix()
                photo_rim.append((indexed[f],v.projection_center(),rays,camera.params[0]*960/camera.width,v.cam_from_world().rotation.matrix()[:2]))
    joins=[]
    for f in cuts:
        before,after=ims[f-1],ims[f]
        a,b=indexed[f-1],indexed[f]
        # Adjacent cameras are separated by one measured VFR exposure. A soft constant-velocity
        # prior estimates their common boundary location from neighbouring measured poses.
        ca=before.projection_center()
        cb=after.projection_center()
        va=np.median(np.diff([ims[k].projection_center() for k in range(f-6,f)],axis=0),axis=0)
        vb=np.median(np.diff([ims[k].projection_center() for k in range(f,f+6)],axis=0),axis=0)
        joins.append((a,b,ca+.5*va,cb-.5*vb))
    def unpack(par):
        rows=par[:7*base].reshape(-1,7)
        R=np.concatenate((Rotation.from_rotvec(rows[:,:3]).as_matrix(),np.eye(3)[None]))
        t=np.vstack([rows[:,3:6],[0,0,0]])
        scales=np.r_[np.exp(rows[:,6]),1.]
        # The repeated rim is one physical object. Eliminate the unobservable segment
        # scale/origin directly instead of allowing thousands of short tracks to pull its
        # independently measured centres apart during initialization.
        for (a,ca,ra,_),(b,cb,rb,_) in rim_pairs:
            if b==base and a!=base:
                scales[a]=rb/ra
                t[a]=cb-scales[a]*R[a]@ca
            elif a==base and b!=base:
                scales[b]=ra/rb
                t[b]=ca-scales[b]*R[b]@cb
        xyz=par[7*base:].reshape(-1,3)
        return R,t,scales,xyz
    def residual(par,detail=False):
        R,t,scales,xyz=unpack(par)
        errors=[]
        for name_group,x,(g,C,D,w) in zip(names,xyz,ray_groups):
            delta=x-(scales[g,None]*np.einsum('nij,nj->ni',R[g],C)+t[g])
            bearing=np.einsum('nij,nj->ni',R[g],D)
            depth=np.einsum('ni,ni->n',delta,bearing)
            distance=np.linalg.norm(delta,axis=1)
            # Two independent camera bearings per photograph.
            cross=np.cross(delta,bearing)/np.maximum(.04,distance[:,None])
            cross+=np.minimum(depth,0)[:,None]
            errors.extend((cross*(415*w[:,None]*(.55 if name_group.startswith("window_") else 1.))).ravel())
        for (a,ca,ra,_),(b,cb,rb,_) in rim_pairs:
            center=scales[a]*R[a]@ca+t[a]-(scales[b]*R[b]@cb+t[b])
            errors.extend(center*650)
            errors.append(1200*np.log(scales[a]*ra/(scales[b]*rb)))
        for k,n in normal.items():
            if k!=base and base in normal:errors.extend(140*(R[k]@n-normal[base]))
        # The same fixed 3D circle must project along the marked rim in each visit. A
        # single photograph still measures this locus when a nearly stationary local
        # camera cannot triangulate a circle by itself.
        for k,C,D,focal,axes in photo_rim:
            center=scales[k]*R[k]@C+t[k]
            rays=D@R[k].T
            ux,uy=axes@R[k].T
            error=circle_error(ring_center-center,z,ring_radius,rays,ux,uy,focal)
            errors.extend(curve_weight*error)
        for a,b,ca,cb in joins:
            errors.extend(190*(scales[a]*R[a]@ca+t[a]-scales[b]*R[b]@cb-t[b]))
            # Neighbouring camera orientations were registered against the full-rate correspondence
            # graph. A soft relative-rotation prior retains this evidence while allowing loop closure.
            errors.extend(14*Rotation.from_matrix(R[b].T@R[a]).as_rotvec())
        return np.asarray(errors)
    initial=np.r_[np.zeros(base*7),X]
    lower=np.full(len(initial),-np.inf);upper=-lower
    lower[6:7*base:7]=-5;upper[6:7*base:7]=5
    for curve_weight in (0.,.3,1.,2.):
        opt=least_squares(residual,initial,loss='soft_l1',f_scale=2.,max_nfev=200,x_scale=1.,bounds=(lower,upper))
        initial=opt.x
    R,t,s,xyz=unpack(opt.x)
    checks=[]
    for name,x,rows in zip(names,xyz,ray_groups):
        g,C,D,w=rows
        delta=x-(s[g,None]*np.einsum('nij,nj->ni',R[g],C)+t[g])
        bearing=np.einsum('nij,nj->ni',R[g],D)
        err=415*np.arccos(np.clip((delta*bearing).sum(1)/np.linalg.norm(delta,axis=1),-1,1))
        checks.append(dict(landmark=name,views=len(g),median_960px=float(np.median(err)),p90_960px=float(np.percentile(err,90)),sfm_xyz=x.tolist()))
    stats=dict(cuts=cuts,source_stage=stage,world_anchors_used=False,initialization_prior="soft boundary velocity from neighbouring measured cameras and relative orientation",
               transforms=[dict(scale=float(v),rotation=u.tolist(),translation=a.tolist()) for v,u,a in zip(s,R,t)],
               ties=checks,rims=[dict(source_frames=a[3],target_frames=b[3],raw_separation=float(np.linalg.norm(a[1]-b[1])),
               adjusted_separation=float(np.linalg.norm(s[a[0]]*R[a[0]]@a[1]+t[a[0]]-s[b[0]]*R[b[0]]@b[1]-t[b[0]])),
               adjusted_radius_ratio=float(s[a[0]]*a[2]/(s[b[0]]*b[2]))) for a,b in rim_pairs],
               observed_ties={name:[dict(frame=i,uv_960=[x,y],seed=seed) for _,_,_,i,x,y,seed in rows] for name,rows in terms.items()})
    # Report boundary displacement for review, never use a presumed walking speed as a measurement.
    for f in cuts:
        a,b=indexed[f-1],indexed[f];ca,cb=ims[f-1].projection_center(),ims[f].projection_center()
        stats.setdefault('boundaries',[]).append(dict(frame=f,before=float(np.linalg.norm(cb-ca)),after=float(np.linalg.norm(s[a]*R[a]@ca+t[a]-s[b]*R[b]@cb-t[b]))))
    write_json(root/f'loop-fit-{stage}.json',stats)
    print(stats['rims'],stats.get('boundaries'),[(v['landmark'],round(v['median_960px'],1)) for v in checks],flush=True)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip');p.add_argument('stage');p.add_argument('survey',type=Path);p.add_argument('--cuts',nargs='+',type=int,required=True)
    a=p.parse_args();fit(a.clip,a.stage,a.cuts,a.survey)
