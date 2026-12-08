"""Register measured 3D landmarks and fixed physical curves. Camera poses never enter this fit."""
import itertools
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def circle_samples(points, rng):
    triples = list(itertools.combinations(range(len(points)),3))
    if not triples:
        return []
    candidates = []
    diameter = np.linalg.norm(np.percentile(points, 90, axis=0) - np.percentile(points, 10, axis=0))
    for ix in rng.choice(len(triples),min(250,len(triples)),replace=False):
        a,b,c=points[list(triples[ix])]
        u,v=b-a,c-a
        n=np.cross(u,v)
        nn=np.linalg.norm(n)
        if nn < 1e-7:
            continue
        center=a+(np.dot(u,u)*np.cross(v,n)+np.dot(v,v)*np.cross(n,u))/(2*nn**2)
        radius=np.linalg.norm(center-a)
        if radius<1e-6 or radius>2*diameter:
            continue
        n/=nn
        h=(points-center)@n
        radial=np.linalg.norm(points-center-h[:,None]*n,axis=1)-radius
        error=np.hypot(h,radial)/max(diameter,1e-6)
        candidates.append((np.sum(np.minimum(error,.3)),center,n,radius))
    return sorted(candidates,key=lambda a:a[0])[:24]


def closest(points, labels, targets):
    out=np.empty_like(points)
    for name,t in targets.items():
        mask=labels==name
        d=points[mask]-t["center"]
        if not len(d):
            continue
        if t["shape"]=="point":
            out[mask]=t["center"]
        elif t["shape"]=="vertical":
            out[mask]=points[mask];out[mask,:2]=np.asarray(t["center"])[:2]
        elif t["shape"]=="plane":
            normal=np.array(t["normal"])
            out[mask]=points[mask]-((d@normal)[:,None]*normal)
        elif t["shape"]=="oriented_ring":
            normal=np.asarray(t["normal"])
            radial=d-(d@normal)[:,None]*normal
            out[mask]=t["center"]+t["radius"]*radial/np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-12)
        else:
            xy=d[:,:2].copy()
            if t["shape"]=="square":
                radius=t["radius"]
                xy=np.clip(xy,-radius,radius)
                axis=np.argmax(np.abs(d[:,:2]),axis=1)
                xy[np.arange(len(d)),axis]=np.where(d[np.arange(len(d)),axis]<0,-radius,radius)
            elif t["shape"]=="ring":
                xy*=t["radius"]/np.maximum(np.linalg.norm(xy,axis=1,keepdims=True),1e-12)
            else:
                raise ValueError(t["shape"])
            out[mask]=np.c_[xy,np.zeros(len(xy))]+t["center"]
    return out


def sim3(source,target):
    a,b=source-source.mean(axis=0),target-target.mean(axis=0)
    u,d,vt=np.linalg.svd(b.T@a)
    proper=np.array([1.,1.,np.linalg.det(u@vt)])
    R=(u*proper)@vt
    scale=np.dot(d,proper)/np.sum(a*a)
    return scale,R,target.mean(axis=0)-scale*(R@source.mean(axis=0))


def ransac(records, targets, threshold=.15):
    if len(records)<6:
        return None
    labels=np.array([r["target"] for r in records])
    xyz=np.array([r["sfm_xyz"] for r in records])
    rng=np.random.default_rng(2053)
    # Four corners of one machine are one reference, regardless of the number of surveyed edges.
    families=np.array([("cheek_feet" if "_cheek_" in n else n) for n in labels])
    group_ids=np.unique(families)
    groups=[np.flatnonzero(families==name) for name in group_ids]
    radial=[(i,r["fit_radius_sfm"],targets[r["source_rim"]]["radius"])
            for i,r in enumerate(records) if r.get("method")=="multi-view rim triangulation"]
    def score(candidate):
        s,R,tr=candidate
        pts=s*xyz@R.T+tr
        ds=np.linalg.norm(pts-closest(pts,labels,targets),axis=1)
        # Equal votes per physical object prevent a densely sampled small rim dominating the fit.
        # Isolated clicks cannot outvote a distributed reference with repeated measurements.
        cost=sum((2 if str(families[g[0]]).endswith("_center") else min(1,len(g)/8))*np.mean(np.log1p((ds[g]/threshold)**2)) for g in groups)
        return cost+sum(.5*np.log1p(((s*measured-expected)/threshold)**2) for _,measured,expected in radial)
    rings={n:circle_samples(xyz[labels==n],rng) for n,t in targets.items()
           if t["shape"]=="ring" and np.sum(labels==n)>=3}
    candidates=[]
    for first,second in itertools.combinations(rings,2):
        wa,wb=(np.array(targets[k]["center"]) for k in (first,second))
        wx=wb-wa; wx[2]=0
        if np.linalg.norm(wx)<.15:
            continue
        wx/=np.linalg.norm(wx)
        wz=np.array([0.,0.,1.])
        basis_w=np.array([wx,np.cross(wz,wx),wz]).T
        for a,b in itertools.product(rings[first][:10],rings[second][:10]):
            _,ca,na,ra=a
            _,cb,nb,rb=b
            for nz in [na,-na,nb,-nb]:
                direction=cb-ca
                x=direction-nz*(direction@nz)
                if np.linalg.norm(x)<1e-6:
                    continue
                x/=np.linalg.norm(x)
                R=basis_w@np.array([x,np.cross(nz,x),nz])
                for s in [np.linalg.norm(wa-wb)/np.linalg.norm(direction),
                          targets[first]["radius"]/ra,targets[second]["radius"]/rb]:
                    tr=wa-s*R@ca
                    candidates.append((s,R,tr))
    points=np.where([targets[n]["shape"]=="point" for n in labels])[0]
    # A triangulated rim centre plus a second identified 3D point fixes horizontal
    # bearing. The plane normal and measured radius supply roll/pitch and scale.
    for ring, circles in rings.items():
        target_center=np.asarray(targets[ring]["center"])
        for _,center,normal,rad in circles[:12]:
            for i,j in itertools.combinations(points,2):
                target_tri=np.array([target_center,targets[labels[i]]["center"],targets[labels[j]]["center"]])
                if labels[i]!=labels[j] and np.linalg.norm(np.cross(target_tri[1]-target_tri[0],target_tri[2]-target_tri[0]))>.05:
                    candidates.append(sim3(np.array([center,xyz[i],xyz[j]]),target_tri))
            for i in points:
                world=targets[labels[i]]["center"]-target_center
                world[2]=0
                if np.linalg.norm(world)<.12:
                    continue
                world/=np.linalg.norm(world)
                zw=np.array([0.,0.,1.])
                basis=np.array([world,np.cross(zw,world),zw]).T
                for z in (normal,-normal):
                    dx=xyz[i]-center
                    x=dx-z*(dx@z)
                    if np.linalg.norm(x)<1e-6:
                        continue
                    x/=np.linalg.norm(x)
                    R=basis@np.array([x,np.cross(z,x),z])
                    scale=targets[ring]["radius"]/rad
                    candidates.append((scale,R,target_center-scale*R@center))
    # The visible walking boards and joist soffits determine gravity from the
    # triangulation, even when a short visible arc does not determine its normal well.
    planes=[n for n in targets if targets[n]["shape"]=="plane"]
    normals=[]
    for name in planes:
        frames={r["frame"] for r in records if r["target"]==name}
        for frame in frames:
            subset=np.array([r["sfm_xyz"] for r in records if r["target"]==name and r["frame"]==frame])
            if len(subset)<5:
                continue
            _,sv,vt=np.linalg.svd(subset-subset.mean(axis=0),full_matrices=False)
            if sv[1]>1e-6 and sv[2]/sv[1]<.2:
                normals.extend((vt[-1],-vt[-1]))
    raw_landmarks=[(xyz[i],np.asarray(targets[labels[i]]["center"])) for i in points]
    for ring, samples in rings.items():
        raw_landmarks.extend((v[1],np.asarray(targets[ring]["center"])) for v in samples[:3])
    upward=[]
    for name in planes:
        if not ("floor" in name or "deck" in name or "boards" in name):
            continue
        by_frame=defaultdict(list)
        for rec in records:
            if rec["target"]==name and "camera_sfm_xyz" in rec:
                by_frame[rec["frame"]].append(rec)
        for measured in by_frame.values():
            if len(measured)<6:
                continue
            cloud=np.array([v["sfm_xyz"] for v in measured])
            _,sv,vt=np.linalg.svd(cloud-cloud.mean(axis=0),full_matrices=False)
            if sv[1]<1e-5 or sv[2]/sv[1]>.18:
                continue
            toward=np.array(measured[0]["camera_sfm_xyz"])-cloud.mean(axis=0)
            n=vt[-1]
            upward.append(n if toward@n>0 else -n)
    gravity=None
    if len(upward)>=2:
        best_axis=max(upward,key=lambda n:sum(n@m>.97 for m in upward))
        support=[m for m in upward if best_axis@m>.97]
        if len(support)>=2:
            gravity=np.mean(support,axis=0)
            gravity/=np.linalg.norm(gravity)
    for z in normals:
        for (from_a,to_a),(from_b,to_b) in itertools.combinations(raw_landmarks,2):
            world=to_b-to_a
            world[2]=0
            src=from_b-from_a
            src-=z*(src@z)
            lw,ls=np.linalg.norm(world),np.linalg.norm(src)
            if lw<1.2 or ls<1e-5:
                continue
            x=src/ls
            wx=world/lw;wz=np.array([0.,0.,1.])
            R=np.array([wx,np.cross(wz,wx),wz]).T@np.array([x,np.cross(z,x),z])
            scale=lw/ls
            candidates.append((scale,R,to_a-scale*R@from_a))
        for i,j in itertools.combinations(points,2):
            world=np.asarray(targets[labels[j]]["center"])-targets[labels[i]]["center"]
            world[2]=0
            src=xyz[j]-xyz[i]
            src-=z*(src@z)
            lw,ls=np.linalg.norm(world),np.linalg.norm(src)
            if lw<.4 or ls<1e-5:
                continue
            x=src/ls
            wx=world/lw;wz=np.array([0.,0.,1.])
            R=np.array([wx,np.cross(wz,wx),wz]).T@np.array([x,np.cross(z,x),z])
            scale=lw/ls
            candidates.append((scale,R,targets[labels[i]]["center"]-scale*R@xyz[i]))
    for _ in range(min(1600,len(points)**3)):
        if len(points)<3:
            break
        chosen=rng.choice(points,3,replace=False)
        aim=np.array([targets[labels[i]]["center"] for i in chosen])
        if np.linalg.matrix_rank(aim[1:]-aim[0],tol=1e-4)<2:
            continue
        candidates.append(sim3(xyz[chosen],aim))
    axes=[(r["target"],np.asarray(r["sfm_xyz"]),np.asarray(r["axis_sfm"])) for r in records if "axis_sfm" in r]
    for (na,pa,za),(nb,pb,zb) in itertools.combinations(axes,2):
        if za@zb<.9:continue
        z=za+zb;z/=np.linalg.norm(z);dx=pb-pa;dx-=z*(dx@z)
        a,b=np.array(targets[na]["center"]),np.array(targets[nb]["center"])
        dw=b-a;dw[2]=0
        if np.linalg.norm(dx)<1e-6 or np.linalg.norm(dw)<.1:continue
        scale=np.linalg.norm(dw)/np.linalg.norm(dx)
        ex=dx/np.linalg.norm(dx);wx=dw/np.linalg.norm(dw);up=np.array([0.,0.,1.])
        rot=np.array([wx,np.cross(up,wx),up]).T@np.array([ex,np.cross(z,ex),z])
        tr=a-scale*rot@pa
        for name in planes:
            heights=[targets[name]["center"][2]-scale*(rot@np.asarray(r["sfm_xyz"]))[2] for r in records if r["target"]==name]
            if heights:
                shift=tr.copy();shift[2]=np.median(heights);candidates.append((scale,rot,shift))
    if not candidates:
        return None
    if gravity is not None:
        candidates=[c for c in candidates if gravity@c[1][2]>.96]
    if not candidates:
        return None
    s,R,tr=min(candidates,key=score)
    weights=np.array([max(1,np.sum(families==n)/8)**-.5 for n in families])
    for i,_,_ in radial:
        weights[i]*=2.5
    def refine(mask,initial):
        def residual(x):
            rot=Rotation.from_rotvec(x[:3])
            loc=np.exp(x[6])*rot.apply(xyz[mask])+x[3:6]
            differences=((loc-closest(loc,labels[mask],targets))*weights[mask,None]).ravel()
            axis_terms=[3*(rot.apply(z)-[0.,0.,1.]) for name,_,z in axes]
            rim_terms=list(np.ravel(axis_terms))
            for i,_,_ in radial:
                r=records[i]
                if mask[i] and "normal_sfm" in r:
                    normal=rot.apply(r["normal_sfm"])
                    rim_terms.extend(3*(normal-[0.,0.,1.]))
                    rim_terms.extend(3*(np.exp(x[6])*rot.apply(xyz[i])+x[3:6]-targets[r["target"]]["center"]))
            radius_errors=[2.5*(np.exp(x[6])*measured-expected) for i,measured,expected in radial if mask[i]]
            differences=np.r_[differences,radius_errors,rim_terms]
            if gravity is not None:
                # An independently triangulated flat walking surface also measures pitch and roll.
                differences=np.r_[differences,4*(rot.apply(gravity)-[0,0,1])]
            return differences
        si,ri,ti=initial
        fit=least_squares(residual,np.r_[Rotation.from_matrix(ri).as_rotvec(),ti,np.log(si)],
                          loss="soft_l1",f_scale=.06,max_nfev=180)
        return (float(np.exp(fit.x[6])),Rotation.from_rotvec(fit.x[:3]).as_matrix(),fit.x[3:6]),fit
    for gate in [np.inf,.65,.30,threshold]:
        pts=s*xyz@R.T+tr
        ds=np.linalg.norm(pts-closest(pts,labels,targets),axis=1)
        mask=ds<gate
        if mask.sum()<7 or len(np.unique(families[mask]))<2:
            break
        candidate,fit=refine(mask,(s,R,tr))
        if score(candidate)<=score((s,R,tr))*1.025:
            s,R,tr=candidate
    pts=s*xyz@R.T+tr
    refs=closest(pts,labels,targets)
    errors=np.linalg.norm(pts-refs,axis=1)
    inliers=errors<=threshold
    kept=np.unique(labels[inliers])
    if len(kept)<2 or "fit" not in locals() or np.linalg.matrix_rank(fit.jac,tol=1e-6)<7:
        return None
    for r,p,q,e,h in zip(records,pts,refs,errors,inliers):
        r.update(fitted_world_xyz=p.tolist(),model_world_xyz=q.tolist(),residual_cm=float(e*100),inlier=bool(h))
    for i,measured,expected in radial:
        records[i].update(fitted_radius_m=float(s*measured),model_radius_m=expected,
                          radius_residual_cm=float(100*(s*measured-expected)))
    return dict(scale=s,rotation=R.tolist(),translation=tr.tolist(),method="structural 3D RANSAC + robust Sim(3) refinement",
                threshold_cm=threshold*100,points=records,inliers=int(inliers.sum()),total=len(records),
                inlier_target_count=len(kept),inlier_rms_cm=float(np.sqrt(np.mean(errors[inliers]**2))*100),
                inlier_median_cm=float(np.median(errors[inliers])*100),all_median_cm=float(np.median(errors)*100))
