"""Triangulate fixed machine axes and point landmarks from independently annotated views."""
import itertools
import numpy as np
from scipy.optimize import least_squares


def bearings(model,im,pixels,size):
    cam=model.cameras[im.camera_id]
    uv=(np.asarray(pixels)+.5)*[cam.width/size[0],cam.height/size[1]]
    xy=cam.cam_from_img(uv)
    return np.column_stack([xy,np.ones(len(xy))])@im.cam_from_world().rotation.matrix()


def measure(model,images,survey):
    rows=[]
    for name,stations in survey.get("axis_observations",{}).items():
        samples=[(f,images[f],coords) for f,coords in stations if f in images]
        if len(samples)<3:
            continue
        planes=[]; centers=[]
        for f,im,coords in samples:
            rays=bearings(model,im,coords,survey["image_size"])
            n=np.cross(rays[0],rays[1]);planes.append(n/np.linalg.norm(n));centers.append(im.projection_center())
        N=np.array(planes);C=np.array(centers)
        def estimate(ix):
            n=N[ix];c=C[ix];_,sv,vt=np.linalg.svd(n,full_matrices=True)
            u=vt[-1]
            h=c.mean(0)@u
            p=np.linalg.lstsq(np.vstack([n,u]),np.r_[np.sum(n*c,axis=1),h],rcond=None)[0]
            return p,u
        best=None
        for ix in itertools.combinations(range(len(N)),2):
            if abs(N[ix[0]]@N[ix[1]])>.99:
                continue
            p,u=estimate(list(ix))
            # Two image bearings per station constrain the projected line.
            dist=np.abs(np.sum(N*(p-C),axis=1))/np.maximum(.01,np.linalg.norm(p-C,axis=1))
            residual=dist+.4*np.abs(N@u)
            inliers=residual<.045
            rank=(int(inliers.sum()),-float(np.median(residual)))
            if rank>(best[0] if best else (0,0)):best=rank,inliers
        if not best or best[1].sum()<3:
            continue
        good=best[1];p,u=estimate(good)
        # Each line was marked from its physically higher station toward the floor.
        signs=[]
        for use,(f,im,coords) in zip(good,samples):
            if use:
                delta=im.cam_from_world()*np.array([p,p+u*.01])
                if delta[:,2].min()>.01:
                    uv=model.cameras[im.camera_id].img_from_cam(delta)
                    signs.append((uv[1]-uv[0])@(np.asarray(coords[0])-coords[1]))
        if not signs:continue
        if np.median(signs)<0:u=-u
        rows.append(dict(target=name,frame=samples[0][0],sfm_xyz=p.tolist(),axis_sfm=u.tolist(),
                         method="triangulated image centre-lines",frames=[f for use,(f,im,coords) in zip(good,samples) if use],
                         offered_frames=[f for f,_,_ in samples]))
    for name,stations in survey.get("point_observations",{}).items():
        samples=[(f,images[f],np.array(uv)) for f,uv in stations if f in images]
        if len(samples)<3:continue
        C=np.array([im.projection_center() for f,im,uv in samples])
        D=np.array([bearings(model,im,[uv],survey["image_size"])[0] for f,im,uv in samples])
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        P=np.eye(3)[None]-D[:,:,None]*D[:,None,:]
        def intersect(ids):
            return np.linalg.lstsq(P[ids].sum(0),np.einsum("nij,nj->i",P[ids],C[ids]),rcond=None)[0]
        def errors(x):
            return np.sqrt(np.sum(np.cross(x-C,D)**2,axis=1))/np.maximum(np.linalg.norm(x-C,axis=1),1e-8)
        best=None
        for i,j in itertools.combinations(range(len(D)),2):
            if D[i]@D[j]>.997:continue
            x=intersect([i,j]);e=errors(x)
            use=(e<.026)&(np.sum((x-C)*D,axis=1)>0)
            rank=(int(use.sum()),-float(np.median(e)))
            if not best or rank>best[0]:best=rank,use
        if best and best[1].sum()>=3:
            use=best[1];x=intersect(use)
            rows.append(dict(target=name,frame=samples[0][0],sfm_xyz=x.tolist(),method="multiview landmark rays",
                             frames=[f for ok,(f,im,uv) in zip(use,samples) if ok],
                             max_ray_angle_deg=float(np.degrees(np.arccos(np.clip(np.min(D[use]@D[use].T),-1,1))))))
    return rows
