"""Triangulate a horizontal rim from its image curves across several exposures; estimate the radius freely."""
import numpy as np
from scipy.optimize import least_squares
from conic import circle_error


def fit_rims(model,images,survey,records):
    normals=[]
    floor_labels=survey.get('horizontal_plane_labels',['walking_floor'])
    for f,name in sorted({(r['frame'],r['target']) for r in records if r['target'] in floor_labels}):
        group=[r for r in records if r['frame']==f and r['target']==name]
        if len(group)<6:continue
        q=np.array([r['sfm_xyz'] for r in group])
        _,sv,vt=np.linalg.svd(q-q.mean(axis=0),full_matrices=False)
        if sv[2]/sv[1]>.18:continue
        n=vt[-1]
        if n@(images[f].projection_center()-q.mean(axis=0))<0:n=-n
        normals.append(n)
    if not normals:
        normals=[np.asarray(r["axis_sfm"]) for r in records if "axis_sfm" in r]
    if not normals:return []
    ref=max(normals,key=lambda n:sum(n@m>.97 for m in normals))
    z=np.mean([n for n in normals if ref@n>.97],axis=0);z/=np.linalg.norm(z)
    x=np.cross(z,[0,0,1] if abs(z[2])<.8 else [1,0,0]);x/=np.linalg.norm(x)
    basis=np.array([x,np.cross(z,x),z])
    results=[]
    for name,groups in survey.get('rim_visits',{}).items():
        for frames in groups:
            centers=[];directions=[];exposures=[];focals=[]; axes_x=[]; axes_y=[]
            for f in frames:
                if f not in images:continue
                im=images[f];cam=model.cameras[im.camera_id]
                samples=[uv for g,t,points in survey['observations'] if g==f and t==name for uv in points]
                if not samples:continue
                xy=(np.array(samples)+.5)*[cam.width/survey['image_size'][0],cam.height/survey['image_size'][1]]
                rt=cam.cam_from_img(xy)
                rays=np.column_stack([rt,np.ones(len(rt))])@im.cam_from_world().rotation.matrix()@basis.T
                use=np.abs(rays[:,2])/np.linalg.norm(rays,axis=1)>.025
                axes=im.cam_from_world().rotation.matrix()@basis.T
                axes_x.extend([axes[0]]*int(use.sum())); axes_y.extend([axes[1]]*int(use.sum()))
                directions.extend(rays[use]);centers.extend([basis@im.projection_center()]*int(use.sum()))
                exposures.extend([f]*int(use.sum()));focals.extend([cam.params[0]*survey['image_size'][0]/cam.width]*int(use.sum()))
            if len(set(exposures))<2 or len(directions)<10:continue
            C=np.asarray(centers);D=np.asarray(directions);F=np.asarray(focals);ex=np.asarray(exposures)
            weights=np.array([max(1,np.sqrt(np.sum(ex==f)/10)) for f in ex])
            center_spread=np.linalg.norm(np.ptp(C,axis=0))
            if center_spread<1e-5:continue
            # Start with several independently scaled height hypotheses relative to observed camera travel.
            def intersections(h):
                depth=(h-C[:,2])/D[:,2]
                return C[:,:2]+depth[:,None]*D[:,:2],depth
            def distances(par):
                normal=np.r_[par[4:6],1.];normal/=np.linalg.norm(normal)
                dot=D@normal
                depth=((par[:3]-C)@normal)/np.where(abs(dot)>1e-8,dot,1e-8)
                err=circle_error(par[:3]-C,normal,np.exp(par[3]),D,axes_x,axes_y,F)
                return np.where(depth>.01,err,200+np.minimum(200,np.abs(depth)))
            solutions=[]
            for direction in [-1,1]:
                for multiple in [.12,.4,1.,2.5,6.,14.]:
                    h=np.median(C[:,2])+direction*multiple*center_spread
                    q,depth=intersections(h)
                    use=depth>.01
                    if np.sum(use)<.7*len(use):continue
                    v=q[use]
                    M=np.column_stack([2*v,np.ones(len(v))])
                    xx,yy,c=np.linalg.lstsq(M,np.sum(v*v,axis=1),rcond=None)[0]
                    rad=np.sqrt(max(1e-5,c+xx**2+yy**2))
                    par=np.r_[xx,yy,h,np.log(rad),0.,0.]
                    sol=least_squares(lambda p:np.r_[distances(p)/weights,20*p[4:6]],par,loss='soft_l1',f_scale=2.,
                                      max_nfev=120,bounds=([-np.inf]*3+[-14,-.25,-.25],[np.inf]*3+[14,.25,.25]))
                    solutions.append((np.median(np.abs(distances(sol.x)))+.1*np.mean(np.minimum(30,np.abs(distances(sol.x)))),sol))
            if not solutions:continue
            _,sol=min(solutions,key=lambda v:v[0])
            ctr=basis.T@sol.x[:3];radius=np.exp(sol.x[3]);err=np.abs(distances(sol.x))
            inlier=err<5.
            viewing=(C-sol.x[:3]);viewing/=np.maximum(np.linalg.norm(viewing,axis=1,keepdims=True),1e-7)
            angle=float(np.rad2deg(np.arccos(np.clip((viewing@viewing.T).min(),-1,1))))
            # Degenerate single-position fits through glass cannot set scale.
            cond=np.linalg.cond(sol.jac)
            if angle<3 or cond>3000 or np.mean(inlier)<.65 or not .02<radius/center_spread<30:continue
            key=name+'_center'
            survey['targets'][key]=dict(shape='point',center=survey['targets'][name]['center'],role=survey['targets'][name].get('role','align'))
            results.append(dict(frame=frames[0],target=key,sfm_xyz=ctr.tolist(),method='multi-view rim triangulation',
                                source_rim=name,frames=frames,normal_sfm=(basis.T@np.r_[sol.x[4:6],1.]/np.linalg.norm(np.r_[sol.x[4:6],1.])).tolist(),fit_radius_sfm=float(radius),
                                fitted_pixels=int(inlier.sum()),offered_pixels=len(err),ray_spread_deg=angle,
                                median_curve_error_px_960=float(np.median(err)),condition_number=float(cond)))
    return results
