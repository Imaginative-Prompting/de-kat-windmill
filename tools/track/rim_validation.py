"""Measure revisit drift with independent centres and the invariant physical shape of one rim."""
import numpy as np
from scipy.optimize import least_squares

from conic import circle_error


def independent_centers(model, images, survey, free_fits, world_scale):
    if not free_fits:
        return None
    groups = survey["rim_visits"]["chalk_lip"]
    group_for = {f: i for i, frames in enumerate(groups) for f in frames}
    if len(group_for) != sum(map(len, groups)):
        raise ValueError("A check frame occurs in multiple visits")
    origin = np.median([r["sfm_xyz"] for r in free_fits], axis=0)
    up = np.mean([r["normal_sfm"] for r in free_fits], axis=0)
    up /= np.linalg.norm(up)
    ex = np.cross(up, [1., 0., 0.]); ex /= np.linalg.norm(ex)
    ey = np.cross(up, ex)
    radii = [r["fit_radius_sfm"] for r in free_fits]
    centers = [next((r["sfm_xyz"] for r in free_fits if r["frames"]==frames), origin) for frames in groups]
    views = []
    for f, name, clicks in survey["observations"]:
        if name != "chalk_lip" or f not in group_for or f not in images:
            continue
        im = images[f]; cam = model.cameras[im.camera_id]
        zoom = cam.width / survey["image_size"][0]
        xy = cam.cam_from_img((np.asarray(clicks)+.5)*zoom)
        axes = im.cam_from_world().rotation.matrix()
        rays = np.column_stack([xy, np.ones(len(xy))]) @ axes
        views.append((f,group_for[f],im.projection_center(),rays,axes,cam.params[0]/zoom))
    p0 = np.r_[np.ravel(centers), 0., 0., np.log(np.median(radii))]
    def fit(start, skip=None):
        def residual(p):
            n=up+p[-3]*ex+p[-2]*ey; n/=np.linalg.norm(n)
            c=p[:-3].reshape(-1,3); radius=np.exp(p[-1])
            return np.concatenate([circle_error(c[k]-C,n,radius,d,A[0],A[1],focal)/np.sqrt(len(d)/10)
                                   for frame,k,C,d,A,focal in views if frame!=skip])
        result=least_squares(residual,start,loss="soft_l1",f_scale=2.,max_nfev=160)
        return result.x
    p=fit(p0)
    c=p[:-3].reshape(-1,3)
    pairs=[(i,j) for i in range(len(c)) for j in range(i+1,len(c))]
    scale=100*world_scale
    held=[]
    for f in group_for:
        v=fit(p,f)[:-3].reshape(-1,3)
        held.append([np.linalg.norm(v[i]-v[j])*scale for i,j in pairs])
    loo=np.asarray(held)
    return dict(method="One freely estimated radius and normal across check images. A separate unconstrained centre for each visit. No world points or camera anchors enter.",
                radius_m=float(np.exp(p[-1])*world_scale),frames=groups,
                centers_sfm=c.tolist(),pairs=[dict(first=groups[i],second=groups[j],
                distance_cm=float(np.linalg.norm(c[i]-c[j])*scale),
                leave_one_frame_out_cm=[float(loo[:,k].min()),float(loo[:,k].max())]) for k,(i,j) in enumerate(pairs)])
