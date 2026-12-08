"""Cross-check gear camera orientations, native landmark pixels and static two-view geometry."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from align import camera_rotation
from decode import TRACK


def held_frame_survey(survey, frame):
    keep=lambda rows:[row for row in rows if row[0]!=frame]
    return dict(survey,targets=dict(survey["targets"]),observations=keep(survey["observations"]),
                regions=keep(survey["regions"]),
                point_observations={name:keep(rows) for name,rows in survey["point_observations"].items()},
                axis_observations={name:keep(rows) for name,rows in survey["axis_observations"].items()},
                rim_visits={name:[[f for f in group if f!=frame] for group in groups]
                            for name,groups in survey["rim_visits"].items()})


def pair_error(x, y, rotation_a, rotation_b, center_a, center_b, focal):
    relative=rotation_b@rotation_a.T
    essential=np.cross(rotation_b@(center_a-center_b),relative,axis=0)
    left=x@essential.T
    right=y@essential
    return focal*np.abs(np.sum(y*left,axis=1))/np.sqrt(np.maximum(1e-15,
            np.sum(left[:,:2]**2+right[:,:2]**2,axis=1)))


def epipolar(images,cam,anchors,config):
    """Sampson distance in ideal 1080p pixels for matching static image tracks."""
    by_id={r["id"]:r for r in anchors}
    result=[]
    for first,second in config["epipolar_pairs"]:
        a,b=by_id[first],by_id[second]
        im,jm=images[a["frame"]],images[b["frame"]]
        maps=[{o.point3D_id:o.xy for o in s.get_observation_points2D()} for s in (im,jm)]
        shared=sorted(maps[0].keys()&maps[1].keys())
        if len(shared)<8:continue
        x,y=[np.c_[cam.cam_from_img(np.asarray([table[k] for k in shared])),np.ones(len(shared))] for table in maps]
        sfm=pair_error(x,y,im.cam_from_world().rotation.matrix(),jm.cam_from_world().rotation.matrix(),
                       im.projection_center(),jm.projection_center(),cam.params[0])
        ext=pair_error(x,y,camera_rotation(a["ypr"]),camera_rotation(b["ypr"]),
                       np.asarray(a["pos"]),np.asarray(b["pos"]),cam.params[0])
        result.append(dict(frames=[a["frame"],b["frame"]],shared_tracks=len(shared),
                    sfm_median_px=float(np.median(sfm)),sfm_p90_px=float(np.percentile(sfm,90)),
                    anchor_median_px=float(np.median(ext)),anchor_p90_px=float(np.percentile(ext,90))))
    return result


def plumb(image,cam):
    """Estimate the vertical vanishing direction from independent long straight edges."""
    gray=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
    width,height=960,540
    gray=cv2.resize(gray,(width,height),interpolation=cv2.INTER_AREA)
    detection=cv2.createLineSegmentDetector().detect(gray)[0]
    if detection is None:return None
    lines=detection.reshape(-1,4);delta=lines[:,:2]-lines[:,2:]
    lengths=np.linalg.norm(delta,axis=1)
    angle=(np.rad2deg(np.arctan2(delta[:,0],delta[:,1]))+90)%180-90
    use=(lengths>28)&(np.abs(angle)<40)
    if use.sum()<20:return None
    lines=lines[use]
    rays=cam.cam_from_img((lines.reshape(-1,2)+.5)*[cam.width/width,cam.height/height]).reshape(-1,2,2)
    mids=rays.mean(axis=1)
    segment=rays[:,0]-rays[:,1]
    segment/=np.linalg.norm(segment,axis=1,keepdims=True)
    weight=np.minimum(lengths[use],130)
    def errors(x):
        direction=np.array([x[0],-1.])-mids*x[1]
        direction/=np.linalg.norm(direction,axis=1,keepdims=True)
        return segment[:,0]*direction[:,1]-segment[:,1]*direction[:,0]
    best=None
    for roll in np.arange(-.55,.51,.055):
        for pitch in np.arange(-1.4,.56,.085):
            err=errors([roll,pitch]);score=np.sum(weight*np.maximum(0,1-(err/.035)**2))
            if best is None or score>best[0]:best=score,[roll,pitch],np.abs(err)<.035
    _,start,inliers=best
    if inliers.sum()<20 or np.ptp(mids[inliers,0])<.65:return None
    fit=least_squares(lambda x:errors(x)[inliers]*np.sqrt(weight[inliers]),start)
    up=np.array([fit.x[0],-1.,fit.x[1]])
    return up/np.linalg.norm(up),int(inliers.sum())


def orientation_constraints(model,images,anchors,cfg):
    by_id={row["id"]:row for row in anchors}
    priors=[by_id[k] for k in cfg["fit"]]
    hold=by_id[cfg["holdout"]]["frame"]
    if hold in [p["frame"] for p in priors] or hold in cfg["plumb_frames"]:
        raise ValueError("The validation exposure entered calibration")
    cam,=model.cameras.values()
    measured=[];gears=[];centers=[];reference_centers=[]
    for a in priors:
        im=images[a["frame"]]
        measured.append(camera_rotation(a["ypr"]).T@im.cam_from_world().rotation.matrix())
        centers.append(im.projection_center())
        reference_centers.append(a["pos"])
        for label,xyz,uv in cfg["gear_points"].get(str(a["frame"]),[]):
            gears.append((a["frame"],label,np.asarray(xyz),
                         np.asarray(uv)*[cam.width,cam.height]/cfg["image_size"],
                         im.cam_from_world().rotation.matrix(),im.projection_center()))
    cv2.setNumThreads(2)
    gravity=[]
    for f in cfg["plumb_frames"]:
        im=images[f]
        hit=plumb(TRACK/"2052"/"frames"/im.name,cam)
        if hit is not None:
            normal,count=hit
            gravity.append((f,im.cam_from_world().rotation.matrix().T@normal,count))
    normals=np.array([v for f,v,n in gravity])
    consensus=normals[np.argmax((normals@normals.T>np.cos(np.deg2rad(4))).sum(axis=1))]
    good=normals@consensus>np.cos(np.deg2rad(6))
    if good.sum()<5:raise ValueError("Too few independent photographed verticals")
    up=np.median(normals[good],axis=0);up/=np.linalg.norm(up)
    def camera_errors(s,R,t):
        return np.array([Rotation.from_matrix(v@R.T).as_rotvec() for v in measured])
    def gear_errors(s,R,t):
        out=[]
        for _,label,xyz,uv,r,c in gears:
            loc=r@((xyz-t)@R/s-c)
            if label=="upright shaft" and xyz[2]<cfg["modeled_shaft_foot_z"]:
                # The source picked the physical centre-line below the modeled foot.
                # Its lateral coordinate is observable, its nominal height is unusable.
                direction=r@R[2]
                line=np.cross(loc,direction)
                bearing=np.r_[cam.cam_from_img(uv),1.]
                residual=cam.params[0]*(line@bearing)/max(np.linalg.norm(line[:2]),1e-12)
                out.append([residual,0.])
            else:
                out.append(cam.img_from_cam(loc)-uv)
        return np.array(out)
    def residual(s,R,t):
        rot=camera_errors(s,R,t)
        # Orientations have different multi-view consistency. Bound the contribution
        # of each complete camera, irrespective of its direction in rotation space.
        lengths=np.linalg.norm(rot,axis=1)/np.deg2rad(cfg["orientation_sigma_deg"])
        group=np.sqrt(np.log1p(lengths**2))/np.maximum(lengths,1e-12)
        positions=(s*np.asarray(centers)@R.T+t-reference_centers)/cfg["position_sigma_m"]
        length=np.linalg.norm(positions,axis=1,keepdims=True)
        position_weight=np.sqrt(np.log1p(length**2))/np.maximum(length,1e-12)
        return np.r_[((rot*group[:,None])/np.deg2rad(cfg["orientation_sigma_deg"])).ravel(),
                (positions*position_weight).ravel(),
                (gear_errors(s,R,t)/cfg["gear_sigma_px"]).ravel(),
                (R@up-[0.,0.,1.])*np.sqrt(good.sum())/np.deg2rad(cfg["gravity_sigma_deg"])]
    def report(s,R,t):
        re=camera_errors(s,R,t);ge=gear_errors(s,R,t)
        a=by_id[cfg["holdout"]]
        im=images[hold]
        reference=camera_rotation(a["ypr"])
        current=im.cam_from_world().rotation.matrix()@R.T
        axis=np.array([[0.,0.,4.75],[0.,0.,5.15]])
        depth=im.cam_from_world()*((axis-t)@R/s)
        delta=np.diff(cam.img_from_cam(depth),axis=0)[0]
        validation=dict(frame=hold,anchor_id=a["id"],excluded_from_fit=True,
            position_disagreement_cm=float(100*np.linalg.norm(s*R@im.projection_center()+t-a["pos"])),
            orientation_disagreement_deg=float(np.rad2deg(Rotation.from_matrix(reference@current.T).magnitude())),
            projected_shaft_tilt_deg=float(np.rad2deg(np.arctan2(delta[0],-delta[1]))),
            photo_shaft_tilt_deg=cfg["holdout_photo_tilt_deg"])
        return dict(orientation_priors=[dict(id=a["id"],frame=a["frame"],residual_deg=float(np.rad2deg(np.linalg.norm(v))))
                         for a,v in zip(priors,re)],gear_points=[dict(frame=f,target=label,residual_px_1080p=float(np.linalg.norm(e)),
                         constraint="axis only" if label=="upright shaft" and xyz[2]<cfg["modeled_shaft_foot_z"] else "point")
                         for (f,label,xyz,*_),e in zip(gears,ge)],held_out_id=cfg["holdout"],held_out_frame=hold,
                    plumb_frames=[dict(frame=f,lines=n,in_consensus=bool(ok)) for (f,_,n),ok in zip(gravity,good)],
                    plumb_consensus_residual_deg=float(np.rad2deg(np.arccos(np.clip((R@up)[2],-1,1)))),
                    held_out_validation=validation,comparison=cfg["comparison"],
                    epipolar_checks=epipolar(images,cam,anchors,cfg),
                    conflict_evidence="review/audit/2052-drive-shared-features.jpg",
                    epipolar_metric="Sampson distance on undistorted common sparse tracks, in pixels at 1920x1080")
    return residual,report
