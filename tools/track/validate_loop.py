"""Independently refit the chalk rim in held-out frames and score its projection against their edge picks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from decode import TRACK,write_json
from rims import fit_rims
from rim_validation import independent_centers


def validate(clip,stage):
    root=TRACK/clip
    survey=json.loads(Path(__file__).with_name(clip+'-rim-checks.json').read_text())
    report=json.loads((root/f'alignment-{stage}.json').read_text())['0']
    a=report['alignment']
    model=pc.Reconstruction(root/stage/'0')
    ims={int(i.name[1:-4]):i for i in model.images.values() if i.has_pose}
    test=fit_rims(model,ims,survey,a['points'])
    target=survey['targets']['chalk_lip']
    theta=np.linspace(0,2*np.pi,3000,endpoint=False)
    circle=np.array(target['center'])+target['radius']*np.column_stack([np.cos(theta),np.sin(theta),np.zeros(len(theta))])
    raw=(circle-np.array(a['translation']))@np.array(a['rotation'])/a['scale']
    pixel=[]
    for f,name,clicks in survey['observations']:
        im=ims[f];cam=model.cameras[im.camera_id];depth=im.cam_from_world()*raw
        visible=(depth[:,2]>.02)&(np.linalg.norm(depth[:,:2],axis=1)<2.3*depth[:,2])
        if visible.any():
            uv=cam.img_from_cam(depth[visible])*[960/cam.width,540/cam.height]-.5
            err=cKDTree(uv).query(clicks)[0]
            pixel.append(dict(frame=f,edge_samples=len(clicks),median_px_1080p=float(2*np.median(err)),p90_px_1080p=float(2*np.percentile(err,90))))
    def compare(refs):
        results=[]
        for i,n in enumerate(refs):
            for m in refs[i+1:]:
                d=a['scale']*np.linalg.norm(np.array(n['sfm_xyz'])-m['sfm_xyz'])
                results.append(dict(visit1=n['frames'],visit2=m['frames'],separation_cm=float(d*100),
                                    radius_difference_cm=float(100*a['scale']*abs(n['fit_radius_sfm']-m['fit_radius_sfm']))))
        return results
    training=[r for r in a['points'] if r.get('source_rim')=='chalk_lip']
    common=independent_centers(model,ims,survey,test,a["scale"])
    checks=dict(invariant_shape_check=common,training=compare(training),held_out=compare(test),held_out_fits=test,held_out_model_reprojection=pixel)
    write_json(root/f'cross-visit-{stage}.json',checks)
    print('training',checks['training'],'held out',checks['held_out'],'model 1080p',[(v['frame'],round(v['median_px_1080p'],1)) for v in pixel],flush=True)
    return checks


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip');p.add_argument('stage')
    a=p.parse_args();validate(a.clip,a.stage)
