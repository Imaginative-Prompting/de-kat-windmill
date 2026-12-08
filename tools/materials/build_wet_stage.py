"""Rectify clean plank interiors from the stage footage into a metric rain-dark timber tile."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from footage_calibration import ROOT, cam_R_from_ypr, linear, project_points, rectify_pixels
from rectify import metric_rectangle

# Coordinates on 960 x 540 reference frames. Edges 0–1 follow the grain.
# The west boards show dark wet oak. The east boards give a second cut and
# earlywood structure, away from the brighter drainage joints and sail rigging.
PATCHES = [
    ('2042-f93', [(475, 332.62), (308.46, 520.04), (337.43, 529.9), (490.66, 335.01)]),
    ('2042-f93', [(668.43, 331.86), (706.62, 507.88), (731.52, 514.09), (680.28, 333.46)]),
    ('2051-f195', [(672.2, 354.69), (674.16, 491.62), (703.26, 497.07), (687.34, 355.67)]),
    ('2051-f195', [(609.44, 356.15), (557.06, 489), (577.52, 493.23), (620.91, 356.95)]),
    ('2051-f195', [(580.49, 358.52), (500.96, 493.35), (521.06, 497.94), (592.11, 359.41)]),
    ('2052-t25', [(88, 390), (650, 446), (649, 471), (89, 411)]),
    ('2051-f195', [(567.24, 347.96), (455.95, 496.44), (472.32, 500.54), (576.35, 348.59)]),
    ('2051-f195', [(540, 344), (358, 526), (388, 526), (555, 344)]),
    ('2051-f195', [(699, 342), (738, 527), (771, 528), (711, 342)]),
    ('2051-f195', [(730, 345), (795, 521), (818, 527), (741, 345)]),
]
TARGET = np.array([.143,.093,.067])  # 1.76–1.78 × v2's in-frame means
SIZE = 1024
SPAN = 2.0  # TEXCOORD_2 tile size on part:stage, in metres


def sample_patch(cam, quad):
    xy = np.array(quad, dtype=float)*[cam["width"]/960, cam["height"]/540]
    origin = np.array(cam["pos"])
    rotation = cam_R_from_ypr(*cam["ypr"])
    focal_px = cam["width"]*cam["f_mm"]/36
    rays = np.column_stack(((xy[:,0]-cam["width"]/2)/focal_px,
                            (cam["height"]/2-xy[:,1])/focal_px, -np.ones(4))) @ rotation
    assert np.all(rays[:,2] < 0)
    world = origin + rays*((7.10-origin[2])/rays[:,2,None])
    rect, (w, h) = metric_rectangle(world)
    px, _ = project_points(rect, origin, rotation, cam["f_mm"], cam["width"], cam["height"])
    with Image.open(ROOT/cam["file_rel"]) as photo:
        patch = linear(rectify_pixels(np.asarray(photo.convert("RGB")), px,
                                      (max(32,round(800*w)),max(16,round(800*h)))))
    luma = patch @ np.array([.2126,.7152,.0722])
    # A joint is both much darker than its neighbourhood and long. Test the
    # original radiance before removing the sky gradient or bounding contrast.
    dark = luma < .42 * gaussian_filter(luma, 10)
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype('uint8'))
    lengths = [max(box[2]*w/luma.shape[1], box[3]*h/luma.shape[0])
               for box in stats[1:] if box[4] >= 16]
    longest = float(max(lengths, default=0))
    if longest > .045:
        raise ValueError(f"{cam['file_rel']}: {longest:.3f} m dark line in plank interior")
    # Remove the lighting gradient using the same grain extraction as v3.
    log_y = np.log(np.maximum(luma,.006))
    flat = log_y-gaussian_filter(log_y,(max(3,.20*len(luma)),max(8,.20*luma.shape[1])))
    wood = np.clip(gaussian_filter(flat,(.65,2.0)), -.34,.34)
    return wood,w,h,dict(frame=cam["file_rel"],quad_px=px.round(2).tolist(),physical_m=[w,h],
                         longest_dark_feature_m=longest)


def feather(distance, width):
    t = np.clip(distance / width, 0, 1)
    return t*t*(3-2*t)


def grain_tile(samples, size):
    """Translate unscaled source interiors into a periodic 2 m tile."""
    seed = 120405
    rng = np.random.default_rng(seed)
    # One 2 m unbroken photographed run per band. Each donor appears once.
    # The packed 2 by 1 m tile keeps both axes at the same sampling density.
    x_axis = (np.arange(size)+.5)*SPAN/size
    y_axis = (np.arange(size//2)+.5)*SPAN/size
    field = np.zeros((size//2,size))
    weights = np.zeros_like(field)
    layout = []
    padx, pady, guard = .014, .005, .002
    order = rng.permutation(len(samples))
    heights = np.array([samples[i][2]-2*(pady+guard) for i in order])
    if heights.sum() < 1 or heights.min() <= 0:
        raise ValueError('Insufficient continuous plank width for a 1 m swatch')
    heights /= heights.sum()
    y = 0.
    for donor, height in zip(order, heights):
        pixels, w, h, _ = samples[donor]
        sy = rng.uniform(pady+guard,h-height-pady-guard)
        # Select the best matching pair of cross-sections 2 m apart in this
        # single interior. No reflected, rescaled or short repeated patches.
        sx_candidates = np.linspace(padx+guard,w-SPAN-padx-guard,45)
        if sx_candidates[-1] < sx_candidates[0]:
            raise ValueError(f'Source {donor} is shorter than a full plank repeat')
        vy = np.linspace(sy,sy+height,30)*pixels.shape[0]/h-.5
        ux = sx_candidates*pixels.shape[1]/w-.5
        coords = np.broadcast_arrays(vy[:,None], ux[None,:])
        left = map_coordinates(pixels, coords, order=1, prefilter=False)
        right = map_coordinates(pixels, [coords[0],coords[1]+SPAN*pixels.shape[1]/w],
                                order=1,prefilter=False)
        sx = sx_candidates[np.argmin(np.mean((left-right)**2,axis=0))]
        x = rng.uniform(0, SPAN)
        dx = (x_axis-x+padx) % SPAN-padx
        dy = (y_axis-y+pady) % 1-pady
        iy = np.flatnonzero(dy < height+pady)
        dy = dy[iy]
        v = (sy+dy)*pixels.shape[0]/h-.5
        def translated(distance):
            u = (sx+distance)*pixels.shape[1]/w-.5
            return map_coordinates(pixels,np.broadcast_arrays(v[:,None],u[None,:]),
                                   order=1,prefilter=False)
        grain = translated(dx)
        overlap = dx < padx
        end_weight = 1-feather(dx[overlap]+padx,2*padx)
        grain[:,overlap] += (translated(SPAN+dx[overlap])-grain[:,overlap])*end_weight
        wy = feather(dy+pady,2*pady)*feather(height+pady-dy,2*pady)
        field[iy] += grain*wy[:,None]
        weights[iy] += wy[:,None]
        layout.append(dict(source=int(donor), destination_m=[x,y], source_m=[sx,sy],
                           size_m=[SPAN,height]))
        y += height
    if not np.allclose(weights, 1, atol=1e-7):
        raise ValueError(f"Incomplete grain tile, weight range {weights.min()} – {weights.max()}")
    return field/weights, dict(seed=seed, span_m=[SPAN,1.0], source_axes=[[1,0],[0,1]],
                               seam_half_width_m=[padx,pady], placements=layout)


def timber(size=SIZE):
    cameras = json.loads((ROOT/'local/bake/cameras_coverage.json').read_text())
    cameras.update(json.loads((ROOT/'local/bake/cameras_r6.json').read_text()))
    samples = [sample_patch(cameras[k],q) for k,q in PATCHES]
    grain, layout = grain_tile(samples, size)
    value=np.exp(1.35*grain)
    color=value[...,None]/value.mean()*TARGET
    assert np.all(color.max(axis=(0,1))<=.25), color.max(axis=(0,1))
    # Physical shallow pores underneath the independent, smooth rain film.
    h_mm=np.clip(.20+.47*grain,0,.40)
    dx=(np.roll(h_mm,-1,1)-np.roll(h_mm,1,1))*size/(2000*SPAN)
    dy=(np.roll(h_mm,-1,0)-np.roll(h_mm,1,0))*size/(2000*SPAN)
    normals=np.stack((-dx,dy,np.ones_like(dx)),axis=-1)
    orm=np.stack((np.clip(.98+.08*grain,.94,1),np.clip(.45-.17*grain,.36,.53),h_mm/.40),axis=-1)
    return color,normals,orm,[r[3] for r in samples],layout


def srgb(c):
    return np.where(c<=.0031308,c*12.92,1.055*c**(1/2.4)-.055)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-dir',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path,required=True)
    args=parser.parse_args()
    dest=args.public_dir.absolute()/'textures/wet-stage'
    if dest.resolve()!=dest or ROOT not in dest.parents:raise ValueError(dest)
    dest.mkdir(exist_ok=True,parents=True)
    evidence=args.evidence_dir.resolve()
    if ROOT not in evidence.parents:raise ValueError(evidence)
    evidence.mkdir(exist_ok=True,parents=True)
    color,normals,orm,refs,layout=timber()
    diffuse=evidence/'wet-timber-srgb.png'
    Image.fromarray(np.uint8(np.clip(srgb(color)*255+.5,0,255))).save(diffuse)
    (evidence/'grain-layout.json').write_text(json.dumps(dict(sources=refs,**layout),indent=2)+'\n')
    tiers={}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp=Path(tmp)
        for tier,limit in [('preview',128),('phone',1024)]:
            maps={}
            for role,field in [('basecolor',color),('orm',orm),('normal',normals)]:
                if role=='normal' and tier=='preview':continue
                size=min(limit,512) if role!='basecolor' else limit
                d=SIZE//size
                pixels=field.reshape(size//2,d,size,d,3).mean(axis=(1,3))
                if role=='normal':pixels=pixels/np.linalg.norm(pixels,axis=2,keepdims=True)*.5+.5
                if role=='basecolor':pixels=srgb(pixels)
                Image.fromarray(np.uint8(np.clip(pixels*255+.5,0,255))).save(tmp/'tile.png')
                name=f'grain-{tier}-{role}.ktx2'
                extra=[] if role=='basecolor' else ['-linear','-mip_linear']
                subprocess.run(['basisu','-ktx2','-mipmap','-q','210','-max_threads','4',*extra,
                                '-file',str(tmp/'tile.png'),'-output_file',str(tmp/name)],check=True,stdout=subprocess.DEVNULL)
                subprocess.run(['basisu','-validate',str(tmp/name)],check=True,stdout=subprocess.DEVNULL)
                (tmp/name).replace(dest/name)
                maps[role]='textures/wet-stage/'+name
            tiers[tier]=maps
    tiers['1k']=tiers['2k']=tiers['phone']
    profile=dict(maps=tiers,mean_linear_rgb=color.mean(axis=(0,1)).round(6).tolist(),
                 max_linear_rgb=color.max(axis=(0,1)).round(6).tolist(),source=refs)
    index=dict(color='#'+bytes(np.uint8(255*srgb(TARGET)+.5)).hex(),plankGrain=True,plankSizeM=[SPAN,1.0],
               clearcoat=.85,clearcoatRoughness=.075,clearcoatIor=1.333,roughness=[.36,.53],orm_height_mm=.40,
               profiles={'timber':profile,'projection':profile})
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    bake=dict(variants=['exterior-projected/stage-deck','ext-stage-deck/chevron-wet'],
              uv='UVMap_Grain (TEXCOORD_2); multiply UV by [1,2], then add the plank U offset',
              plank_uv_offsets=str(evidence/'planks.json'), diffuse_srgb=str(diffuse),
              diffuse_sha256=digest(diffuse), linear_mean=profile['mean_linear_rgb'],
              linear_peak=profile['max_linear_rgb'], roughness=index['roughness'],
              height_mm=index['orm_height_mm'], coat_weight=index['clearcoat'],
              coat_roughness=index['clearcoatRoughness'], water_ior=index['clearcoatIor'],
              phone_maps={k:{'path':str(dest/Path(v).name),'sha256':digest(dest/Path(v).name)}
                          for k,v in tiers['phone'].items()})
    (evidence/'bake-material.json').write_text(json.dumps(bake,indent=2)+'\n')
    (dest/'index.json').write_text(json.dumps(index,indent=2)+'\n')


if __name__=='__main__':main()
