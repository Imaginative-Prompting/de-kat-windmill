"""Rectify local De Kat reed samples in metric coordinates from the solved stage frames."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "tools/texture"))
from camera_match import cam_R_from_ypr, project_points
from rectify import rectify_pixels


def quad_at(camera, uv, extent, dims):
    yaw = math.radians(dims["octagon.rotation_deg"]["value"])
    profile = dims["octagon.thatch_profile"]["value"]
    c = np.array(camera["pos"])
    w,h = camera["width"],camera["height"]
    rot = cam_R_from_ypr(*camera["ypr"])
    focal = camera["f_mm"]
    ray = np.array([(uv[0]-0.5)*36/focal, -(uv[1]-0.5)*h/w*36/focal,-1]) @ rot
    hits = []
    for i in range(8):
        th = yaw + (i+0.5)*math.pi/4
        normal = np.array([math.cos(th),math.sin(th),0])
        right = np.array([-normal[1],normal[0],0])
        for (lo,r0),(hi,r1) in zip(profile,profile[1:]):
            taper = (r1-r0)/(hi-lo)*math.cos(math.pi/8)
            n = normal-np.array([0.,0.,taper])
            plane = r0*math.cos(math.pi/8)-lo*taper
            if n@ray >= -1e-8: continue
            distance = (plane-n@c)/(n@ray)
            p = c+ray*distance
            half = (r0+(p[2]-lo)*(r1-r0)/(hi-lo))*math.sin(math.pi/8)
            if distance>0 and lo<=p[2]<=hi and abs(p@right)<half:
                along = np.cross(n,right); along /= np.linalg.norm(along)
                pts = [p+extent[0]*u*right+extent[1]*v*along for u,v in [(-0.5,0.5),(0.5,0.5),(0.5,-0.5),(-0.5,-0.5)]]
                hits.append((distance,pts))
    if not hits: raise ValueError("Reference ray missed the measured tower")
    return project_points(np.array(min(hits,key=lambda t:t[0])[1]),c,rot,focal,w,h)[0]


def main():
    cams = json.loads((ROOT/"local/bake/cameras_coverage.json").read_text())
    cams.update(json.loads((ROOT/"local/bake/cameras_r6.json").read_text()))
    dims = json.loads((ROOT/"blender/dimensions.json").read_text())["dims"]
    public = ROOT/"app/public/textures/relief"
    public.mkdir(parents=True, exist_ok=True)
    # source centres on one face, away from trim, bindings, windows and tail.
    # Include only the material itself, including inside the bleed: the right
    # edge of the older west crop crossed the tower silhouette into bright sky.
    rects = [("st-2046-thatch",(0.65,0.27),(.58,.46)), ("st-2051-cap",(0.445,0.73),(.72,.54)),
             ("2052-t25",(.61,.16),(.48,.24)), ("st-2046-thatch",(.48,.047),(.36,.14))]
    atlas = Image.new("RGB",(512,2048))
    for i,(key,point,extent) in enumerate(rects):
        cam = cams[key]
        # Capture a bleed outside the physical repeat. Crossfade the opposing
        # edges through that overlap; mirroring makes stalks meet in V shapes.
        size, bleed = 512, 32
        full = size + 2*bleed
        quad = quad_at(cam,point,np.asarray(extent)*full/size,dims)
        source = np.array(Image.open(ROOT/cam["file_rel"]).convert("RGB"))
        sample = rectify_pixels(source,quad,(full,full)).astype(np.float32)
        centre = np.median(sample,axis=(0,1))
        if i==1:
            # Even a small sky wedge produces a light rim and dark halo on
            # every repeat after illumination correction. Check the native crop.
            sky = (sample[...,2]>170) & (sample[...,2]>sample[...,0]+5)
            if np.mean(sky)>0.001:
                raise ValueError(f"Upper reed sample crosses the sky ({np.mean(sky):.2%} of pixels).")
        target = [(89,110,86),(87,69,61),centre,centre][i]
        sample -= gaussian_filter(sample,(45 if i==0 else 65,45 if i==0 else 65,0))-target
        ramp = 0.5-0.5*np.cos(np.pi*(np.arange(2*bleed)+0.5)/(2*bleed))
        weight = np.ones(full)
        weight[:2*bleed], weight[-2*bleed:] = ramp, 1-ramp
        weights = weight[:,None]*weight[None,:]
        tile = np.zeros((size,size,3),dtype=np.float32)
        for yy in (0,size):
            for xx in (0,size):
                patch = sample[yy:yy+size,xx:xx+size]*weights[yy:yy+size,xx:xx+size,None]
                tile[:patch.shape[0],:patch.shape[1]] += patch
        tile = Image.fromarray(np.uint8(np.clip(tile,0,255)))
        atlas.paste(tile,(0,512*i))
        print(key,"quad_px",quad.round().astype(int).tolist(),"median_srgb",np.median(sample,axis=(0,1)).tolist(),flush=True)
    with tempfile.TemporaryDirectory(dir=public) as work:
        tmp=Path(work)
        atlas.save(tmp/"reed.png")
        subprocess.run(["basisu","-ktx2","-mipmap","-q","200","-max_threads","4","-file",str(tmp/"reed.png"),
                        "-output_file",str(tmp/"reed.ktx2")],check=True,stdout=subprocess.DEVNULL)
        subprocess.run(["basisu","-validate",str(tmp/"reed.ktx2")],check=True,stdout=subprocess.DEVNULL)
        (tmp/"reed.ktx2").replace(public/"reed.ktx2")


if __name__ == "__main__":
    main()
