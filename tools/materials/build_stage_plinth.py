"""Rectify the tarred kickboard and fit reflectance against the painted boards in the same shot."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from footage_calibration import ROOT, inverse_neutral, linear, paint_quad, rectify_pixels

# The calibrated mint face lies above the tar, on the same flat. Coordinates
# are from the 390 x 844 centre crop. The RGB references are unlit float means
# in review/r12-mat/bake-albedo/surface-linear-rgb.json on those same faces.
REFERENCES = [
    ("2052-t25", (238, 564), (.46,.47,.55,.50), [.450474,.766035,.385195]),
    ("st-2046-thatch", (196, 682), (.36,.652,.42,.679), [.318360,.717150,.370644]),
]
WIDTH, HEIGHT = 256, 64
WIDTH_M, HEIGHT_M = .38, .074

def srgb(linear_rgb):
    return np.uint8(np.rint(255*np.clip(np.where(linear_rgb<=.0031308,12.92*linear_rgb,
                                                   1.055*linear_rgb**(1/2.4)-.055),0,1)))

def maps():
    cams = json.loads((ROOT/"local/bake/cameras_coverage.json").read_text())
    cams.update(json.loads((ROOT/"local/bake/cameras_r6.json").read_text()))
    dims = json.loads((ROOT/"blender/dimensions.json").read_text())["dims"]
    samples, fits, records = [], [], []
    for key,(x,y),mint,paint in REFERENCES:
        cam = cams[key]
        centre=(.5+(x/390-.5)*(390/844)/(cam["width"]/cam["height"]), y/844)
        quad=paint_quad(cam,centre,dims,(WIDTH_M*1.125,HEIGHT_M),(7.105,7.225),.004,face_offset=0)
        with Image.open(ROOT/cam["file_rel"]) as image:
            image=ImageOps.exif_transpose(image).convert("RGB")
            tile=rectify_pixels(np.asarray(image),quad,(WIDTH+32,HEIGHT))
            portrait=ImageOps.fit(image,(1170,2532),method=Image.Resampling.LANCZOS)
            box=[round(v*(1170 if i%2==0 else 2532)) for i,v in enumerate(mint)]
            green=np.median(np.asarray(portrait.crop(box)),axis=(0,1))
        tar=np.median(tile,axis=(0,1))
        clean=(tile.max(axis=2)<140)&(np.ptp(tile.astype(float),axis=2)<32)
        if clean.mean()<.93:
            raise ValueError(f"{key} includes paint or flooring ({clean.mean():.2%} clean)")
        fit=inverse_neutral(tar)/inverse_neutral(green)*paint
        fits.append(fit)
        records.append(dict(pose=key,quad=quad.round(2).tolist(),tar_p50_srgb=tar.tolist(),
                            mint_p50_srgb=green.tolist(),mint_mean_linear_rgb=paint,
                            inferred_tar_linear_rgb=fit.tolist(),clean_fraction=float(clean.mean())))
        luma=linear(tile)@np.array([.2126,.7152,.0722])
        # Remove the photograph's broad illumination field and keep the
        # brush ridges and wood pores; bridge the join with real overlap.
        texture=np.clip(np.log((luma+.002)/(gaussian_filter(luma,(11,31))+.002)),-.30,.30)
        fade=np.linspace(0,1,32)[None,:]
        texture[:,:32]=texture[:,WIDTH:]*(1-fade)+texture[:,:32]*fade
        samples.append(texture[:,:WIDTH])
    weights=np.array([.2126,.7152,.0722])
    # The west face supplies the warm daylight chroma. Use both independent
    # mint-normalized estimates for the common diffuse luminance.
    target=fits[0]/(fits[0]@weights)*np.sqrt((fits[0]@weights)*(fits[1]@weights))
    field=np.concatenate([samples[0],samples[1]],axis=0)
    # Overlap adjoining rows over 6 mm to keep the wrap continuous.
    for join in (0,HEIGHT):
        left=field[(join-7)%len(field)].copy()
        for dy in range(-6,1):
            t=(dy+7)/8
            field[(join+dy)%len(field)]=(1-t)*left+t*field[join]
    variation=np.exp(field)
    color=target[None,None,:]*(variation/variation.mean())[:,:,None]
    h=np.clip(.00012+.00021*gaussian_filter(field,(.5,.8),mode="wrap"),0,.00024)
    dx=(np.roll(h,-1,axis=1)-np.roll(h,1,axis=1))/(2*WIDTH_M/WIDTH)
    dy=(np.roll(h,-1,axis=0)-np.roll(h,1,axis=0))/(2*HEIGHT_M/HEIGHT)
    normals=np.stack((-dx,dy,np.ones_like(h)),axis=-1)
    normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
    rough=np.clip(.65-.22*field,.57,.74)
    orm=np.stack((.93+.07*h/.00024,rough,h/.00024),axis=-1)
    meta=dict(tile_m=[WIDTH_M,2*HEIGHT_M],height_mm=.24,roughness=[.57,.74],color="#"+bytes(srgb(target)).hex(),
              mean_linear_rgb=target.tolist(),source=records)
    return color,normals,orm,meta

def main():
    base,normals,orm,meta=maps()
    dest=ROOT/"app/public/textures/plinth"
    if dest.resolve()!=dest:raise ValueError("Plinth output must be local to the lane")
    dest.mkdir(parents=True,exist_ok=True)
    meta["maps"]={}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp=Path(tmp)
        for tier,ratio in (("preview",4),("phone",1)):
            tier_maps={}
            for role,data in (("basecolor",base),("orm",orm),("normal",normals)):
                if role=="normal" and tier=="preview":continue
                h,w=data.shape[:2]
                filtered=data.reshape(h//ratio,ratio,w//ratio,ratio,3).mean(axis=(1,3))
                if role=="normal":
                    filtered=filtered/np.linalg.norm(filtered,axis=-1,keepdims=True)*.5+.5
                pixels=srgb(filtered) if role=="basecolor" else np.uint8(np.clip(filtered*255+.5,0,255))
                Image.fromarray(pixels).save(tmp/"map.png")
                name=f"{tier}-{role}.ktx2"
                flags=[] if role=="basecolor" else ["-linear","-mip_linear"]
                subprocess.run(["basisu","-ktx2","-mipmap","-q","220","-max_threads","4",*flags,
                                "-file",str(tmp/"map.png"),"-output_file",str(tmp/name)],check=True,stdout=subprocess.DEVNULL)
                subprocess.run(["basisu","-validate",str(tmp/name)],check=True,stdout=subprocess.DEVNULL)
                tier_maps[role]="textures/plinth/"+name
            meta["maps"][tier]=tier_maps
        meta["maps"]["1k"]=meta["maps"]["2k"]=meta["maps"]["phone"]
        (tmp/"index.json").write_text(json.dumps(meta,indent=2)+"\n")
        for p in [*sorted(tmp.glob("*.ktx2")),tmp/"index.json"]:p.replace(dest/p.name)
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    main()
