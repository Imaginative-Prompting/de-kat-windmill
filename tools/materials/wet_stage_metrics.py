"""Measure wet-stage masks and view-angle strata on paired, exposure-locked phone captures."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps
from scipy.spatial.transform import Rotation
from footage_calibration import inverse_neutral

base,wet = map(Path, sys.argv[1:])
rows=json.loads((wet/"proof.json").read_text())
metrics={}
deckPixels=0
deckSums=np.zeros(3)
for row in rows:
    key=row["id"]
    shot=Image.open(row["app"]).convert("RGB")
    mask=np.asarray(Image.open(row["regions"]["deck"]).convert("L").resize(shot.size,Image.Resampling.NEAREST))>128
    if np.count_nonzero(mask)<256: raise ValueError(f"Missing deck pixels in {key}")
    photo=ImageOps.fit(ImageOps.exif_transpose(Image.open(row["frame"])).convert("RGB"),shot.size,method=Image.Resampling.LANCZOS)
    before=Image.open(base/(key+"-app.png")).convert("RGB")
    off=Image.open(wet/(key+"-coat-off.png")).convert("RGB")
    values={k:np.asarray(v)[mask].astype(np.float32) for k,v in [("photo",photo),("old",before),("coat_on",shot),("coat_off",off)]}
    diff=np.max(np.abs(values["coat_on"]-values["coat_off"]),axis=1)
    albedo=json.loads((wet/(key+"-albedo.json")).read_text())["means"]["exterior-projected/stage-deck"]
    deckSums+=np.asarray(albedo["mean_linear_rgb"])*albedo["pixels"]
    deckPixels+=albedo["pixels"]
    metrics[key]=dict(mask_pixels=int(mask.sum()),mean_linear_rgb=albedo["mean_linear_rgb"],
                      deck_p10_p50_p90_rgb={name:np.percentile(v,[10,50,90],axis=0).round().astype(int).tolist() for name,v in values.items()},
                      deck_p98_display_luma={name:round(float(np.percentile(v @ [.2126,.7152,.0722],98)/255),4)
                                             for name,v in values.items()},
                      coat_only_changed_pct_above_3=round(float((diff>3).mean())*100,3),
                      coat_only_p50_p90_p99_rgb_delta=np.percentile(diff,[50,90,99]).round(2).tolist())
metrics["weighted_linear_rgb"]=(deckSums/deckPixels).round(5).tolist()
if max(metrics[r["id"]]["coat_only_p50_p90_p99_rgb_delta"][-1] for r in rows)<2:
    raise ValueError("No measured sky reflection on the deck at any of the held poses")
(wet/"comparisons/wet-deck.json").write_text(json.dumps(metrics,indent=2)+"\n")

report={}
for row in json.loads((wet/"proof.json").read_text()):
    view=row["capture"]["held"]
    with Image.open(row["app"]) as render:
        width,height=render.size
        x=np.arange(width)[None,:]+.5
        y=np.arange(height)[:,None]+.5
        dx=(x*2/width-1)/view["projection"][0]
        dy=(1-y*2/height)/view["projection"][5]
        up=Rotation.from_quat(view["quaternion"]).as_matrix()[1,:]
        cos=-(up[0]*dx+up[1]*dy-up[2])/np.sqrt(dx*dx+dy*dy+1)
        surface=np.asarray(Image.open(row["regions"]["deck"]).convert("L").resize(render.size,Image.Resampling.NEAREST))>128
        film=np.asarray(render.convert("RGB"))
        wood=np.asarray(Image.open(wet/(row["id"]+"-coat-off.png")).convert("RGB"))
        photo=np.asarray(ImageOps.fit(ImageOps.exif_transpose(Image.open(row["frame"])).convert("RGB"),render.size,method=Image.Resampling.LANCZOS))
        strata={}
        for label,lo,hi in [("grazing",0,.30),("oblique",.30,.50),("steeper",.50,1.001)]:
            take=surface & (cos>=lo) & (cos<hi)
            if take.sum()<512:continue
            strata[label]=dict(pixels=int(take.sum()),cosine=float(np.median(cos[take])),
                               rgb_p50={k:np.median(v[take],axis=0).astype(int).tolist() for k,v in [("photo",photo),("wet",film),("coat_off",wood)]})
        for values in strata.values():
            channels = values["rgb_p50"]
            Y = np.array([.2126,.7152,.0722])
            values["remaining_scene_radiance_ratio"] = round(float((inverse_neutral(channels["photo"]) @ Y) /
                                                                   (inverse_neutral(channels["wet"]) @ Y)),3)
        report[row["id"]]=strata
(wet/"comparisons"/"view-angle.json").write_text(json.dumps(report,indent=2)+"\n")
