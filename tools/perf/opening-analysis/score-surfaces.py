"""Rescore the exact preselected blocks and mask with one texture group changed."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"app/tools/opening-proof"))
from appearance import lab, measures
reference,run=map(Path,sys.argv[1:])
locations=json.loads((reference/"crop-locations.json").read_text())
rows=[]
for id in ("water","runners-open"):
    d=next((reference.parent/"roof-v6-comparison/colour-1024").glob("*/"+id))
    final=lab(d/"final-native.png")
    for f in sorted(run.glob(id+"-*.png")):
        first=lab(f)
        for loc in [r for r in locations if r["track"]==id]:
            if "region" in loc:
                mask=next((d/"masks").glob("*-mask-"+loc["region"]+".png"))
                s=np.asarray(Image.open(mask).convert("L"))>200
            else:
                x,y,x1,y1=loc["block"];s=np.s_[y:y1,x:x1]
            a,b=first[s],final[s]
            rows.append({"track":id,"case":f.stem[len(id)+1:],"where":loc.get("region",loc.get("block")),
                         **measures(abs(a[...,0]-b[...,0]),deltaE_ciede2000(a,b))})
(run/"scores.json").write_text(json.dumps(rows,indent=2)+"\n")
