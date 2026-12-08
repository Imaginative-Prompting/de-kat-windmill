"""Compare the displayed phone frame in CIELAB after a six-device-pixel Gaussian."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, xyz2lab

SIZE = (1170, 2532)
SIGMA = 6
BLOCK = 32
MATRIX = np.array([[.4124564, .3575761, .1804375],
                   [.2126729, .7151522, .0721750],
                   [.0193339, .1191920, .9503041]], dtype=np.float32)

def lab(file):
    rgb = np.asarray(Image.open(file).convert("RGB"))
    rgb = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    blurred = cv2.GaussianBlur(linear, (0, 0), SIGMA, borderType=cv2.BORDER_REPLICATE)
    return xyz2lab(blurred @ MATRIX.T, illuminant="D65", observer="2")

def measures(dl, de):
    return {"pixels": dl.size, "meanAbsL": float(dl.mean()),
            "de2000p95": float(np.quantile(de, .95, method="higher"))}

def worst(records):
    return {metric: {"name": name, "value": records[name][metric]} for metric in ("meanAbsL","de2000p95")
            for name in [max(records, key=lambda k:records[k][metric])]}

if __name__ == "__main__":
    folder=Path(sys.argv[1])
    reference=Path(sys.argv[2]) if len(sys.argv)>2 else folder
    if reference != folder:
        with Image.open(folder/"first-native.png") as image:
            image.convert("RGB").resize((390,844), Image.Resampling.LANCZOS).save(folder/"first.png")
    first,final=lab(folder/"first-native.png"),lab(reference/"final-native.png")
    dl=np.abs(first[:,:,0]-final[:,:,0])
    de=np.empty_like(dl)
    for y in range(0,SIZE[1],128):
        de[y:y+128]=deltaE_ciede2000(first[y:y+128],final[y:y+128])
    blocks={}
    for y in range(0,SIZE[1],BLOCK):
        for x in range(0,SIZE[0],BLOCK):
            blocks[f"{x},{y}"]=measures(dl[y:y+BLOCK,x:x+BLOCK],de[y:y+BLOCK,x:x+BLOCK])
    regions={}
    for f in sorted((reference/"masks").glob("*-mask-*.png")):
        mask=np.asarray(Image.open(f).convert("L"))
        if mask.shape!=dl.shape:raise ValueError("Mask/display dimensions differ")
        mask=mask>200
        if mask.any():regions[f.stem.split("-mask-",1)[1]]=measures(dl[mask],de[mask])
    if not regions:raise ValueError("No named regions rendered")
    bw,rw=worst(blocks),worst(regions)
    result={"width":SIZE[0],"height":SIZE[1],"sigmaDevicePx":SIGMA,"block":BLOCK,
            "blockCount":len(blocks),"worstBlock":bw,"worstRegion":rw,"regions":regions,
            "passed":all(c["meanAbsL"]["value"]<=2 and c["de2000p95"]["value"]<=3 for c in (bw,rw))}
    (folder/"appearance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("worstBlock","worstRegion","passed")}))
