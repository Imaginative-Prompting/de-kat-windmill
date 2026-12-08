"""Locate the measured worst blocks in the frozen phone frames and show the named runner-face mask."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
size = (1170, 2532)
face = "2036-f57-runner-face"
ink, paper, muted, amber = "#172630", "#faf9f5", "#445764", "#e9a116"
sheet = Image.new("RGB", (1150, 1190), paper)
draw = ImageDraw.Draw(sheet)
def font(px, bold=False):
    file = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/" + file, px)
def label(x, y, value, px, bold=False, fill=ink):
    draw.text((x,y), value, fill=fill, font=font(px,bold))
def folder(mode, route):
    paths = list((base / ("colour-" + mode)).glob("*/" + route + "/appearance.json"))
    if len(paths) != 1:
        raise ValueError((mode, route, paths))
    return paths[0].parent
def frame(directory, state):
    rgb = np.asarray(Image.open(directory / (state + "-native.png")).convert("RGB"))
    return Image.fromarray(cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR))
def place(box, im):
    x,y,w,h = box
    im = im.copy()
    im.thumbnail((w,h),Image.Resampling.LANCZOS)
    sheet.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def crop_around(cx,cy,w,h):
    x,y = max(0,min(size[0]-w,cx-w//2)),max(0,min(size[1]-h,cy-h//2))
    return (x,y,x+w,y+h)
def draw_crop(im, bounds, mask=None):
    im = im.crop(bounds)
    if mask is not None:
        m = np.asarray(mask.crop(bounds)) > 200
        edges = cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        pixels = np.asarray(im).copy()
        pixels[edges.astype(bool)] = (233,161,22)
        im = Image.fromarray(pixels)
    return im.resize((433,235),Image.Resampling.LANCZOS)

label(30,19,"What changes when the opening sharpens?",34,True)
label(31,65,"Whole-mill 29054e0b  /  1024 interior atlas  /  same camera and stopped drive",18,fill=muted)
label(34,108,"Frame",17,True)
label(199,108,"First complete view",19,True)
label(705,108,"Fully streamed",19,True)
rows, evidence = [("water","block"),("runners-open","block"),("runners-open","region")], []
for i,(route,kind) in enumerate(rows):
    y=150+332*i
    d=folder("1024",route)
    stats=json.loads((d/"appearance.json").read_text())
    first,final=frame(d,"first"),frame(d,"final")
    mask=None
    if kind=="block":
        l, e = (stats["worstBlock"][k] for k in ("meanAbsL","de2000p95"))
        if l["name"] != e["name"]:
            raise ValueError("Show separate worst blocks when their coordinates differ")
        x,by=map(int,e["name"].split(","))
        rect=(x,by,x+32,by+32)
        roi=crop_around(x+16,by+16,326,177)
        metrics={"meanAbsL":l["value"],"de2000p95":e["value"]}
        title=f"{route}   /   32 × 32 block at ({x}, {by})"
        overlap={}
        for f in sorted((d/"masks").glob("*-mask-*.png")):
            n=int((np.asarray(Image.open(f).convert("L").crop(rect))>200).sum())
            if n: overlap[f.stem.split("-mask-")[1]]=n
        evidence.append({"track":route,"block":rect,"context":roi,"metrics":metrics,"maskPixelsOf1024":overlap})
    else:
        mask=Image.open(next((d/"masks").glob("*-mask-"+face+".png"))).convert("L").point(lambda x:255 if x>200 else 0)
        rect=mask.getbbox()
        x0,y0,x1,y1=rect
        w=min(size[0],max(x1-x0+24,round((y1-y0+36)*433/235)))
        roi=crop_around((x1+x0)//2,(y1+y0)//2,w,round(w*235/433))
        metrics=stats["regions"][face]
        b=json.loads((folder("frustum",route)/"appearance.json").read_text())["regions"][face]
        title=f"runners-open   /   named runner face ({metrics['pixels']:,} mask pixels)"
        evidence.append({"track":route,"region":face,"bounds":rect,"context":roi,"metrics":metrics,"frustum":b})
    label(30,y,title,22,True)
    overview=first.resize((102,221),Image.Resampling.LANCZOS)
    ox,oy=102/size[0],221/size[1]
    ImageDraw.Draw(overview).rectangle((roi[0]*ox,roi[1]*oy,roi[2]*ox,roi[3]*oy),outline=amber,width=2)
    sheet.paste(overview,(40,y+40))
    for left,im in ((175,first),(680,final)):
        crop=draw_crop(im,roi,mask)
        if kind=="block":
            sx,sy=433/(roi[2]-roi[0]),235/(roi[3]-roi[1])
            ImageDraw.Draw(crop).rectangle(((rect[0]-roi[0])*sx-2,(rect[1]-roi[1])*sy-2,
                     (rect[2]-roi[0])*sx+1,(rect[3]-roi[1])*sy+1),outline=amber,width=2)
        sheet.paste(crop,(left,y+37))
    caption=f"Mean |ΔL*|  {metrics['meanAbsL']:.2f}     ΔE00 p95  {metrics['de2000p95']:.2f}"
    if kind=="region": caption+=f"     Frustum variant  {b['meanAbsL']:.2f} / {b['de2000p95']:.2f}"
    label(175,y+282,caption,18,True)
    draw.line((30,y+319,1120,y+319),fill="#c6d0d2")
label(30,1154,"Crops show original colour. Scores use a 6-device-pixel Gaussian at 1170 × 2532. Limits: 2 and 3.",17,fill=muted)
sheet.save(out/"water-runners-crops.png")
(out/"crop-locations.json").write_text(json.dumps(evidence,indent=2)+"\n")
