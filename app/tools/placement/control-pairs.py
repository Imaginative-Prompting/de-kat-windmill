# python3 -I app/tools/placement/control-pairs.py <out.jpg> <camera> …   (run from the checkout root)
# Each control of each named camera drawn on both sides (release 10, 2 Dec): the pixel (blue square) and its model_xyz
# projected through the camera as solved (orange disc, joined by a line), on the frame AND on app.png (the model from that
# camera). The same feature on both sides with the two marks apart = camera error; different features = a mis-picked
# control; a model side hidden in app.png = a point cast through something (never readable there). Writes only <out.jpg>.
import json, math, sys
from PIL import Image, ImageDraw
def project(c, W, xyz):
    y, p, r = (math.radians(v) for v in c["ypr"])
    fwd = (math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p))
    cr = lambda a, b: (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    n = lambda v: tuple(x / math.sqrt(sum(t*t for t in v)) for x in v)
    r0 = n(cr(fwd, (0, 0, 1))); u0 = cr(r0, fwd)
    right = tuple(r0[i]*math.cos(r) + u0[i]*math.sin(r) for i in range(3)); up = tuple(u0[i]*math.cos(r) - r0[i]*math.sin(r) for i in range(3))
    d = tuple(xyz[i] - c["pos"][i] for i in range(3)); z = sum(d[i]*fwd[i] for i in range(3)); fpx = c["f_mm"] / 36 * W
    return None if z <= 0 else (W/2 + fpx * sum(d[i]*right[i] for i in range(3)) / z, None, sum(d[i]*up[i] for i in range(3)) / z * -fpx)
out, cams = sys.argv[1], sys.argv[2:]; rows = []
for cam in cams:
    o = json.load(open(f"review/placement/{cam}/objects.json")); L = json.load(open(f"spec/placement/{cam}.json")); c = o["camera"]
    pair = []
    for src in (o["frame"], f"review/placement/{cam}/app.png"):
        im = Image.open(src).convert("RGB"); W, H = im.size; d = ImageDraw.Draw(im); s = max(2, W // 500)
        for k, ctl in enumerate(L.get("controls", [])):
            hx, hy = ctl["his"]; pr = project(c, W, ctl["model_xyz"]) if ctl.get("model_xyz") else None
            if pr: mx, my = pr[0], H/2 + pr[2]; d.line([(hx, hy), (mx, my)], fill=(240, 228, 66), width=s); d.ellipse([mx-7*s, my-7*s, mx+7*s, my+7*s], fill=(230, 159, 0), outline=(0, 0, 0), width=s)
            d.rectangle([hx-9*s, hy-9*s, hx+9*s, hy+9*s], outline=(86, 180, 233), width=2*s)
            d.text((hx + 12*s, hy - 12*s), f"{k+1} {ctl['on'].replace('part:', '')}", fill=(255, 255, 255), font_size=16*s, stroke_width=s, stroke_fill=(0, 0, 0))
        d.rectangle([0, 0, W, 28*s], fill=(0, 0, 0)); d.text((8*s, 4*s), f"{cam}: {'the frame' if src == o['frame'] else 'model (app.png)'}", fill=(255, 255, 255), font_size=18*s)
        im.thumbnail((1200, 1200)); pair.append(im)
    row = Image.new("RGB", (pair[0].width + pair[1].width, max(p.height for p in pair))); row.paste(pair[0], (0, 0)); row.paste(pair[1], (pair[0].width, 0)); rows.append(row)
sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows))); y = 0
for r in rows: sheet.paste(r, (0, y)); y += r.height
sheet.save(out, quality=85); print(out, sheet.size)
