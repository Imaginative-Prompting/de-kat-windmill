"""Tile frames (or crops) into one sheet with labels. usage: tile.py <out.jpg> <cols> <width> <img[@x0,y0,x1,y1]> ..."""
import sys
from PIL import Image, ImageDraw
out, cols, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tiles = []
for spec in sys.argv[4:]:
    path, _, box = spec.partition("@")
    im = Image.open(path).convert("RGB")
    if box:
        im = im.crop(tuple(int(v) for v in box.split(",")))
    h = round(im.height * W / im.width)
    im = im.resize((W, h), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lab = path.rsplit("/", 1)[-1] + (f" @{box}" if box else "")
    d.rectangle((0, 0, 8 * len(lab) + 8, 16), fill=(0, 0, 0)); d.text((4, 2), lab, fill=(255, 230, 0))
    tiles.append(im)
rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
H = sum(max(t.height for t in r) for r in rows)
sheet = Image.new("RGB", (cols * W, H), (20, 20, 20)); y = 0
for r in rows:
    for j, t in enumerate(r):
        sheet.paste(t, (j * W, y))
    y += max(t.height for t in r)
sheet.save(out, quality=88)
