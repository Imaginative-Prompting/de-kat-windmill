"""Proof of place: the map's mills and bridges, projected through the cameras solved for the source frames, marked on each
photo and on the app's render from the same camera.

  python tools/city/place_proof.py --city app/public/city/city.json --photos <capture dir> --renders <dir> --tag r2 \
      --out <sheet.jpg>

--renders holds <frame>-<tag>.png from app/tools/city/stills.mjs. The marks are computed here from the map's positions and
the solved camera alone (the same pinhole as the app's holdCamera), so they owe nothing to the render.
"""
import argparse
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont, ImageOps

# blender/out/match_cameras.json: position (m: east, north, up), yaw/pitch/roll (deg), 35 mm focal length on a 36 mm width.
# Those solves fit De Kat alone, so the camera's own spot is loose sideways. 2058 stands as solved. 2065 and 2068 are
# moved sideways (turned to keep De Kat where it was) by the one shift that puts ONE far mill where the photo shows it: 2065 by 9 m
# on Het Jonge Schaap, 2068 by 13 m on De Zoeker. What checks the map is everything else: in 2065 De Zoeker then hides
# behind De Kat, and in 2068 De Gekroonde Poelenburg's house is out of the frame, as in the photos (one of its sails can
# still reach in at the right edge, by the angle ours happen to stand at).
CAMERAS = {
    "2058": (((20.234, 44.205, 2.076), (203.666, 11.495, -0.384), 48.0), "2058", "as solved"),
    "2065": (((9.98, -75.28, 2.3), (355.8, 7.081, -1.8), 48.0), "2065m", "camera moved 9 m, fitted on Het Jonge Schaap"),
    "2068": (((-56.98, -170.1, 2.4), (15.88, 2.235, 1.5), 125.22), "2068m", "camera moved 13 m, fitted on De Zoeker"),
}
W, H = 1600, 1200
WATER = -0.53
# Orange and sky blue (Okabe-Ito): mills and bridges.
MILL, BRIDGE = (213, 94, 0), (0, 114, 178)


def basis(ypr):
    yaw, pitch, roll = (math.radians(v) for v in ypr)
    fwd = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))
    right = (fwd[1], -fwd[0], 0.0)
    n = math.hypot(right[0], right[1])
    right = (right[0] / n, right[1] / n, 0.0)
    up = (right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0])
    c, s = math.cos(roll), math.sin(roll)
    return ([right[i] * c + up[i] * s for i in range(3)], [up[i] * c - right[i] * s for i in range(3)], fwd)


def project(camera, point):
    pos, ypr, f_mm = camera
    right, up, fwd = basis(ypr)
    d = [point[i] - pos[i] for i in range(3)]
    z = sum(d[i] * fwd[i] for i in range(3))
    if z < 1.0:
        return None
    f = f_mm / 36.0 * W
    return (W / 2 + f * sum(d[i] * right[i] for i in range(3)) / z, H / 2 - f * sum(d[i] * up[i] for i in range(3)) / z)


def mark(image, camera, city, font):
    draw = ImageDraw.Draw(image)
    pos = camera[0]
    for bridge in city["bridges"]:
        if bridge["len"] < 60 or bridge["w"] < 8:
            continue
        line = [project(camera, (p[0], p[1], 6.0)) for p in bridge["pts"]]
        if all(p is not None and -200 < p[0] < W + 200 and 0 < p[1] < H for p in line):
            draw.line(line, fill=BRIDGE, width=4)
    used = []
    for mill in sorted(city["mills"], key=lambda m: math.hypot(m["e"] - pos[0], m["n"] - pos[1])):
        dist = math.hypot(mill["e"] - pos[0], mill["n"] - pos[1])
        foot = project(camera, (mill["e"], mill["n"], WATER))
        top = project(camera, (mill["e"], mill["n"], 20.0))
        if foot is None or top is None or dist > 900 or not (0 <= top[0] <= W):
            continue
        x, y = top[0], max(top[1], 40.0)
        draw.line([foot, (x, y)], fill=MILL, width=4)
        label = f"{mill['name']}  {dist:.0f} m"
        width = draw.textlength(label, font=font)
        left = min(max(x - width / 2, 6), W - width - 6)
        row = y - 34
        while any(abs(row - r) < 32 and left < b and left + width > a for a, b, r in used) and row > 34:
            row -= 32
        used.append((left, left + width, row))
        draw.rectangle((left - 5, row - 2, left + width + 5, row + 29), fill=(255, 255, 255))
        draw.text((left, row), label, fill=(0, 0, 0), font=font)
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.city) as fh:
        city = json.load(fh)
    font = ImageFont.load_default(size=26)
    head = 56
    sheet = Image.new("RGB", (W * 2 + 12, (H + head) * len(CAMERAS)), (255, 255, 255))
    for row, (name, (camera, view, how)) in enumerate(CAMERAS.items()):
        photo = ImageOps.exif_transpose(Image.open(os.path.join(a.photos, f"IMG_{name}.jpeg"))).convert("RGB")
        render = Image.open(os.path.join(a.renders, f"{view}-{a.tag}.png")).convert("RGB")
        top = row * (H + head)
        title = ImageDraw.Draw(sheet)
        title.text((12, top + 12), f"IMG_{name}: the photo", fill=(0, 0, 0), font=ImageFont.load_default(size=32))
        title.text((W + 24, top + 12), f"IMG_{name}: the app, {how}", fill=(0, 0, 0),
                   font=ImageFont.load_default(size=32))
        sheet.paste(mark(photo.resize((W, H), Image.LANCZOS), camera, city, font), (0, top + head))
        sheet.paste(mark(render.resize((W, H), Image.LANCZOS), camera, city, font), (W + 12, top + head))
    sheet.save(a.out, quality=88)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
