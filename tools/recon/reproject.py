"""Show a world cloud on the source frames: every point is projected into the keyframe with its solved camera (z-buffered),
coloured by world height (cividis ramp, colour-blind safe) and blended over the image. A level or patch claimed from the
cloud is checked by eye this way (which surface of the frame carries which height).

  local/venv/bin/python tools/recon/reproject.py <points.ply> --workspace <ws> --world <world.json> --frames 1217,1421
      --z 4.9,5.5 --out <dir>/<name> [--select x0,x1,y0,y1,z0,z1] [--alpha 0.65] [--splat 1]
--select limits which points are drawn (world box); --z sets the colour range. Writes <out>-f<frame>.jpg.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image, ImageDraw

from plan import ramp
from plyio import read_ply


def world_cameras(workspace, world):
    """{frame ordinal: dict(R world->cam, C world centre, K (fx, fy, cx, cy), w, h, name)} for a workspace's views."""
    W = json.loads(Path(world).read_text())
    s, R, t = W["scale"], np.array(W["R"]), np.array(W["t"])
    rec = pycolmap.Reconstruction(str(Path(workspace) / "sparse"))
    out = {}
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        if cam.model.name == "PINHOLE":
            fx, fy, cx, cy = cam.params
        elif cam.model.name == "SIMPLE_PINHOLE":
            fx = fy = cam.params[0]
            cx, cy = cam.params[1:3]
        else:
            raise SystemExit(f"{workspace}: camera model {cam.model.name} (expected the undistorted pinhole)")
        out[int(im.name[1:7])] = dict(R=im.cam_from_world().rotation.matrix() @ R.T,
                                      C=s * R @ np.asarray(im.projection_center()) + t,
                                      K=(fx, fy, cx, cy), w=cam.width, h=cam.height, name=im.name)
    return out


def project(cam, P):
    """Pixel coordinates and depth of world points P; mask of those in front and inside the image."""
    X = (P - cam["C"]) @ cam["R"].T
    z = X[:, 2]
    fx, fy, cx, cy = cam["K"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * X[:, 0] / z + cx
        v = fy * X[:, 1] / z + cy
    ok = (z > 0.05) & (u >= 0) & (u < cam["w"]) & (v >= 0) & (v < cam["h"])
    return u, v, z, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--z", required=True)
    ap.add_argument("--select")
    ap.add_argument("--alpha", type=float, default=0.65)
    ap.add_argument("--splat", type=int, default=1, help="half-size in px of each point's square")
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = read_ply(a.ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    keep = d["confidence"] >= a.min_conf if "confidence" in d else np.ones(len(P), bool)
    if a.select:
        b = [float(x) for x in a.select.split(",")]
        keep &= np.all((P >= [b[0], b[2], b[4]]) & (P <= [b[1], b[3], b[5]]), axis=1)
    P = P[keep]
    z0, z1 = (float(x) for x in a.z.split(","))
    cams = world_cameras(a.workspace, a.world)
    for f in (int(x) for x in a.frames.split(",")):
        cam = cams[f]
        img = np.asarray(Image.open(Path(a.workspace) / "images" / cam["name"]).convert("RGB")).astype(float)
        u, v, depth, ok = project(cam, P)
        ui, vi, di, zz = u[ok].astype(int), v[ok].astype(int), depth[ok], P[ok, 2]
        order = np.argsort(-di)  # far first, near overwrites
        over = np.full(img.shape, np.nan)
        col = ramp((zz[order] - z0) / (z1 - z0)).astype(float)
        r = a.splat
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                yy = np.clip(vi[order] + dy, 0, cam["h"] - 1)
                xx = np.clip(ui[order] + dx, 0, cam["w"] - 1)
                over[yy, xx] = col
        m = ~np.isnan(over[..., 0])
        img[m] = (1 - a.alpha) * img[m] + a.alpha * over[m]
        out = Image.fromarray(img.astype(np.uint8))
        dr = ImageDraw.Draw(out)
        dr.rectangle([0, 0, 760, 26], fill=(0, 0, 0))
        dr.text((8, 7), f"f{f}  {Path(a.ply).name}: colour = world height {z0:.2f} (dark blue) .. {z1:.2f} (yellow) m, "
                        f"{int(ok.sum()):,} points", fill=(255, 255, 255))
        for i, zk in enumerate(np.linspace(z0, z1, 6)):
            c = tuple(int(x) for x in ramp(np.array([(zk - z0) / (z1 - z0)]))[0])
            dr.rectangle([780 + 70 * i, 2, 800 + 70 * i, 22], fill=c)
            dr.text((803 + 70 * i, 7), f"{zk:.2f}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        path = f"{a.out}-f{f}.jpg"
        out.save(path, quality=90)
        print(path, int(ok.sum()))


if __name__ == "__main__":
    main()
