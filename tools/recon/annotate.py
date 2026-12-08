"""Annotate a fused cloud: per-point view count, widest triangulation angle, mean view sharpness, a confidence, and world xyz.

  local/venv/bin/python tools/recon/annotate.py <workspace> <fused.ply> --world <world.json> --out <points.ply>

The view indices (COLMAP .vis sidecar, or OpenMVS's per-point view_indices) are matched to the workspace's images by testing the candidate orders (sorted image id, registration
order, sorted name) and keeping the one under which the points project inside their own views (the check is reported).
confidence = min(1, views/6) * min(1, angle_deg/10): a point seen by 6+ views across 10 deg or more is 1.0.
Output PLY (world metres): x y z nx ny nz red green blue views angle_deg sharpness confidence, plus a JSON summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap

from plyio import read_ply, read_vis, write_ply


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace"); ap.add_argument("ply")
    ap.add_argument("--world", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ws = Path(a.workspace)
    rec = pycolmap.Reconstruction(str(ws / "sparse"))
    sel = {f["name"]: f for f in json.loads((ws / "selection.json").read_text())["frames"]}
    d = read_ply(a.ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    N = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64)
    if "view_indices" in d:  # OpenMVS: per-point view lists in the PLY itself
        vis = d["view_indices"]; counts = np.array([len(v) for v in vis], np.int32)
    else:  # COLMAP fusion: the .vis sidecar
        counts, vis = read_vis(Path(a.ply).with_name(Path(a.ply).name + ".vis"))
    if len(counts) != len(P):
        raise SystemExit(f"vis has {len(counts)} points, ply {len(P)}")
    ims = list(rec.images.values())
    orders = {"image_id": sorted(ims, key=lambda i: i.image_id), "name": sorted(ims, key=lambda i: i.name),
              "reg": [rec.images[i] for i in rec.reg_image_ids()]}
    rng = np.random.default_rng(0)
    test = rng.choice(len(P), min(3000, len(P)), replace=False)
    scores = {}
    for key, order in orders.items():
        ok = tot = 0
        for i in test:
            for j in vis[i]:
                if j >= len(order):
                    continue
                im = order[j]; cam = rec.cameras[im.camera_id]
                x = im.cam_from_world() * P[i]
                if x[2] <= 0:
                    tot += 1; continue
                uv = cam.img_from_cam(x)
                ok += int(0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height); tot += 1
        scores[key] = ok / max(tot, 1)
    best = max(scores, key=scores.get)
    order = orders[best]
    C = np.array([np.asarray(im.projection_center()) for im in order])
    sharp = np.array([sel[im.name]["sharpness"] for im in order])
    angle = np.zeros(len(P)); msharp = np.zeros(len(P))
    for i, v in enumerate(vis):
        v = np.asarray(v, int)
        rays = C[v] - P[i]; rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        cosm = (rays @ rays.T).min()
        angle[i] = np.degrees(np.arccos(np.clip(cosm, -1, 1)))
        msharp[i] = sharp[v].mean()
    conf = np.minimum(1, counts / 6) * np.minimum(1, angle / 10)
    W = json.loads(Path(a.world).read_text())
    s, R, t = W["scale"], np.array(W["R"]), np.array(W["t"])
    Pw = (s * (R @ P.T)).T + t; Nw = (R @ N.T).T
    write_ply(a.out, {"x": Pw[:, 0].astype("f4"), "y": Pw[:, 1].astype("f4"), "z": Pw[:, 2].astype("f4"),
                      "nx": Nw[:, 0].astype("f4"), "ny": Nw[:, 1].astype("f4"), "nz": Nw[:, 2].astype("f4"),
                      "red": d["red"], "green": d["green"], "blue": d["blue"],
                      "views": counts.astype("u2"), "angle_deg": angle.astype("f4"),
                      "sharpness": msharp.astype("f4"), "confidence": conf.astype("f4")})
    summ = dict(points=len(P), vis_order=best, vis_order_in_frame=scores, world=a.world,
                views_median=float(np.median(counts)), views_ge3=float((counts >= 3).mean()),
                angle_median_deg=float(np.median(angle)), confidence_median=float(np.median(conf)))
    Path(a.out).with_suffix(".json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
