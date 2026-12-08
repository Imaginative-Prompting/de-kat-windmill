"""Register piece A to piece B through a third, CONTINUOUS SfM that tracked frames of both (the tracking work's local stair
model). Independent of the dense point-to-plane ICP and of the cross-piece image matching.

  local/venv/bin/python tools/recon/bridge_sfm.py --model <local sfm dir> --src-ws A/ws --src-world A/world.json
      --src-points A/points.ply --dst-ws B/ws --dst-world B/world.json --dst-points B/points.ply --out bridge.json

For each side, every model point tracked in a shared keyframe is lifted with that piece's dense cloud rendered into the
same view; a robust similarity maps model -> piece world. Composed: dst = s R src + t. s should be 1.000 (both worlds are
metric); its distance from 1 is the relative scale error of the two pieces.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap

from plyio import read_ply
from reproject import world_cameras
from tie import depth_buffer, kabsch, lift


def undistort(cam, uv):
    """Normalized undistorted coordinates for a RADIAL / SIMPLE_RADIAL / PINHOLE model's pixels."""
    name = cam.model.name
    p = cam.params
    if name == "PINHOLE":
        return np.stack([(uv[:, 0] - p[2]) / p[0], (uv[:, 1] - p[3]) / p[1]], 1)
    f, cx, cy = p[0], p[1], p[2]
    k1, k2 = (p[3], p[4]) if name == "RADIAL" else ((p[3], 0.0) if name == "SIMPLE_RADIAL" else (0.0, 0.0))
    xd = np.stack([(uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f], 1)
    x = xd.copy()
    for _ in range(20):
        r2 = (x ** 2).sum(1, keepdims=True)
        x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return x


def side(model, ws, world, ply, min_conf):
    cams = world_cameras(ws, world)
    d = read_ply(ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= min_conf]
    X_model, X_world, frames = [], [], []
    for im in model.images.values():
        f = int(im.name[1:7])
        if f not in cams:
            continue
        cam = cams[f]
        obs = [(p2.xy, p2.point3D_id) for p2 in im.points2D if p2.has_point3D()]
        if not obs:
            continue
        uv = np.array([o[0] for o in obs], float)
        x = undistort(model.cameras[im.camera_id], uv)
        fx, fy, cx, cy = cam["K"]
        kp = np.stack([fx * x[:, 0] + cx, fy * x[:, 1] + cy], 1)
        inside = (kp[:, 0] >= 0) & (kp[:, 0] < cam["w"]) & (kp[:, 1] >= 0) & (kp[:, 1] < cam["h"])
        z = np.full(len(kp), np.nan)
        z[inside] = lift(depth_buffer(cam, P), kp[inside])
        good = np.isfinite(z)
        rays = np.stack([x[:, 0], x[:, 1], np.ones(len(x))], 1)[good]
        X_world.append(cam["C"] + (rays * z[good, None]) @ cam["R"])
        X_model.append(np.array([model.points3D[obs[i][1]].xyz for i in np.where(good)[0]]))
        frames.append((f, int(good.sum())))
    return np.concatenate(X_model), np.concatenate(X_world), frames


def robust_sim(P, Q, tol=0.03, iters=4000, seed=0):
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False)
        s, R, t = kabsch(P[i], Q[i], with_scale=True)
        if not np.isfinite(s) or s <= 0:
            continue
        n = int((np.linalg.norm(s * P @ R.T + t - Q, axis=1) < tol).sum())
        if n > best_n:
            best_n, best = n, (s, R, t)
    s, R, t = best
    for tl in (0.04, 0.03, 0.025, 0.02, 0.02):
        r = np.linalg.norm(s * P @ R.T + t - Q, axis=1)
        m = r < 2.5 * tl
        s, R, t = kabsch(P[m], Q[m], 1 / (1 + (r[m] / tl) ** 2), with_scale=True)
    r = np.linalg.norm(s * P @ R.T + t - Q, axis=1)
    return s, R, t, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    for name in ("src", "dst"):
        ap.add_argument(f"--{name}-ws", required=True)
        ap.add_argument(f"--{name}-world", required=True)
        ap.add_argument(f"--{name}-points", required=True)
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = pycolmap.Reconstruction(a.model)
    res = dict(model=a.model, note="dst_world = s R @ src_world + t (metres)")
    sides = {}
    for name in ("src", "dst"):
        Xm, Xw, frames = side(model, *(getattr(a, f"{name}_{k}") for k in ("ws", "world", "points")), a.min_conf)
        s, R, t, r = robust_sim(Xm, Xw)
        inl = r < 0.04
        res[name] = dict(frames_points=frames, correspondences=len(Xm), inliers=int(inl.sum()),
                         residual_cm_median=float(np.median(r[inl]) * 100), model_to_world_scale=float(s),
                         inlier_centroid_world=Xw[inl].mean(0).tolist(), inlier_extent_m=np.ptp(Xw[inl], axis=0).round(2).tolist())
        sides[name] = (s, R, t)
        print(name, res[name]["inliers"], "/", len(Xm), "inliers, median", round(res[name]["residual_cm_median"], 2), "cm,",
              "scale", round(float(s), 5), "frames", frames)
    (sa, Ra, ta), (sb, Rb, tb) = sides["src"], sides["dst"]
    s = sb / sa
    R = Rb @ Ra.T
    t = tb - s * R @ ta
    res.update(s=float(s), R=R.tolist(), t=t.tolist(),
               rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(dict(s=res["s"], t=res["t"], rot_deg=res["rot_deg"]), indent=1))


if __name__ == "__main__":
    main()
