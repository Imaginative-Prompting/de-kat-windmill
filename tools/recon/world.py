"""Map an MVS workspace's SfM frame into the model's world: a similarity fitted on camera centres of reliable frames.

  local/venv/bin/python tools/recon/world.py <workspace> --cameras <manifest.json> [--segments stage:0-609,stair:610-931,drive:998-2041]
      [--fit-frames a-b] [--out <workspace>/world.json]

Fits on every reliable frame of the model inside --fit-frames (default: the workspace's first..last), robustly (two passes,
drop > 3x median residual). Reports per segment: centre residual (cm) and orientation residual (deg) of every reliable frame,
and the same for the workspace's own keyframes. A keyframe whose mapped pose disagrees with the manifest by more than
--max-cm / --max-deg is listed as 'disagrees' (the caller drops it from MVS or trusts neither).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    scale = np.trace(np.diag(d) @ s) / xs.var(0).sum()
    return scale, r, md - scale * r @ ms


def world_rot(row):
    return Rotation.from_rotvec(row["rvec"]).as_matrix()  # world -> camera (OpenCV)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--segments", default="stage:0-609,stair:610-931,drive:998-2041")
    ap.add_argument("--fit-frames")
    ap.add_argument("--max-cm", type=float, default=10.0)
    ap.add_argument("--max-deg", type=float, default=1.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    ws = Path(a.workspace)
    sel = json.loads((ws / "selection.json").read_text())
    rec = pycolmap.Reconstruction(sel["model"])
    man = {r["frame"]: r for r in json.loads(Path(a.cameras).read_text())["frames"]}
    lo, hi = (map(int, a.fit_frames.split("-")) if a.fit_frames else (sel["first"], sel["last"]))
    by_name = {im.name: im for im in rec.images.values()}
    rows = []
    for f in range(lo, hi + 1):
        m = man.get(f)
        im = by_name.get(f"f{f:06d}.jpg")
        if not m or not im or not m.get("reliable") or not m.get("rvec"):
            continue
        rows.append((f, np.asarray(im.projection_center()), np.asarray(m["pos"], float),
                     im.cam_from_world().rotation.matrix(), world_rot(m)))
    src = np.array([r[1] for r in rows]); dst = np.array([r[2] for r in rows])
    keep = np.ones(len(rows), bool)
    for _ in range(2):
        s, R, t = umeyama(src[keep], dst[keep])
        res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        keep = res <= max(3 * np.median(res[keep]), 0.02)
    segs = []
    for part in a.segments.split(","):
        name, rng = part.split(":"); x, y = map(int, rng.split("-")); segs.append((name, x, y))

    def seg_of(f):
        return next((n for n, x, y in segs if x <= f <= y), "other")

    def ang(r_sfm, r_world):
        # mapped world->cam rotation: R_sfm @ R^T
        d = (r_sfm @ R.T) @ r_world.T
        return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))

    per = {}
    for (f, c, w, rs, rw), e in zip(rows, res):
        d = per.setdefault(seg_of(f), dict(cm=[], deg=[], frames=[]))
        d["cm"].append(e * 100); d["deg"].append(ang(rs, rw)); d["frames"].append(f)
    summary = {k: dict(n=len(v["cm"]), cm_median=float(np.median(v["cm"])), cm_p90=float(np.percentile(v["cm"], 90)),
                       deg_median=float(np.median(v["deg"])), deg_p90=float(np.percentile(v["deg"], 90)))
               for k, v in per.items()}
    keyframes = []
    for k in sel["frames"]:
        f = k["frame"]; m = man.get(f); im = by_name[k["name"]]
        if not m or not m.get("rvec"):
            keyframes.append(dict(frame=f, status="no world pose")); continue
        e = float(np.linalg.norm(s * R @ np.asarray(im.projection_center()) + t - np.asarray(m["pos"])) * 100)
        g = ang(im.cam_from_world().rotation.matrix(), world_rot(m))
        keyframes.append(dict(frame=f, segment=seg_of(f), cm=e, deg=g, reliable=bool(m.get("reliable")),
                              status="agrees" if e <= a.max_cm and g <= a.max_deg else "disagrees"))
    out = dict(workspace=str(ws), cameras=a.cameras, fit_frames=[lo, hi], n_fit=int(keep.sum()), n_reliable=len(rows),
               scale=float(s), R=R.tolist(), t=t.tolist(), note="world = scale * R @ sfm + t (metres, X east, Y north, Z up)",
               segments=summary, keyframes=keyframes,
               disagreeing=[k["frame"] for k in keyframes if k["status"] != "agrees"])
    path = Path(a.out) if a.out else ws / "world.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(scale=out["scale"], n_fit=out["n_fit"], segments=summary,
                          disagreeing=len(out["disagreeing"]), of=len(keyframes)), indent=1))


if __name__ == "__main__":
    main()
