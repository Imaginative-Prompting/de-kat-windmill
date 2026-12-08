"""Learned correspondences (SuperPoint + LightGlue) for a clip registration's pairs, added to its SIFT database.

    local/venv/bin/python tools/track/learned_pairs.py match <registration dir> [--pairs pairs-cross.txt ...] [--device mps]
    local/venv/bin/python tools/track/learned_pairs.py augment <registration dir> [--pairs pairs-cross.txt ...]

SIFT fails where the clip and the walk see the same structure from very different places (2040 from under the tail vs 2052's walk
round the stage: only the 400 m horizon matched). match (a torch process; COLMAP and PyTorch's OpenMP runtimes are kept apart) runs
SuperPoint (exactly 2,048 points at 1,280 px on the long side) and LightGlue on every listed pair of <dir>/images, writing
<dir>/learned/<image>.npz (keypoints in the 1,920 frame) and <dir>/learned/pairs/<n>.npy (index pairs). augment (a COLMAP process)
backs the database up once (db.sqlite.sift), appends each image's learned keypoints that don't coincide (2 px) with a SIFT keypoint,
and writes the learned matches merged with any SIFT matches, re-verified with each image's own camera; a pair is kept only if it
gets more inliers than before (>= 15, spread over >= 5 of 6 x 4 cells). Then run register_clip.py --steps map align.
MPS: run it outside any sandbox that hides the GPU, and never retry it in a loop.
"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

import numpy as np

TRACK = Path(__file__).resolve().parents[2] / "local/track"
NKP = 2048


def pair_list(d, files):
    pairs = []
    for f in files:
        for line in (d / f).read_text().splitlines():
            if line.strip(): pairs.append(tuple(line.split()[:2]))
    return list(dict.fromkeys(pairs))


def key(name): return name.replace("/", "__")[:-4]


def match(a):
    sys.modules["pycolmap"] = None
    for directory in (TRACK / "lib", TRACK / "vendor/LightGlue", TRACK / "vendor/Hierarchical-Localization"):
        sys.path.insert(0, str(directory))
    import cv2, torch
    from hloc.extractors.superpoint import SuperPoint
    from hloc.matchers.lightglue import LightGlue
    torch.set_num_threads(3); torch.hub.set_dir(str(TRACK / "weights"))
    d = Path(a.dir); out = d / "learned"; (out / "pairs").mkdir(parents=True, exist_ok=True)
    pairs = pair_list(d, a.pairs)
    # Fixed shapes: exactly 2,048 keypoints per image and no adaptive pruning. MPS compiles and caches a Metal graph per tensor
    # shape, so varying keypoint counts grew "other allocations" past 26 GB within a minute (5 Dec).
    ext = SuperPoint(dict(nms_radius=3, keypoint_threshold=0.0, max_keypoints=NKP, fix_sampling=True)).eval().to(a.device)
    mat = LightGlue(dict(features="superpoint", filter_threshold=0.1, flash=False, depth_confidence=-1, width_confidence=-1)).eval().to(a.device)
    cache = {}
    def feats(name):
        if name in cache: return cache[name]
        f = out / f"{key(name)}.npz"
        if not f.exists():
            g = cv2.imread(str(d / "images" / name), cv2.IMREAD_GRAYSCALE); h, w = g.shape
            s = 1280 / max(h, w); small = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            r = ext({"image": torch.from_numpy(small)[None, None].float().to(a.device) / 255})
            ks = r["keypoints"][0].cpu().numpy(); ds = r["descriptors"][0].cpu().numpy()
            if len(ks) < NKP:  # pad (a far-off point with a zero descriptor never matches) so every shape stays the same
                ks = np.vstack([ks, np.full((NKP - len(ks), 2), -1000.0)]); ds = np.hstack([ds, np.zeros((ds.shape[0], NKP - ds.shape[1]))])
            np.savez(f, keypoints=((ks + 0.5) / s - 0.5).astype(np.float32), keypoints_small=ks.astype(np.float32),
                     desc=ds.astype(np.float16), size=np.array(small.shape[::-1]))
        z = np.load(f); size = tuple(int(v) for v in z["size"])
        # LightGlue normalises keypoints by the image size it is given: the small image's coordinates and size.
        v = dict(keypoints=torch.from_numpy(z["keypoints_small"])[None].float().to(a.device),
                 descriptors=torch.from_numpy(z["desc"].astype(np.float32))[None].to(a.device),
                 image=torch.empty((1, 1, size[1], size[0]), device=a.device))
        cache[name] = v
        if len(cache) > 120: cache.pop(next(iter(cache)))
        return v
    (out / "pairs.json").write_text(json.dumps({"pairs": [[x, y, hashlib.sha1(f"{x} {y}".encode()).hexdigest()[:16]] for x, y in pairs]}) + "\n")
    done = 0
    with torch.inference_mode():
        for x, y in pairs:
            if a.device == "mps" and done and done % 40 == 0: torch.mps.empty_cache()  # the MPS allocator otherwise grows to ~50 GB
            f = out / "pairs" / (hashlib.sha1(f"{x} {y}".encode()).hexdigest()[:16] + ".npy")
            if f.exists(): continue
            A, B = feats(x), feats(y)
            m = mat({**{k + "0": v for k, v in A.items()}, **{k + "1": v for k, v in B.items()}})["matches0"][0].cpu().numpy()
            i = np.flatnonzero(m >= 0)
            np.save(f, np.column_stack([i, m[i]]).astype(np.uint32)); done += 1
    print(json.dumps(dict(pairs=len(pairs), matched_now=done)))


def augment(a):
    import pycolmap as pc
    from scipy.spatial import cKDTree
    d = Path(a.dir); out = d / "learned"; db_path = d / "db.sqlite"
    if not (d / "db.sqlite.sift").exists(): subprocess.check_call(["cp", "-c", str(db_path), str(d / "db.sqlite.sift")])
    else: subprocess.check_call(["cp", "-c", str(d / "db.sqlite.sift"), str(db_path)])  # re-runs start from the SIFT-only database
    listed = [p for p in json.loads((out / "pairs.json").read_text())["pairs"] if (out / "pairs" / f"{p[2]}.npy").exists()]
    db = pc.Database.open(db_path)
    imgs = {im.name: im for im in db.read_all_images()}; cams = {c.camera_id: c for c in db.read_all_cameras()}
    maps, xy = {}, {}
    for name in sorted({n for x, y, _ in listed for n in (x, y)}):
        z = np.load(out / f"{key(name)}.npz"); valid = (z["keypoints_small"] >= 0).all(1)  # padding (at -1000) never enters the database
        pts = z["keypoints"][valid].astype(np.float64) + 0.5  # COLMAP pixel centres
        iid = imgs[name].image_id; kp = db.read_keypoints(iid)
        if len(kp):
            dist, near = cKDTree(kp[:, :2]).query(pts)
        else:
            dist, near = np.full(len(pts), np.inf), np.zeros(len(pts), int)
        new = dist > 2.0; near[new] = len(kp) + np.arange(new.sum())
        ext = np.zeros((new.sum(), kp.shape[1] if len(kp) else 6), np.float32); ext[:, :2] = pts[new]
        if ext.shape[1] == 6: ext[:, 2] = ext[:, 5] = 1.0
        joined = np.vstack([kp, ext]) if len(kp) else ext
        idx = np.full(len(valid), -1); idx[valid] = near
        db.update_keypoints(iid, joined); maps[name] = idx; xy[name] = joined[:, :2].astype(np.float64)
    opt = pc.TwoViewGeometryOptions(compute_relative_pose=True); opt.ransac.max_error = 3.0
    kept = []
    for x, y, h in listed:
        lm = np.load(out / "pairs" / f"{h}.npy")
        if len(lm): lm = lm[(maps[x][lm[:, 0]] >= 0) & (maps[y][lm[:, 1]] >= 0)]
        if len(lm) < 15: continue
        a_, b_ = imgs[x].image_id, imgs[y].image_id
        new = np.column_stack([maps[x][lm[:, 0]], maps[y][lm[:, 1]]]).astype(np.uint32)
        old = db.read_matches(a_, b_) if db.exists_matches(a_, b_) else np.empty((0, 2), np.uint32)
        prior = db.read_two_view_geometry(a_, b_) if db.exists_two_view_geometry(a_, b_) else None
        merged = np.unique(np.vstack([old, new]), axis=0).astype(np.uint32)
        g = pc.estimate_two_view_geometry(cams[imgs[x].camera_id], xy[x], cams[imgs[y].camera_id], xy[y], merged, opt)
        n = len(g.inlier_matches)
        if n < 15 or (prior is not None and n <= len(prior.inlier_matches)): continue
        uv = xy[x][g.inlier_matches[:, 0]]; cam = cams[imgs[x].camera_id]
        if len(np.unique((uv // [cam.width / 6, cam.height / 4]).astype(int), axis=0)) < 5: continue
        if db.exists_matches(a_, b_): db.delete_matches(a_, b_)
        db.write_matches(a_, b_, merged)
        if prior is None: db.write_two_view_geometry(a_, b_, g)
        else: db.update_two_view_geometry(a_, b_, g)
        kept.append([x, y, n])
    db.close()
    cross = [k for k in kept if k[0].startswith("clip/") != k[1].startswith("clip/")]
    (out / "augment.json").write_text(json.dumps(dict(listed=len(listed), kept=len(kept), clip_to_walk=len(cross), pairs=kept)) + "\n")
    print(json.dumps(dict(listed=len(listed), kept=len(kept), clip_to_walk=len(cross), best=sorted(cross, key=lambda k: -k[2])[:8])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["match", "augment"]); ap.add_argument("dir")
    ap.add_argument("--pairs", nargs="+", default=["pairs-cross.txt"]); ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    a = ap.parse_args()
    match(a) if a.cmd == "match" else augment(a)
