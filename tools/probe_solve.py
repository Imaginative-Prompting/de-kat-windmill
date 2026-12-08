#!/usr/bin/env python3
"""Feasibility probe: can the walk-through clips be camera-solved (the first step of photogrammetry or a splat)?

  local/venv/bin/python tools/probe_solve.py <clip.mov> --out <empty or new dir> [--fps 2] [--width 1920]

1. Decodes the clip at 10 fps (scaled to --width), scores every frame's sharpness (variance of the Laplacian on a
   centre crop), keeps the sharpest frame in each 1/--fps window, deletes the rest.
2. COLMAP (pycolmap, CPU SIFT): one shared OPENCV camera, sequential matching (overlap 12, quadratic), incremental
   mapping.
3. Writes <out>/summary.json (frames kept, sharpness stats, registered images, points, reprojection error, models,
   estimated focal) and <out>/topdown.png (cameras and sparse points from above, the largest model).

The target is explicit and must not hold anything but a previous run of this probe: it never writes anywhere else.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

import cv2
import numpy as np
import pycolmap


def sharpness(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    c = g[h // 6: h - h // 6, w // 6: w - w // 6]
    return float(cv2.Laplacian(c, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=1920)
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    if os.path.exists(out):
        if os.listdir(out) and not os.path.exists(os.path.join(out, ".probe_solve")):
            sys.exit(f"refusing: {out} exists and is not a probe_solve output")
        shutil.rmtree(out)
    os.makedirs(out)
    open(os.path.join(out, ".probe_solve"), "w").write("made by tools/probe_solve.py\n")
    t0 = time.time()

    raw = os.path.join(out, "raw")
    img = os.path.join(out, "images")
    os.makedirs(raw); os.makedirs(img)
    subprocess.run(["ffmpeg", "-v", "error", "-i", a.clip, "-vf", f"fps=10,scale={a.width}:-2",
                    "-q:v", "2", os.path.join(raw, "f%05d.jpg")], check=True)
    frames = sorted(glob.glob(os.path.join(raw, "*.jpg")))
    scores = [sharpness(f) for f in frames]
    win = max(1, round(10 / a.fps))
    kept = []
    for i in range(0, len(frames), win):
        j = i + int(np.argmax(scores[i:i + win]))
        name = f"k{len(kept):04d}_{os.path.basename(frames[j])}"
        shutil.copy(frames[j], os.path.join(img, name))
        kept.append((name, scores[j]))
    shutil.rmtree(raw)
    t_extract = time.time() - t0

    db = os.path.join(out, "database.db")
    sparse = os.path.join(out, "sparse")
    os.makedirs(sparse)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              device=pycolmap.Device.cpu)
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = 12
    pairing.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=pairing, device=pycolmap.Device.cpu)
    t_match = time.time() - t0 - t_extract
    recs = pycolmap.incremental_mapping(db, img, sparse)
    t_map = time.time() - t0 - t_extract - t_match

    models = []
    for k, r in sorted(recs.items(), key=lambda kv: -kv[1].num_reg_images()):
        cam = next(iter(r.cameras.values()))
        models.append({"id": k, "registered": r.num_reg_images(), "points": r.num_points3D(),
                       "mean_reproj_px": round(r.compute_mean_reprojection_error(), 3),
                       "mean_track_len": round(r.compute_mean_track_length(), 2),
                       "camera": {"model": str(cam.model), "w": cam.width, "h": cam.height,
                                  "params": [round(float(p), 4) for p in cam.params]}})
    sc = np.array([s for _, s in kept])
    summary = {"clip": os.path.basename(a.clip), "fps_kept": a.fps, "width": a.width,
               "decoded_frames": len(frames), "kept_frames": len(kept),
               "sharpness": {"p10": round(float(np.percentile(sc, 10)), 1), "median": round(float(np.median(sc)), 1),
                             "p90": round(float(np.percentile(sc, 90)), 1)},
               "models": models,
               "registered_best": models[0]["registered"] if models else 0,
               "seconds": {"extract": round(t_extract), "features_match": round(t_match), "map": round(t_map)}}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)

    if models:
        r = recs[models[0]["id"]]
        pts = np.array([p.xyz for p in r.points3D.values()])
        cams = np.array([im.projection_center() for im in r.images.values() if im.has_pose])
        # top-down: the two axes of largest camera spread
        allp = np.vstack([cams, pts])
        lo, hi = np.percentile(allp, 2, axis=0), np.percentile(allp, 98, axis=0)
        ax = np.argsort(hi - lo)[::-1][:2]
        S = 1200
        canvas = np.full((S, S, 3), 255, np.uint8)
        span = max((hi - lo)[ax]) or 1.0
        def px(v):
            return ((v[:, ax] - lo[ax]) / span * (S - 80) + 40).astype(int)
        for x, y in px(pts):
            if 0 <= x < S and 0 <= y < S:
                canvas[y, x] = (90, 90, 90)
        for x, y in px(cams):
            cv2.circle(canvas, (int(x), int(y)), 4, (0, 114, 178), -1)  # Okabe-Ito blue
        cv2.putText(canvas, f"{summary['clip']}: {models[0]['registered']}/{len(kept)} frames, "
                    f"{models[0]['points']} pts, {models[0]['mean_reproj_px']} px",
                    (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imwrite(os.path.join(out, "topdown.png"), canvas)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
