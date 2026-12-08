"""Track a short clip per frame in the walks' world: one SfM of every frame of the clip together with certified reference frames
of a walk that saw the same place, the reference cameras then HELD at their world poses.

    local/venv/bin/python tools/track/register_clip.py <clip> --refs 2052:0-536:3 [--refs 2053:283-1701:6] --focal-mm 15.78 \
        --destination local/track/<clip>/candidate-<date> [--steps decode extract match map align] [--ref-cameras 2052=<file>]

Steps:
- decode: every frame of IMG_<clip>.mov at 1920 on its long side (autorotated: 2039 is portrait) as clip/f<ordinal>.jpg, with each
  frame's exact PTS; the reference frames as r<ref>/f<ordinal>.jpg (cloned from a walk's 1080p proxies when they exist, else decoded).
  Only reference frames marked reliable in their manifest are used.
- extract: SIFT at full size, 8,000 a frame; one camera per folder, each with its MEASURED intrinsics (the clip: --focal-mm on the
  36 mm-wide convention, k = 0, the clip's own SfM; a walk: its published K and k), never refined.
- match: the clip's frames sequentially (1..8, 12, 16, 24 apart), every --cross-every-th clip frame against EVERY reference frame (no
  pose prior: a prior on the octagon could pick the wrong flat), the reference frames sequentially among themselves, plus a vocabulary-tree search from every second clip frame, all verified.
- map: incremental mapping. The model holding the most clip frames with at least 6 reference frames is used.
- align: a Sim(3) from the model's reference centres to their world centres (reported per reference frame), then one robust bundle
  adjustment with every reference camera held at its world pose and the intrinsics held. Each clip frame gets pos / ypr / rvec /
  tvec / K / f_mm in the walks' schema; it is reliable only if registered with reprojection <= --max-rms, >= --min-obs
  observations and >= --min-tied observations of points the reference frames also see (directly tied to the world) or within
  --chain frames of such a frame; short gaps are interpolated and marked unreliable; frames that never registered are 'unsolved'.
Writes <dir>/cameras.json and <dir>/register.json (models, alignment residuals, per-frame verdicts). Heavy (decode, SIFT, mapping).
"""
import argparse, json, shutil, subprocess
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation, Slerp

import sys
sys.path.insert(0, str(Path(__file__).parent))
from align import camera_ypr

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / "local/track"
VIDEO = ROOT / "data/capture-2026-11-30"


def probe(clip):
    src = VIDEO / f"IMG_{clip}.mov"
    meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_entries",
        "stream=time_base,width,height:stream_side_data=rotation:packet=pts", "-of", "json", str(src)]))
    st = meta["streams"][0]; num, den = map(int, st["time_base"].split("/"))
    pts = sorted(int(p["pts"]) for p in meta["packets"])
    rot = next((int(sd.get("rotation", 0)) for sd in st.get("side_data_list", []) if "rotation" in sd), 0)
    w, h = st["width"], st["height"]
    if abs(rot) == 90: w, h = h, w
    return dict(src=src, pts=pts, time_base=f"{num}/{den}", times=[p * num / den for p in pts], width=w, height=h, rotation=rot)


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def world_pose(row):
    R = cv2.Rodrigues(np.array(row["rvec"], float))[0]
    return pc.Rigid3d(pc.Rotation3d(R), np.array(row["tvec"], float))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip"); ap.add_argument("--destination", required=True)
    ap.add_argument("--refs", action="append", required=True, help="<walk>:<first>-<last>:<step>")
    ap.add_argument("--ref-cameras", action="append", default=[], help="<walk>=<cameras.json> (default local/track/<walk>/cameras.json)")
    ap.add_argument("--focal-mm", type=float, required=True, help="the clip's measured focal, 36 mm-wide convention")
    ap.add_argument("--steps", nargs="+", default=["decode", "extract", "match", "map", "align"])
    ap.add_argument("--max-rms", type=float, default=2.5); ap.add_argument("--min-obs", type=int, default=60)
    ap.add_argument("--min-tied", type=int, default=15); ap.add_argument("--chain", type=int, default=30)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--cross-every", type=int, default=6, help="every Nth clip frame is matched against every reference frame")
    ap.add_argument("--range", help="first-last: only these frames of the clip (a stretch of a walk re-solved against its own certified frames)")
    ap.add_argument("--merge-into", help="a full manifest of this clip: write <dir>/cameras-merged.json with the --range frames replaced")
    a = ap.parse_args()
    out = Path(a.destination); img = out / "images"; db = out / "db.sqlite"; out.mkdir(parents=True, exist_ok=True)
    info = probe(a.clip)
    first, last = (map(int, a.range.split("-")) if a.range else (0, len(info["pts"]) - 1))
    a.first, a.last = first, last
    long_side = 1920; scale = long_side / max(info["width"], info["height"])
    W, H = round(info["width"] * scale), round(info["height"] * scale)
    refcams = {k: v for k, v in (x.split("=", 1) for x in a.ref_cameras)}
    refs = []
    for spec in a.refs:
        walk, rng, step = spec.split(":"); lo, hi = map(int, rng.split("-"))
        rows = {r["frame"]: r for r in json.loads(Path(refcams.get(walk, TRACK / walk / "cameras.json")).read_text())["frames"]}
        frames = [f for f in range(lo, hi + 1, int(step)) if rows.get(f, {}).get("reliable") and rows[f].get("rvec")]
        refs.append(dict(walk=walk, frames=frames, rows=rows))
    if "decode" in a.steps:
        (img / "clip").mkdir(parents=True, exist_ok=True)
        proxies = TRACK / a.clip / "frames"
        if all((proxies / f"f{i:06d}.jpg").exists() for i in range(first, last + 1)) and (W, H) == (1920, 1080):
            for i in range(first, last + 1): subprocess.check_call(["cp", "-c", str(proxies / f"f{i:06d}.jpg"), str(img / "clip" / f"f{i:06d}.jpg")])
        else:
            subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", str(info["src"]), "-vf",
                                   f"select='between(n\\,{first}\\,{last})',scale={W}:{H}:flags=lanczos",
                                   "-fps_mode", "passthrough", "-q:v", "2", "-start_number", str(first), str(img / "clip" / "f%06d.jpg")])
        n = len(list((img / "clip").glob("f*.jpg")))
        if n != last - first + 1: raise SystemExit(f"decoded {n} frames, expected {last - first + 1}")
        for r in refs:
            d = img / f"r{r['walk']}"; d.mkdir(exist_ok=True)
            # The walk's 1080p proxies, else frames an earlier registration decoded (refcache), else decode now.
            cache = TRACK / r["walk"] / "refcache"; cache.mkdir(exist_ok=True)
            missing = []
            for f in r["frames"]:
                p = next((q for q in (TRACK / r["walk"] / "frames" / f"f{f:06d}.jpg", cache / f"f{f:06d}.jpg") if q.exists()), None)
                if p: subprocess.check_call(["cp", "-c", str(p), str(d / p.name)])
                else: missing.append(f)
            if missing:
                tmp = out / "tmp-decode"; tmp.mkdir(exist_ok=True)
                lo_m, hi_m = min(missing), max(missing)
                subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", str(VIDEO / f"IMG_{r['walk']}.mov"), "-vf",
                    f"select='between(n\\,{lo_m}\\,{hi_m})',scale=1920:1080:flags=lanczos", "-fps_mode", "passthrough", "-q:v", "2",
                    "-start_number", str(lo_m), str(tmp / "f%06d.jpg")])
                if len(list(tmp.glob("f*.jpg"))) != hi_m - lo_m + 1: raise SystemExit("reference decode: frame count mismatch")
                for f in missing:
                    (tmp / f"f{f:06d}.jpg").rename(d / f"f{f:06d}.jpg")
                    subprocess.check_call(["cp", "-c", str(d / f"f{f:06d}.jpg"), str(cache / f"f{f:06d}.jpg")])
                for p in tmp.glob("f*.jpg"): p.unlink()
                tmp.rmdir()
    names = sorted(str(p.relative_to(img)) for p in img.glob("*/f*.jpg"))
    common = dict(database_path=db, image_path=img)
    if "extract" in a.steps:
        db.unlink(missing_ok=True)
        opts = pc.FeatureExtractionOptions(max_image_size=1920, num_threads=a.threads, use_gpu=False)
        opts.sift.max_num_features = 8000; opts.sift.peak_threshold = 0.004
        pc.extract_features(**common, image_names=names, camera_mode=pc.CameraMode.PER_FOLDER,
                            reader_options=pc.ImageReaderOptions(camera_model="RADIAL"), extraction_options=opts, device=pc.Device.cpu)
        # Each folder's camera gets its measured intrinsics.
        d = pc.Database.open(db)
        by_folder = {}
        for im in d.read_all_images(): by_folder.setdefault(im.name.split("/")[0], im.camera_id)
        for folder, cid in by_folder.items():
            cam = d.read_camera(cid)
            if folder == "clip":
                f = a.focal_mm / 36 * W if W >= H else a.focal_mm / 36 * H  # 36 mm across the long side
                cam.params = [f, W / 2, H / 2, 0, 0]
            else:
                row = next(r for r in next(x for x in refs if f"r{x['walk']}" == folder)["rows"].values() if r.get("K"))
                s = 1920 / row["width"]; k = (row.get("distCoeffs") or [0, 0])[:2]
                cam.params = [row["K"][0][0] * s, 960, 540, k[0], k[1]]
            cam.has_prior_focal_length = True
            d.update_camera(cam)
        d.close()
    if "match" in a.steps:
        clip_names = [n for n in names if n.startswith("clip/")]
        pairs = [(clip_names[i], clip_names[i + d]) for i in range(len(clip_names)) for d in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24)
                 if i + d < len(clip_names)]
        (out / "pairs-seq.txt").write_text("".join(f"{x} {y}\n" for x, y in pairs))
        matching = pc.FeatureMatchingOptions(num_threads=a.threads, use_gpu=False)
        verify = pc.TwoViewGeometryOptions(compute_relative_pose=True)
        pc.match_image_pairs(db, matching_options=matching, pairing_options=pc.ImportedPairingOptions(match_list_path=str(out / "pairs-seq.txt")),
                             verification_options=verify, device=pc.Device.cpu)
        ref_names = [n for n in names if not n.startswith("clip/")]
        # The reference frames chain among themselves (sequential, within each walk), so they triangulate their own points.
        ref_seq = [(x, y) for i, x in enumerate(ref_names) for y in ref_names[i + 1:i + 6] if x.split("/")[0] == y.split("/")[0]]
        cross = ref_seq + [(c, r) for c in clip_names[::a.cross_every] for r in ref_names]
        (out / "pairs-cross.txt").write_text("".join(f"{x} {y}\n" for x, y in cross))
        pc.match_image_pairs(db, matching_options=matching, pairing_options=pc.ImportedPairingOptions(match_list_path=str(out / "pairs-cross.txt")),
                             verification_options=verify, device=pc.Device.cpu)
        (out / "queries.txt").write_text("".join(n + "\n" for n in clip_names[::2]))
        vt = pc.VocabTreePairingOptions(num_images=30, vocab_tree_path=str(TRACK / "vocab_tree_faiss_flickr100K_words32K.bin"),
                                        match_list_path=str(out / "queries.txt"), num_threads=a.threads)
        pc.match_vocabtree(db, matching_options=matching, pairing_options=vt, verification_options=verify, device=pc.Device.cpu)
    if "map" in a.steps:
        sfm = out / "sfm"
        if sfm.exists(): shutil.rmtree(sfm)
        sfm.mkdir()
        opts = pc.IncrementalPipelineOptions(num_threads=a.threads, random_seed=17, ba_use_gpu=False, min_model_size=6,
                                             ba_refine_focal_length=False, ba_refine_extra_params=False, ba_refine_principal_point=False)
        opts.mapper.init_min_tri_angle = 4
        pc.incremental_mapping(**common, output_path=sfm, options=opts)
    if "align" in a.steps:
        align(a, out, info, refs, W, H)


def align(a, out, info, refs, W, H):
    models = []
    for d in sorted((out / "sfm").glob("*/")):
        if not (d / "images.bin").exists(): continue
        m = pc.Reconstruction(d)
        names = [im.name for im in m.images.values() if im.has_pose]
        models.append(dict(dir=d, model=m, clip=sum(n.startswith("clip/") for n in names), refs=sum(n.startswith("r") for n in names)))
    summary = [dict(dir=str(x["dir"].name), clip_frames=x["clip"], ref_frames=x["refs"]) for x in models]
    usable = [x for x in models if x["refs"] >= 6]
    report = dict(clip=a.clip, models=summary, refs=[dict(walk=r["walk"], offered=len(r["frames"])) for r in refs])
    span = range(a.first, a.last + 1); n_frames = len(span)
    frames_out = []
    def blank(i, status, reason):
        return dict(clip=f"IMG_{a.clip}", frame=i, time_s=info["times"][i], pts=info["pts"][i], width=info["width"], height=info["height"],
                    pos=None, ypr=None, reliable=False, status=status, reliability_reason=reason)
    if not usable:
        report["verdict"] = "unsolved: no model holds 6 or more reference frames (the clip does not register to the walk)"
        frames_out = [blank(i, "unsolved", report["verdict"]) for i in span]
    else:
        best = max(usable, key=lambda x: (x["clip"], x["refs"])); m = best["model"]; report["used_model"] = best["dir"].name
        rowsby = {f"r{r['walk']}": r["rows"] for r in refs}
        im = {x.name: x for x in m.images.values() if x.has_pose}
        ref_names = [n for n in im if not n.startswith("clip/")]
        def wrow(n): return rowsby[n.split("/")[0]][int(n.split("/")[1][1:-4])]
        src = np.array([im[n].projection_center() for n in ref_names]); dst = np.array([wrow(n)["pos"] for n in ref_names])
        s, R, t = umeyama(src, dst)
        res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        keep = res < max(0.25, 3 * np.median(res))  # a ref frame mis-registered in the clip model must not steer the fit
        s, R, t = umeyama(src[keep], dst[keep]); res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        report["sim3"] = dict(scale=s, residual_cm_median=100 * float(np.median(res[keep])), residual_cm_max=100 * float(res[keep].max()),
                              refs_used=int(keep.sum()), refs_rejected=[ref_names[i] for i in np.flatnonzero(~keep)])
        m.transform(pc.Sim3d(s, pc.Rotation3d(R), t))
        used_refs = [n for n, k in zip(ref_names, keep) if k]
        for n in ref_names:
            if n in used_refs: im[n].frame.set_cam_from_world(im[n].camera_id, world_pose(wrow(n)))
        for n in ref_names:
            if n not in used_refs: m.deregister_frame(im[n].frame_id)
        im = {x.name: x for x in m.images.values() if x.has_pose}
        config = pc.BundleAdjustmentConfig()
        for n, x in im.items(): config.add_image(x.image_id)
        for n in used_refs: config.set_constant_rig_from_world_pose(im[n].frame_id)
        for cid in m.cameras: config.set_constant_cam_intrinsics(cid)
        opts = pc.BundleAdjustmentOptions(refine_focal_length=False, refine_extra_params=False, refine_principal_point=False)
        opts.ceres.use_gpu = False; opts.ceres.loss_function_type = pc.LossFunctionType.HUBER; opts.ceres.loss_function_scale = 4.0
        opts.ceres.solver_options.num_threads = a.threads; opts.ceres.solver_options.max_num_iterations = 300
        summ = pc.create_default_bundle_adjuster(opts, config, m).solve()
        report["adjustment"] = summ.brief_report()
        report["removed_observations"] = pc.ObservationManager(m).filter_all_points3D(4.0, 0.5)
        ref_pts = {p.point3D_id for n in used_refs for p in im[n].points2D if p.has_point3D()}
        verdict = {}
        for n, x in im.items():
            if not n.startswith("clip/"): continue
            i = int(n[6:-4]); pose = x.cam_from_world(); cam = m.cameras[x.camera_id]; e = []; tied = 0
            for p in x.points2D:
                if not p.has_point3D(): continue
                uv = cam.img_from_cam(pose * m.points3D[p.point3D_id].xyz)
                if uv is not None: e.append(np.linalg.norm(np.asarray(uv) - p.xy))
                tied += p.point3D_id in ref_pts
            e = np.array(e) * 1080 / min(W, H)
            verdict[i] = dict(pose=pose, rms=float(np.sqrt(np.mean(e ** 2))) if len(e) else None, obs=len(e), tied=tied)
        tied_frames = [i for i, v in verdict.items() if v["tied"] >= a.min_tied]
        f_src = a.focal_mm / 36 * max(info["width"], info["height"])
        K = [[f_src, 0, info["width"] / 2], [0, f_src, info["height"] / 2], [0, 0, 1]]
        reg = sorted(verdict)
        for i in span:
            if i in verdict:
                v = verdict[i]; Rm = v["pose"].rotation.matrix(); C = v["pose"].inverse().translation
                reasons = []
                if v["rms"] is None or v["rms"] > a.max_rms: reasons.append(f"reprojection {v['rms']} px > {a.max_rms}")
                if v["obs"] < a.min_obs: reasons.append(f"{v['obs']} observations < {a.min_obs}")
                near = min((abs(i - j) for j in tied_frames), default=10 ** 9)
                if v["tied"] < a.min_tied and near > a.chain: reasons.append(f"{v['tied']} ties to the walk's points, nearest tied frame {near} away")
                row = blank(i, "registered_world" if not reasons else "unreliable", "; ".join(reasons) or None)
                row.update(pos=C.tolist(), ypr=camera_ypr(Rm), rvec=cv2.Rodrigues(Rm)[0].ravel().tolist(), tvec=v["pose"].translation.tolist(),
                           reliable=not reasons, observations=v["obs"], tied_to_walk=v["tied"], reprojection_rms_px_1080p=v["rms"])
            else:
                lo = max((j for j in reg if j < i), default=None); hi = min((j for j in reg if j > i), default=None)
                if lo is not None and hi is not None and hi - lo <= 6:
                    w = (i - lo) / (hi - lo); P0, P1 = verdict[lo]["pose"].inverse(), verdict[hi]["pose"].inverse()
                    C = (1 - w) * P0.translation + w * P1.translation
                    Rcw = Slerp([0, 1], Rotation.from_matrix([P0.rotation.matrix(), P1.rotation.matrix()]))([w]).as_matrix()[0]
                    Rm = Rcw.T
                    row = blank(i, "interpolated", f"not registered; interpolated between f{lo} and f{hi}")
                    row.update(pos=C.tolist(), ypr=camera_ypr(Rm), rvec=cv2.Rodrigues(Rm)[0].ravel().tolist(), tvec=(-Rm @ C).tolist())
                else:
                    row = blank(i, "unsolved", "not registered in the clip+walk model")
            row.update(f_mm=a.focal_mm, K=K, distCoeffs=[0, 0, 0, 0, 0], camera_model="RADIAL")
            frames_out.append(row)
        report["frames"] = dict(registered=len(verdict), reliable=sum(r["reliable"] for r in frames_out),
                                interpolated=sum(r["status"] == "interpolated" for r in frames_out),
                                unsolved=sum(r["status"] == "unsolved" for r in frames_out), of=n_frames)
        report["per_frame"] = {i: dict(rms=v["rms"], obs=v["obs"], tied=v["tied"]) for i, v in verdict.items()}
    man = dict(clip=f"IMG_{a.clip}", frame_base=0, time_base=info["time_base"],
               world="metres; X east, Y north, Z up; ypr compass yaw, elevation, roll in degrees",
               image_coordinates="COLMAP pixel centres at half-integers; source resolution (autorotated)",
               note=f"the tracking work register_clip.py: SfM of every frame with reference frames {', '.join(a.refs)} held at their world poses",
               frames=frames_out)
    (out / "cameras.json").write_text(json.dumps(man, indent=1) + "\n")
    if a.merge_into:
        full = json.loads(Path(a.merge_into).read_text()); new = {r["frame"]: r for r in frames_out}
        def merged(r):
            n = new.get(r["frame"])
            if n is None: return r
            if n.get("pos") is None:  # not re-solved: keep the old pose, flagged
                return {**r, "reliable": False, "status": "unreliable", "reliability_reason": f"{r.get('reliability_reason') or ''}; re-solve: {n['reliability_reason']}".strip("; ")}
            return {**r, **{k: v for k, v in n.items() if k not in ("K", "f_mm", "distCoeffs", "camera_model")}, "registration": "register_clip"}
        full["frames"] = [merged(r) for r in full["frames"]]
        full.setdefault("corrections", []).append(dict(range=[a.first, a.last], by="register_clip.py", refs=a.refs, report=str(out / "register.json")))
        (out / "cameras-merged.json").write_text(json.dumps(full, indent=1) + "\n")
    (out / "register.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_frame"}, indent=1, default=str))


if __name__ == "__main__":
    main()
