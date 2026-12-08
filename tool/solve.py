"""Full-rate CPU SIFT / sequential + loop matching. Derived from tools/track/solve.py f9a99cf."""
import json
import os
from pathlib import Path
import sqlite3
import time
from tempfile import TemporaryDirectory
from uuid import uuid4

import pycolmap as pc

from frames import check_bundle
from ingest import config_digest, digest, write_report


def solve(cfg, root, work, args):
    inventory = json.loads((work / "ingest.json").read_text())
    if config_digest(cfg) != inventory.get("config_sha256"):
        raise ValueError("Run ingest for the current config before solve")
    row = next((r for r in inventory["media"] if r["id"] == args.clip[0] and r["kind"] == "clip"), None)
    if not row:
        raise ValueError(f"Unknown clip: {args.clip[0]}")
    bundle = work / "frames" / row["id"] / ("v1-" + row["sha256"])
    if not bundle.is_dir() or digest(root / row["file"]) != row["sha256"]:
        raise ValueError(f"Ingest and decode the current {row['id']} before solve")
    check_bundle(bundle, row)
    meta = json.loads((bundle / "frames.json").read_text())
    names = [r["name"] for r in meta["frames"]]
    vocab = args.vocab.resolve(strict=True)
    vocab_hash = digest(vocab)
    if args.vocab_sha256 and vocab_hash != args.vocab_sha256:
        raise ValueError("Loop vocabulary SHA-256 differs from the requested one")
    w, h = meta["width"], meta["height"]
    if args.focal_px is not None:
        focal, origin = args.focal_px, "explicit initial focal at the proxy resolution"
    elif row["focal"]:
        focal, origin = w * row["focal"]["horizontal36mm"] / 36, row["focal"]["source"]
    else:
        focal, origin = 1.2 * max(w,h), "unmeasured initial seed; verify the fitted intrinsics independently"
    base = work / "solve" / row["id"]
    base.mkdir(parents=True, exist_ok=True)
    final = base / ("run-" + uuid4().hex[:12])
    threads = args.threads
    with TemporaryDirectory(dir=base) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        db = out / "sift.db"
        images = bundle / "frames"
        times = {}
        started = time.monotonic()
        reader = pc.ImageReaderOptions(camera_model="RADIAL", camera_params=f"{focal},{w/2},{h/2},0,0")
        features = pc.FeatureExtractionOptions(max_image_size=1600, num_threads=threads, use_gpu=False)
        features.sift.max_num_features = 2600
        pc.extract_features(database_path=db, image_path=images, image_names=names, camera_mode=pc.CameraMode.SINGLE,
                            reader_options=reader, extraction_options=features, device=pc.Device.cpu)
        with sqlite3.connect(db) as conn:
            offered = {r[0] for r in conn.execute("SELECT name FROM images JOIN keypoints USING (image_id)")}
        if offered != set(names):
            raise ValueError("Feature extraction skipped frames")
        times["extract"] = time.monotonic() - started
        start = time.monotonic()
        pairs = pc.SequentialPairingOptions(overlap=args.overlap, quadratic_overlap=args.quadratic_overlap,
            loop_detection=True, loop_detection_period=8, loop_detection_num_images=16,
            loop_detection_min_index_distance=40, loop_detection_max_num_features=1200,
            vocab_tree_path=vocab, num_threads=threads)
        pc.match_sequential(db, matching_options=pc.FeatureMatchingOptions(num_threads=threads, use_gpu=False),
                            pairing_options=pairs, verification_options=pc.TwoViewGeometryOptions(compute_relative_pose=True),
                            device=pc.Device.cpu)
        times["match"] = time.monotonic() - start
        start = time.monotonic()
        models_dir = out / "models"
        models_dir.mkdir()
        opts = pc.GlobalPipelineOptions(num_threads=threads, random_seed=17)
        opts.mapper.global_positioning.use_gpu = False
        opts.mapper.bundle_adjustment.ceres.use_gpu = False
        opts.mapper.bundle_adjustment.ceres.solver_options.num_threads = threads
        opts.mapper.track_required_tracks_per_view = 650
        models = pc.global_mapping(database_path=db, image_path=images, output_path=models_dir, options=opts)
        times["map"] = time.monotonic() - start
        by_name = {r["name"]: r["frame"] for r in meta["frames"]}
        reports, registered = [], set()
        for key, model in sorted(models.items()):
            ordinals = sorted(by_name[im.name] for im in model.images.values() if im.has_pose)
            registered.update(ordinals)
            model.update_point_3d_errors()
            reports.append(dict(model=key, registered=len(ordinals), frames=ordinals, points=model.num_points3D(),
                                mean_reprojection_px=model.compute_mean_reprojection_error(),
                                intrinsics=next(iter(model.cameras.values())).params.tolist()))
        report = dict(clip=row["id"], source_sha256=row["sha256"], frame_index_sha256=digest(bundle / "frames.json"),
            vocab_sha256=vocab_hash, pycolmap=pc.__version__, sequential_overlap=args.overlap,
            quadratic_overlap=args.quadratic_overlap, loop_detection=True, threads=threads, seed=17,
            feature_max_image_size=1600, sift_max_num_features=2600, camera_model="RADIAL",
            initial_focal_px=focal, initial_focal_source=origin, proxy_size=[w,h],
            offered=len(names), registered=len(registered), unregistered=sorted(set(by_name.values())-registered),
            models=len(reports), model_reports=reports, elapsed_s=times, world_alignment=None)
        write_report(out / "report.json", report)
        os.rename(out, final)
    print(f"{len(registered)}/{len(names)} registered in {len(reports)} components. {final / 'report.json'}", flush=True)
    if not reports:
        raise ValueError("No reconstruction; inspect the retained solve and frame evidence")
