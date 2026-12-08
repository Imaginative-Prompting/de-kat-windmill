"""Full-rate shared-camera SfM, using pycolmap 4.2 on CPU."""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import pycolmap as pc

from decode import ROOT, TRACK, write_json


def run(clip, step, threads, *, overlap=21, quadratic=False, feature_width=1600,
        max_features=2600, focal_px=None, database="sift.db", model_dir=None):
    root = TRACK / clip
    db = root / database
    frames = root / "frames"
    meta = json.loads((root / "frames.json").read_text())
    names = [r["name"] for r in meta["frames"]]
    common = dict(database_path=db, image_path=frames)
    if step == "extract":
        # A measured focal from each clip's earlier independent SfM; joint BA refines it.
        if focal_px is None:
            probe = json.loads((ROOT / f"local/probe-solve/IMG_{clip}/summary.json").read_text())
            prior = probe["models"][0]["camera"]
            focal_px = sum(prior["params"][:2]) / 2 * meta["width"] / prior["w"]
        reader = pc.ImageReaderOptions(camera_model="RADIAL",
            camera_params=f"{focal_px},{meta['width']/2},{meta['height']/2},0,0")
        opts = pc.FeatureExtractionOptions(max_image_size=feature_width, num_threads=threads, use_gpu=False)
        opts.sift.max_num_features = max_features
        pc.extract_features(**common, image_names=names, camera_mode=pc.CameraMode.SINGLE,
                            reader_options=reader, extraction_options=opts, device=pc.Device.cpu)
        with sqlite3.connect(db) as conn:
            counts = conn.execute("select count(*), min(rows) from keypoints").fetchone()
            assert counts[0] == len(names), counts
    elif step == "match":
        vocab = TRACK / "vocab_tree_faiss_flickr100K_words32K.bin"
        if not vocab.is_file():
            raise FileNotFoundError(vocab)
        opts = pc.SequentialPairingOptions(overlap=overlap, quadratic_overlap=quadratic,
            loop_detection=True, loop_detection_period=8, loop_detection_num_images=16,
            loop_detection_min_index_distance=40, loop_detection_max_num_features=1200,
            vocab_tree_path=vocab, num_threads=threads)
        matching = pc.FeatureMatchingOptions(num_threads=threads, use_gpu=False)
        verify = pc.TwoViewGeometryOptions(compute_relative_pose=True)
        pc.match_sequential(db, matching_options=matching, pairing_options=opts,
                            verification_options=verify, device=pc.Device.cpu)
    else:
        out = root / (model_dir or step)
        out.mkdir(exist_ok=True)
        if step == "global":
            opts = pc.GlobalPipelineOptions(num_threads=threads, random_seed=17)
            mapper = opts.mapper
            mapper.global_positioning.use_gpu = False
            mapper.bundle_adjustment.ceres.use_gpu = False
            mapper.bundle_adjustment.ceres.solver_options.num_threads = threads
            mapper.track_required_tracks_per_view = 650
            models = pc.global_mapping(**common, output_path=out, options=opts)
        else:
            opts = pc.IncrementalPipelineOptions(num_threads=threads, random_seed=17,
                ba_use_gpu=False, min_model_size=4, ba_global_frames_ratio=1.35,
                ba_global_points_ratio=1.35, ba_global_max_num_iterations=45)
            opts.mapper.init_min_tri_angle = 8
            opts.ba_global_max_refinements = 2
            models = pc.incremental_mapping(**common, output_path=out, options=opts)
        reports = []
        for key, model in models.items():
            model.update_point_3d_errors()
            reports.append(dict(model=key, registered=model.num_reg_images(), points=model.num_points3D(),
                                mean_reprojection_px_1080p=model.compute_mean_reprojection_error(),
                                intrinsics=next(iter(model.cameras.values())).params.tolist()))
        write_json(root / (out.name + ".json"), reports)
        print(reports, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["2053", "2052"])
    parser.add_argument("steps", nargs="+", choices=["decode", "extract", "match", "global", "incremental"])
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--overlap", type=int, default=21, help="COLMAP sequential overlap; 21 covers offsets 1–20")
    parser.add_argument("--quadratic-overlap", action="store_true", help="Use exponential offsets for probe parity")
    parser.add_argument("--feature-width", type=int, default=1600)
    parser.add_argument("--max-features", type=int, default=2600)
    parser.add_argument("--focal-px", type=float, help="Initial focal at 1920; default uses this clip's earlier SfM")
    parser.add_argument("--database", default="sift.db")
    parser.add_argument("--model-dir", help="Output model directory below this clip's track directory")
    args = parser.parse_args()
    for step in args.steps:
        start = time.monotonic()
        if step == "decode":
            from decode import decode
            decode(args.clip)
        else:
            run(args.clip, step, args.threads, overlap=args.overlap, quadratic=args.quadratic_overlap,
                feature_width=args.feature_width, max_features=args.max_features, focal_px=args.focal_px,
                database=args.database, model_dir=args.model_dir)
        print(step, round(time.monotonic() - start, 1), "seconds", flush=True)
