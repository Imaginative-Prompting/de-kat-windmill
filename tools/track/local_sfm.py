"""A fresh, dense SfM of one stretch of a clip (every frame, full 1920 width), to re-link frames the clip-wide model lost.

    local/venv/bin/python tools/track/local_sfm.py <clip> <first> <last> --destination <dir> [--focal-px 834.77]
        [--steps decode extract match map] [--max-features 8000] [--overlap 30]

The clip-wide reconstruction keeps its features at 1600 px and 2,600 a frame; on close, blurred timber that loses the chain
(2052's stair, f976-977 had 2 and 0 tracked points). Here every frame of the stretch is decoded at 1920 x 1080 (zero-based
presentation ordinals, f<ordinal>.jpg), SIFT runs at full size with more features, matching is sequential with a long
quadratic overlap, and incremental mapping runs with the clip's MEASURED intrinsics held (RADIAL, the published f and k).
Include certified frames on both sides of the stretch so tools/track/bridge.py --model can hold them in the world.
Writes <dir>/frames/, <dir>/db.sqlite, <dir>/sfm/<n>/ and <dir>/sfm.json (registered frames per model, gaps, reprojection).
Heavy (decode, SIFT, mapping): run through
"""
import argparse, json, subprocess
from pathlib import Path

import pycolmap as pc

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
    ap.add_argument("--destination", required=True)
    ap.add_argument("--steps", nargs="+", default=["decode", "extract", "match", "map"])
    ap.add_argument("--focal-px", type=float, help="at 1920 wide; default: the published manifest's K / 2")
    ap.add_argument("--max-features", type=int, default=8000); ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.destination); frames = out / "frames"; db = out / "db.sqlite"
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((ROOT / "local/track" / a.clip / "cameras.json").read_text())["frames"]
    row = next(r for r in man if r.get("K"))
    f = a.focal_px or row["K"][0][0] * 1920 / row["width"]
    k1, k2 = (row.get("distCoeffs") or [0, 0])[:2]
    if "decode" in a.steps:
        frames.mkdir(exist_ok=True)
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / "data/capture-2026-11-30" / f"IMG_{a.clip}.mov"),
            "-vf", f"select='between(n\\,{a.first}\\,{a.last})',scale=1920:1080:flags=lanczos", "-fps_mode", "passthrough",
            "-q:v", "2", "-start_number", str(a.first), str(frames / "f%06d.jpg")])
    names = sorted(p.name for p in frames.glob("f*.jpg"))
    if len(names) != a.last - a.first + 1: raise SystemExit(f"decoded {len(names)} frames, expected {a.last - a.first + 1}")
    common = dict(database_path=db, image_path=frames)
    if "extract" in a.steps:
        db.unlink(missing_ok=True)
        reader = pc.ImageReaderOptions(camera_model="RADIAL", camera_params=f"{f},960,540,{k1},{k2}")
        opts = pc.FeatureExtractionOptions(max_image_size=1920, num_threads=a.threads, use_gpu=False)
        opts.sift.max_num_features = a.max_features
        opts.sift.peak_threshold = 0.004  # dim interior timber: keep weaker corners
        pc.extract_features(**common, image_names=names, camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                            extraction_options=opts, device=pc.Device.cpu)
    if "match" in a.steps:
        pairing = pc.SequentialPairingOptions(overlap=a.overlap, quadratic_overlap=True, loop_detection=False, num_threads=a.threads)
        matching = pc.FeatureMatchingOptions(num_threads=a.threads, use_gpu=False)
        pc.match_sequential(db, matching_options=matching, pairing_options=pairing,
                            verification_options=pc.TwoViewGeometryOptions(compute_relative_pose=True), device=pc.Device.cpu)
    if "map" in a.steps:
        sfm = out / "sfm"; sfm.mkdir(exist_ok=True)
        opts = pc.IncrementalPipelineOptions(num_threads=a.threads, random_seed=17, ba_use_gpu=False, min_model_size=4,
                                             ba_refine_focal_length=False, ba_refine_extra_params=False, ba_refine_principal_point=False)
        opts.mapper.init_min_tri_angle = 6
        models = pc.incremental_mapping(**common, output_path=sfm, options=opts)
        report = []
        for key, m in models.items():
            reg = sorted(int(im.name[1:-4]) for im in m.images.values() if im.has_pose)
            gaps = [[x, y] for x, y in zip(reg, reg[1:]) if y - x > 1]
            report.append(dict(model=key, registered=len(reg), first=reg[0], last=reg[-1], gaps=gaps, points=m.num_points3D(),
                               mean_reprojection_px_1080p=m.compute_mean_reprojection_error()))
        report.sort(key=lambda r: -r["registered"])
        (out / "sfm.json").write_text(json.dumps(dict(clip=a.clip, stretch=[a.first, a.last], focal_px_1920=f, models=report), indent=1) + "\n")
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
