"""Prepare a dense-MVS workspace for one filmed space from a clip's connected SfM model (known cameras, no re-solve).

Selects keyframes in an ordinal range (sharpest per window, blurred frames skipped), decodes exactly those presentation
ordinals from the source movie at the model's 1920x1080, and writes a COLMAP undistorted workspace (images/, sparse/,
stereo/) that both COLMAP patch-match (on a CUDA machine) and OpenMVS InterfaceCOLMAP (the Mac) read.

  local/venv/bin/python tools/recon/prep.py --clip 2052 --first 467 --last 2041 --window 7 --out local/recon/<space>/ws
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import pycolmap

ROOT = Path(__file__).resolve().parents[2]


def decode(src, picks, names, rows, raw, threads=2):
    """Sequential read (the project's verified decode, tools/track/decode.py): each decoded frame's time must equal its
    container PTS time, so an ordinal names exactly one exposure. Writes the picks at 1920x1080 (INTER_AREA), JPEG q95."""
    want = dict(zip(picks, names))
    cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_N_THREADS, threads, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    last = max(picks)
    for i in range(last + 1):
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"decode stopped at ordinal {i}")
        if i not in want:
            continue
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if abs(t - rows[i]["time_s"]) > 1 / 600 + 1e-6:
            raise SystemExit(f"ordinal {i}: decoded time {t} != frames.json {rows[i]['time_s']}")
        proxy = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(raw / want[i]), proxy, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError(want[i])
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--window", type=int, default=7, help="one keyframe per this many ordinals")
    ap.add_argument("--model", help="SfM model dir (default local/track/<clip>/connected/0)")
    ap.add_argument("--out", required=True, help="new workspace dir under local/recon/")
    ap.add_argument("--src-images", type=int, default=20, help="patch-match source images per reference")
    ap.add_argument("--only", help="comma list of ordinals (overrides the window selection; smoke tests)")
    ap.add_argument("--cameras", help="camera manifest whose frames[].reliable gates the selection (e.g. the tracking work's candidate)")
    ap.add_argument("--threads", type=int, default=2, help="decoder threads")
    ap.add_argument("--min-obs", type=int, default=300, help="least SfM observations a keyframe must have in the model")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if not str(out).startswith(str(ROOT / "local/recon")):
        raise SystemExit("--out must be under local/recon/")
    if out.exists():
        raise SystemExit(f"{out} exists; give a new workspace dir")
    track = ROOT / "local/track" / a.clip
    model = Path(a.model) if a.model else track / "connected/0"
    meta = json.loads((track / "frames.json").read_text())
    rows = {r["frame"]: r for r in meta["frames"]}
    rec = pycolmap.Reconstruction(str(model))
    obs = {im.name: im.num_points3D for im in rec.images.values()}
    reliable = None
    if a.cameras:
        reliable = {r["frame"] for r in json.loads(Path(a.cameras).read_text())["frames"] if r.get("reliable")}

    if a.only:
        picks = [int(x) for x in a.only.split(",")]
    else:
        picks = []
        for start in range(a.first, a.last + 1, a.window):
            cand = [rows[i] for i in range(start, min(start + a.window, a.last + 1))
                    if i in rows and not rows[i]["blurred"] and obs.get(rows[i]["name"], 0) >= a.min_obs
                    and (reliable is None or i in reliable)]
            if cand:
                picks.append(max(cand, key=lambda r: r["sharpness"])["frame"])
    names = [rows[i]["name"] for i in picks]

    raw = out / "raw"
    raw.mkdir(parents=True)
    decode(ROOT / f"data/capture-2026-11-30/IMG_{a.clip}.mov", picks, names, rows, raw, a.threads)

    # Trim the model to the keyframes (patch-match's automatic source choice must only see images in the workspace,
    # and the box loads the sparse model per run); points keep only keyframe observations, and need two of them.
    keep = set(names)
    for im in list(rec.images.values()):
        if im.name not in keep:
            rec.deregister_frame(im.frame_id)
    for pid in list(rec.point3D_ids()):
        if rec.points3D[pid].track.length() < 2:
            rec.delete_point3D(pid)
    trimmed = out / "sparse-trimmed"
    trimmed.mkdir()
    rec.write(str(trimmed))
    pycolmap.undistort_images(str(out), str(trimmed), str(raw), image_names=names,
                              num_patch_match_src_images=a.src_images)
    shutil.rmtree(trimmed)
    shutil.rmtree(raw)
    (out / "selection.json").write_text(json.dumps(dict(
        clip=a.clip, model=str(model), first=a.first, last=a.last, window=a.window, cameras=a.cameras,
        min_obs=a.min_obs,
        frames=[dict(frame=i, name=rows[i]["name"], time_s=rows[i]["time_s"], pts=rows[i]["pts"],
                     sharpness=rows[i]["sharpness"], sfm_obs=obs.get(rows[i]["name"], 0)) for i in picks]), indent=1) + "\n")
    print(f"{len(picks)} views -> {out}")


if __name__ == "__main__":
    main()
