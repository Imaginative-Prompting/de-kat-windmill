"""Decode the original presentation sequence. Track 1080p JPEGs on CPU; return to source for selected 4K frames."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT / "local/track"


def write_json(path, value):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def decode(clip):
    src = ROOT / f"data/capture-2026-11-30/IMG_{clip}.mov"
    dest = TRACK / clip
    frames = dest / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_entries", "stream=nb_frames,time_base,width,height:packet=pts", "-of", "json", src]))
    stream = meta["streams"][0]
    time_base = Fraction(stream["time_base"])
    pts = sorted(int(p["pts"]) for p in meta["packets"])
    assert len(pts) == len(set(pts)) == int(stream["nb_frames"])
    capture = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, 5, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    cv2.setNumThreads(2)
    rows, thumbnails = [], []
    for i, stamp in enumerate(pts):
        ok, img = capture.read()
        if not ok or img.shape[:2] != (stream["height"], stream["width"]):
            raise ValueError(f"Missing or wrongly oriented frame {i}")
        time_s = float(stamp * time_base)
        backend_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if abs(time_s - backend_time) > float(time_base):
            raise ValueError(f"Frame {i}: container time {time_s} differs from decoded time {backend_time}")
        name = f"f{i:06d}.jpg"
        proxy = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(g, cv2.CV_32F).var())
        thumbnails.append(cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA))
        if not cv2.imwrite(str(frames / name), proxy, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError(name)
        rows.append(dict(frame=i, pts=stamp, time_s=time_s, sharpness=score, name=name))
    assert not capture.read()[0]
    capture.release()
    # A relative flag for the audit. Every flagged frame still enters the mapper.
    threshold = float(np.percentile([r["sharpness"] for r in rows], 10))
    for row in rows:
        row["blurred"] = row["sharpness"] < threshold
    np.save(dest / "thumbs.npy", np.stack(thumbnails))
    write_json(dest / "frames.json", dict(clip=src.stem, frame_base=0, time_base=str(time_base),
               width=1920, height=1080, source_width=stream["width"], source_height=stream["height"], jpeg_quality=95,
               sharpness_method="1080p grayscale Laplacian variance; blurred below clip p10",
               blur_threshold=threshold, frames=rows))
    print(f"{src.stem}: {len(rows)} frames, final PTS {pts[-1]}, blur threshold {threshold:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["2053", "2052"])
    decode(parser.parse_args().clip)
