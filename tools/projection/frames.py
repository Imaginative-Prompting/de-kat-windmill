"""Choose sharp source frames per second; run through gpu.py on the local Mac."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


def extract(clip, out, window=1.0):
    if window <= 0:
        raise ValueError("window must be positive")
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,color_transfer,color_primaries,color_space:stream_side_data=rotation:frame=best_effort_timestamp_time",
        "-show_frames", "-of", "json", str(clip)])
    data = json.loads(probe)
    stream = data["streams"][0]
    times = [float(f["best_effort_timestamp_time"]) for f in data["frames"]]
    if any(stream.get(k) != "bt709" for k in ("color_transfer", "color_primaries", "color_space")):
        raise ValueError("expected the Rec.709 source colour metadata of these captures")
    if any(s.get("rotation", 0) for s in stream.get("side_data_list", [])):
        raise ValueError("source rotation needs an explicit camera-coordinate transform")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pattern = str(Path(tmp) / "%06d.png")
        ffmpeg = ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-i", str(clip), "-an"]
        # Keep original decoded frame indices. Ten candidates per second for these 30 Hz sources.
        subprocess.run(ffmpeg + ["-vf", "select=not(mod(n\\,3)),scale=768:-2,format=gray",
            "-fps_mode", "vfr", "-start_number", "0", pattern], check=True)
        candidates = sorted(Path(tmp).glob("*.png"))
        if len(candidates) != len(range(0, len(times), 3)):
            raise ValueError("decoded ordinal count disagrees with frame timestamps")
        best = {}
        for i, p in enumerate(candidates):
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            h, w = gray.shape
            crop = gray[h//6:5*h//6, w//6:5*w//6]
            # Median of tiles reduces dominance of one sharp lamp, plaque or visitor.
            scores = [cv2.Laplacian(tile, cv2.CV_32F).var() for row in np.array_split(crop, 4) for tile in np.array_split(row, 4, axis=1)]
            index = 3 * i
            frame = {"frame": index, "seconds": times[index], "sharpness": float(np.median(scores))}
            bucket = int((times[index] - times[0]) / window)
            if bucket not in best or frame["sharpness"] > best[bucket]["sharpness"]:
                best[bucket] = frame
        selected = list(best.values())
        expr = "+".join(f"eq(n\\,{f['frame']})" for f in selected)
        colour = "colorspace=all=bt709:trc=iec61966-2-1:format=yuv444p,format=rgb24"
        subprocess.run(ffmpeg + ["-vf", f"select={expr},{colour}", "-fps_mode", "vfr", "-start_number", "0",
            str(Path(tmp) / "rgb-%06d.png")], check=True)
        for i, frame in enumerate(selected):
            frame["file"] = f"frame-{frame['frame']:05d}.png"
            (Path(tmp) / f"rgb-{i:06d}.png").replace(out / frame["file"])
    result = {"clip": clip.name, "width": stream["width"], "height": stream["height"], "colour": "sRGB",
              "source_frames": len(times), "window_seconds": window, "frames": selected}
    (out / "frames.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{clip.name}: {len(times)} source frames, {len(selected)} selected, {out}/frames.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--window", type=float, default=1.0)
    args = p.parse_args()
    extract(args.clip, args.out, args.window)
