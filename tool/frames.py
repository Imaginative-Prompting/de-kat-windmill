"""Full-rate software proxy decode, extracted from tools/track/decode.py (5f00b14)."""
from fractions import Fraction
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from ingest import config_digest, digest, ffprobe, fingerprint, write_report


def clock_ticks(path, row):
    packets = ffprobe(path, "-show_packets", "-show_entries", "packet=pts,flags")["packets"]
    # B frames reorder packet arrival. Discard-marked preroll is outside the edit list.
    pts = sorted(int(p["pts"]) for p in packets if "pts" in p and "D" not in p.get("flags", ""))
    if not pts or len(pts) != len(packets) or len(set(pts)) != len(pts) or row["declared_frames"] not in (None, len(pts)):
        frames = ffprobe(path, "-threads", "2", "-show_frames", "-show_entries", "frame=best_effort_timestamp")["frames"]
        if any("best_effort_timestamp" not in f for f in frames):
            raise ValueError(f"{path.name}: decoded frames lack presentation timestamps")
        pts = [int(f["best_effort_timestamp"]) for f in frames]
    if not pts or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError(f"{path.name}: ambiguous display sequence")
    return pts


def sizes(row):
    if row["display_size"] is None or row.get("pixel_aspect") not in (None, "0:1", "1:1"):
        raise ValueError(f"{row['id']}: rectify display transform and pixel aspect before tracking")
    if row.get("display_matrix"):
        # Accept the phone's right-angle rotations; OpenCV ignores matrix skew, reflection and scale.
        matrix = [list(map(int, line.split(":")[1].split())) for line in row["display_matrix"].strip().splitlines()]
        a, b = matrix[0][:2]
        c, d = matrix[1][:2]
        if sorted([abs(a),abs(b)]) != [0,65536] or a*d-b*c != 65536**2 or a*c+b*d != 0:
            raise ValueError(f"{row['id']}: unsupported non-rotation display matrix")
    w, h = row["display_size"]
    ratio = min(1, 1920 / max(w, h))
    return (max(1, round(w * ratio)), max(1, round(h * ratio)))


def decode(path, row, output):
    pts = clock_ticks(path, row)
    tick = Fraction(row["time_base"])
    size = sizes(row)
    thumb_size = tuple(max(1, round(n * 96/max(size))) for n in size)
    frames = output / "frames"
    frames.mkdir(parents=True)
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 5,
                           cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    rows = []
    thumbs = np.lib.format.open_memmap(output / "thumbs.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(pts), thumb_size[1], thumb_size[0]))
    encoded_hash = hashlib.sha256()
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_ORIENTATION_META) % 360 != -row["rotation_ccw_deg"] % 360:
            raise ValueError(f"{path.name}: decoder cannot reproduce stream orientation")
        for i, stamp in enumerate(pts):
            ok, img = cap.read()
            if not ok or list(img.shape[1::-1]) != row["display_size"]:
                raise ValueError(f"{path.name}: missing or wrongly oriented frame {i}")
            backend_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if i == 0:
                offset = min((0, pts[0]), key=lambda start: abs(float((stamp - start)*tick) - backend_time))
            if abs(float((stamp - offset) * tick) - backend_time) > float(tick) + 1e-9:
                raise ValueError(f"{path.name} frame {i}: decoded time disagrees with PTS {stamp}")
            proxy = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(proxy, cv2.COLOR_BGR2GRAY)
            thumbs[i] = cv2.resize(gray, thumb_size, interpolation=cv2.INTER_AREA)
            score = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            name = f"f{i:06d}.jpg"
            ok, jpeg = cv2.imencode(".jpg", proxy, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise OSError(f"JPEG encoding failed at {i}")
            (frames / name).write_bytes(jpeg.tobytes())
            encoded_hash.update(jpeg)
            rows.append(dict(frame=i, pts=stamp, time_s=float((stamp - pts[0])*tick), sharpness=score, name=name))
        if cap.read()[0]:
            raise ValueError(f"{path.name}: decoded additional frames absent from timestamp index")
    finally:
        cap.release()
        thumbs.flush()
        del thumbs
    threshold = float(np.percentile([r["sharpness"] for r in rows], 10))
    for r in rows:
        r["blurred"] = r["sharpness"] < threshold
    write_report(output / "frames.json", dict(clip=row["id"], source_sha256=row["sha256"], frame_base=0,
                 time_base=str(tick), first_pts=pts[0], width=size[0], height=size[1],
                 source_width=row["display_size"][0], source_height=row["display_size"][1],
                 jpeg_quality=95, sharpness_method="proxy grayscale Laplacian variance; blurred below clip p10",
                 blur_threshold=threshold, frames=rows))
    write_report(output / "checksums.json", dict(frames_json=digest(output / "frames.json"),
                 thumbs_npy=digest(output / "thumbs.npy"), ordered_jpegs=encoded_hash.hexdigest()))
    return len(rows)


def check_bundle(output, row):
    sums = json.loads((output / "checksums.json").read_text())
    manifest = output / "frames.json"
    meta = json.loads(manifest.read_text())
    if meta["source_sha256"] != row["sha256"] or sums["frames_json"] != digest(manifest):
        raise ValueError(f"{output}: existing frame index differs from its recorded hash or source")
    h = hashlib.sha256()
    for r in meta["frames"]:
        h.update((output / "frames" / r["name"]).read_bytes())
    if h.hexdigest() != sums["ordered_jpegs"] or digest(output / "thumbs.npy") != sums["thumbs_npy"]:
        raise ValueError(f"{output}: proxy or thumbnail checksum mismatch")
    return len(meta["frames"])


def frame_stage(cfg, root, work, clip_ids):
    inventory_path = work / "ingest.json"
    if not inventory_path.is_file():
        raise ValueError("Run ingest before frames")
    inventory = json.loads(inventory_path.read_text())
    if inventory.get("config_sha256") != config_digest(cfg):
        raise ValueError("Project config has changed; run ingest again")
    clips = [m for m in inventory["media"] if m["kind"] == "clip"]
    if bad := set(clip_ids) - {r["id"] for r in clips}:
        raise ValueError(f"Unknown clip(s): {sorted(bad)}")
    for r in clips:
        if clip_ids and r["id"] not in clip_ids:
            continue
        path = root / r["file"]
        before = fingerprint(path)
        if digest(path) != r["sha256"]:
            raise ValueError(f"{r['id']}: media changed; run ingest again")
        parent = work / "frames" / r["id"]
        parent.mkdir(parents=True, exist_ok=True)
        output = parent / ("v1-" + r["sha256"])
        if output.is_dir():
            count = check_bundle(output, r)
        else:
            with TemporaryDirectory(dir=parent) as tmp:
                staged = Path(tmp) / "bundle"
                count = decode(path, r, staged)
                if before != fingerprint(path):
                    raise ValueError(f"{r['id']}: source changed during decode")
                try:
                    staged.rename(output)
                except OSError:
                    if not output.is_dir():
                        raise
                    count = check_bundle(output, r)
        print(f"{r['id']}: {count} full-rate proxy frames, {output}", flush=True)
