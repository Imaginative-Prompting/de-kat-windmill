"""Read local camera originals, carrying timestamp and focal provenance explicitly."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from PIL import ExifTags, Image

VIDEO = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".webm", ".3gp", ".mxf"}
PHOTO = {".jpg", ".jpeg", ".heic", ".heif", ".avif", ".png", ".tif", ".tiff", ".dng", ".webp", ".bmp", ".cr2", ".cr3", ".nef", ".arw"}


def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def ffprobe(path, *args):
    proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0", *args,
                           "-of", "json", str(path)], text=True, capture_output=True)
    if proc.returncode:
        raise ValueError(f"{path.name}: ffprobe failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def clip_metadata(path, item):
    probe = ffprobe(path, "-show_streams", "-show_format")
    if len(probe["streams"]) != 1:
        raise ValueError(f"{path.name}: expected a video stream")
    stream = probe["streams"][0]
    container = probe["format"]
    tags = container.get("tags", {})
    matrix = next((s for s in stream.get("side_data_list", []) if s["side_data_type"] == "Display Matrix"), {})
    rotation = matrix.get("rotation", 0)
    w, h = stream["width"], stream["height"]
    quarter = rotation % 180 == 90
    display = [h, w] if quarter else ([w, h] if rotation % 180 == 0 else None)
    date = tags.get("com.apple.quicktime.creationdate") or tags.get("date")
    return dict(kind="clip", stream_index=stream["index"], codec=stream["codec_name"], raster=[w, h],
                display_size=display, rotation_ccw_deg=rotation, display_matrix=matrix.get("displaymatrix"),
                pixel_aspect=stream.get("sample_aspect_ratio"), time_base=stream["time_base"],
                start_pts=stream.get("start_pts"), duration_s=float(stream.get("duration") or container["duration"]),
                declared_frames=int(stream["nb_frames"]) if "nb_frames" in stream else None,
                avg_frame_rate=stream.get("avg_frame_rate"), nominal_frame_rate=stream.get("r_frame_rate"),
                colour={k: stream[k] for k in ("color_space", "color_transfer", "color_primaries", "color_range") if k in stream},
                make=tags.get("com.apple.quicktime.make"), device=tags.get("com.apple.quicktime.model"),
                lens=tags.get("com.apple.quicktime.camera.lens_model"), captured_at=date,
                timestamp_source=("com.apple.quicktime.creationdate" if tags.get("com.apple.quicktime.creationdate")
                                  else "date" if date else None),
                container_created_at=tags.get("creation_time"), focal=item.get("focal"))


def photo_metadata(path):
    with Image.open(path) as im:
        base = im.getexif()
        tags = base.get_ifd(ExifTags.IFD.Exif)
        orientation = base.get(274, 1)
        if orientation not in range(1, 9):
            raise ValueError(f"{path.name}: invalid EXIF orientation {orientation}")
        original, offset = tags.get(36867), tags.get(36881)
        exif = {ExifTags.TAGS[k]: str(tags[k]) for k in
                (33434, 33437, 34855, 36867, 36881, 37386, 37521, 41988, 41989, 42036)
                if k in tags}
        focal = {key: float(tags[k]) for k, key in [(37386, "physical_mm"), (41989, "equivalent_35mm"),
                                                    (41988, "digital_zoom_ratio")] if k in tags}
        return dict(kind="photo", codec=im.format, raster=list(im.size), orientation=orientation,
                    display_size=list(im.size[::-1] if orientation >= 5 else im.size),
                    make=base.get(271), device=base.get(272), lens=tags.get(42036),
                    captured_at=original + (offset or "") if original else None,
                    timestamp_source="EXIF DateTimeOriginal" if original else None,
                    exif=exif, focal=focal if focal.get("physical_mm") or focal.get("equivalent_35mm") else None)


def capture_files(root):
    for path, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "archive"]
        for name in files:
            if not name.startswith(".") and Path(name).suffix.lower() in VIDEO | PHOTO:
                yield (Path(path) / name).relative_to(root).as_posix()


def fingerprint(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def ingest(cfg, root, work):
    items = cfg["clips"] + cfg["photos"]
    listed = {Path(m["file"]).as_posix() for m in items}
    if missing := sorted(set(capture_files(root)) - listed):
        raise ValueError("Unlisted capture media: " + ", ".join(missing))
    clips = {m["id"] for m in cfg["clips"]}
    rows = []
    for item in items:
        path = root / item["file"]
        before = fingerprint(path)
        sha = digest(path)
        if item.get("sha256", sha) != sha:
            raise ValueError(f"{item['id']}: original differs from configured SHA-256")
        is_clip = item["id"] in clips
        if path.suffix.lower() in (PHOTO if is_clip else VIDEO):
            raise ValueError(f"{path.name}: check whether this is a clip or a photo")
        row = clip_metadata(path, item) if is_clip else photo_metadata(path)
        if before != fingerprint(path):
            raise ValueError(f"{item['id']}: original changed while reading")
        rows.append(dict(id=item["id"], file=item["file"], sha256=sha, bytes=before[2], **row))
    gaps = {k: [r["id"] for r in rows if not r[k]] for k in ("captured_at", "lens", "focal")}
    write_report(work / "ingest.json", dict(version=1, project=cfg["id"], config_sha256=config_digest(cfg), media=rows, missing=gaps))
    print(f"{len(rows)} originals, {sum(r['bytes'] for r in rows)} bytes; {work / 'ingest.json'}")
    for key, ids in gaps.items():
        print(f"Missing {key}: {', '.join(ids) or 'none'}")
