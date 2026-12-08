"""Resolve independently cited evidence and cut context thumbnails from existing images on CPU."""

from functools import lru_cache
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def clip_id(clip):
    return Path(clip).stem.upper()


def sheet_frame(times, nominal):
    # FFmpeg fps=2:start_time=0 (round=near) keeps the last input whose
    # timestamp rounds to this output tick or an earlier one. A PTS on
    # the upper half-tick belongs to the next output, including VFR.
    if nominal is None or nominal < 0 or abs(2 * nominal - round(2 * nominal)) > 1e-7:
        return None
    if nominal > times[-1] + 0.25:
        return None
    frame = int(np.searchsorted(times, nominal + 0.25 - 1e-9) - 1)
    return max(0, frame)


@lru_cache(maxsize=6)
def picture(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


@lru_cache(maxsize=3)
def video_picture(path, frame, pts_s):
    def open_clip():
        return cv2.VideoCapture(
            path,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE],
        )

    cap = open_clip()
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - pts_s) > 0.002:
            cap.release()
            cap = open_clip()
            for _ in range(frame + 1):
                if not cap.grab():
                    raise ValueError(f"Missing frame {frame} of {path}")
            ok, bgr = cap.retrieve()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - pts_s) > 0.002:
            raise ValueError(f"Decoded exposure differs from {path} f{frame} ({pts_s} s)")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


class Evidence:
    def __init__(self, root, floor, doc):
        self.root, self.floor, self.doc = root, floor, doc
        self.out = root / "review/audit" / (floor + "-reconcile-crops")
        self.out.mkdir(parents=True, exist_ok=True)
        self.media = {
            clip_id(p.name): p for p in (root / "data/capture-2026-11-30").glob("*") if p.is_file()
        }
        previous = self.out.parent / (floor + "-reconcile.json")
        saved = json.loads(previous.read_text()) if previous.is_file() else {}
        self.old = {(i["source"], i["id"]): i for side in ("a", "b") for i in saved.get(side, [])}
        self.cams = doc["cameras"]
        self.tracks = {}
        self.sheets = {}
        self.times = {}
        self.pts = {}
        self.sheet_sources = set()
        for source in {i["source"] for i in doc["items"]}:
            method = json.loads((root / source).read_text()).get("methodology", {})
            if "fps=2:start_time=0," in method.get("sheet_command", ""):
                self.sheet_sources.add(source)
        clips = {clip_id(e["clip"]) for i in doc["items"] for e in i["evidence"] + i["plan_points"]}
        for clip in clips:
            folder = root / "local/track" / clip.removeprefix("IMG_")
            if (folder / "frames.json").is_file():
                rows = json.loads((folder / "frames.json").read_text())["frames"]
                self.tracks[clip] = (folder, rows)
                self.times[clip] = np.array([r["time_s"] for r in rows])
                self.pts[clip] = [r["pts"] for r in rows]
            elif clip in self.media and self.media[clip].suffix.lower() in (".mov", ".mp4"):
                cmd = [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_packets",
                    "-show_entries",
                    "packet=pts:stream=time_base",
                    "-of",
                    "json",
                    str(self.media[clip]),
                ]
                probe = json.loads(subprocess.check_output(cmd))
                tb = Fraction(probe["streams"][0]["time_base"])
                self.pts[clip] = sorted(int(r["pts"]) for r in probe["packets"])
                self.times[clip] = np.asarray(self.pts[clip]) * float(tb)
            self.read_sheets(clip)

    def read_sheets(self, clip):
        # Pass B retained its 2-column by 3-row inspection sheets after removing the individual
        # review frames. Recover each tile and, when available, verify it against full-rate pixels.
        folder = self.root / "local/audit-b/sheets" / clip
        if not folder.is_dir():
            return
        track = self.tracks.get(clip)
        thumbs = None
        if track and (track[0] / "thumbs.npy").is_file():
            t = np.load(track[0] / "thumbs.npy")
            th, tw = t.shape[1:]
            thumbs = t.reshape(len(t), -1).astype(np.float32)
            thumbs -= thumbs.mean(axis=1, keepdims=True)
            thumbs /= np.maximum(np.linalg.norm(thumbs, axis=1, keepdims=True), 1e-9)
        for p in sorted(folder.glob("s_*_t*-*.jpg")):
            m = re.search(r"_t([\d.]+)-([\d.]+)\.jpg$", p.name)
            if not m:
                continue
            first, last = map(float, m.groups())
            im = picture(str(p))
            w, h = im.width // 2, im.height // 3
            if abs(w / h - 16 / 9) > 0.03:
                continue
            for j in range(round((last - first) * 2) + 1):
                at = first + j * 0.5
                x = (j % 2) * w
                y = (j // 2) * h
                box = [x, y, x + w, y + h]
                row = dict(
                    clip=clip,
                    time_s=at,
                    frame=None,
                    pts_s=None,
                    file=str(p.relative_to(self.root)),
                    tile=box,
                )
                if thumbs is not None:
                    view = (
                        cv2.resize(
                            np.asarray(im.crop(box).convert("L")), (tw, th), interpolation=cv2.INTER_AREA
                        )
                        .astype(np.float32)
                        .ravel()
                    )
                    view -= view.mean()
                    corr = thumbs @ (view / max(1e-9, np.linalg.norm(view)))
                    best, second = np.argsort(corr)[-2:][::-1]
                    if corr[best] > 0.95 and corr[best] - corr[second] > 0.002:
                        row.update(
                            frame=int(best),
                            pts_s=float(self.times[clip][best]),
                            identity="matched source pixels",
                        )
                self.sheets[(clip, at)] = row

    def track_file(self, clip, frame):
        if clip in self.tracks:
            folder, rows = self.tracks[clip]
            if 0 <= frame < len(rows):
                for group in ("keyframes", "frames"):
                    p = folder / group / rows[frame]["name"]
                    if p.is_file():
                        return str(p.relative_to(self.root))
        for c in self.cams:
            if c["clip"] == clip and c.get("frame") == frame and (self.root / c["frame_file"]).is_file():
                return c["frame_file"]
        return None

    def cited(self, item):
        refs = []
        for e in item["evidence"]:
            clip = clip_id(e["clip"])
            where = e.get("where", e.get("frame_region", ""))
            for t in e.get("times_s") or [e.get("time_s")]:
                ref = dict(clip=clip, time_s=t, frame=None, pts_s=None, where=where)
                times = self.times.get(clip)
                if e.get("frame") is not None:
                    f = e["frame"]
                    ref.update(
                        frame=f,
                        pts_s=float(times[f]) if times is not None else e.get("pts_s"),
                        file=self.track_file(clip, f),
                    )
                elif clip in self.media and self.media[clip].suffix.lower() in (".jpg", ".jpeg", ".png"):
                    ref.update(
                        frame=0,
                        pts_s=0,
                        file=str(self.media[clip].relative_to(self.root)),
                        identity="still",
                    )
                elif t is not None and e.get("end_s") is not None and times is not None:
                    lo = int(np.searchsorted(times, t - 1e-7))
                    hi = int(np.searchsorted(times, e["end_s"] + 1e-7, side="right") - 1)
                    ref.update(end_s=e["end_s"], identity="cited time interval")
                    if lo <= hi and lo < len(times):
                        ref.update(
                            frame=lo, end_frame=hi, pts_s=float(times[lo]), end_pts_s=float(times[hi])
                        )
                elif (clip, t) in self.sheets and "/b/" in item["source"]:
                    ref.update(self.sheets[clip, t])
                if (
                    item["source"] in self.sheet_sources
                    and ref["frame"] is None
                    and times is not None
                    and e.get("times_s")
                ):
                    frame = sheet_frame(times, t)
                    if frame is not None:
                        ref.update(
                            frame=frame,
                            pts_s=float(times[frame]),
                            file=self.track_file(clip, frame),
                            identity="pass B fps=2 reproduction",
                        )
                if ref["frame"] is not None and clip in self.pts:
                    ref["pts"] = self.pts[clip][ref["frame"]]
                    if ref.get("end_frame") is not None:
                        ref["end_pts"] = self.pts[clip][ref["end_frame"]]
                refs.append(ref)
        return refs

    def choices(self, item, refs):
        for g in item["plan_points"]:
            clip = clip_id(g["clip"])
            f = g.get("frame")
            t = g["time_s"]
            path = (
                g.get("file_rel")
                or g.get("frame_reference")
                or (self.track_file(clip, f) if f is not None else None)
            )
            if not path:
                c = next(
                    (
                        c
                        for c in self.cams
                        if c["clip"] == clip and c.get("time_s") == t and c.get("frame") is not None
                    ),
                    None,
                )
                if c:
                    path = c["frame_file"]
                    f = c["frame"]
            if path and (self.root / path).is_file():
                times = self.times.get(clip)
                yield dict(
                    clip=clip,
                    time_s=t,
                    frame=f,
                    pts_s=float(times[f]) if times is not None and f is not None else g.get("pts_s"),
                    file=path,
                    pixels=g["pixels"],
                    image_size=g.get("image_size"),
                    identity="labelled contacts",
                )
        # Prefer a verified exposure when an item also lists a time-only inspection tile.
        for ref in sorted(refs, key=lambda ref: ref["frame"] is None):
            if ref.get("file"):
                yield ref
            elif ref.get("end_frame") is not None:
                # Representative in the actual cited interval. Do not label it as a frame the pass used for a contact.
                clip = ref["clip"]
                mid = (ref["frame"] + ref["end_frame"]) // 2
                options = sorted(range(ref["frame"], ref["end_frame"] + 1), key=lambda f: abs(f - mid))
                for f in options:
                    path = self.track_file(clip, f)
                    if path:
                        yield dict(
                            ref,
                            frame=f,
                            pts_s=float(self.times[clip][f]),
                            file=path,
                            identity="source within cited interval",
                        )
                        break
                else:
                    for (c, t), s in self.sheets.items():
                        if c == clip and ref["time_s"] <= t <= ref["end_s"]:
                            yield dict(
                                s, where=ref["where"], identity="inspection tile within cited interval"
                            )
                            break
            elif ref.get("frame") is not None:
                path = self.track_file(ref["clip"], ref["frame"])
                if path:
                    yield dict(ref, file=path)

    def thumbnail(self, item):
        refs = self.cited(item)
        prior = self.old.get((item["source"], item["id"]), {})
        if item["evidence"] == prior.get("evidence"):
            verified = {
                (e["clip"], e["time_s"], e["where"]): e
                for e in prior.get("evidence_frames", [])
                if e["frame"] is not None
            }
            for e in refs:
                old = verified.get((e["clip"], e["time_s"], e["where"]))
                if old and e["frame"] is None:
                    e.update(old)
        item["evidence_frames"] = refs
        c = next(
            (s for s in self.choices(item, refs) if s.get("file") and (self.root / s["file"]).is_file()),
            None,
        )
        if (
            not c
            and item["evidence"] == prior.get("evidence")
            and prior.get("thumbnail")
            and (self.out.parent / prior["thumbnail"]).is_file()
        ):
            item.update(thumbnail=prior["thumbnail"], thumbnail_evidence=prior["thumbnail_evidence"])
            return
        if not c:
            for e in refs:
                times = self.times.get(e["clip"])
                if times is None or e["time_s"] is None:
                    continue
                f = (
                    e["frame"]
                    if e["frame"] is not None
                    else min(len(times) - 1, int(np.searchsorted(times, e["time_s"])))
                )
                c = dict(
                    e,
                    frame=f,
                    pts_s=float(times[f]),
                    video=str(self.media[e["clip"]].relative_to(self.root)),
                    identity="source review frame at cited time",
                )
                break
        if c:
            if "video" in c:
                im = video_picture(str(self.root / c["video"]), c["frame"], c["pts_s"])
            else:
                im = picture(str(self.root / c["file"]))
            if c.get("tile"):
                im = im.crop(c["tile"])
            w, h = im.size
            if c.get("pixels"):
                size = c.get("image_size") or [w, h]
                px = np.asarray(c["pixels"]) * [w / size[0], h / size[1]]
                left, right = px[:, 0].min(), px[:, 0].max()
                top, bottom = px[:, 1].min(), px[:, 1].max()
                # Include the object above the labelled floor contact.
                box = [left - 0.17 * w, top - 0.45 * h, right + 0.17 * w, bottom + 0.11 * h]
            else:
                region = c.get("where", "").lower()
                left, right = ("left" in region), ("right" in region)
                top, bottom = (
                    any(v in region for v in ["upper", "ceiling", "top "]),
                    any(v in region for v in ["lower", "bottom"]),
                )
                box = [
                    0 if not right or left else 0.36 * w,
                    0 if not bottom or top else 0.31 * h,
                    w if not left or right else 0.64 * w,
                    h if not top or bottom else 0.69 * h,
                ]
            box = [int(max(0, box[0])), int(max(0, box[1])), int(min(w, box[2])), int(min(h, box[3]))]
            c["context_crop_px"] = box
            im = im.crop(box)
        elif item["model_xy"] and item.get("model", {}).get("status") == "extra":
            x, y = item["model_xy"]
            im = Image.new("RGB", (450, 280), "white")
            draw = ImageDraw.Draw(im)

            def screen(p):
                return (225 + (p[0] - x) * 30, 145 - (p[1] - y) * 30)

            for a, b in self.doc["lines"]:
                draw.line([screen(a), screen(b)], fill="#888888", width=2)
            draw.ellipse((219, 139, 231, 151), outline="#D55E00", width=3)
            draw.text((8, 8), "Model section / item centre", fill="black")
            c = dict(identity="model-only section", model_xy_m=[x, y])
        else:
            item.update(thumbnail=None, thumbnail_evidence=None)
            return
        im.thumbnail((520, 330), Image.Resampling.LANCZOS)
        pass_id = Path(item["source"]).parent.name
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", item["id"])
        path = self.out / (pass_id + "-" + safe + ".jpg")
        im.save(path, quality=90)
        item.update(thumbnail=str(path.relative_to(self.out.parent)), thumbnail_evidence=c)


if __name__ == "__main__":
    doc = json.load(sys.stdin)
    ctx = Evidence(Path(sys.argv[1]), sys.argv[2], doc)
    for item in doc["items"]:
        ctx.thumbnail(item)
    print(json.dumps(doc["items"], allow_nan=False))
