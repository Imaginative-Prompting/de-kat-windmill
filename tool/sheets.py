"""Generate canonical watching aids (contact sheets + native-pixel coordinate grids) directly from frames.json."""
from fractions import Fraction
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from frames import check_bundle
from ingest import config_digest, digest, fingerprint, write_report

# Okabe-Ito colour-blind-safe palette (RGB).
OI_BLUE = (0, 114, 178)
OI_VERMILION = (213, 94, 0)
OI_YELLOW = (240, 228, 66)
OI_SKY = (86, 180, 233)
BG_DARK = (20, 22, 26)
FG_LIGHT = (242, 244, 247)


def _font(size):
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def select_sheet_frames(frames, fps=2.0, every_frame=False):
    """Select canonical frames from frames.json without VFR drift."""
    if not frames:
        return []
    if every_frame:
        return list(frames)
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("fps must be positive and finite")
    step = 1.0 / fps
    duration = frames[-1]["time_s"]
    chosen = []
    seen = set()
    # Walk nominal timestamps t = 0, step, 2*step, ... picking the nearest canonical frame.
    n_steps = max(1, int(math.floor(duration / step)) + 1)
    times = [r["time_s"] for r in frames]
    cursor = 0
    for k in range(n_steps):
        target = k * step
        while cursor + 1 < len(times) and abs(times[cursor + 1] - target) <= abs(times[cursor] - target):
            cursor += 1
        if cursor not in seen:
            seen.add(cursor)
            chosen.append(frames[cursor])
    if (len(frames) - 1) not in seen:
        chosen.append(frames[-1])
    return chosen


def select_grid_frames(frames, window_s=5.0, explicit=None):
    """Pick sharpest unblurred frame per time window, or explicit frame ordinals."""
    if explicit:
        by_id = {r["frame"]: r for r in frames}
        out = []
        for idx in sorted(set(explicit)):
            if idx not in by_id:
                raise ValueError(f"Requested grid frame {idx} outside clip range 0..{len(frames) - 1}")
            out.append(by_id[idx])
        return out
    if not frames:
        return []
    if not (math.isfinite(window_s) and window_s > 0):
        raise ValueError("grid-window must be positive and finite")
    buckets = {}
    for r in frames:
        b = int(r["time_s"] // window_s)
        buckets.setdefault(b, []).append(r)
    selected = []
    for b in sorted(buckets):
        cand = [r for r in buckets[b] if not r.get("blurred")] or buckets[b]
        best = max(cand, key=lambda r: (r["sharpness"], -r["frame"]))
        selected.append(best)
    return selected


def build_contact_sheets(clip_id, bundle, selected, out_dir, cols=3, rows=4, tile_width=640):
    """Render canonical contact sheets with burned-in ordinal, exact time_s, PTS and sharpness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    if per_sheet < 1 or tile_width < 64:
        raise ValueError("Invalid contact sheet grid or tile width")
    first = Image.open(bundle / "frames" / selected[0]["name"])
    fw, fh = first.size
    first.close()
    tile_h = max(1, round(tile_width * fh / fw))
    bar_h = max(22, round(tile_width * 0.042))
    pad = 8
    header_h = 34
    sheet_w = pad + cols * (tile_width + pad)
    sheet_h = header_h + pad + rows * (tile_h + bar_h + pad)
    title_font = _font(18)
    label_font = _font(max(11, round(bar_h * 0.54)))

    sheets = []
    for s_idx in range(0, len(selected), per_sheet):
        chunk = selected[s_idx : s_idx + per_sheet]
        sheet_num = s_idx // per_sheet + 1
        canvas = Image.new("RGB", (sheet_w, sheet_h), BG_DARK)
        draw = ImageDraw.Draw(canvas)
        t_start, t_end = chunk[0]["time_s"], chunk[-1]["time_s"]
        f_start, f_end = chunk[0]["frame"], chunk[-1]["frame"]
        header = (f"{clip_id}  sheet {sheet_num:02d}  "
                  f"frames f{f_start:06d}..f{f_end:06d}  "
                  f"t={t_start:.3f}s..{t_end:.3f}s  ({len(chunk)} tiles)")
        draw.text((pad, 8), header, fill=FG_LIGHT, font=title_font)

        tiles = []
        for slot, r in enumerate(chunk):
            rr, cc = divmod(slot, cols)
            x0 = pad + cc * (tile_width + pad)
            y0 = header_h + pad + rr * (tile_h + bar_h + pad)
            with Image.open(bundle / "frames" / r["name"]) as im:
                tile = im.convert("RGB").resize((tile_width, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x0, y0))
            bar_color = OI_VERMILION if r.get("blurred") else OI_BLUE
            draw.rectangle([x0, y0 + tile_h, x0 + tile_width, y0 + tile_h + bar_h], fill=bar_color)
            blur_tag = " [BLUR]" if r.get("blurred") else ""
            label = f"f{r['frame']:06d}  {r['time_s']:.3f}s  pts={r['pts']}  S={r['sharpness']:.0f}{blur_tag}"
            draw.text((x0 + 6, y0 + tile_h + 4), label, fill=FG_LIGHT, font=label_font)
            tiles.append(dict(row=rr, col=cc, frame=r["frame"], pts=r["pts"],
                              time_s=r["time_s"], sharpness=r["sharpness"], blurred=bool(r.get("blurred"))))

        fname = f"sheet-{sheet_num:03d}.jpg"
        canvas.save(out_dir / fname, quality=92)
        sheets.append(dict(file=f"sheets/{fname}", sheet=sheet_num, tiles=tiles))
    return sheets


def draw_native_grid(rgb_img, label, major_step=200, minor_step=100, view_long_edge=1920):
    """Draw a native-pixel coordinate grid on an RGB numpy array, returning a viewable PIL Image."""
    nh, nw = rgb_img.shape[:2]
    scale = min(1.0, view_long_edge / max(nw, nh))
    vw, vh = max(1, round(nw * scale)), max(1, round(nh * scale))
    im = Image.fromarray(rgb_img).resize((vw, vh), Image.Resampling.LANCZOS)

    banner_h = 38
    margin_l, margin_r, margin_t, margin_b = 58, 58, 30, 30
    canvas = Image.new("RGB", (vw + margin_l + margin_r, vh + banner_h + margin_t + margin_b), BG_DARK)
    canvas.paste(im, (margin_l, banner_h + margin_t))
    draw = ImageDraw.Draw(canvas, "RGBA")
    banner_font = _font(17)
    tick_font = _font(12)

    draw.text((12, 9), f"{label}  |  native {nw}x{nh}  grid={major_step}px (minor {minor_step}px)",
              fill=FG_LIGHT, font=banner_font)

    # Minor lines first, then major lines with native pixel labels on all 4 sides.
    if minor_step > 0 and minor_step < major_step:
        for nx in range(minor_step, nw, minor_step):
            if nx % major_step == 0:
                continue
            vx = margin_l + round(nx * scale)
            draw.line([(vx, banner_h + margin_t), (vx, banner_h + margin_t + vh)], fill=(*OI_SKY, 70), width=1)
        for ny in range(minor_step, nh, minor_step):
            if ny % major_step == 0:
                continue
            vy = banner_h + margin_t + round(ny * scale)
            draw.line([(margin_l, vy), (margin_l + vw, vy)], fill=(*OI_SKY, 70), width=1)

    for nx in range(0, nw + 1, major_step):
        vx = margin_l + min(vw, round(nx * scale))
        draw.line([(vx, banner_h + margin_t), (vx, banner_h + margin_t + vh)], fill=(*OI_YELLOW, 150), width=1)
        txt = str(nx)
        draw.text((vx - 12, banner_h + 8), txt, fill=OI_YELLOW, font=tick_font)
        draw.text((vx - 12, banner_h + margin_t + vh + 8), txt, fill=OI_YELLOW, font=tick_font)

    for ny in range(0, nh + 1, major_step):
        vy = banner_h + margin_t + min(vh, round(ny * scale))
        draw.line([(margin_l, vy), (margin_l + vw, vy)], fill=(*OI_YELLOW, 150), width=1)
        txt = str(ny)
        draw.text((6, vy - 7), txt, fill=OI_YELLOW, font=tick_font)
        draw.text((margin_l + vw + 6, vy - 7), txt, fill=OI_YELLOW, font=tick_font)

    return canvas, [nw, nh], [vw, vh]


def extract_native_video_grids(video_path, media_row, selected, out_dir, major_step=200, minor_step=100, view_long_edge=1920):
    """Single-pass CPU decode of exact frame ordinals matching frames.py, writing native-coordinate grid JPEGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not selected:
        return []
    targets = {r["frame"]: r for r in selected}
    max_frame = max(targets)
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_N_THREADS, 5,
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE,
    ])
    grids = []
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_ORIENTATION_META) % 360 != -media_row["rotation_ccw_deg"] % 360:
            raise ValueError(f"{video_path.name}: decoder cannot reproduce stream orientation")
        for i in range(max_frame + 1):
            if i not in targets:
                if not cap.grab():
                    raise ValueError(f"{video_path.name}: stream ended before frame {i}")
                continue
            ok, bgr = cap.read()
            if not ok or list(bgr.shape[1::-1]) != media_row["display_size"]:
                raise ValueError(f"{video_path.name}: missing or wrongly oriented native frame {i}")
            r = targets[i]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            label = f"{media_row['id']}  f{r['frame']:06d}  t={r['time_s']:.6f}s  pts={r['pts']}  S={r['sharpness']:.0f}"
            canvas, native_sz, view_sz = draw_native_grid(rgb, label, major_step, minor_step, view_long_edge)
            fname = f"grid-f{r['frame']:06d}.jpg"
            canvas.save(out_dir / fname, quality=94)
            grids.append(dict(
                file=f"grids/{fname}",
                frame=r["frame"],
                pts=r["pts"],
                time_s=r["time_s"],
                sharpness=r["sharpness"],
                blurred=bool(r.get("blurred")),
                native_size=native_sz,
                view_size=view_sz,
                grid_step_px=major_step,
            ))
    finally:
        cap.release()
    return grids


def build_photo_grid(photo_path, media_row, work, major_step=200, minor_step=100, view_long_edge=1920):
    """EXIF-transpose a still photo upright and render a native-coordinate grid."""
    parent = work / "sheets" / media_row["id"]
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / ("v1-" + media_row["sha256"])
    with Image.open(photo_path) as original:
        upright = ImageOps.exif_transpose(original).convert("RGB")
        rgb = np.asarray(upright)
    if list(rgb.shape[1::-1]) != media_row["display_size"]:
        raise ValueError(f"{media_row['id']}: EXIF-transposed raster differs from ingest display_size")
    label = f"{media_row['id']}  still (EXIF orientation {media_row.get('orientation', 1)} -> upright)"
    canvas, native_sz, view_sz = draw_native_grid(rgb, label, major_step, minor_step, view_long_edge)
    with TemporaryDirectory(dir=parent) as td:
        staged = Path(td) / "bundle"
        (staged / "grids").mkdir(parents=True)
        fname = f"grid-{media_row['id']}.jpg"
        canvas.save(staged / "grids" / fname, quality=94)
        manifest = dict(
            media=media_row["id"],
            kind="photo",
            source_sha256=media_row["sha256"],
            native_size=native_sz,
            view_size=view_sz,
            grid_step_px=major_step,
            grids=[dict(file=f"grids/{fname}", frame=0, time_s=0.0, native_size=native_sz,
                        view_size=view_sz, grid_step_px=major_step)],
            plan_point_template=dict(clip=media_row["id"], pixels=[[0, 0]], image_size=native_sz),
        )
        write_report(staged / "sheets.json", manifest)
        if target.exists():
            # Refresh atomically by replacing files inside a clean target swap.
            old = parent / (".old-" + target.name)
            target.rename(old)
            try:
                staged.rename(target)
            finally:
                import shutil
                shutil.rmtree(old, ignore_errors=True)
        else:
            staged.rename(target)
    print(f"{media_row['id']}: 1 EXIF-upright native grid ({native_sz[0]}x{native_sz[1]}), {target / 'sheets.json'}", flush=True)
    return target / "sheets.json"


def build_clip_aids(clip_path, media_row, work, args):
    """Build canonical contact sheets and native-resolution coordinate grids for one clip."""
    bundle = work / "frames" / media_row["id"] / ("v1-" + media_row["sha256"])
    if not bundle.is_dir():
        raise ValueError(f"Decode frames for {media_row['id']} first (capture.mjs frames --clip {media_row['id']})")
    check_bundle(bundle, media_row)
    meta = json.loads((bundle / "frames.json").read_text())
    frames = meta["frames"]
    sheet_frames = select_sheet_frames(frames, fps=args.fps, every_frame=args.every_frame)
    explicit = [int(x) for x in args.grid_frames.split(",") if x.strip()] if args.grid_frames else None
    grid_frames = [] if args.no_grids else select_grid_frames(frames, window_s=args.grid_window, explicit=explicit)

    parent = work / "sheets" / media_row["id"]
    parent.mkdir(parents=True, exist_ok=True)
    tag = "all" if args.every_frame else f"fps{args.fps:g}"
    target = parent / f"v1-{tag}-{media_row['sha256'][:12]}"
    before = fingerprint(clip_path)
    with TemporaryDirectory(dir=parent) as td:
        staged = Path(td) / "bundle"
        staged.mkdir()
        sheets = build_contact_sheets(
            media_row["id"], bundle, sheet_frames, staged / "sheets",
            cols=args.cols, rows=args.rows, tile_width=args.tile_width,
        )
        grids = extract_native_video_grids(
            clip_path, media_row, grid_frames, staged / "grids",
            major_step=args.grid_step, minor_step=args.minor_grid, view_long_edge=args.grid_view_width,
        )
        if before != fingerprint(clip_path):
            raise ValueError(f"{media_row['id']}: source changed while generating watching aids")
        sample = grids[0] if grids else (sheet_frames[0] if sheet_frames else None)
        template = None
        if sample:
            template = dict(
                clip=media_row["id"],
                frame=sample["frame"],
                pts=sample["pts"],
                time_s=sample["time_s"],
                pixels=[[0, 0]],
                image_size=media_row["display_size"],
            )
        manifest = dict(
            media=media_row["id"],
            kind="clip",
            source_sha256=media_row["sha256"],
            frames_json_sha256=digest(bundle / "frames.json"),
            time_base=meta["time_base"],
            native_size=media_row["display_size"],
            sampling="every frame" if args.every_frame else f"{args.fps:g} fps canonical (nearest frames.json ordinal)",
            total_clip_frames=len(frames),
            sheet_tiles=len(sheet_frames),
            sheet_count=len(sheets),
            grid_count=len(grids),
            sheets=sheets,
            grids=grids,
            plan_point_template=template,
        )
        write_report(staged / "sheets.json", manifest)
        if target.exists():
            import shutil
            old = parent / (".old-" + target.name)
            target.rename(old)
            try:
                staged.rename(target)
            finally:
                shutil.rmtree(old, ignore_errors=True)
        else:
            staged.rename(target)
    print(f"{media_row['id']}: {len(sheets)} contact sheet(s) ({len(sheet_frames)} tiles) + {len(grids)} native grid(s), {target / 'sheets.json'}", flush=True)
    return target / "sheets.json"


def run_sheets(cfg, root, work, args):
    inv_path = work / "ingest.json"
    if not inv_path.is_file():
        raise ValueError("Run ingest before sheets")
    inv = json.loads(inv_path.read_text())
    if inv.get("config_sha256") != config_digest(cfg):
        raise ValueError("Project config has changed; run ingest again")
    by_id = {m["id"]: m for m in inv["media"]}

    selected_ids = []
    if args.floor:
        floor = next((f for f in cfg["floors"] if f["id"] == args.floor), None)
        if not floor:
            raise ValueError(f"Unknown floor: {args.floor}")
        selected_ids.extend(floor["media"])
    selected_ids.extend(args.clip or [])
    selected_ids.extend(args.photo or [])
    if not selected_ids:
        selected_ids = [m["id"] for m in inv["media"]]
    # Deduplicate preserving order.
    ordered = list(dict.fromkeys(selected_ids))
    if missing := [m for m in ordered if m not in by_id]:
        raise ValueError(f"Unknown media ID(s): {', '.join(missing)}")

    outputs = []
    for mid in ordered:
        row = by_id[mid]
        src = root / row["file"]
        if digest(src) != row["sha256"]:
            raise ValueError(f"{mid}: original changed; run ingest again")
        if row["kind"] == "photo":
            outputs.append(build_photo_grid(src, row, work, args.grid_step, args.minor_grid, args.grid_view_width))
        else:
            outputs.append(build_clip_aids(src, row, work, args))
    return outputs
