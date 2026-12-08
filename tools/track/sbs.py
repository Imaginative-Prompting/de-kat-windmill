#!/usr/bin/env python3
"""The footage | our render from the tracked camera, every frame, as one labelled mp4 (the shot-for-shot review and gate).

    python3 tools/track/sbs.py <clip> <renders dir> <out.mp4> [--release "release 12"] [--work <dir>] [--cameras <file>]

<renders dir> is app/tools/track-render.mjs --sequence output (renders.json + <clip>-f<frame>-app.jpg). Every frame of the clip
appears, in order; a frame with no render says why (no solved camera). Each half is labelled with the frame, its time, the solve's
status and the pose used, so an unreliable stretch is never mistaken for a model fault. Output: 1920 x 588, H.264, bt709, at the
clip's average frame rate. Heavy (decodes 4K): run through
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("renders"); ap.add_argument("out")
ap.add_argument("--release", default="release 12"); ap.add_argument("--work"); ap.add_argument("--cameras")
a = ap.parse_args()
repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
video = os.path.join(repo, "data/capture-2026-11-30", f"IMG_{a.clip}.mov")
cam_file = a.cameras or os.path.join(repo, "local/track", a.clip, "cameras.json")
cams = {f["frame"]: f for f in json.load(open(cam_file))["frames"]}
meta = json.load(open(os.path.join(a.renders, "renders.json")))
rendered = {r["frame"]: r for r in meta["rows"] if "frame" in r}
probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
    "stream=nb_read_packets:format=duration", "-of", "json", video]))
n_frames = int(probe["streams"][0]["nb_read_packets"]); duration = float(probe["format"]["duration"])
fps = n_frames / duration
work = a.work or tempfile.mkdtemp(prefix=f"sbs-{a.clip}-")
his_dir = os.path.join(work, "his"); out_dir = os.path.join(work, "sbs")
os.makedirs(his_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
# Every frame, in presentation order, numbered from 0 like the track's frame index.
subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", "scale=960:540", "-fps_mode", "passthrough",
    "-q:v", "3", "-start_number", "0", os.path.join(his_dir, "%06d.jpg")])
his_n = len(os.listdir(his_dir))
if his_n != n_frames: print(f"note: decoded {his_n} frames, container says {n_frames}", file=sys.stderr)
try: font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
except OSError: font = ImageFont.load_default()
W, H, BAR = 960, 540, 48
fixed_pose = f"cap {meta.get('capYaw', 0):g}°, sails held at {meta.get('sailDeg', 0):g}°"
counts = {"reliable": 0, "unreliable": 0, "none": 0}
for n in range(his_n):
    c = cams.get(n); r = rendered.get(n)
    status = "none" if not (c and c.get("pos")) else ("reliable" if c.get("reliable") else "unreliable")
    counts[status] += 1
    t = c["time_s"] if c else n / fps
    pose = (f"cap {c.get('cap_yaw_deg', meta.get('capYaw', 0)):.0f}°, sails {c['sail_deg']:.0f}° (measured)" if c and c.get("sail_deg") is not None else fixed_pose)
    frame = Image.new("RGB", (2 * W, H + BAR), (12, 12, 12))
    frame.paste(Image.open(os.path.join(his_dir, f"{n:06d}.jpg")).convert("RGB"), (0, BAR))
    if r:
        frame.paste(Image.open(os.path.join(a.renders, r["file"])).convert("RGB").resize((W, H), Image.BILINEAR), (W, BAR))
    d = ImageDraw.Draw(frame)
    if not r:
        d.text((W + 30, BAR + H // 2 - 10), "no render: this frame has no solved camera", fill=(255, 200, 80), font=font)
    d.text((10, 6), f"FOOTAGE  IMG_{a.clip}  frame {n}  t={t:6.2f} s", fill=(255, 230, 90), font=font)
    d.text((10, 26), "the real De Kat, 30 Nov 2026", fill=(170, 170, 170), font=font)
    col = {"reliable": (120, 200, 255), "unreliable": (255, 140, 60), "none": (255, 90, 90)}[status]
    d.text((W + 10, 6), f"OURS  {a.release}, rendered from the tracked camera", fill=(120, 200, 255), font=font)
    d.text((W + 10, 26), f"solve: {status.upper()}   ·   {pose}", fill=col, font=font)
    if status != "reliable": d.rectangle([W, BAR, 2 * W - 1, BAR + H - 1], outline=col, width=4)
    frame.save(os.path.join(out_dir, f"{n:06d}.jpg"), quality=88)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.6f}", "-start_number", "0", "-i", os.path.join(out_dir, "%06d.jpg"),
    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-colorspace", "bt709", "-movflags", "+faststart", a.out])
print(json.dumps({"clip": a.clip, "frames": his_n, "fps": round(fps, 3), "solve": counts, "out": a.out}))
if not a.work: shutil.rmtree(work)
