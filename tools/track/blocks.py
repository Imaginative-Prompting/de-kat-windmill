#!/usr/bin/env python3
"""The block gate: the bar (5 Dec) is that no 20 x 20 px area of ours, in any frame, is unexplained by the video from the same camera.

    python3 tools/track/blocks.py <clip> <renders dir> <out dir> [--cameras f] [--people dir] [--explained file.json] [--frames a-b]
                                  [--release "release 12"] [--video]

Inputs: the movie (data/capture-2026-11-30/IMG_<clip>.mov), our frames from app/tools/track-render.mjs --sequence (1920 x 1080), the
solve (local/track/<clip>/cameras.json or --cameras), person masks from tools/track/people.swift (--people), and a hand list of named,
owned explanations (--explained).

Per frame, at 1920 x 1080, in 20 x 20 px blocks (96 x 54):
- Exposure / white balance / the phone's tone mapping: ours gets a SMOOTH gain field per channel (linear light): the median ratio of the footage's to
  ours in a 6 x 4 grid of cells (each ~320 x 270 px, 16 x 13 blocks: too coarse to hide an object), bilinear between cells. Its spread
  per frame is reported (LIGHT diagnostics: a blue cast shows as a B gain far from R).
- COLOUR: CIE76 Delta-E of the block means (Lab). STRUCTURE: object-scale edges (blur 2 px, > 3 L/px) in 8 directions; per block,
  1 - F of the edges found in ours and ours found in the footage's, within R_TOL = 8 px in the same or a neighbouring direction (the "few cm"
  of the bar at ~3 m). An edge with nothing near it on the other side (a missing or extra object) fails; two plain blocks agree.
- What counts as a match comes from THE VIDEO, never from ours: the frame against the frame LAG frames earlier (~0.5 s; structure: the
  previous frame; LAG = 1: flow over longer lags proved too inaccurate, giving a 19 Delta-E floor on 5 Dec), warped onto it (DIS optical
  flow), gives each block's own variation; the phone's local tone mapping is taken out by the gain field (each cell held within one
  stop of the frame's overall gain, so a real light difference still shows). The frame against its own next frame agrees almost
  perfectly (structure 1 - F ~0.01, Delta-E ~2.4 at the 95th pct, 5 Dec), so no render can sit inside that; the thresholds are
  DEFINITIONAL constants instead, fixed on 5 Dec before any fix was judged by them and never tuned to pass anything: STRUCTURE fails
  when 1 - F > 0.5 (most of the block's object edges have no counterpart within 8 px: something there is missing, extra, or misplaced
  by more than a few cm); COLOUR fails when Delta-E76 > 10 after the exposure field (a clearly different colour). A block where the
  video itself is unstable gets 2 x its own variation if that is larger (capped 0.6 / 10). Two tiers: LAYOUT = structure fails (first
  priority); LOOK = only colour fails. The footage's own floors are written out as diagnostics.
- A block that doesn't match is EXPLAINED only by a computed cause, in this order: SOLVE (the frame's camera is unreliable), VISITOR (a
  quarter of the block is a person in the frame), CLIPPED (half the block is blown out or crushed), BLUR (the frame's sharpness is under
  half the clip's median and only STRUCTURE failed: colour still has to match), LISTED (a named, owned entry in --explained:
  {"items":[{"frames":[a,b],"box":[x0,y0,x1,y1] (1080p px),"cause":"...","owner":"..."}]}). Anything else is LAYOUT or LOOK (both unexplained).
Writes <out>/blocks.json (floors, per-frame counts, the clip's totals, worst frames) and with --video <out>/IMG_<clip>-blocks.mp4: footage |
ours at 960 x 540 each: LAYOUT blocks filled vermillion on ours and outlined on the footage, LOOK blocks yellow dots, explained blocks tinted
blue, counts on the bar (Okabe-Ito colours). Measured 5 Dec: about 1.3 cores and 1.7 GB.
"""
import argparse, json, os, subprocess, sys
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("renders"); ap.add_argument("out")
ap.add_argument("--cameras"); ap.add_argument("--people"); ap.add_argument("--explained"); ap.add_argument("--frames")
ap.add_argument("--release", default="release 12"); ap.add_argument("--video", action="store_true")
a = ap.parse_args()
repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
video = os.path.join(repo, "data/capture-2026-11-30", f"IMG_{a.clip}.mov")
cams = {f["frame"]: f for f in json.load(open(a.cameras or os.path.join(repo, "local/track", a.clip, "cameras.json")))["frames"]}
meta = json.load(open(os.path.join(a.renders, "renders.json")))
rows = {r["frame"]: r for r in meta["rows"] if "frame" in r}
listed = json.load(open(a.explained))["items"] if a.explained else []
f_lo, f_hi = (map(int, a.frames.split("-")) if a.frames else (0, 10 ** 9))
W, H, B = 1920, 1080, 20
BX, BY = W // B, H // B
CAP_C, CAP_S, K, LAG = 10.0, 0.6, 2.0, 1
T_S, T_C = 0.5, 10.0  # definitional (see the docstring); fixed 5 Dec, never tuned
SOLVE, VISITOR, CLIPPED, BLUR, LISTED, LOOK, FAIL, MATCH = 1, 2, 3, 4, 5, 8, 9, 0
NAMES = {MATCH: "match", SOLVE: "solve", VISITOR: "visitor", CLIPPED: "clipped", BLUR: "blur", LISTED: "listed", LOOK: "LOOK", FAIL: "LAYOUT"}
GX_, GY_ = 6, 4

def blocks_mean(x):  # (H, W[, C]) -> (BY, BX[, C])
    return x.reshape(BY, B, BX, B, *x.shape[2:]).mean(axis=(1, 3))

def to_lin(rgb8):
    v = rgb8.astype(np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

def lab_of_lin(lin):
    v = np.clip(lin, 0, 1)
    srgb = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)
    return cv2.cvtColor(srgb, cv2.COLOR_RGB2Lab)

R_TOL = 8  # px at 1080p: an edge counts as present within 8 px (~3 cm at 3 m with the 15.65 mm lens) in the same or a neighbouring direction
DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_TOL + 1, 2 * R_TOL + 1))

def blocks_sum(x):
    return x.reshape(BY, B, BX, B).sum(axis=(1, 3))

def orient(lab):
    """Object-scale edges split into 8 directions: (per-bin edge maps, per-bin dilated maps over bin +-1, per-block edge count)."""
    # Object scale, not grain: blurred at sigma 2 px (1080p) and only gradients over 3 L units per px, so wood grain, thatch straws and
    # sensor noise don't decide STRUCTURE; edges of boards, beams, openings and machinery do. Fine texture is judged by LOOK instead.
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 2.0)
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) / 8.0; ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    bins = np.minimum((ang / 22.5).astype(np.int32), 7); strong = mag > 3.0
    E = [(strong & (bins == b)).astype(np.uint8) for b in range(8)]
    D = [cv2.dilate(E[b] | E[(b + 1) % 8] | E[(b - 1) % 8], DIL) for b in range(8)]
    return (E, D), blocks_sum(strong.astype(np.int32))

def structure_d(h1, e1, h2, e2):
    """1 - F of oriented edge agreement per block, within R_TOL px: recall = the edges that ours has, precision = ours that the footage has."""
    (E1, D1), (E2, D2) = h1, h2
    rec = sum(blocks_sum(E1[b] & D2[b]) for b in range(8)) / np.maximum(e1, 1)
    prec = sum(blocks_sum(E2[b] & D1[b]) for b in range(8)) / np.maximum(e2, 1)
    f = np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-6), 0.0)
    flat = (e1 < 20) & (e2 < 20)  # both plain at object scale (under 20 edge pixels of 400)
    return np.where(flat, 0.0, 1.0 - f)

def delta_e(l1, l2):
    return np.linalg.norm(blocks_mean(l1) - blocks_mean(l2), axis=-1)

def decode():
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{H}:flags=area", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = 0
    while True:
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3: break
        try:
            yield n, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        except GeneratorExit:
            p.stdout.close(); p.terminate(); p.wait(); return
        n += 1
    p.wait()

dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
# Pass 1: the footage's own frame-to-frame variation (the floors) and the sharpness, from the video alone.
var_c, var_s, sharp = {}, {}, {}
prev, ring = None, {}
for n, his in decode():
    if n > f_hi: break
    g = cv2.cvtColor(cv2.resize(his, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    sharp[n] = float(cv2.Laplacian(g, cv2.CV_64F).var())
    if n >= f_lo and prev is not None and n in rows:
        flow = dis.calc(g, prev[0], None)  # where each pixel of this frame was in the previous one
        fx = cv2.resize(flow[..., 0], (W, H)) * 2; fy = cv2.resize(flow[..., 1], (W, H)) * 2
        warped = cv2.remap(prev[1], GX + fx, GY + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lh, lw = lab_of_lin(to_lin(his)), lab_of_lin(to_lin(warped))
        hh, eh = orient(lh); hw, ew = orient(lw)
        var_s[n] = structure_d(hh, eh, hw, ew).astype(np.float32)
        old = ring.get(n - LAG)
        if old is not None:
            fl = dis.calc(g, old[0], None)
            fx = cv2.resize(fl[..., 0], (W, H)) * 2; fy = cv2.resize(fl[..., 1], (W, H)) * 2
            wl = cv2.remap(old[1], GX + fx, GY + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            var_c[n] = delta_e(lh, lab_of_lin(to_lin(wl))).astype(np.float32)
        else:
            var_c[n] = delta_e(lh, lw).astype(np.float32)
    prev = (g, his)
    ring[n] = (g, his); ring.pop(n - LAG - 1, None)
rel = [n for n in var_c if cams.get(n, {}).get("reliable")]
med_sharp = float(np.median([sharp[n] for n in rel] or list(sharp.values())))
sharp_rel = [n for n in rel if sharp[n] >= med_sharp]
floor_c = float(np.percentile(np.stack([var_c[n] for n in sharp_rel]), 95)) if sharp_rel else 6.0
floor_s = float(np.percentile(np.stack([var_s[n] for n in sharp_rel]), 95)) if sharp_rel else 0.3

# Pass 2: the frame against ours.
os.makedirs(a.out, exist_ok=True)
writer = None
if a.video:
    fps = len(sharp) / float(json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", video]))["format"]["duration"])
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x588", "-r", f"{fps:.6f}", "-i", "-",
                               "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                               "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart", os.path.join(a.out, f"IMG_{a.clip}-blocks.mp4")],
                              stdin=subprocess.PIPE)
per_frame, total = [], {k: 0 for k in NAMES.values()}
VERM, BLUE = np.array([213, 94, 0], np.float32), np.array([86, 180, 233], np.float32)
for n, his in decode():
    if n > f_hi: break
    if n < f_lo or n not in rows: continue
    ours = cv2.cvtColor(cv2.imread(os.path.join(a.renders, rows[n]["file"])), cv2.COLOR_BGR2RGB)
    if ours.shape[:2] != (H, W): ours = cv2.resize(ours, (W, H), interpolation=cv2.INTER_AREA)
    lin_h, lin_o = to_lin(his), to_lin(ours)
    ok = (lin_h > 0.003) & (lin_h < 0.9) & (lin_o > 0.003) & (lin_o < 0.9)
    gain = np.array([np.median(lin_h[..., c][ok[..., c]] / lin_o[..., c][ok[..., c]]) if ok[..., c].sum() > 1000 else 1.0 for c in range(3)], np.float32)
    gain = np.clip(np.nan_to_num(gain, nan=1.0), 0.25, 4.0)
    field = np.empty((GY_, GX_, 3), np.float32)
    ch, cw = H // GY_, W // GX_
    for j in range(GY_):
        for i in range(GX_):
            sl = (slice(j * ch, (j + 1) * ch), slice(i * cw, (i + 1) * cw))
            for c in range(3):
                m = ok[sl][..., c]
                field[j, i, c] = np.median(lin_h[sl][..., c][m] / lin_o[sl][..., c][m]) if m.sum() > 2000 else gain[c]
    field = np.clip(np.nan_to_num(field, nan=1.0), gain * 0.5, gain * 2.0)  # local tone mapping: within one stop of the frame's gain
    gfield = cv2.resize(field, (W, H), interpolation=cv2.INTER_LINEAR)
    lh, lo = lab_of_lin(lin_h), lab_of_lin(lin_o * gfield)
    hh, eh = orient(lh); ho, eo = orient(lo)
    dc, ds = delta_e(lh, lo), structure_d(hh, eh, ho, eo)
    tc = np.minimum(np.maximum(T_C, K * var_c.get(n, 0)), CAP_C); ts = np.minimum(np.maximum(T_S, K * var_s.get(n, 0)), CAP_S)
    bad_c, bad_s = dc > tc, ds > ts
    state = np.where(bad_s, FAIL, np.where(bad_c, LOOK, MATCH)).astype(np.int8)
    failing = (state == FAIL) | (state == LOOK)
    c = cams.get(n, {})
    if not c.get("reliable"): state[failing] = SOLVE
    else:
        if a.people:
            mp = os.path.join(a.people, f"{n:06d}.png")
            if os.path.exists(mp):
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if m.shape != (H, W): m = cv2.resize(m, (W, H))
                state[failing & (blocks_mean((m > 127).astype(np.float32)) >= 0.25)] = VISITOR
        clipped = blocks_mean(((his.max(-1) >= 250) | (his.max(-1) <= 5)).astype(np.float32)) >= 0.5
        un = (state == FAIL) | (state == LOOK)
        state[un & clipped] = CLIPPED
        if sharp[n] < 0.5 * med_sharp: state[(state == FAIL) & ~bad_c] = BLUR
        for it in listed:
            if it["frames"][0] <= n <= it["frames"][1]:
                x0, y0, x1, y1 = it["box"]; sub = np.zeros((BY, BX), bool); sub[y0 // B:(y1 + B - 1) // B, x0 // B:(x1 + B - 1) // B] = True
                state[((state == FAIL) | (state == LOOK)) & sub] = LISTED
    counts = {NAMES[k]: int((state == k).sum()) for k in NAMES}
    for k, v in counts.items(): total[k] += v
    per_frame.append({"frame": n, "time_s": round(c.get("time_s", 0.0), 3), "reliable": bool(c.get("reliable")), "sharpness": round(sharp[n], 1),
                      "gain": [round(float(x), 3) for x in gain],
                      "field_spread": [round(float(field[..., c].max() / max(1e-3, field[..., c].min())), 2) for c in range(3)], **counts})
    if writer:
        sh, so = cv2.resize(his, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.resize(ours, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32)
        big = cv2.resize(state.astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST)
        f, e = (big == FAIL)[..., None], ((big != FAIL) & (big != MATCH) & (big != LOOK))[..., None]
        so = so * (1 - 0.55 * f) + VERM * 0.55 * f; so = so * (1 - 0.30 * e) + BLUE * 0.30 * e
        lk = cv2.resize((state == LOOK).astype(np.uint8), (BX, BY), interpolation=cv2.INTER_NEAREST)
        for (yy, xx) in zip(*np.nonzero(lk)): cv2.circle(so, (int(xx * 10 + 5), int(yy * 10 + 5)), 2, (240, 228, 66), -1)
        edge = cv2.morphologyEx((big == FAIL).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        sh[edge] = VERM
        frame = np.full((588, 1920, 3), 12, np.uint8); frame[48:, :960] = np.clip(sh, 0, 255); frame[48:, 960:] = np.clip(so, 0, 255)
        bar = f"IMG_{a.clip} f{n} t={c.get('time_s', 0):6.2f}s  solve {'RELIABLE' if c.get('reliable') else 'UNRELIABLE'}   |   {a.release}: LAYOUT {counts['LAYOUT']}, LOOK {counts['LOOK']} of {BX * BY} blocks  (explained: visitor {counts['visitor']}, blur {counts['blur']}, clipped {counts['clipped']}, solve {counts['solve']}, listed {counts['listed']})"
        cv2.putText(frame, bar, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 230, 90), 1, cv2.LINE_AA)
        writer.stdin.write(frame.tobytes())
if writer: writer.stdin.close(); writer.wait()
nb = BX * BY * max(1, len(per_frame))
rel_pf = [p for p in per_frame if p["reliable"]]
summary = {"clip": a.clip, "release": a.release, "renders": a.renders, "glbSha": meta.get("glbSha"), "block_px": B, "grid": [BX, BY],
           "thresholds": {"structure_1mF": T_S, "colour_dE": T_C, "edge_tol_px": R_TOL, "k": K, "caps": [CAP_C, CAP_S]},
           "his_own_floors": {"colour_dE": round(floor_c, 2), "structure": round(floor_s, 4),
                      "from": f"the frame vs the previous frame warped, 95th pct over {len(sharp_rel)} sharp reliable frames"},
           "median_sharpness": round(med_sharp, 1), "frames": len(per_frame), "totals": total,
           "layout_share": round(total["LAYOUT"] / nb, 4), "look_share": round(total["LOOK"] / nb, 4),
           # A frame whose camera is unreliable is all SOLVE: it proves nothing about the model, so it never counts as clean (5 Dec: walk 1's
           # 94 "clean" frames were exactly its 94 unreliable ones). Shares over reliable frames are the release's numbers.
           "reliable_frames": len(rel_pf),
           "layout_share_reliable": round(sum(p["LAYOUT"] for p in rel_pf) / (BX * BY * max(1, len(rel_pf))), 4),
           "look_share_reliable": round(sum(p["LOOK"] for p in rel_pf) / (BX * BY * max(1, len(rel_pf))), 4),
           "reliable_frames_clean": sum(1 for p in rel_pf if p["LAYOUT"] + p["LOOK"] == 0),
           "unreliable_frames_unjudged": len(per_frame) - len(rel_pf),
           "worst": sorted(per_frame, key=lambda p: -p["LAYOUT"])[:20], "per_frame": per_frame}
json.dump(summary, open(os.path.join(a.out, "blocks.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("clip", "frames", "thresholds", "totals", "layout_share_reliable", "look_share_reliable", "reliable_frames", "reliable_frames_clean", "unreliable_frames_unjudged")}))
