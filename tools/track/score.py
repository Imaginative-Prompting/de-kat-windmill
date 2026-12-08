#!/usr/bin/env python3
"""Where do the frames and ours diverge? A per-frame structure score for a shot-for-shot render.

    python3 tools/track/score.py <clip> <renders dir> <out dir> [--cameras <file>] [--tol 6]

For every frame that has a render (app/tools/track-render.mjs --sequence), both images go to 960 x 540 grey, get edge maps (Canny after a
light blur, thresholds from each image's own median), and are compared within a tolerance of --tol pixels: recall = the edges with one of
ours nearby (what of the footage's we have), precision = our edges with one of the footage's nearby (what we draw that the footage doesn't), F1 of the two, minus the same F1 with ours mirrored (chance: busy frames match a lot anyway). It measures
STRUCTURE in the right place (openings, beams, machinery outlines), not colour or light. Motion blur in the frame lowers the edge count,
so a frame's score is only read beside its neighbours and the sharpness (also written).
Writes <out>/score.json (per frame, plus the stretches under the clip's 25th percentile, longest first) and <out>/score.png (the
timeline; colour-blind safe: blue = reliable solve, orange = unreliable). Heavy (decodes 4K): run through
"""
import argparse, json, os, subprocess
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("renders"); ap.add_argument("out")
ap.add_argument("--cameras"); ap.add_argument("--tol", type=int, default=6)
a = ap.parse_args()
repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
video = os.path.join(repo, "data/capture-2026-11-30", f"IMG_{a.clip}.mov")
cams = {f["frame"]: f for f in json.load(open(a.cameras or os.path.join(repo, "local/track", a.clip, "cameras.json")))["frames"]}
rows = {r["frame"]: r for r in json.load(open(os.path.join(a.renders, "renders.json")))["rows"] if "frame" in r}
W, H = 960, 540
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.tol + 1, 2 * a.tol + 1))

def edges(grey):
    g = cv2.GaussianBlur(grey, (5, 5), 1.2)
    m = float(np.median(g))
    return cv2.Canny(g, int(max(10, 0.66 * m)), int(min(255, max(30, 1.33 * m)))) > 0

proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{H},format=gray", "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
out = []
n = 0
while True:
    buf = proc.stdout.read(W * H)
    if len(buf) < W * H: break
    r = rows.get(n)
    if r:
        his = np.frombuffer(buf, np.uint8).reshape(H, W)
        ours = cv2.resize(cv2.imread(os.path.join(a.renders, r["file"]), cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA)
        eh, eo = edges(his), edges(ours)
        near_o = cv2.dilate(eo.astype(np.uint8), kernel) > 0
        near_h = cv2.dilate(eh.astype(np.uint8), kernel) > 0
        rec = float((eh & near_o).sum() / max(1, eh.sum())); prec = float((eo & near_h).sum() / max(1, eo.sum()))
        f1 = 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec)
        # Chance: the same edge maps with ours mirrored left-right (same density and texture, wrong place). Busy frames match a
        # lot by chance; "excess" = f1 - chance is what lines up because it is in the right place.
        eo_m, near_o_m = eo[:, ::-1], near_o[:, ::-1]
        rec_c = float((eh & near_o_m).sum() / max(1, eh.sum())); prec_c = float((eo_m & near_h).sum() / max(1, eo_m.sum()))
        chance = 0.0 if rec_c + prec_c == 0 else 2 * rec_c * prec_c / (rec_c + prec_c)
        c = cams.get(n, {})
        out.append({"frame": n, "time_s": round(c.get("time_s", 0.0), 3), "reliable": bool(c.get("reliable")), "f1": round(f1, 4), "chance": round(chance, 4), "excess": round(f1 - chance, 4),
                    "recall": round(rec, 4), "precision": round(prec, 4), "his_sharpness": round(float(cv2.Laplacian(his, cv2.CV_64F).var()), 1),
                    "his_edges": int(eh.sum()), "our_edges": int(eo.sum())})
    n += 1
proc.wait()
if not out: raise SystemExit("no rendered frames matched the clip")
f1s = np.array([o["excess"] for o in out]); q25 = float(np.percentile(f1s, 25))
# Low stretches: runs of >= 0.5 s where the 9-frame running median sits under the clip's 25th percentile.
med = np.array([np.median(f1s[max(0, i - 4): i + 5]) for i in range(len(f1s))])
low, start = [], None
for i, v in enumerate(med):
    if v < q25 and start is None: start = i
    if (v >= q25 or i == len(med) - 1) and start is not None:
        end = i if v >= q25 else i + 1
        t0, t1 = out[start]["time_s"], out[end - 1]["time_s"]
        if t1 - t0 >= 0.5:
            low.append({"from_s": t0, "to_s": t1, "frames": [out[start]["frame"], out[end - 1]["frame"]], "median_excess": round(float(np.median(f1s[start:end])), 4),
                        "reliable_share": round(sum(o["reliable"] for o in out[start:end]) / (end - start), 2)})
        start = None
low.sort(key=lambda s: s["to_s"] - s["from_s"], reverse=True)
os.makedirs(a.out, exist_ok=True)
summary = {"clip": a.clip, "renders": a.renders, "tol_px": a.tol, "frames": len(out), "excess_median": round(float(np.median(f1s)), 4),
           "excess_q25": round(q25, 4), "excess_median_reliable": round(float(np.median([o["excess"] for o in out if o["reliable"]] or [0])), 4),
           "f1_median": round(float(np.median([o["f1"] for o in out])), 4),
           "low_stretches": low, "per_frame": out}
json.dump(summary, open(os.path.join(a.out, "score.json"), "w"), indent=1)
# Timeline (Okabe-Ito blue / orange).
img = np.full((262, 1600, 3), 255, np.uint8)
hi = max(0.05, float(f1s.max())); lo = min(-0.02, float(f1s.min())); Y = lambda v: int(30 + 195 * (hi - v) / (hi - lo))  # fit the data
t_max = max(o["time_s"] for o in out) or 1.0
for o in out:
    x = int(20 + (1560 * o["time_s"] / t_max)); y = Y(o["excess"])
    cv2.circle(img, (x, y), 1, (178, 114, 0) if o["reliable"] else (0, 159, 230), -1)
for i, o in enumerate(out):
    if i: cv2.line(img, (int(20 + 1560 * out[i - 1]["time_s"] / t_max), Y(med[i - 1])), (int(20 + 1560 * o["time_s"] / t_max), Y(med[i])), (40, 40, 40), 1)
y25 = Y(q25); cv2.line(img, (20, y25), (1580, y25), (150, 150, 150), 1); cv2.line(img, (20, Y(0)), (1580, Y(0)), (210, 210, 210), 1)
for s in range(0, int(t_max) + 1, 5):
    x = int(20 + 1560 * s / t_max); cv2.line(img, (x, 230), (x, 236), (0, 0, 0), 1)
    cv2.putText(img, f"{s}", (x - 6, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
cv2.putText(img, f"IMG_{a.clip} structure match above chance per frame (F1 minus mirrored F1, {a.tol} px); pale line = chance; dark = 9-frame median; grey = 25th pct; blue reliable, orange unreliable",
            (20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite(os.path.join(a.out, "score.png"), img)
print(json.dumps({k: summary[k] for k in ("clip", "frames", "excess_median", "excess_q25", "excess_median_reliable", "f1_median")} | {"low_stretches": low[:8]}))
