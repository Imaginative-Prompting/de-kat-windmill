#!/usr/bin/env python3
"""The sails' angle (and optionally the cap's heading) per frame, measured from the frames by rendering the app from the solved camera.

    python3 tools/track/sails.py candidates <clip> <cameras.json> <out dir> [--step 3] [--sail-step 6] [--cap -102] [--caps -110,-102,-94]
    node app/tools/track-render.mjs <dist> <clip> <out dir>/renders 0-999999999 --sequence --cameras <out dir>/candidates.json
    python3 tools/track/sails.py measure <clip> <cameras.json> <out dir> [--write <cameras out.json>]
    python3 tools/track/sails.py candidates <clip> <cameras.json> <out dir> --caps-only --sails-from <out dir>/sails.json --caps -126,-120,...
    node app/tools/track-render.mjs <dist> <clip> <out dir>/renders-caps 0-999999999 --sequence --cameras <out dir>/candidates-caps.json
    python3 tools/track/sails.py caps <clip> <cameras.json> <out dir> [--write <cameras out.json>]

candidates: for every --step-th frame with a solved camera, one entry per candidate sail angle (0 to 90 deg in --sail-step; the four
sails repeat every 90 deg) at the clip's cap heading, as frame ids <frame>*1000 + <k> with sail_deg / cap_yaw_deg set, the same
convention as the app's pose({sailDeg, capYawDeg}) (track-render poses each entry with them). --caps adds a cap sweep at the sail angle 0
for the cap heading (the cap does not turn within a clip; it is measured once per clip).
measure: the frame and each candidate's render go to 960 x 540 edges; only pixels where the candidates differ count (that is where the
sails are; a frame where they never differ does not show the sails). Each candidate is scored by the edges near ours and ours near the footage's
there (F1, 4 px). The best angle is refined on the score curve (periodic, 90 deg). Then a circular fit in time (each angle as a phase
on the 90-deg circle, no unwrapping): one rate for the span, then per frame a local phase and rate over a --span window (doubled, and
the frame marked bridged, where the sails are out of view), with the spread as the residual; frames outside the measured span get none.
--write adds sail_deg / cap_yaw_deg (and
sail_fit_residual_deg) to a copy of the cameras file. Writes <out>/sails.json. Heavy (decodes 4K):
"""
import argparse, json, os, subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
W, H = 960, 540


def edges(grey):
    g = cv2.GaussianBlur(grey, (5, 5), 1.2); m = float(np.median(g))
    return cv2.Canny(g, int(max(10, 0.66 * m)), int(min(255, max(30, 1.33 * m)))) > 0


def candidates(a):
    man = json.loads(Path(a.cameras).read_text())
    rows = [r for r in man["frames"] if r.get("pos") and r["frame"] % a.step == 0]
    sails = np.arange(0, 90, a.sail_step) if not a.caps_only else np.array([])
    fitted = {int(k): v["sail_deg"] for k, v in json.loads(Path(a.sails_from).read_text())["per_frame"].items()} if a.sails_from else {}
    if a.caps_only and not fitted: raise SystemExit("--caps-only needs --sails-from <sails.json>")
    out = []
    for r in rows:
        if a.caps_only and r["frame"] not in fitted: continue
        for k, s in enumerate(sails):
            out.append({**r, "frame": r["frame"] * 1000 + k, "source_frame": r["frame"], "sail_deg": float(s), "cap_yaw_deg": a.cap})
        for j, c in enumerate(a.caps or []):
            # The cap sweep poses the sails at their fitted angle for this frame (else 0), so only the cap differs from the frame.
            out.append({**r, "frame": r["frame"] * 1000 + 500 + j, "source_frame": r["frame"], "sail_deg": float(fitted.get(r["frame"], 0.0)), "cap_yaw_deg": c})
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    (d / ("candidates-caps.json" if a.caps_only else "candidates.json")).write_text(json.dumps(dict(clip=man.get("clip"), sail_deg=sails.tolist(), cap=a.cap, caps=a.caps or [],
                                                         frames=out)) + "\n")
    print(json.dumps(dict(frames=len(rows), renders=len(out))))


def his_frames(clip, wanted):
    """Grey 960x540 of the wanted presentation ordinals (autorotated), decoded once."""
    video = REPO / "data/capture-2026-11-30" / f"IMG_{clip}.mov"
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", str(video)]))
    st = info["streams"][0]; rot = next((int(s.get("rotation", 0)) for s in st.get("side_data_list", []) if "rotation" in s), 0)
    w, h = (H, W) if abs(rot) == 90 else (W, H)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={w}:{h},format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    got, n = {}, 0; want = set(wanted)
    while True:
        buf = p.stdout.read(w * h)
        if len(buf) < w * h: break
        if n in want: got[n] = np.frombuffer(buf, np.uint8).reshape(h, w)
        n += 1
    p.wait(); return got, (w, h)


def measure(a):
    d = Path(a.out); cand = json.loads((d / "candidates.json").read_text())
    sails = np.array(cand["sail_deg"]); renders = {r["frame"]: r for r in json.loads((d / "renders" / "renders.json").read_text())["rows"] if "frame" in r}
    by = {}
    for r in cand["frames"]: by.setdefault(r["source_frame"], []).append(r["frame"])
    his, (w, h) = his_frames(a.clip, by)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    meas = {}; cap_scores = {}
    for f, ids in sorted(by.items()):
        if f not in his: continue
        sail_ids = [i for i in ids if i % 1000 < 500]
        imgs = []
        for i in sail_ids:
            if i not in renders: break
            g = cv2.imread(str(d / "renders" / renders[i]["file"]), cv2.IMREAD_GRAYSCALE)
            imgs.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA))
        if len(imgs) != len(sail_ids): continue
        stack = np.stack(imgs).astype(np.float32)
        region = (stack.max(0) - stack.min(0)) > 25  # where the candidates differ: the sails
        region = cv2.dilate(region.astype(np.uint8), kernel) > 0
        share = float(region.mean())
        if share < 0.01: meas[f] = dict(visible=False, share=share); continue
        E = edges(his[f]) & region; Ed = cv2.dilate(E.astype(np.uint8), kernel) > 0
        scores = []
        for g in imgs:
            O = edges(g) & region; Od = cv2.dilate(O.astype(np.uint8), kernel) > 0
            rec = (E & Od).sum() / max(1, E.sum()); pre = (O & Ed).sum() / max(1, O.sum())
            scores.append(2 * rec * pre / max(1e-9, rec + pre))
        scores = np.array(scores); k = int(scores.argmax()); n = len(scores)
        y0, y1, y2 = scores[(k - 1) % n], scores[k], scores[(k + 1) % n]
        den = y0 - 2 * y1 + y2; off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        step = sails[1] - sails[0]
        meas[f] = dict(visible=True, share=share, sail_deg=float((sails[k] + off * step) % 90), score=float(y1), refined=bool(den < 0),
                       contrast=float(y1 - np.median(scores)), curve=[round(float(x), 4) for x in scores])
        caps = [i for i in ids if i % 1000 >= 500]
        for j, i in enumerate(caps):
            if i not in renders: continue
            g = cv2.resize(cv2.imread(str(d / "renders" / renders[i]["file"]), cv2.IMREAD_GRAYSCALE), (w, h))
            Eh = edges(his[f]); Ehd = cv2.dilate(Eh.astype(np.uint8), kernel) > 0; O = edges(g); Od = cv2.dilate(O.astype(np.uint8), kernel) > 0
            rec = (Eh & Od).sum() / max(1, Eh.sum()); pre = (O & Ehd).sum() / max(1, O.sum())
            cap_scores.setdefault(cand["caps"][j], []).append(2 * rec * pre / max(1e-9, rec + pre))
    # Temporal fit on the circle: the four sails repeat every 90 deg, so each measurement is a phase z = exp(i 4 angle). A clean
    # measurement (contrast > --min-contrast, refined on its score curve) weighs by its contrast. One rate for the whole span is
    # found first (|sum w z exp(-i 4 r t)| over r), then per frame a local fit (Gaussian window, sigma --span/2 s) of phase and a rate
    # within 25 deg/s of it. No unwrapping, so a stretch where the sails leave the frame cannot lose count of the turns.
    man = json.loads(Path(a.cameras).read_text()); t_of = {r["frame"]: r["time_s"] for r in man["frames"]}
    good = sorted(f for f, m in meas.items() if m.get("visible") and m["contrast"] > a.min_contrast and m.get("refined", True))
    result = dict(clip=a.clip, measured=meas, cap_scores={str(k): float(np.mean(v)) for k, v in cap_scores.items()})
    if cap_scores:
        best = max(cap_scores, key=lambda c: np.mean(cap_scores[c])); result["cap_yaw_deg"] = best
    if len(good) >= 6:
        t = np.array([t_of[f] for f in good]); w = np.array([meas[f]["contrast"] for f in good])
        z = np.exp(1j * np.deg2rad(4 * np.array([meas[f]["sail_deg"] for f in good])))
        def resultant(r, ww, t0=0.0): return np.sum(ww * z * np.exp(-1j * np.deg2rad(4 * r * (t - t0)))) / ww.sum()
        R = np.arange(-150, 150.001, 0.25); conc = np.array([abs(resultant(r, w)) for r in R]); rate = float(R[conc.argmax()])
        def spread(c): return float(np.rad2deg(np.sqrt(-2 * np.log(max(c, 1e-6)))) / 4)
        per_frame = {}
        for r in man["frames"]:
            tq = r["time_s"]
            if not (t[0] - 0.25 <= tq <= t[-1] + 0.25): continue
            ww = w * np.exp(-0.5 * ((t - tq) / (a.span / 2)) ** 2); support = float(ww.sum() / w.max())
            bridged = support < 1.5
            if bridged: ww = w * np.exp(-0.5 * ((t - tq) / a.span) ** 2)  # a gap: the window doubles, and the frame says so
            rs = np.arange(rate - 25, rate + 25.001, 0.25); v = [resultant(x, ww, tq) for x in rs]; j = int(np.argmax(np.abs(v)))
            per_frame[r["frame"]] = dict(sail_deg=float(np.rad2deg(np.angle(v[j])) / 4 % 90), residual_deg=spread(abs(v[j])),
                                         rate_deg_per_s=float(rs[j]), support=round(support, 2), bridged=bridged)
        result.update(rate_deg_per_s=rate, rpm=abs(rate) / 6, concentration=float(conc.max()), spread_deg=spread(conc.max()),
                      fitted_frames=len(per_frame), measured_frames=len(good), span_s=[float(t[0]), float(t[-1])], per_frame=per_frame)
    else:
        result.update(per_frame={}, note=f"sails not measurable: {len(good)} frames show them clearly")
    (d / "sails.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("measured", "per_frame")}, indent=1))
    if a.write:
        for r in man["frames"]:
            p = result["per_frame"].get(r["frame"])
            if p: r.update(sail_deg=p["sail_deg"], sail_fit_residual_deg=p["residual_deg"], sail_bridged=p["bridged"])
            if "cap_yaw_deg" in result and r.get("pos"): r["cap_yaw_deg"] = result["cap_yaw_deg"]
        man.setdefault("machine_pose", {}).update(sails=str(d / "sails.json"), rpm=result.get("rpm"), cap_yaw_deg=result.get("cap_yaw_deg"))
        Path(a.write).write_text(json.dumps(man, indent=1) + "\n")


def caps(a):
    """The cap's heading for the clip: renders of the cap sweep (candidates --caps-only, sails at their fitted angles), each scored
    by edge F1 only where the cap candidates differ; the per-frame curves are summed and the best heading refined on the sum."""
    d = Path(a.out); cand = json.loads((d / "candidates-caps.json").read_text()); caps_ = np.array(cand["caps"])
    renders = {r["frame"]: r for r in json.loads((d / "renders-caps" / "renders.json").read_text())["rows"] if "frame" in r}
    by = {}
    for r in cand["frames"]: by.setdefault(r["source_frame"], []).append(r["frame"])
    his, (w, h) = his_frames(a.clip, by)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); curves = {}
    for f, ids in sorted(by.items()):
        if f not in his or any(i not in renders for i in ids): continue
        imgs = [cv2.resize(cv2.imread(str(d / "renders-caps" / renders[i]["file"]), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_AREA) for i in sorted(ids)]
        stack = np.stack(imgs).astype(np.float32); region = cv2.dilate((((stack.max(0) - stack.min(0)) > 25)).astype(np.uint8), kernel) > 0
        if region.mean() < 0.01: continue
        E = edges(his[f]) & region; Ed = cv2.dilate(E.astype(np.uint8), kernel) > 0; sc = []
        for g in imgs:
            O = edges(g) & region; Od = cv2.dilate(O.astype(np.uint8), kernel) > 0
            rec = (E & Od).sum() / max(1, E.sum()); pre = (O & Ed).sum() / max(1, O.sum()); sc.append(2 * rec * pre / max(1e-9, rec + pre))
        curves[f] = sc
    if not curves: raise SystemExit("no frame shows the cap sweep")
    C = np.array(list(curves.values())); total = C.mean(0); k = int(total.argmax())
    off = 0.0
    if 0 < k < len(total) - 1:
        y0, y1, y2 = total[k - 1:k + 2]; den = y0 - 2 * y1 + y2; off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    best = float(caps_[k] + off * (caps_[1] - caps_[0])); wins = np.bincount(C.argmax(1), minlength=len(caps_))
    res = dict(clip=a.clip, caps=caps_.tolist(), mean_score=[round(float(x), 4) for x in total], frame_wins=wins.tolist(), frames=len(curves),
               cap_yaw_deg=best, at_edge=k in (0, len(total) - 1), per_frame={str(f): [round(float(x), 4) for x in c] for f, c in curves.items()})
    (d / "caps.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k_: v for k_, v in res.items() if k_ != "per_frame"}))
    if a.write:
        man = json.loads(Path(a.write).read_text()) if Path(a.write).exists() else json.loads(Path(a.cameras).read_text())
        for r in man["frames"]:
            if r.get("pos"): r["cap_yaw_deg"] = best
        man.setdefault("machine_pose", {}).update(cap_yaw_deg=best, caps=str(d / "caps.json"))
        Path(a.write).write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["candidates", "measure", "caps"]); ap.add_argument("clip"); ap.add_argument("cameras"); ap.add_argument("out")
    ap.add_argument("--step", type=int, default=3); ap.add_argument("--sail-step", type=float, default=6)
    ap.add_argument("--cap", type=float, default=-102); ap.add_argument("--caps", type=lambda s: [float(x) for x in s.split(",")])
    ap.add_argument("--min-contrast", type=float, default=0.03); ap.add_argument("--write")
    ap.add_argument("--span", type=float, default=1.5, help="local fit window (s)")
    ap.add_argument("--sails-from", help="candidates: pose the cap sweep's sails at this sails.json's fitted angles")
    ap.add_argument("--caps-only", action="store_true", help="candidates: the cap sweep alone, to candidates-caps.json")
    a = ap.parse_args()
    {"candidates": candidates, "measure": measure, "caps": caps}[a.cmd](a)
