"""Write re-solved frames (hold_solve.py output) into a camera manifest, and bridge frames no solve reaches.

    python3 tools/track/merge_stretch.py <cameras.json> <out.json> \
        [--solved <hold_solve.json>:<a-b>:<reason> ...] [--interpolate <a-b>:<reason>] [--max-rms 2.5] [--min-tied 15] [--min-obs 60]

--solved: each frame of a-b present in the solve replaces the manifest's pose; it is reliable only if its reprojection RMS <= --max-rms,
observations >= --min-obs and observations of points the solve's held frames also see >= --min-tied (else unreliable, with why).
--interpolate: frames a-b keep their manifest ROTATION (the SfM's relative orientation) but get positions interpolated in time between
the nearest solved frames outside the range (a-1 and b+1), flagged unreliable with <reason>: a continuous path for viewing, never a
measurement. The input manifest is only read; `corrections[]` records what was merged.
"""
import argparse, json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cameras"); ap.add_argument("out")
    ap.add_argument("--solved", action="append", default=[]); ap.add_argument("--interpolate", action="append", default=[])
    ap.add_argument("--max-rms", type=float, default=2.5); ap.add_argument("--min-tied", type=int, default=15); ap.add_argument("--min-obs", type=int, default=60)
    a = ap.parse_args()
    man = json.loads(Path(a.cameras).read_text()); rows = {r["frame"]: r for r in man["frames"]}
    log = []
    for spec in a.solved:
        path, rng, reason = spec.split(":", 2); lo, hi = map(int, rng.split("-"))
        sol = json.loads(Path(path).read_text())["frames"]; n_ok = n = 0
        for k, v in sol.items():
            f = int(k)
            if not lo <= f <= hi: continue
            why = []
            if v["rms_px_1080p"] is None or v["rms_px_1080p"] > a.max_rms: why.append(f"reprojection {v['rms_px_1080p']} px")
            if v["observations"] < a.min_obs: why.append(f"{v['observations']} observations")
            if v["tied_to_held"] < a.min_tied: why.append(f"{v['tied_to_held']} ties to certified points")
            rows[f].update(pos=v["pos"], ypr=v["ypr"], rvec=v["rvec"], tvec=v["tvec"], reliable=not why, aligned=True,
                           status="re-solved" if not why else "unreliable", reprojection_rms_px_1080p=v["rms_px_1080p"],
                           observations=v["observations"], reliability_reason=reason if not why else f"{reason}; failed: {', '.join(why)}")
            n += 1; n_ok += not why
        log.append(dict(solved=path, range=[lo, hi], frames=n, reliable=n_ok, reason=reason))
    for spec in a.interpolate:
        rng, reason = spec.split(":", 1); lo, hi = map(int, rng.split("-"))
        A, B = rows[lo - 1], rows[hi + 1]; ta, tb = A["time_s"], B["time_s"]
        for f in range(lo, hi + 1):
            r = rows[f]; w = (r["time_s"] - ta) / (tb - ta)
            C = (1 - w) * np.array(A["pos"]) + w * np.array(B["pos"])
            import cv2
            R = cv2.Rodrigues(np.array(r["rvec"], float))[0]
            r.update(pos=C.tolist(), tvec=(-R @ C).tolist(), reliable=False, status="interpolated", reliability_reason=reason)
        log.append(dict(interpolated=[lo, hi], between=[lo - 1, hi + 1], reason=reason))
    man.setdefault("corrections", []).append(dict(by="merge_stretch.py", steps=log))
    Path(a.out).write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
