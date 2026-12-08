"""Walk 2's cameras moved into the model's frame, for renders of the corrected model from the source viewpoints: the same similarity
recon applies to walk 2's cloud (truemetres.walk2_point), so every pixel stays where it was. A candidate file with per-frame
sail_deg from the measured edge-runner phase (the ground-floor work, 5 Dec) has that phase turned too: the runner's compass bearing
round its spindle goes through walk2_az, so sail_deg moves by that angle over the spindle's gear ratio (spec/drive.json).

  local/venv/bin/python tools/ground/true_cameras.py <in cameras.json> <out cameras.json>"""
import json
import sys

import cv2
import numpy as np

from walk2 import LANE, TM

_EYE = np.eye(3)
T = np.stack([TM.walk2_point(_EYE[k]) - TM.walk2_point(np.zeros(3)) for k in range(3)], 1) / TM.W2_K   # walk -> model turn


def runner_ratio():
    """Spindle-s turns per windshaft turn (spec/drive.json, from the recorded tooth counts): runner bearing = sail_deg x this."""
    return json.loads((LANE / "spec/drive.json").read_text())["shafts"]["spindle-s"]["ratio_to_sails"]


def convert_row(row, dsail):
    r = dict(row)
    if r.get("pos") is None:
        return r
    C = TM.walk2_point(np.array(r["pos"], float))
    r["pos"] = C.tolist()
    if r.get("rvec") is not None:
        R = cv2.Rodrigues(np.array(r["rvec"], float))[0] @ T.T
        r["rvec"] = cv2.Rodrigues(R)[0].ravel().tolist()
        r["tvec"] = (-R @ C).tolist()
    if r.get("ypr") is not None:
        r["ypr"] = [float(TM.walk2_az(r["ypr"][0])), r["ypr"][1], r["ypr"][2]]
    if r.get("sail_deg") is not None:
        r["sail_deg"] = r["sail_deg"] + dsail
    return r


def check(a, b):
    """Pixels stay put, and ypr still points where rvec does."""
    rng = np.random.default_rng(0)
    worst_px = worst_deg = 0.0
    for r0, r1 in list(zip(a, b))[::13]:
        if r0.get("rvec") is None:
            continue
        f, cx, cy, k1, k2 = r0["params"]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        dist = np.array([k1, k2, 0, 0, 0.0])
        R0, R1 = (cv2.Rodrigues(np.array(r["rvec"], float))[0] for r in (r0, r1))
        C0, C1 = (-R.T @ np.array(r["tvec"], float) for r, R in ((r0, R0), (r1, R1)))
        X = C0 + (rng.uniform(-1, 1, (40, 3)) * [0.9, 0.6, 0.0] + [0, 0, 2.0]) @ R0          # in front of the camera
        uv0 = cv2.projectPoints(X, cv2.Rodrigues(R0)[0], -R0 @ C0, K, dist)[0].reshape(-1, 2)
        uv1 = cv2.projectPoints(TM.walk2_point(X), cv2.Rodrigues(R1)[0], -R1 @ C1, K, dist)[0].reshape(-1, 2)
        worst_px = max(worst_px, float(np.abs(uv0 - uv1).max()))
        yaw, el = np.radians(r1["ypr"][0]), np.radians(r1["ypr"][1])
        fwd = np.array([np.sin(yaw) * np.cos(el), np.cos(yaw) * np.cos(el), np.sin(el)])
        worst_deg = max(worst_deg, float(np.degrees(np.arccos(np.clip(fwd @ R1[2], -1, 1)))))
    return worst_px, worst_deg


def main(src, dst):
    d = json.loads(open(src).read())
    ratio = runner_ratio()
    az0 = 100.0
    dsail = ((TM.walk2_az(az0) - az0 + 180.0) % 360.0 - 180.0) / ratio
    rows = [convert_row(r, dsail) for r in d["frames"]]
    px, deg = check(d["frames"], rows)
    d = dict(d, frames=rows)
    d["true_metres_walk2"] = dict(K=TM.W2_K, turn_deg=TM.W2_TURN, from_file=src, sail_deg_added=dsail, spindle_ratio=ratio)
    d["note"] = "MODEL coordinates (tools/ground/true_cameras.py through truemetres walk 2). " + d.get("note", "")
    open(dst, "w").write(json.dumps(d))
    print(f"wrote {dst}: {len(rows)} frames; largest pixel move {px:.4f} px; ypr against rvec {deg:.3f} deg; "
          f"sail_deg {dsail:+.2f} (spindle ratio {ratio:.6f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
