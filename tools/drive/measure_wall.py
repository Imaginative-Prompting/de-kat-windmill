#!/usr/bin/env python3
"""Wall-hung items: picks/2052-wall.json -> raw v4 points in blender/measured/drive-floor.json ("wall").
A corner picked in two far-apart views is triangulated; the others are cut with the surface they lie on.

    local/venv/bin/python lanes/drive-r13/tools/drive/measure_wall.py [--write]     (run from 27-windmill)

Each pick's ray is cut with the surface it lies on: a flat's leaning board face, or the E corner post's inside face, pulled
`inset` into the room (recon's true-metre shell, truemetres.SHELL, and the post section from the shell's dimensions).
The build reads only the along-wall position and height from these points and seats the item on its own wall."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import cam

HERE = Path(__file__).resolve().parent
LANE = HERE.parents[1]
PICKS = HERE / "picks" / "2052-wall.json"
SPEC = LANE / "blender" / "measured" / "drive-floor.json"

FLAT_K = {n: k for k, n in enumerate(("NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW", "NNW"))}   # cam.flat_dir's k
CORNER_AZ = {"NE": 42.95, "E": 87.95, "SE": 132.95, "S": 177.95}                                   # compass, = flat0_az - 22.5 + 45 k


def post_numbers():
    """The posts' section and corner offsets: the model's dimensions if they carry the shell, else the fix lane's."""
    for p in (LANE / "blender" / "dimensions.json", LANE.parent / "fix-r13" / "blender" / "dimensions.json"):
        if p.is_file():
            d = json.loads(p.read_text())["dims"]
            if "octagon.post_section" in d:
                return d["octagon.post_section"]["value"], d.get("octagon.post_face_offset", {}).get("value", {})
    raise SystemExit("no octagon.post_section found (merge the shell or keep the fix lane)")


def on_post(pick, corner, inset):
    """Where a pick's ray meets corner post `corner`'s inside face (leaning), inset m into the room.  Returns v4."""
    section, offsets = post_numbers()
    S = cam.TM.SHELL
    az = math.radians(CORNER_AZ[corner])
    n = np.array([math.sin(az), math.cos(az), 0.0])
    a = S["post_r"] - section[1] / 2 + offsets.get(corner, 0.0)
    # n . M = a - lean (z - zref) - inset
    nm = n + np.array([0.0, 0.0, S["post_lean"]])
    dm = a + S["post_lean"] * S["z_ref"] - inset
    nv = cam.TM.K * (cam.TM.T.T @ nm)
    cv_ = dm - nm @ cam.TM.M0 + nv @ cam.TM.F
    return cam.on_plane(pick, nv, cv_)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    picks = json.loads(PICKS.read_text())["items"]
    out = {}
    for name, it in picks.items():
        pts, model = {}, {}
        for label, (u, v) in it["picks"].items():
            pick = (it["frame"], u, v)
            second = it.get("picks2", {}).get(label)
            if second:
                X, rep = cam.tri([pick, (it["frame2"], *second)], report=True)
                if rep["rms_px"] > 12:
                    raise SystemExit(f"{name} {label}: the two views disagree by {rep['rms_px']:.0f} px")
            elif it["wall"].endswith("-post"):
                X = on_post(pick, it["wall"][:-5], it["inset"])
            else:
                X = cam.on_wall(pick, FLAT_K[it["wall"]], it["inset"])
            pts[label] = [round(float(c), 4) for c in X]
            model[label] = cam.model(X)
        M = np.array(list(model.values()))
        ext = M.max(0) - M.min(0)
        plan = float(np.hypot(ext[0], ext[1]))
        print(f"{name:20s} {it['wall']:6s} f{it['frame']}  centre {np.round(M.mean(0), 3).tolist()}  "
              f"width {plan:.3f}  height {ext[2]:.3f}")
        out[name] = {"wall": it["wall"], "frame": it["frame"], "inset": it["inset"], "points": pts}
    if args.write:
        spec = json.loads(SPEC.read_text())
        spec["wall"] = out
        SPEC.write_text(json.dumps(spec, indent=1) + "\n")
        print("wrote", SPEC)


if __name__ == "__main__":
    main()
