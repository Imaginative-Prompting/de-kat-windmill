"""The drive piece in a candidate's frame, for the tools that take world.json + cloud (fit.py, the splat checks).

  local/venv/bin/python tools/recon/to_candidate.py --candidate local/track/2052/world-candidate-r13-v4
      --a-points $D/A/points-A.ply --b-world $D/B/world-drive.json --b-points $D/B/points-B.ply --out $D/v4

Writes <out>/world-B.json (drive SfM -> candidate frame: the drive world fit composed with candidate.json's
p_candidate = scale R p_drive + t) and <out>/points.ply (piece A's cloud as it is, which is already in the stage frame,
followed by piece B's cloud moved, normals rotated; column "piece" 0 = A, 1 = B).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from plyio import read_ply, write_ply

COLUMNS = ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "views", "angle_deg", "sharpness", "confidence")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("candidate", "a-points", "b-world", "b-points", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    T = json.loads((Path(a.candidate) / "candidate.json").read_text())["drive_to_candidate"]
    k, R, t = float(T.get("scale", 1.0)), np.array(T["R"]), np.array(T["t"])
    W = json.loads(Path(a.b_world).read_text())
    sd, Rd, td = W["scale"], np.array(W["R"]), np.array(W["t"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world-B.json").write_text(json.dumps(dict(
        scale=k * sd, R=(R @ Rd).tolist(), t=(k * R @ td + t).tolist(), candidate=a.candidate, from_world=a.b_world,
        note="candidate = scale R @ drive_sfm + t"), indent=1) + "\n")
    A, B = read_ply(a.a_points), read_ply(a.b_points)
    P = k * np.stack([B["x"], B["y"], B["z"]], 1).astype(np.float64) @ R.T + t
    N = np.stack([B["nx"], B["ny"], B["nz"]], 1).astype(np.float64) @ R.T
    moved = dict(B)
    for i, c in enumerate("xyz"):
        moved[c] = P[:, i].astype("f4")
        moved["n" + c] = N[:, i].astype("f4")
    cols = {c: np.concatenate([A[c], moved[c].astype(A[c].dtype)]) for c in COLUMNS}
    cols["piece"] = np.concatenate([np.zeros(len(A["x"]), "u1"), np.ones(len(B["x"]), "u1")])
    write_ply(out / "points.ply", cols)
    print(f"{out}: {len(A['x'])} A + {len(B['x'])} B points; world-B scale {k * sd:.6f}")


if __name__ == "__main__":
    main()
