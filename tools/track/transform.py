"""Move chosen frames of a camera manifest by a rigid world transform (a measured correction between segment alignments).

    python3 tools/track/transform.py <cameras.json> <out cameras.json> --matrix <record.json | 16 numbers> \
        (--segments stair,drive-floor | --frames 610-2041) [--note "..."]

The matrix M maps the frames' current world to the corrected world (X' = M X, a 4x4 rigid transform, rotation + translation).
Each moved frame keeps its intrinsics; its centre becomes M C, its world-to-camera rotation R M_r^T, and pos / ypr / rvec / tvec are
rewritten together. The manifest records what moved, by which matrix, and why (`corrections[]`). The input file is only read.
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from align import camera_ypr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cameras"); ap.add_argument("out")
    ap.add_argument("--matrix", required=True, nargs="+")
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--segments"); g.add_argument("--frames")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if len(a.matrix) == 1:
        rec = json.loads(Path(a.matrix[0]).read_text())
        M = np.array(rec["transform"]["matrix_4x4_applied_to_stair_world_points"] if "transform" in rec else rec["matrix"], float)
        source = a.matrix[0]
    else:
        M = np.array([float(x) for x in a.matrix]).reshape(4, 4); source = "command line"
    Mr, Mt = M[:3, :3], M[:3, 3]
    if abs(np.linalg.det(Mr) - 1) > 1e-4 or np.abs(Mr @ Mr.T - np.eye(3)).max() > 1e-4: raise SystemExit("matrix is not a rigid rotation")
    man = json.loads(Path(a.cameras).read_text())
    if a.segments:
        segs = set(a.segments.split(",")); pick = lambda r: r.get("segment") in segs
    else:
        lo, hi = map(int, a.frames.split("-")); pick = lambda r: lo <= r["frame"] <= hi
    moved = []
    for r in man["frames"]:
        if not pick(r) or r.get("pos") is None: continue
        R = cv2.Rodrigues(np.array(r["rvec"], float))[0]
        C = Mr @ np.array(r["pos"], float) + Mt
        R2 = R @ Mr.T
        r.update(pos=C.tolist(), ypr=camera_ypr(R2), rvec=cv2.Rodrigues(R2)[0].ravel().tolist(), tvec=(-R2 @ C).tolist())
        moved.append(r["frame"])
    if not moved: raise SystemExit("no frames matched")
    man.setdefault("corrections", []).append(dict(matrix=M.tolist(), source=source, selection=a.segments or a.frames,
                                                  frames=[moved[0], moved[-1]], count=len(moved), note=a.note))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(dict(out=a.out, moved=len(moved), first=moved[0], last=moved[-1])))


if __name__ == "__main__":
    main()
