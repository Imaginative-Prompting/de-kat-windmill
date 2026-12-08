"""Write a clip's cameras in the reconstruction's ONE frame (pieces chained onto a reference piece, then to world).

  local/venv/bin/python tools/recon/export_cameras.py --manifest <track cameras.json> --world <A/world.json>
      --piece A:467-975:<A model dir>  --piece B:978-2041:<B model dir>:<B-to-A.json>  --out <space>/cameras.json

Each piece's SfM poses (as solved, no re-solve) are mapped by [piece -> reference SfM] (identity for the reference) and
then [reference SfM -> world]. Rows keep every manifest field (ordinal, PTS, intrinsics, sharpness) and get new pos, ypr,
rvec, tvec plus recon_piece; status 'recon_frame'. Frames outside every piece keep no pose (pos null).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track"))
from align import camera_ypr  # noqa: E402


def sim(path):
    w = json.loads(Path(path).read_text())
    return w["scale"], np.array(w["R"]), np.array(w["t"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--piece", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text())
    sw, Rw, tw = sim(a.world)
    rows = {r["frame"]: r for r in man["frames"]}
    out_rows = []
    mapped = {}
    for spec in a.piece:
        parts = spec.split(":")
        name, rng, model = parts[0], parts[1], parts[2]
        lo, hi = map(int, rng.split("-"))
        s1, R1, t1 = sim(parts[3]) if len(parts) > 3 else (1.0, np.eye(3), np.zeros(3))
        s, R, t = sw * s1, Rw @ R1, sw * Rw @ t1 + tw
        rec = pycolmap.Reconstruction(model)
        for im in rec.images.values():
            f = int(im.name[1:7])
            if not lo <= f <= hi:
                continue
            Rs = im.cam_from_world().rotation.matrix()
            C = s * R @ np.asarray(im.projection_center()) + t
            Rc = Rs @ R.T
            mapped[f] = dict(pos=C.tolist(), ypr=[float(x) for x in camera_ypr(Rc)],
                             rvec=cv2.Rodrigues(Rc)[0].ravel().tolist(), tvec=(-Rc @ C).tolist(),
                             recon_piece=name, sfm_observations=im.num_points3D)
    for f in sorted(rows):
        r = dict(rows[f])
        r["track_status"], r["track_reliable"] = r.get("status"), r.get("reliable")
        if f in mapped:
            r.update(mapped[f], status="recon_frame")
        else:
            r.update(pos=None, ypr=None, rvec=None, tvec=None, status="outside_recon", reliable=False)
        out_rows.append(r)
    res = dict({k: v for k, v in man.items() if k != "frames"}, frames=out_rows,
               note=f"recon one-frame cameras: pieces {a.piece}; reference->world {a.world}. "
                    "reliable keeps the tracking work's flag; status says whether the frame has a recon pose.")
    Path(a.out).write_text(json.dumps(res) + "\n")
    print(f"{len(mapped)} frames with recon poses -> {a.out}")


if __name__ == "__main__":
    main()
