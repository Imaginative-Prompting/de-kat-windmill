"""Which of the frames each dense point was matched in (the reconstruction's own visibility, so "frames that see it" never
means a view through a plain surface that has no points).

  local/venv/bin/python tools/recon/point_views.py --cloud <fused.ply | dense.ply> <ws> [--cloud ...] --check <points.ply>
      --out <point-views.npz>

The clouds in the order they were joined into points.ply (to_candidate.py: A then B). A COLMAP fused.ply keeps its lists in
fused.ply.vis, an OpenMVS dense.ply in the PLY itself; indices are images sorted by id (annotate.py checks this order).
Checked: the number of frames of every point equals points.ply's own "views" column. Writes offsets (n + 1) and frames
(the frame numbers of point i are frames[offsets[i]:offsets[i + 1]]).
"""
import argparse
from pathlib import Path

import numpy as np
import pycolmap

from plyio import read_ply, read_vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloud", nargs=2, action="append", required=True, metavar=("PLY", "WORKSPACE"))
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    counts, frames = [], []
    for ply, ws in a.cloud:
        vis_file = Path(str(ply) + ".vis")
        if vis_file.exists():
            c, lists = read_vis(vis_file)
        else:
            lists = read_ply(ply)["view_indices"]
            c = np.array([len(v) for v in lists], np.int32)
        rec = pycolmap.Reconstruction(str(Path(ws) / "sparse"))
        number = np.array([int(im.name[1:7]) for im in sorted(rec.images.values(), key=lambda im: im.image_id)], np.int32)
        counts.append(np.asarray(c, np.int32))
        frames.append(number[np.concatenate([np.asarray(v) for v in lists]).astype(np.int64)])
        print(f"{ply}: {len(c):,} points, {int(np.sum(c)):,} views")
    counts = np.concatenate(counts)
    stated = read_ply(a.check)["views"]
    if len(stated) != len(counts) or not np.array_equal(stated.astype(np.int64), counts.astype(np.int64)):
        raise SystemExit(f"{a.check}: its views column does not match these lists ({len(stated):,} vs {len(counts):,} points)")
    offsets = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    np.savez(a.out, offsets=offsets, frames=np.concatenate(frames))
    print(f"matches {a.check}'s views column for all {len(counts):,} points -> {a.out}")


if __name__ == "__main__":
    main()
