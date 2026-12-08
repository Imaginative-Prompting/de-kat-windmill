"""Measure a flat object (a sign, a printed sheet) in a piece's world from corners picked on the frames: each corner ray is
intersected with the plane of the dense surface inside the picked outline (a scale check against a known printed size).

  local/venv/bin/python tools/recon/measure.py --workspace <ws> --world <world.json> --points <points.ply>
      --picks picks.json [--out measure.json] [--show <dir>]

picks.json: {"name": {"1369": [[x,y],[x,y],[x,y],[x,y]], ...}, ...}  corners in order TL, TR, BR, BL (full-res px).
Reports side lengths (top, right, bottom, left), diagonals, and the plane's rms, per object and frame.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from levels import ransac_plane
from plyio import read_ply
from reproject import project, world_cameras


def inside(poly, x, y):
    n, res, j = len(poly), np.zeros(len(x), bool), len(poly) - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        res ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        j = i
    return res


def corner_world(cam, plane_n, plane_c, uv):
    fx, fy, cx, cy = cam["K"]
    ray = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0]) @ cam["R"]
    t = ((plane_c - cam["C"]) @ plane_n) / (ray @ plane_n)
    return cam["C"] + t * ray


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--grow", type=float, default=1.25, help="outline scaled about its centre to gather plane points")
    ap.add_argument("--out")
    ap.add_argument("--show")
    a = ap.parse_args()
    cams = world_cameras(a.workspace, a.world)
    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= 0.3]
    picks = json.loads(Path(a.picks).read_text())
    out = {}
    for name, frames in picks.items():
        rows = []
        for f, corners in frames.items():
            cam = cams[int(f)]
            C = np.array(corners, float)
            big = C.mean(0) + (C - C.mean(0)) * a.grow
            u, v, z, ok = project(cam, P)
            idx = np.where(ok)[0]
            idx = idx[inside(big.tolist(), u[idx], v[idx])]
            # keep the visible surface: nearest depth per 4 px cell
            cell = (v[idx] // 4).astype(int) * 100000 + (u[idx] // 4).astype(int)
            order = np.lexsort((z[idx], cell))
            vis = idx[order][np.unique(cell[order], return_index=True)[1]]
            n, c, inl = ransac_plane(P[vis], tol=0.008)
            X = np.array([corner_world(cam, n, c, uv) for uv in C])
            side = [float(np.linalg.norm(X[(i + 1) % 4] - X[i])) for i in range(4)]
            diag = [float(np.linalg.norm(X[2] - X[0])), float(np.linalg.norm(X[3] - X[1]))]
            rms = float(np.sqrt(np.mean(((P[vis][inl] - c) @ n) ** 2)))
            view = np.degrees(np.arccos(abs((cam["C"] - c) @ n) / np.linalg.norm(cam["C"] - c)))
            row = dict(frame=int(f), width_m=(side[0] + side[2]) / 2, height_m=(side[1] + side[3]) / 2,
                       sides_m=side, diagonals_m=diag, plane_points=int(inl.sum()), plane_rms_mm=rms * 1000,
                       distance_m=float(np.linalg.norm(cam["C"] - X.mean(0))), view_angle_deg=float(view),
                       corners_world=X.tolist())
            rows.append(row)
            print(f"{name} f{f}: width {row['width_m'] * 100:.1f} cm, height {row['height_m'] * 100:.1f} cm "
                  f"(sides {' '.join(f'{s * 100:.1f}' for s in side)}), diag {diag[0] * 100:.1f}/{diag[1] * 100:.1f}, "
                  f"plane {int(inl.sum())} pts rms {rms * 1000:.1f} mm, dist {row['distance_m']:.2f} m, angle {view:.0f}")
            if a.show:
                Path(a.show).mkdir(parents=True, exist_ok=True)
                im = Image.open(Path(a.workspace) / "images" / cam["name"]).convert("RGB")
                dr = ImageDraw.Draw(im)
                dr.polygon([tuple(p) for p in C], outline=(240, 228, 66))
                crop = im.crop((int(C[:, 0].min()) - 40, int(C[:, 1].min()) - 40, int(C[:, 0].max()) + 40,
                                int(C[:, 1].max()) + 40))
                crop = crop.resize((crop.width * 5, crop.height * 5))
                crop.save(f"{a.show}/{name}-f{f}.png")
        out[name] = rows
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
