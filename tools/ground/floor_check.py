"""Where walk 2's ground floor is, cell by cell, in recon's dense cloud (raw walk frame): the densest horizontal layer of each 0.5 m
cell, against recon's plane (truemetres W2_FLOOR). Every height placed from walk 2 is taken above that plane, so this says how well it
fits where each thing stands.

  local/venv/bin/python tools/ground/floor_check.py      (queue it: --class cpu --cores 1 --mem-gb 2)"""
import json

import numpy as np

from walk2 import CLOUD, REVIEW, TM, floor_walk, read_ply

CELL, Z0, Z1, BIN = 0.5, 0.30, 0.75, 0.005


def main():
    d = read_ply(CLOUD)
    x, y, z = (np.asarray(d[k], float) for k in "xyz")
    keep = (z > Z0) & (z < Z1) & (x > -7) & (x < 7) & (y > -8) & (y < 7)
    x, y, z = x[keep], y[keep], z[keep]
    ix, iy = np.floor((x + 7) / CELL).astype(int), np.floor((y + 8) / CELL).astype(int)
    rows = []
    for key in np.unique(ix * 1000 + iy):
        i, j = divmod(int(key), 1000)
        zz = z[(ix == i) & (iy == j)]
        if len(zz) < 300:
            continue
        h, e = np.histogram(zz, bins=np.arange(Z0, Z1 + BIN, BIN))
        k = int(np.argmax(h))
        peak = zz[(zz > e[k] - 0.012) & (zz < e[k] + BIN + 0.012)]
        if len(peak) < 0.25 * len(zz):                      # no clear layer: clutter, not floor
            continue
        cx, cy = -7 + (i + 0.5) * CELL, -8 + (j + 0.5) * CELL
        rows.append((cx, cy, float(np.median(peak)), len(peak)))
    r = np.array(rows)
    fit_z = floor_walk(r[:, 0], r[:, 1])
    res = r[:, 2] - fit_z
    ok = np.abs(res) < 0.05                                  # cells whose layer is the floor (not a plinth, tray or bench)
    A = np.c_[np.ones(ok.sum()), r[ok, 0], r[ok, 1]]
    w = np.sqrt(r[ok, 3])
    coef = np.linalg.lstsq(A * w[:, None], r[ok, 2] * w, rcond=None)[0]
    level = np.average(r[ok, 2], weights=r[ok, 3])
    out = dict(cells=len(r), floor_cells=int(ok.sum()), recon_plane=list(TM.W2_FLOOR), refit_plane=coef.round(5).tolist(),
               rms_to_recon_cm=float(np.sqrt(np.mean(res[ok] ** 2)) * 100),
               rms_to_level_cm=float(np.sqrt(np.average((r[ok, 2] - level) ** 2, weights=r[ok, 3])) * 100),
               level_z=float(level))
    print(json.dumps(out, indent=1))
    print("  x      y     floor   recon   res cm   points")
    for cx, cy, fz, n in sorted(rows, key=lambda t: (t[1], t[0])):
        print(f"{cx:5.2f} {cy:6.2f}  {fz:6.3f}  {floor_walk(cx, cy):6.3f}  {(fz - floor_walk(cx, cy)) * 100:6.1f}  {n:7d}")
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW / "floor-check.json").write_text(json.dumps(dict(out, rows=rows)))


if __name__ == "__main__":
    main()
