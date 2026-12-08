"""Fits the three drive-floor barrels to their picks (tools/drive/picks/2052-barrels.json) and prints the raw-v4 values
that blender/measured/drive-floor.json carries.

    local/venv/bin/python lanes/drive-r13/tools/drive/measure_barrels.py        (from 27-windmill)

Each barrel is one upright axis; each picked ring is a level circle round it with its own radius and height above the
drive floor (v4 z 5.270).  Priors, where given, are the mill's keg (radius, height of that hoop), in model metres.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cam  # noqa: E402

PICKS = Path(__file__).resolve().parent / 'picks' / '2052-barrels.json'
PX_SIGMA = 3.0
ANGLES = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)


def ring_pixels(frame: int, xy, radius: float, z: float) -> np.ndarray:
    """The image of a level circle (v4 metres)."""
    pts = np.c_[xy[0] + radius * np.cos(ANGLES), xy[1] + radius * np.sin(ANGLES), np.full(ANGLES.size, z)]
    return cam.project(frame, pts)[0]


def fit(rings: dict, start_xy) -> dict:
    """One axis (x, y) and each ring's radius and height, all in v4; returns them with their one-sigma errors."""
    names = list(rings)
    k = float(cam.TM.K)
    x0 = list(start_xy)
    for name in names:
        r = rings[name]
        x0 += [(r.get('radius_prior') or [0.18])[0] / k, cam.FLOOR_V4 + (r.get('height_prior') or [0.54])[0] / k]

    def residuals(q):
        out = []
        for i, name in enumerate(names):
            spec, radius, z = rings[name], q[2 + 2 * i], q[3 + 2 * i]
            for frame, picks in spec['frames'].items():
                image = ring_pixels(int(frame), q[:2], radius, z)
                out += [np.min(np.linalg.norm(image - p, axis=1)) / PX_SIGMA for p in picks]
            if spec.get('radius_prior'):
                value, sigma = spec['radius_prior']
                out.append((radius - value / k) / (sigma / k))
            if spec.get('height_prior'):
                value, sigma = spec['height_prior']
                out.append((z - cam.FLOOR_V4 - value / k) / (sigma / k))
        return np.array(out)

    sol = least_squares(residuals, x0, loss='soft_l1')
    cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    n_priors = sum(bool(r.get('radius_prior')) + bool(r.get('height_prior')) for r in rings.values())
    res = residuals(sol.x)
    n_px = res.size - n_priors
    total, i = 0.0, 0
    for name in names:                                     # pixel residuals only, for the rms
        n = sum(len(p) for p in rings[name]['frames'].values())
        total += float(np.sum((res[i:i + n] * PX_SIGMA) ** 2))
        i += n + bool(rings[name].get('radius_prior')) + bool(rings[name].get('height_prior'))
    return {'xy': sol.x[:2], 'xy_sd': sd[:2], 'rms_px': (total / n_px) ** 0.5,
            'rings': {name: {'radius': sol.x[2 + 2 * j], 'z': sol.x[3 + 2 * j]} for j, name in enumerate(names)}}


def bar_azimuth(ends_by_frame: dict, z: float) -> float:
    """Compass bearing in v4 (0..180) of the handle bar lying on a lid at v4 height z."""
    angles = []
    for frame, ends in ends_by_frame.items():
        a, b = (cam.on_plane((int(frame), *p), (0.0, 0.0, 1.0), (0.0, 0.0, z)) for p in ends)
        angles.append(np.degrees(np.arctan2(b[0] - a[0], b[1] - a[1])) % 180.0)
    return float(np.mean(angles))


def main() -> None:
    data = json.loads(PICKS.read_text())
    k = float(cam.TM.K)
    starts = {'drive-barrel-10': (3.245, -2.347), 'drive-north-trash-barrel-1': (1.83, 3.14),
              'drive-south-green-barrel-1': (0.39, -3.81)}
    for name, start in starts.items():
        out = fit(data[name]['rings'], start)
        model = cam.model([out['xy'][0], out['xy'][1], cam.FLOOR_V4])
        print(f"{name}: v4 centre [{out['xy'][0]:.4f}, {out['xy'][1]:.4f}] +- {100 * k * out['xy_sd'][0]:.1f}, "
              f"{100 * k * out['xy_sd'][1]:.1f} cm, rms {out['rms_px']:.1f} px (model {model[0]:.3f}, {model[1]:.3f})")
        for ring, r in out['rings'].items():
            print(f"    {ring}: v4 z {r['z']:.4f} ({k * (r['z'] - cam.FLOOR_V4):.3f} m above the floor), "
                  f"radius {k * r['radius']:.3f} m")
        if 'lid_bar' in data[name]:
            z = out['rings'].get('lid_far', out['rings'].get('lid_rim'))['z']
            print(f"    lid bar: v4 compass {bar_azimuth(data[name]['lid_bar'], z):.1f} deg")
    knot, rep = cam.tri([(int(f), u, v) for f, (u, v) in data['drive-barrel-10']['rope_tail_knot'].items()], report=True)
    print(f"check, the rope's end knot by barrel 10: v4 {np.round(knot, 4).tolist()}, rms {rep['rms_px']:.1f} px, "
          f"ray gap {rep['gap_cm']:.1f} cm")


if __name__ == '__main__':
    main()
