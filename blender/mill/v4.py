"""The one place that turns v4 measurements into model metres.

Every position measured on IMG_2052 is stored RAW in v4 (the camera world of
local/track/2052/world-candidate-r13-v4: X east, Y north, Z up, deck 7.10, drive floor at z 5.270):

    blender/measured/drive-fence.json   the drive-floor pit fence
    blender/measured/spindle.json       the stone spindles' chamfer and brace toes
    blender/props/klem_shape.py         the clamps under the spindle hoods (constants)
    blender/props/hood_shape.py         the spindle hoods (loft tables, creases, studs)

The build converts them with the functions below and nowhere else, so a change of frame or scale is a rebuild.

The numbers are recon's and are IMPORTED from tools/recon/truemetres.py, never copied (the review, 7 Dec 12:4x):
model = M0 + K * T (v4 - F), F = the upright shaft at deck height in v4, M0 = the same point in the model, where the
build puts the upright at x = y = 0, and T = the turn that puts v4's walk on map north.  v4's own origin is 5.6 cm west
of that axis, so plan coordinates go through point() and plan angles through angle(); length() is only for sizes and for
offsets measured from something (a run, a face, a spindle's axis).
Drive-floor heights come from the model's floor-1 with on_floor(): when floor-1 moves, a rebuild moves them with it.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np


def _truemetres():
    """recon's module (tools/recon/truemetres.py), from this checkout, else from the main checkout two levels up.  Its tools also use
    cv2, which Blender's Python lacks; the converter itself is numpy alone, so cv2 is stood in for while it loads."""
    here = Path(__file__).resolve()
    roots = [here.parents[2], here.parents[4]]
    path = next((r / 'tools/recon/truemetres.py' for r in roots if (r / 'tools/recon/truemetres.py').is_file()), None)
    if path is None:
        raise SystemExit(f'mill/v4.py: tools/recon/truemetres.py not found under {" or ".join(map(str, roots))}')
    stand_in = importlib.util.find_spec('cv2') is None and 'cv2' not in sys.modules
    if stand_in:
        sys.modules['cv2'] = types.ModuleType('cv2')
    sys.path.insert(0, str(path.parent))            # its own helpers (plyio)
    try:
        spec = importlib.util.spec_from_file_location('windmill_truemetres', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
        if stand_in:
            del sys.modules['cv2']
    return mod


TM = _truemetres()
SCALE = float(TM.K)
FLOOR1_V4 = 5.270       # the drive floor in v4


def length(v: float) -> float:
    """A size, or an offset measured from something of its own (not a plan coordinate: see point())."""
    return v * SCALE


def height(z: float) -> float:
    """An absolute height (stage level and above, or anything not standing on the drive floor)."""
    return float(TM.height(z))


def on_floor(z: float, floor_z: float) -> float:
    """A height on the drive floor; floor_z is the MODEL's floors.z['floor-1'], never a typed number."""
    return floor_z + (z - FLOOR1_V4) * SCALE


def local_verts(verts, floor_z):
    """A part measured round an upright axis: x, y from that axis (sizes), z a height on the drive floor."""
    return [(length(x), length(y), on_floor(z, floor_z)) for x, y, z in verts]


def point(p, floor_z=None):
    """(x, y) or (x, y, z) from v4 to model metres; with floor_z the height is taken from the drive floor."""
    q = TM.model_from_v4([p[0], p[1], p[2] if len(p) > 2 else float(TM.F[2])])
    x, y = float(q[0]), float(q[1])
    if len(p) == 2:
        return (x, y)
    return (x, y, float(q[2]) if floor_z is None else on_floor(p[2], floor_z))


def angle(deg: float) -> float:
    """A plan angle (degrees counter-clockwise from +X) read in v4 -> the model's."""
    d = TM.model_dir([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
    return math.degrees(math.atan2(float(d[1]), float(d[0])))


def to_v4(p, floor_z=None):
    """The inverse of point(), for checking built geometry against the v4 cameras."""
    q = np.array([p[0], p[1], p[2] if len(p) > 2 else float(TM.M0[2])], float)
    v = TM.F + TM.T.T @ (q - TM.M0) / SCALE
    x, y = float(v[0]), float(v[1])
    if len(p) == 2:
        return (x, y)
    z = float(v[2]) if floor_z is None else FLOOR1_V4 + (p[2] - floor_z) / SCALE
    return (x, y, z)
