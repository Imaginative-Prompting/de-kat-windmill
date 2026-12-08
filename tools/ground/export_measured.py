"""Write the build's ground-floor placements (blender/props/ground_measured.json, tracked, MODEL coordinates) from the RAW walk-2
readings (blender/measured/ground.json, tracked, walk 2's own coordinates), converting every value through recon's
tools/recon/truemetres.py, IMPORTED (walk2.py), never copied. A re-measure, or a new correction from recon, is a re-run.

  local/venv/bin/python tools/ground/export_measured.py            write the model file
  local/venv/bin/python tools/ground/export_measured.py --check    fail if the model file is not what the raw file converts to

Heights are written ABOVE floor 0 (the build adds the model's floor-0 key; floor 0's own level is not settled, review 7 Dec).

An object's raw entry groups its values by what they are, and each group has one conversion:
  points     [x, y, z] positions                                  -> walk2_place: "k" = [x, y], "k_h" = height above floor 0
  plan       [x, y] positions                                     -> walk2_place (plan only)
  polylines  [[x, y], ...]                                        -> walk2_place per point
  heights    h above the floor beside the thing                   -> W2_K x h (above floor 0)
  lengths    sizes (number or list)                               -> x W2_K
  az         compass bearings, degrees                            -> walk2_az
  ccw        angles counter-clockwise from +X (east), degrees     -> the same turn as walk2_az
  meta       copied as it is (row, confidence, method, note, pm_cm: the reading's own +- before the converter's +- 8 cm)
"""
import json
import sys

import numpy as np

from walk2 import LANE, TM, floor_walk

RAW = LANE / "blender/measured/ground.json"
OUT = LANE / "blender/props/ground_measured.json"


def _r(v):
    return round(float(v), 4)


def point(p):
    """[x, y] and the height above floor 0 (walk2_place puts floor 0 at W2_FLOOR_Z)."""
    q = TM.walk2_place(np.array(p, float))
    return [_r(q[0]), _r(q[1])], _r(q[2] - TM.W2_FLOOR_Z)


def plan(p):
    return point([p[0], p[1], floor_walk(p[0], p[1])])[0]


def length(v):
    return [length(x) for x in v] if isinstance(v, list) else _r(v * TM.W2_K)


def height(h):
    return length(h)


def az(v):
    return _r(TM.walk2_az(v))


def ccw(v):
    return _r((90.0 - TM.walk2_az(90.0 - v)) % 360.0)


CONVERT = {"points": point, "plan": plan, "polylines": lambda pl: [plan(p) for p in pl], "heights": height, "lengths": length,
           "az": az, "ccw": ccw}


def walk2_plan():
    """The plan part of truemetres.walk2_point as a 2x3 affine [[a, b, tx], [c, d, ty]], sampled from the function itself. The
    build moves whole walk-2 groups (the shed-room walls and what hangs on them) with it (blender/mill/walk2_ground.py)."""
    o, ex, ey = (TM.walk2_point(np.array(p, float))[:2] for p in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    return [[float(round(v, 9)) for v in (ex[0] - o[0], ey[0] - o[0], o[0])],
            [float(round(v, 9)) for v in (ex[1] - o[1], ey[1] - o[1], o[1])]]


def export():
    raw = json.loads(RAW.read_text())
    out = {"source": "blender/measured/ground.json (raw walk-2 readings, tools/ground/export_measured.py; never edit this file)",
           "converter": {"from": "tools/recon/truemetres.py walk2_place / walk2_az / W2_K", "W2_K": TM.W2_K,
                         "W2_TURN_deg": TM.W2_TURN, "pm_m": 0.08},
           "walk2": {"plan": walk2_plan(), "k": TM.W2_K},
           "objects": {}}
    for name, entry in raw["objects"].items():
        unknown = set(entry) - set(CONVERT) - {"meta"}
        if unknown:
            raise SystemExit(f"{name}: unknown value group(s) {sorted(unknown)}")
        o = {}
        for group, conv in CONVERT.items():
            for key, v in entry.get(group, {}).items():
                if key in o:
                    raise SystemExit(f"{name}.{key}: given twice")
                if group == "points":
                    o[key], o[key + "_h"] = conv(v)
                else:
                    o[key] = conv(v)
        o.update(entry.get("meta", {}))
        out["objects"][name] = o
    return out


def main():
    new = export()
    if "--check" in sys.argv:
        old = json.loads(OUT.read_text()) if OUT.exists() else None
        if old != new:
            print(f"STALE: {OUT.relative_to(LANE)} is not what {RAW.relative_to(LANE)} converts to; run export_measured.py")
            sys.exit(1)
        print(f"ok: {len(new['objects'])} objects match")
        return
    OUT.write_text(json.dumps(new, indent=1) + "\n")
    print(len(new["objects"]), "objects ->", OUT.relative_to(LANE))


if __name__ == "__main__":
    main()
