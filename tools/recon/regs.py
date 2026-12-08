"""Registrations between the two dense pieces of IMG_2052 in ONE form, p_B = s R p_A + t (world metres), and back to
register.py's form (A_sfm = scale R B_sfm + t), which overlay.py and export_cameras.py read.

  local/venv/bin/python tools/recon/regs.py <tie.json> --a-world A/world.json --b-world B/world.json --out B-to-A-tie.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def world_sim(path):
    w = json.loads(Path(path).read_text())
    return w["scale"], np.array(w["R"]), np.array(w["t"])


def from_register(path, a_world, b_world):
    """register.py output (A_sfm = s R B_sfm + t) -> (s, R, t) with p_B = s R p_A + t."""
    T = json.loads(Path(path).read_text())
    s, R, t = T["scale"], np.array(T["R"]), np.array(T["t"])
    sa, Ra, ta = world_sim(a_world)
    sb, Rb, tb = world_sim(b_world)
    M = (sa * s / sb) * Ra @ R @ Rb.T  # p_A = M p_B + v
    v = ta + sa * Ra @ t - M @ tb
    k = np.cbrt(np.linalg.det(M))
    Q = M / k
    return float(1 / k), Q.T, -(Q.T @ v) / k


def to_register(s, R, t, a_world, b_world):
    """(s, R, t) with p_B = s R p_A + t -> register.py's dict(scale, R, t) with A_sfm = scale R B_sfm + t."""
    sa, Ra, ta = world_sim(a_world)
    sb, Rb, tb = world_sim(b_world)
    return dict(scale=float(sb / (s * sa)), R=(Ra.T @ R.T @ Rb).tolist(), t=(Ra.T @ (R.T @ (tb - t) / s - ta) / sa).tolist())


def load(path, a_world, b_world):
    """-> [(name, s, R, t)] from a tie.py, bridge_sfm.py or register.py result."""
    T = json.loads(Path(path).read_text())
    if "reprojection" in T:
        out = [("tie 3D rigid", 1.0, np.array(T["R"]), np.array(T["t"]))]
        out += [(f"tie reprojection {k}", v["s"], np.array(v["R"]), np.array(v["t"])) for k, v in T["reprojection"].items()]
        return out
    if "s" in T:
        return [(Path(path).stem, T["s"], np.array(T["R"]), np.array(T["t"]))]
    return [(Path(path).stem, *from_register(path, a_world, b_world))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("registration")
    ap.add_argument("--a-world", required=True)
    ap.add_argument("--b-world", required=True)
    ap.add_argument("--pick", default=None, help="which entry of a multi-registration file (default: the first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load(a.registration, a.a_world, a.b_world)
    name, s, R, t = next(r for r in rows if a.pick is None or r[0] == a.pick)
    out = to_register(s, R, t, a.a_world, a.b_world)
    out.update(note="A_sfm = scale R @ B_sfm + t", from_file=a.registration, which=name, src="B", dst="A")
    # round trip
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    s2, R2, t2 = from_register(a.out, a.a_world, a.b_world)
    err = max(abs(s2 - s), float(np.abs(R2 - R).max()), float(np.abs(t2 - t).max()))
    if err > 1e-9:
        raise SystemExit(f"round trip error {err}")
    print(f"{name} -> {a.out} (scale {out['scale']:.5f}, round trip {err:.1e})")


if __name__ == "__main__":
    main()
