"""v4 into the MODEL's metres: the ONE scale, heading and fixed point every tool and recon tool uses (review, 7 Dec).

    model = M0 + K * T(HEADING) @ (v4 - F)
                                     K = 1.026
                                     HEADING = 2.65 deg            true compass bearing = v4 bearing + HEADING
                                     F  = (0.0546, -0.0019, 7.10)  the upright shaft at deck height, in v4
                                     M0 = (0, 0, 7.10)             the same point in the model (build_mill.py puts the
                                                                   upright at x = y = 0)
    function: model_from_v4(X).      "true metres" in recon's files and reports means these model coordinates.
    DIRECTIONS ARE TURNED TOO: a bearing, a normal or a plane read in v4 goes through model_az(), model_dir() or
    model_plane(). Never convert an x alone, a y alone, or one axis of a rotated frame: convert the point, then project.

The model's frame is the Dutch national grid's (north = map north): its sheds, banks and ground come from 3D BAG and AHN.
v4's own heading is not: walk 1 was aligned on estimated model features.  HEADING comes from mapped things seen from the
stage (chimneys at 569 and 727 m, De Zoeker, houses and sheds north and south): 2.65 +- 0.15 deg (heading.py).  The
3D BAG octagon of the mill itself (flats at 20.42 + 45k) agrees: the v4 wall fit reads 17.8 + 45k.  A rotation about
the upright, so distances, radii, heights and everything interior RELATIVE to each other are unchanged.

v4's own origin is 5.6 cm WEST of the real axis: a v4 position scaled about the origin (as everything was before 7 Dec
12:5x) lands 5.6 cm too far EAST in the model.  The octagon fit (walls.py) agrees with the upright to 2 cm.

K: v4 reads 0.975 +- 0.008 of true size (rulers: an A4 sheet in the drive walk 0.973 +- 0.006, the ISO F001 fire sign
0.993 +- 0.019, the stage walk against the recorded 7.10 m stage 0.983 +- 0.007). The two walks differ by 1.0 +- 0.9 %,
so one factor holds. Heights: the deck stays at 7.10, v4's drive floor 5.270 becomes 5.222.

  local/venv/bin/python tools/recon/truemetres.py build      (queue it: --class cpu --mem-gb 6)

writes local/recon/2052-door-drive/v4-true/, a derived copy of everything the gate, the error maps and the compare tool
read, so no tool scales anything itself: points.ply, splat-points.ply, world-A.json, world-B.json, point-views.npz,
cameras.json (all frames, for the app stills), cameras-common.json, splat-job/ (the splat's views and renders, depths
scaled), median/ (median depth scaled) and manifest.json (inputs and their sha256). Never edit it by hand: rebuild.
Camera pictures are unchanged by construction: a point and its camera move together, so every pixel stays where it was.

WALK 2 (IMG_2053, the ground floor) has its own correction (taper.py + walls.py, 7 Dec): its release world is turned
against the building and short.  Anything the model took from walk 2's coordinates sits in that frame.  ONE function
converts a walk-2 reading into the model, walk2_place(); every tool uses it:

    true xy = W2_K * turn(W2_TURN) @ (walk xy - W2_AXIS)                     (turn: counter-clockwise seen from above)
    true z  = W2_FLOOR_Z + W2_K * (z - walk 2's floor at that x, y)          (a height above floor 0 is just x W2_K)

W2_FLOOR_Z = 0.76 since 7 Dec 16:4x (it was 0.50, so every walk-2 height converted before then is 26 cm low): read from
outside (still IMG_2068 against the same window in walk 2, 0.77 +- 0.04) and from inside (walk 1's cam wheel seen by walk 2
from both sides, 0.77 +- 0.11); review/recon/ground/floor0.png.  Floor 1 stays 5.22, so floor 0 to floor 1 is 4.46 m.

W2_AXIS is the walk-2 position that lands on the upright, model (0, 0); a true compass bearing = the walk-2 bearing - 4.11 deg
(walk 2 stands 6.76 deg against v4, and v4 itself HEADING against the map; walk 2's own west shed wall says the same).
Good to about +- 8 cm at 3.5 m from the axis (scale +- 1.4 %, turn +- 0.6 deg, centre +- 5 cm).

  local/venv/bin/python tools/recon/truemetres.py walk2 X Y Z                (a walk-2 position -> where it really is)
  local/venv/bin/python tools/recon/truemetres.py build2                     (queue it: --class cpu --mem-gb 3)
writes local/recon/2053-ground/true/: points-2053.ply and world.json, one similarity (pixels stay put; walk 2's floor
keeps its 0.9 deg slope, since its vertical lines read level).
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from plyio import read_ply, write_ply

K = 1.026
M0 = np.array([0.0, 0.0, 7.10])                 # the upright at deck height, model
F = np.array([0.0546, -0.0019, 7.10])           # the same point in v4: the ring of the shaft and the lantern's discs (gears.py)
P0 = M0                                         # (kept name: heights scale about the deck)
HEADING = 2.65                                  # +- 0.15 deg: true compass bearing = v4 bearing + HEADING (heading.py)


def _turn_cw(deg):
    """The rotation about the vertical that ADDS deg to a compass bearing (clockwise seen from above)."""
    a = np.radians(deg)
    return np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


T = _turn_cw(HEADING)

SHELL = dict(flat0_az=20.45, z_ref=6.2, inner_r=4.143, lean=0.0324, boards=0.025, post_r=4.278, post_lean=0.0351)   # walls.py


def model_az(az):
    """A compass bearing (degrees) read in v4 -> the model's."""
    return (az + HEADING) % 360.0


def model_dir(n):
    """A direction or a normal (..., 3) or (..., 2) read in v4 -> the model's: a turn only, no scale, no shift."""
    n = np.asarray(n, float)
    return n @ T[:n.shape[-1], :n.shape[-1]].T


def model_plane(n, d):
    """The v4 plane n . X = d -> (unit normal, d) of the same plane in model coordinates."""
    n = np.asarray(n, float)
    k = np.linalg.norm(n)
    n, d = n / k, d / k
    m = model_dir(n)
    return m, float(m @ model_from_v4(n * d))


def walk2_az(az):
    """A compass bearing (degrees) read in walk 2 -> the model's."""
    return (az - W2_TURN) % 360.0


def board_face(z):
    """The wall boards' inside face at height z: flat distance from the upright (walls.py, one leaning octagon)."""
    return SHELL["inner_r"] - SHELL["lean"] * (z - SHELL["z_ref"])


W2_K = 1.053                        # +- 0.014: three corner posts against the octagon floor 1 and the body's lean give
W2_TURN = 4.11                      # +- 0.6 deg: true compass bearing = walk-2 bearing - 4.11 (= 6.76 against v4 - HEADING; taper.py)
W2_AXIS = np.array([0.009, -0.038])  # the walk-2 position that lands on the upright, model (0, 0) (taper.py)
W2_FLOOR = (0.537, 0.0079, 0.0144)  # walk 2's ground floor: z = a + b x + c y
W2_FLOOR_Z = 0.76                   # +- 0.04: the ground floor's true height above the yard (see above)

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "local/recon/2052-door-drive"
OUT = D / "v4-true"
JOB = ROOT / "local/recon/splat/2052-v4"
MEDIAN = ROOT / "local/recon/splat/2052-v4-median-4"
APP_CAMERAS = ROOT / "local/track/2052/world-candidate-r13-v4/cameras.json"
COMMON_CAMERAS = ROOT / "local/recon/blocks/v4/cameras-common.json"


def model_from_v4(X):
    """v4 positions (..., 3) -> model coordinates (true metres, map north, the upright at x = y = 0)."""
    return M0 + K * (np.asarray(X, float) - F) @ T.T


point = model_from_v4


def height(z):
    return M0[2] + K * (z - F[2])


def world(w):
    """A world.json (X_v4 = scale R X_sfm + t) -> the same cameras in model coordinates."""
    return dict(w, scale=K * w["scale"], R=(T @ np.array(w["R"], float)).tolist(),
                t=(K * T @ (np.array(w["t"], float) - F) + M0).tolist())


def viewmat(V):
    """A 4 x 4 world-to-camera matrix: the camera turned and moved with the world."""
    V = np.array(V, float)
    R, t = V[:3, :3].copy(), V[:3, 3].copy()
    V[:3, :3] = R @ T.T
    V[:3, 3] = K * (t + R @ F) - R @ T.T @ M0
    return V


def camera_row(row):
    """One row of a cameras.json (pos, rvec, tvec, ypr = compass yaw, elevation, roll)."""
    row = dict(row)
    if row.get("pos") is not None:
        row["pos"] = point(row["pos"]).tolist()
    if row.get("tvec") is not None and row.get("rvec") is not None:
        R = cv2.Rodrigues(np.array(row["rvec"], float))[0]
        row["rvec"] = cv2.Rodrigues(R @ T.T)[0].ravel().tolist()
        row["tvec"] = (K * (np.array(row["tvec"], float).ravel() + R @ F) - R @ T.T @ M0).tolist()
    if row.get("ypr") is not None:
        row["ypr"] = [(row["ypr"][0] + HEADING) % 360, row["ypr"][1], row["ypr"][2]]
    return row


def _w2_turn():
    a = np.radians(W2_TURN)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _w2_origins():
    z = W2_FLOOR[0] + W2_FLOOR[1] * W2_AXIS[0] + W2_FLOOR[2] * W2_AXIS[1]
    return np.array([W2_AXIS[0], W2_AXIS[1], z]), np.array([0.0, 0.0, W2_FLOOR_Z])


def walk2_point(X):
    """Walk-2 positions (..., 3) -> model coordinates, one similarity (what the cameras and the cloud use)."""
    p0, q0 = _w2_origins()
    return q0 + W2_K * (np.asarray(X, float) - p0) @ _w2_turn().T


def walk2_place(X):
    """Where in the MODEL a thing placed at walk-2 position X (..., 3) really stands: as walk2_point, but its height is
    taken above walk 2's own sloping floor and put above the model's level one."""
    X = np.asarray(X, float)
    out = walk2_point(X)
    floor = W2_FLOOR[0] + W2_FLOOR[1] * X[..., 0] + W2_FLOOR[2] * X[..., 1]
    out[..., 2] = W2_FLOOR_Z + W2_K * (X[..., 2] - floor)
    return out


def walk2_world(w):
    """Walk 2's world.json (X_walk = scale R X_sfm + t) -> the same cameras in true metres."""
    p0, q0 = _w2_origins()
    T = _w2_turn()
    return dict(w, scale=W2_K * w["scale"], R=(T @ np.array(w["R"], float)).tolist(),
                t=(q0 + W2_K * T @ (np.array(w["t"], float) - p0)).tolist())


def build2(a):
    src, out = ROOT / "local/recon/2053-ground", ROOT / "local/recon/2053-ground/true"
    out.mkdir(parents=True, exist_ok=True)
    d = read_ply(src / "points-2053.ply")
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    Y = walk2_point(X)
    cols = dict(d)
    for i, k in enumerate("xyz"):
        cols[k] = Y[:, i].astype(d[k].dtype)
    if "nx" in d:
        n = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64) @ _w2_turn().T
        for i, k in enumerate(("nx", "ny", "nz")):
            cols[k] = n[:, i].astype(d[k].dtype)
    write_ply(out / "points-2053.ply", cols)
    w = walk2_world(json.loads((src / "world.json").read_text()))
    w["note"] = f"MODEL coordinates (truemetres.py walk 2: K {W2_K}, turn {W2_TURN} deg, walk {W2_AXIS.tolist()} -> (0, 0)) from local/recon/2053-ground/world.json"
    (out / "world.json").write_text(json.dumps(w, indent=1))
    from fit import cams_world
    worst = 0.0
    pick = np.arange(0, len(X), 997)
    for c0, c1 in list(zip(cams_world(src / "ws", src / "world.json"), cams_world(src / "ws", out / "world.json")))[::7]:
        seen = []
        for c, P in ((c0, X[pick]), (c1, Y[pick])):
            Pc = (P - c["C"]) @ c["R"].T
            z = np.where(Pc[:, 2:] > 0.3, Pc[:, 2:], np.nan)
            seen.append(Pc[:, :2] / z * c["K"][0])
        near = np.abs(seen[0]).max(1) < 1200
        if near.any():
            worst = max(worst, float(np.nanmax(np.abs(seen[0] - seen[1]).max(1)[near])))
    print(f"wrote {out}; largest pixel move between walk-2 and true cameras: {worst:.4f} px")


def walk2(a):
    X = np.array(a.xyz, float)
    q = walk2_place(X)
    print(f"walk 2 ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f}) -> true ({q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}), moved {np.linalg.norm(q - X) * 100:.0f} cm")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _cloud(src, dst):
    d = read_ply(src)
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    Y = point(X)
    cols = dict(d)
    for i, k in enumerate("xyz"):
        cols[k] = Y[:, i].astype(d[k].dtype)
    if "nx" in d:
        n = np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64) @ T.T
        for i, k in enumerate(("nx", "ny", "nz")):
            cols[k] = n[:, i].astype(d[k].dtype)
    write_ply(dst, cols)


def _renders(src_dir, dst_dir, names):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        d = dict(np.load(src_dir / f"{name}.npz"))
        for k in ("depth", "expected"):
            if k in d:
                d[k] = (d[k] * np.float32(K)).astype(np.float32)
        np.savez_compressed(dst_dir / f"{name}.npz", **d)


def _cameras(src, dst, note):
    d = json.loads(src.read_text())
    d["frames"] = [camera_row(r) for r in d["frames"]]
    d["true_metres"] = dict(K=K, heading_deg=HEADING, F_v4=F.tolist(), M0=M0.tolist(), from_file=str(src.relative_to(ROOT)))
    d["note"] = note + d.get("note", "")
    dst.write_text(json.dumps(d))


def build(a):
    out = OUT
    tmp = out.parent / (out.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)                       # only ever our own half-built copy
    tmp.mkdir(parents=True)
    inputs = [D / "v4/points.ply", D / "v4/splat-points.ply", D / "A/world-stage.json", D / "v4/world-B.json",
              D / "v4/point-views.npz", APP_CAMERAS, COMMON_CAMERAS, JOB / "in/cameras.json", JOB / "raycast/views-view.json"]
    _cloud(D / "v4/points.ply", tmp / "points.ply")
    _cloud(D / "v4/splat-points.ply", tmp / "splat-points.ply")
    for name, src in (("world-A.json", D / "A/world-stage.json"), ("world-B.json", D / "v4/world-B.json")):
        w = world(json.loads(src.read_text()))
        w["note"] = f"MODEL coordinates, true metres (truemetres.py: K {K}, heading +{HEADING} deg, v4 {F.tolist()} -> {M0.tolist()}) from {src.relative_to(ROOT)}"
        (tmp / name).write_text(json.dumps(w, indent=1))
    shutil.copy2(D / "v4/point-views.npz", tmp / "point-views.npz")           # per point, in points.ply order
    _cameras(APP_CAMERAS, tmp / "cameras.json", f"MODEL coordinates (K {K}, heading +{HEADING} deg, the upright at x = y = 0). ")
    _cameras(COMMON_CAMERAS, tmp / "cameras-common.json", f"MODEL coordinates (K {K}, heading +{HEADING} deg, the upright at x = y = 0). ")
    job = tmp / "splat-job"
    (job / "in").mkdir(parents=True)
    (job / "in/data").symlink_to((JOB / "in/data").resolve())
    names = []
    for src, dst in ((JOB / "in/cameras.json", job / "in/cameras.json"), (JOB / "raycast/views-view.json", job / "raycast/views-view.json")):
        d = json.loads(src.read_text())
        for v in d["views"]:
            v["viewmat"] = viewmat(v["viewmat"]).tolist()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(d))
        names = [v["name"] for v in d["views"] if v["name"].startswith("view-")]
    _renders(JOB / "out/renders", job / "out/renders", names)
    _renders(MEDIAN / "out/renders", tmp / "median/out/renders", names)
    (tmp / "manifest.json").write_text(json.dumps(dict(
        made=time.strftime("%Y-%m-%d %H:%M"), K=K, heading_deg=HEADING, F_v4=F.tolist(), M0=M0.tolist(), views=names,
        inputs={str(p.relative_to(ROOT)): _sha(p) for p in inputs}), indent=1))
    if out.exists():
        old = out.parent / f"{out.name}.old-{time.strftime('%H%M%S')}"
        out.rename(old)
        print("kept the previous copy as", old)
    tmp.rename(out)
    print("wrote", out)


def check(a):
    """Every pixel must stay put: project the same points through the v4 and the true cameras."""
    from fit import cams_world
    d = read_ply(D / "v4/points.ply")
    e = read_ply(OUT / "points.ply")
    pick = np.arange(0, len(d["x"]), 4001)
    X = np.stack([d["x"], d["y"], d["z"]], 1)[pick].astype(float)
    Y = np.stack([e["x"], e["y"], e["z"]], 1)[pick].astype(float)
    worst = 0.0
    for ws, w0, w1 in ((D / "A/ws", D / "A/world-stage.json", OUT / "world-A.json"),
                       (D / "B/ws", D / "v4/world-B.json", OUT / "world-B.json")):
        for c0, c1 in list(zip(cams_world(ws, w0), cams_world(ws, w1)))[::9]:
            seen = []
            for c, P in ((c0, X), (c1, Y)):
                Pc = (P - c["C"]) @ c["R"].T
                z = np.where(Pc[:, 2:] > 0.3, Pc[:, 2:], np.nan)
                seen.append(Pc[:, :2] / z * c["K"][0])
            move = np.abs(seen[0] - seen[1]).max(1)
            near = np.abs(seen[0]).max(1) < 1200                            # in the picture
            if near.any():
                worst = max(worst, float(np.nanmax(move[near])))
    rows = 0.0                                                             # each row's pos must still be -R^T tvec
    for r in json.loads((OUT / "cameras.json").read_text())["frames"][::25]:
        if r.get("tvec") is None or r.get("pos") is None:
            continue
        R = cv2.Rodrigues(np.array(r["rvec"], float))[0]
        rows = max(rows, float(np.abs(-R.T @ np.array(r["tvec"], float).ravel() - np.array(r["pos"])).max()))
    deck = np.abs(e["z"][np.abs(d["z"] - 7.1) < 0.002] - 7.1).max()
    up = model_from_v4(F)
    moved = np.linalg.norm(Y - model_from_v4(X), axis=1).max()
    a = np.radians(np.arange(0.0, 360.0, 37.0))
    ring = model_from_v4(F + 4.0 * np.stack([np.sin(a), np.cos(a), np.zeros_like(a)], 1))
    turned = (np.degrees(np.arctan2(ring[:, 0], ring[:, 1])) - np.degrees(a) + 180.0) % 360.0 - 180.0
    rng = np.random.default_rng(0)
    off = 0.0
    for _ in range(50):                                                   # random planes: their points must stay on them
        n, d = rng.normal(size=3), float(rng.normal() * 5.0)
        n /= np.linalg.norm(n)
        side = np.cross(n, rng.normal(size=(20, 3)))
        m, e = model_plane(n, d)
        off = max(off, float(np.abs(model_from_v4(n * d + side) @ m - e).max()))
    print(f"a v4 bearing + {HEADING} = the model's: {turned.min():.4f}..{turned.max():.4f} deg; model_az(17.8) = {model_az(17.8):.2f}; "
          f"points of a v4 plane on its model_plane: {off * 1000:.6f} mm")
    print(f"the upright (v4 {F.tolist()}) -> model ({up[0]:.4f}, {up[1]:.4f}, {up[2]:.2f}); cloud copy against model_from_v4: {moved * 1000:.2f} mm")
    print(f"largest pixel move between v4 and true cameras: {worst:.4f} px (float32 point rounding)")
    print(f"cameras.json: pos against -R^T tvec: {rows * 1000:.4f} mm")
    print(f"points at deck height stay there: {deck * 1000:.2f} mm; drive floor 5.270 -> {height(5.270):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "check", "build2", "walk2"))
    ap.add_argument("xyz", nargs="*", type=float, help="walk2 only: a position in walk 2's coordinates")
    a = ap.parse_args()
    if a.cmd == "walk2" and len(a.xyz) != 3:
        ap.error("walk2 takes X Y Z")
    {"build": build, "check": check, "build2": build2, "walk2": walk2}[a.cmd](a)


if __name__ == "__main__":
    main()
