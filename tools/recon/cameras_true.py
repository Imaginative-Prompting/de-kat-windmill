"""Walk 2's cameras in the MODEL's true metres, for the app stills and the block gate (review, 7 Dec: R12 and R13 are
scored from the same TRUE cameras).

  local/venv/bin/python tools/recon/cameras_true.py

reads local/track/2053/cameras.json and writes local/recon/2053-ground/true/cameras.json (every frame; its self-check is
printed). Walk 1's are local/recon/2052-door-drive/v4-true/cameras.json (truemetres.py build). The pixel check puts every
37th point of walk 2's dense cloud, placed by walk2_place(), through the new cameras and compares with the same point
through the old ones (every 25th reliable frame, at 1920 wide). Queue it: --class cpu --cores 1 --mem-gb 4.

The model's ground floor was placed with walk2_place(): heights above walk 2's own floor, which slopes 0.94 deg, put on
a level one. That is a shear, which no camera pose repeats exactly, so each camera's pose is FITTED: the pose from which
the placed points of the dense cloud land where the camera saw the raw ones (the nearest point of each 20 x 20 px block,
cv2.solvePnP from the plain conversion; focal length and lens unchanged). Nothing of the pictures or of any render of ours
enters, so every release is scored from the same cameras. Turned and scaled alone, the offset was 8.8 px median at 1920
wide (the block gate allows 8); the printed pixel check says what the fit leaves.
"""
import hashlib
import json
import sys

import cv2
import numpy as np

import truemetres as tm
from plyio import read_ply

sys.path.insert(0, str(tm.ROOT / "tools/track"))
from align import camera_rotation, camera_ypr             # the walk solve's own yaw / elevation / roll

SRC = tm.ROOT / "local/track/2053/cameras.json"
OUT = tm.ROOT / "local/recon/2053-ground/true/cameras.json"


def camera_row(row):
    """The plain conversion: turned and scaled about the upright, its height taken above walk 2's floor."""
    row = dict(row)
    if row.get("pos") is None:
        return row
    R = cv2.Rodrigues(np.array(row["rvec"], float))[0] @ tm._w2_turn().T
    return _posed(row, R, tm.walk2_place(np.array(row["pos"], float)))


def _posed(row, R, C):
    row["pos"] = [float(v) for v in C]
    row["rvec"] = cv2.Rodrigues(R)[0].ravel().tolist()
    row["tvec"] = (-R @ C).tolist()
    row["ypr"] = [float(v) for v in camera_ypr(R)]
    return row


def fitted_row(old, X, Y):
    """camera_row, then the pose that puts the placed points Y where `old` saw the raw ones X. (row, rotation deg, shift m)"""
    row = camera_row(old)
    if row.get("pos") is None:
        return row, None, None
    u, z = _pixels(old, X)
    seen = np.flatnonzero((u[:, 0] >= 0) & (u[:, 0] < 1920) & (u[:, 1] >= 0) & (u[:, 1] < 1080) & (z > 0.3) & (z < 12.0))
    order = seen[np.argsort(z[seen])]
    block = (u[order, 1] // 20).astype(int) * 96 + (u[order, 0] // 20).astype(int)
    near = order[np.unique(block, return_index=True)[1]]      # the nearest point of each block: what the camera saw there
    if len(near) < 200:
        return row, None, None
    f, cx, cy, k1, k2 = old["params"]
    r0 = np.array(row["rvec"], float).reshape(3, 1)
    t0 = np.array(row["tvec"], float).reshape(3, 1)
    ok, r, t = cv2.solvePnP(Y[near], u[near] * 2.0, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]),
                            np.array([k1, k2, 0, 0, 0.0]), r0.copy(), t0.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return row, None, None
    R0, R = cv2.Rodrigues(r0)[0], cv2.Rodrigues(r)[0]
    turn = float(np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1.0) / 2.0, -1.0, 1.0))))
    C = -R.T @ t.ravel()
    return _posed(row, R, C), turn, float(np.linalg.norm(C - (-R0.T @ t0.ravel())))


def _pixels(row, X):
    """Points (N, 3) in the row's world -> pixels at 1920 x 1080 and the depth."""
    Xc = X @ cv2.Rodrigues(np.array(row["rvec"], float))[0].T + np.array(row["tvec"], float)
    f, cx, cy, k1, k2 = row["params"]
    n = Xc[:, :2] / np.where(Xc[:, 2:] > 0.3, Xc[:, 2:], np.nan)
    r2 = (n * n).sum(1, keepdims=True)
    return (n * (1.0 + k1 * r2 + k2 * r2 * r2) * f + (cx, cy)) / 2.0, Xc[:, 2]


def cloud(step, offset=0):
    d = read_ply(tm.ROOT / "local/recon/2053-ground/points-2053.ply")
    return np.stack([d["x"], d["y"], d["z"]], 1)[offset::step].astype(float)


def pixel_check(before, after, label):
    X = cloud(37, 5)                                         # points the fit never saw
    Y = tm.walk2_place(X)
    moves = []
    for old, new in [(o, n) for o, n in zip(before, after) if n.get("reliable")][::25]:
        a, za = _pixels(old, X)
        b, _ = _pixels(new, Y)
        seen = (a[:, 0] > 0) & (a[:, 0] < 1920) & (a[:, 1] > 0) & (a[:, 1] < 1080) & (za > 0.3) & (za < 8.0)
        seen &= np.isfinite(b).all(1)                       # a point 0.3 m from the lens can pass in one frame only
        if seen.sum() > 200:
            moves.append(np.linalg.norm(b[seen] - a[seen], axis=1))
    m = np.concatenate(moves)
    print(f"pixel check ({label}), {len(moves)} frames, {len(m)} points within 8 m: new camera on the placed point against old "
          f"camera on the raw point: median {np.median(m):.1f} px, 95th {np.percentile(m, 95):.1f}, 99th {np.percentile(m, 99):.1f} px")


def main():
    raw = SRC.read_bytes()
    d = json.loads(raw)
    d.pop("r11_vertical_stack", None)                       # the old floor 0 = 0.50 stack does not describe these
    before = d["frames"]
    X = cloud(37)
    Y = tm.walk2_place(X)
    fits = [fitted_row(r, X, Y) for r in before]
    d["frames"] = [row for row, _, _ in fits]
    d["true_metres"] = dict(K=tm.W2_K, turn_deg=tm.W2_TURN, axis_walk=tm.W2_AXIS.tolist(), floor_walk=list(tm.W2_FLOOR),
                            floor_0_z_m=tm.W2_FLOOR_Z, from_file=str(SRC.relative_to(tm.ROOT)),
                            from_sha256=hashlib.sha256(raw).hexdigest())
    d["note"] = "MODEL coordinates, true metres (tools/recon/cameras_true.py). "
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d))

    pose = ypr = 0.0
    spread, turns, shifts = [], [], []
    for (_, turn, shift), new in zip(fits, json.loads(OUT.read_text())["frames"]):
        if new.get("pos") is None:
            continue
        R = cv2.Rodrigues(np.array(new["rvec"], float))[0]
        pose = max(pose, float(np.abs(-R.T @ np.array(new["tvec"], float) - new["pos"]).max()))
        ypr = max(ypr, float(np.abs(camera_rotation(new["ypr"]) - R).max()))
        if new.get("reliable"):
            spread.append(float(np.hypot(*new["pos"][:2])))
            if turn is not None:
                turns.append(turn)
                shifts.append(shift)
    print(f"wrote {OUT}: {len(d['frames'])} frames, {len(spread)} reliable, {len(turns)} of those fitted")
    print(f"pos against -R^T tvec {pose * 1000:.4f} mm; ypr against rvec {ypr:.2e}; reliable cameras {min(spread):.2f}.."
          f"{max(spread):.2f} m from the upright")
    print(f"the fit moved them from the plain conversion by median {np.median(turns):.2f} deg (max {max(turns):.2f}) and "
          f"{np.median(shifts) * 100:.1f} cm (max {max(shifts) * 100:.1f})")
    pixel_check(before, [camera_row(r) for r in before], "plain conversion")
    pixel_check(before, d["frames"], "fitted")


if __name__ == "__main__":
    main()
