"""IMG_2052's two pieces in ONE LEVEL frame, written as a CANDIDATE camera file (never over a release).

Frame: the stage world (metres, X east, Y north, Z up), unchanged.
  stage walk  f0-466     release poses
  piece A     f467-975   the connected SfM through the STAGE alignment (the release aligned the stair separately,
                         3.1 deg and 3.2 % off the stage alignment, which tilts the stair)
  piece B     f978-2041  the drive floor, moved as one piece (--scale 1 keeps its own metre; a --scale brings it to the
                         stage walk's): its measured true up (vertical lines) is tilted onto Z; yaw and the horizontal
                         shift come from the A-B image-feature ties (tie.py), fitted in pixels both ways; the height from
                         the ties too (--height ties) or putting floor-1 --drop-m below the stage deck (--height drop)
  f976-977               interpolated between the pieces (no solve)

  local/venv/bin/python tools/recon/candidate.py --tie $D/tie-A-to-B --drop $D/drop.json --a-ws $D/A/ws
      --a-world $D/A/world-stage.json --b-ws $D/B/ws --b-world $D/B/world-drive.json
      --release local/track/2052/release-current/cameras.json --model local/track/2052/connected/0
      --scale 1.0512 --height ties --out local/track/2052/world-candidate-r13-v4

Scaling a piece (camera centres and everything it saw by the same factor, rotations unchanged) moves no pixel of its own.

Writes <out>/cameras.json (the release's format; each row gains recon_source) and <out>/candidate.json (the transform,
fit residuals, and what changed against the release).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares

from regs import to_register
from reproject import world_cameras
from tie import rot_between

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track"))
from align import camera_ypr  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])
A_RANGE, B_RANGE, B_RELEASE_FROM, STAGE_END = (467, 975), (978, 2041), 998, 466


def rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def fit_level_3d(P, Q, R0, th0, tz=None, schedule=(0.08, 0.06, 0.04, 0.03, 0.025, 0.02, 0.02, 0.02)):
    """P ~ Rz(th) R0 Q + t (A ~ moved B), Cauchy IRLS; tz held when given."""
    X = Q @ R0.T
    th = th0
    t = np.median(P - X @ rz(th).T, axis=0)
    if tz is not None:
        t[2] = tz
    for tol in schedule:
        r = np.linalg.norm(X @ rz(th).T + t - P, axis=1)
        m = r < 2.5 * tol
        w = 1 / (1 + (r[m] / tol) ** 2)
        w /= w.sum()
        mx, mp = w @ X[m], w @ P[m]
        a, b = X[m, :2] - mx[:2], P[m, :2] - mp[:2]
        th = float(np.arctan2(w @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), w @ (a * b).sum(1)))
        t = mp - rz(th) @ mx
        if tz is not None:
            t[2] = tz
    return th, t, np.linalg.norm(X @ rz(th).T + t - P, axis=1)


def pixels(X, cams):
    Rc, C, K = (np.array([c[k] for c in cams]) for k in ("R", "C", "K"))
    x = np.einsum("nij,nj->ni", Rc, X - C)
    z = np.maximum(x[:, 2], 0.05)
    return np.stack([K[:, 0] * x[:, 0] / z + K[:, 2], K[:, 1] * x[:, 1] / z + K[:, 3]], 1)


def reprojection_errors(R, t, P, Q, ca, cb, pa, qb):
    """2 x n pixel errors: A's 3D point into the B view, and B's moved 3D point into the A view."""
    return np.stack([np.linalg.norm(pixels((P - t) @ R, cb) - qb, axis=1),
                     np.linalg.norm(pixels(Q @ R.T + t, ca) - pa, axis=1)])


def fit_level_pixels(P, Q, ca, cb, pa, qb, R0, th0, t0, tz=None, f_scale=2.0):
    def unpack(p):
        t = np.array([p[1], p[2], tz if tz is not None else p[3]])
        return rz(p[0]) @ R0, t

    def resid(p):
        R, t = unpack(p)
        fwd = pixels((P - t) @ R, cb) - qb
        back = pixels(Q @ R.T + t, ca) - pa
        return np.clip(np.concatenate([fwd.ravel(), back.ravel()]), -200, 200)

    p0 = [th0, t0[0], t0[1]] + ([] if tz is not None else [t0[2]])
    sol = least_squares(resid, p0, loss="cauchy", f_scale=f_scale, x_scale=[0.02] + [0.05] * (len(p0) - 1))
    R, t = unpack(sol.x)
    return float(sol.x[0]), R, t


def slerp_pose(a, b, w):
    Ra, Rb = a["R"], b["R"]
    rv = cv2.Rodrigues(Rb @ Ra.T)[0].ravel()
    return dict(R=cv2.Rodrigues(rv * w)[0] @ Ra, C=(1 - w) * a["C"] + w * b["C"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tie", required=True)
    ap.add_argument("--drop", required=True)
    for side in ("a", "b"):
        ap.add_argument(f"--{side}-ws", required=True)
        ap.add_argument(f"--{side}-world", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--drop-m", type=float, default=1.80)
    ap.add_argument("--height", choices=["drop", "ties"], default="drop",
                    help="floor-1 --drop-m below the deck (drop.py's figure, midway between the two pieces' metres), or "
                         "where the ties put it (no step between the pieces)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="stage-walk metres per drive-piece metre (the drive piece is scaled by this before the level fit)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scale = a.scale
    if not 0.8 < scale < 1.25:
        raise SystemExit(f"--scale {scale} is not a plausible ratio between two metres of the same walk")
    out = Path(a.out)
    if out.resolve().name.startswith(("world-release", "release")) or out.is_symlink():
        raise SystemExit(f"refusing to write a candidate into {out}")
    if (out / "cameras.json").exists() and not (out / "candidate.json").exists():
        raise SystemExit(f"{out} holds a cameras.json this tool did not write")

    drop = json.loads(Path(a.drop).read_text())
    up_b = np.array(drop["up_B"])
    up_b /= np.linalg.norm(up_b)
    floor_b = drop["floor1_in_B"]["level_height_along_up"] * scale
    deck_z = drop["deck_in_A"]["centre"][2]
    R0 = rot_between(up_b, Z)
    tz = deck_z - a.drop_m - floor_b

    # from here on "B" is the drive piece scaled about its world origin (points and camera centres alike)
    z = np.load(Path(a.tie) / "correspondences.npz")
    P, Q, meta = z["P"], z["Q"] * scale, z["meta"]  # P: A world, Q: B (drive) world, scaled
    A, B = world_cameras(a.a_ws, a.a_world), world_cameras(a.b_ws, a.b_world)
    ca = [A[int(f)] for f in meta[:, 0]]
    cb = [dict(B[int(f)], C=B[int(f)]["C"] * scale) for f in meta[:, 1]]
    pa, qb = meta[:, 2:4], meta[:, 4:6]
    tie = json.loads((Path(a.tie) / "tie.json").read_text())
    Rf = np.array(tie["R"]).T                      # free 6-DOF tie fit, turned round: A = Rf B + tf
    tf = -Rf @ np.array(tie["t"])
    if scale != 1.0:                               # the same rotation and shift fit again on the scaled points
        inl = z["inlier"]
        mp, mq = P[inl].mean(0), Q[inl].mean(0)
        U, _, Vt = np.linalg.svd((P[inl] - mp).T @ (Q[inl] - mq))
        Rf = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
        tf = mp - Rf @ mq
    M = Rf @ R0.T
    th0 = float(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))

    variants = {}
    th3, t3, r3 = fit_level_3d(P, Q, R0, th0)
    variants["level 3D, height free"] = (rz(th3) @ R0, t3)
    th3h, t3h, _ = fit_level_3d(P, Q, R0, th0, tz=tz)
    variants["level 3D, height from the drop"] = (rz(th3h) @ R0, t3h)
    thf, Rpf, tpf = fit_level_pixels(P, Q, ca, cb, pa, qb, R0, th3, t3)
    variants["level pixels, height free"] = (Rpf, tpf)
    thh, Rph, tph = fit_level_pixels(P, Q, ca, cb, pa, qb, R0, th3h, t3h, tz=tz)
    variants["level pixels, height from the drop"] = (Rph, tph)
    th, R, t = (thh, Rph, tph) if a.height == "drop" else (thf, Rpf, tpf)
    chosen = "level pixels, height from the drop" if a.height == "drop" else "level pixels, height free"
    variants["free 6-DOF 3D tie (tie.py)"] = (Rf, tf)
    drop_used = float(deck_z - (floor_b + t[2]))

    centre = P[z["inlier"]].mean(0)
    centre_b = (centre - t) @ R
    table = {}
    for name, (Rv, tv) in variants.items():
        e = reprojection_errors(Rv, tv, P, Q, ca, cb, pa, qb)
        good = (e < 6).any(0)
        r = np.linalg.norm(Q @ Rv.T + tv - P, axis=1)
        ti = z["inlier"]
        fwd = pixels((P[ti] - tv) @ Rv, [c for c, k in zip(cb, ti) if k]) - qb[ti]
        back = pixels(Q[ti] @ Rv.T + tv, [c for c, k in zip(ca, ti) if k]) - pa[ti]
        near = (np.linalg.norm(fwd, axis=1) < 60) & (np.linalg.norm(back, axis=1) < 60)
        table[name] = dict(
            chosen=name == chosen,
            within_5cm=int((r < 0.05).sum()), median_cm_within_5cm=round(float(np.median(r[r < 0.05]) * 100), 2),
            matches_under_6px=int(good.sum()), median_px=round(float(np.median(e[:, good])), 2),
            bias_px_A_point_in_B_view=np.median(fwd[near], axis=0).round(1).tolist(),
            bias_px_B_point_in_A_view=np.median(back[near], axis=0).round(1).tolist(),
            floor1_below_deck_m=round(float(deck_z - (floor_b + tv[2])), 3),
            b_up_vs_Z_deg=round(float(np.degrees(np.arccos(np.clip((Rv @ up_b)[2], -1, 1)))), 2),
            vs_chosen_at_tie_centre_cm=((Rv @ centre_b + tv - centre) * 100).round(1).tolist(),
            vs_chosen_rot_deg=round(rot_deg(Rv @ R.T), 2))
        print(f"{name:44s} {json.dumps(table[name])}")

    # ---- the camera file
    rel = json.loads(Path(a.release).read_text())
    rows = {r["frame"]: dict(r) for r in rel["frames"]}
    rec = pycolmap.Reconstruction(a.model)
    sfm = {int(i.name[1:7]): i for i in rec.images.values()}
    wa, wb = (json.loads(Path(p).read_text()) for p in (a.a_world, a.b_world))

    def from_sfm(f, w):
        s, Rw, tw = w["scale"], np.array(w["R"]), np.array(w["t"])
        im = sfm[f]
        return dict(R=im.cam_from_world().rotation.matrix() @ Rw.T, C=s * Rw @ im.projection_center() + tw)

    def move(p):  # drive-world pose -> candidate frame
        return dict(R=p["R"] @ R.T, C=R @ (scale * p["C"]) + t)

    def from_release(r):
        return dict(R=cv2.Rodrigues(np.array(r["rvec"], float))[0], C=np.array(r["pos"], float))

    poses, source, unreliable = {}, {}, set()
    for f, r in rows.items():
        if f <= STAGE_END:
            source[f] = "release (stage walk)"
        elif A_RANGE[0] <= f <= A_RANGE[1]:
            poses[f] = from_sfm(f, wa)
            source[f] = "connected SfM, stage alignment"
            if f >= 930:
                unreliable.add(f)  # close blurred stair timber: tens of observations, the release interpolated here
        elif B_RANGE[0] <= f <= B_RANGE[1]:
            if f >= B_RELEASE_FROM and r.get("pos"):
                poses[f] = move(from_release(r))
                source[f] = "release drive pose, moved"
            else:
                poses[f] = move(from_sfm(f, wb))
                source[f] = "connected SfM, drive alignment, moved"
                unreliable.add(f)
    for f in range(A_RANGE[1] + 1, B_RANGE[0]):
        w = (f - A_RANGE[1]) / (B_RANGE[0] - A_RANGE[1])
        poses[f] = slerp_pose(poses[A_RANGE[1]], poses[B_RANGE[0]], w)
        source[f] = "interpolated between the pieces"
        unreliable.add(f)

    diff = {}
    out_rows = []
    for f in sorted(rows):
        r = rows[f]
        r["recon_source"] = source.get(f, "release")
        if f in poses:
            p = poses[f]
            if r.get("pos") and r.get("rvec"):
                old = from_release(r)
                diff[f] = (float(np.linalg.norm(old["C"] - p["C"])), rot_deg(p["R"] @ old["R"].T))
            r.update(pos=p["C"].tolist(), ypr=[float(x) for x in camera_ypr(p["R"])],
                     rvec=cv2.Rodrigues(p["R"])[0].ravel().tolist(), tvec=(-p["R"] @ p["C"]).tolist())
            if f in unreliable:
                r.update(reliable=False, status="interpolated" if f in range(A_RANGE[1] + 1, B_RANGE[0]) else "weak_solve")
        out_rows.append(r)

    changed = {}
    for lo, hi in ((0, 466), (467, 536), (537, 609), (610, 929), (930, 975), (976, 997), (998, 2041)):
        d = [diff[f] for f in range(lo, hi + 1) if f in diff]
        changed[f"f{lo}-{hi}"] = (dict(frames=len(d), median_cm=round(float(np.median([x[0] for x in d]) * 100), 1),
                                       max_cm=round(float(max(x[0] for x in d) * 100), 1),
                                       median_deg=round(float(np.median([x[1] for x in d])), 2))
                                  if d else dict(frames=0, note="release poses kept"))

    out.mkdir(parents=True, exist_ok=True)
    note = ("CANDIDATE (windmill recon, not promoted): IMG_2052 in ONE LEVEL stage-world frame. Stage walk = release; "
            "f467-975 connected SfM through the stage alignment; drive floor moved as one piece"
            + (f", its metre x{scale:.4f} to the stage walk's" if scale != 1.0 else "") + ": level from its vertical "
            f"lines, yaw+shift from A-B feature ties, floor-1 {drop_used:.3f} m below the deck "
            f"(height from {'the drop' if a.height == 'drop' else 'the ties'}). See candidate.json.")
    doc = {key: v for key, v in rel.items() if key != "frames"}
    doc["note"] = note
    doc["frames"] = out_rows
    (out / "cameras.json").write_text(json.dumps(doc) + "\n")
    reg = to_register(1.0 / scale, R.T, -R.T @ t / scale, a.a_world, a.b_world)
    reg.update(note="A_sfm = scale R @ B_sfm + t (register.py form, for overlay.py / export_cameras.py)")
    report = dict(made_by="tools/recon/candidate.py", made=time.strftime("%Y-%m-%d %H:%M"), inputs=vars(a),
                  frame="stage world: metres, X east, Y north, Z up",
                  drive_to_candidate=dict(note="p_candidate = scale * R @ p_drive + t (p_drive = release drive coordinates)",
                                          scale=scale, R=R.tolist(), t=t.tolist(), yaw_deg=float(np.degrees(th)),
                                          total_rotation_deg=rot_deg(R), up_drive=up_b.tolist()),
                  tie_transform_A_to_B=dict(note="p_B = scale * R @ p_A + t (p_B = release drive coordinates)",
                                            scale=1.0 / scale, R=R.T.tolist(), t=(-R.T @ t / scale).tolist()),
                  register_B_to_A=reg, deck_z=deck_z, floor1_z=round(deck_z - drop_used, 4), drop_m=round(drop_used, 4),
                  fits=table, change_vs_release=changed)
    (out / "candidate.json").write_text(json.dumps(report, indent=1) + "\n")
    for k, v in changed.items():
        print("vs release", k, v)
    print("floor-1 z", report["floor1_z"], "deck z", round(deck_z, 3), "->", out)


if __name__ == "__main__":
    main()
