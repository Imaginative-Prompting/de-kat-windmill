"""Register one dense piece onto another (similarity: scale, rotation, translation) by trimmed point-to-plane ICP.

  local/venv/bin/python tools/recon/register.py --src B/fused.ply --src-world B/world.json --dst A/fused.ply --dst-world A/world.json
      [--box xmin,xmax,ymin,ymax,zmin,zmax] [--holdout-box ...] --out B-to-A.json

The initial guess composes the two world fits (src SfM -> world -> dst SfM). ICP then uses only points inside --box (world
coordinates under the dst fit, e.g. the drive floor's machinery and fences both pieces see), trims to the closest 70%, and
solves a similarity each round (Umeyama on point-to-plane-projected targets). Reports the residual inside the box and,
held out, inside --holdout-box (never used to fit).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from plyio import read_ply


def load(ply):
    d = read_ply(ply)
    return (np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64),
            np.stack([d["nx"], d["ny"], d["nz"]], 1).astype(np.float64))


def sim(w):
    return w["scale"], np.array(w["R"]), np.array(w["t"])


def _rodrigues(k, th):
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        S[2, 2] = -1
    R = u @ S @ vt
    s = np.trace(np.diag(d) @ S) / xs.var(0).sum()
    return s, R, md - s * R @ ms


def in_box(Pw, box):
    b = box
    return ((Pw[:, 0] >= b[0]) & (Pw[:, 0] <= b[1]) & (Pw[:, 1] >= b[2]) & (Pw[:, 1] <= b[3])
            & (Pw[:, 2] >= b[4]) & (Pw[:, 2] <= b[5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--src-world", required=True)
    ap.add_argument("--dst", required=True); ap.add_argument("--dst-world", required=True)
    ap.add_argument("--box"); ap.add_argument("--holdout-box")
    ap.add_argument("--not-box", action="append", default=[], help="world box left out of the fit (repeatable), e.g. the stair")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--dmax", type=float, default=0.5, help="first correspondence bound (world m)")
    ap.add_argument("--dmin", type=float, default=0.06, help="last correspondence bound (world m)")
    ap.add_argument("--dof", choices=["rigid", "sim", "yaw"], default="sim",
                    help="second stage: rigid, with scale, or yaw (world up held from the fits)")
    ap.add_argument("--profile-dz", help="a,b,step (m): after the fit, hold the height offset at best+dz and refit yaw + "
                                         "horizontal shift; records the residual per dz (how well the height is pinned)")
    ap.add_argument("--exclude-glb", help="GLB whose parts matching --exclude-re are masked out of both clouds (moving parts)")
    ap.add_argument("--exclude-re", default=r"stone-wheel|lantern|wallower|cam-wheel|camshaft|upright-shaft|spindle|runner|chisel")
    ap.add_argument("--exclude-pad", type=float, default=0.25, help="m around each excluded part's surface")
    ap.add_argument("--start-range", type=float, default=0.6, help="multi-start: initial offsets along world up, +-m")
    ap.add_argument("--start-step", type=float, default=0.2)
    ap.add_argument("--max-pts", type=int, default=400000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Ps, Ns = load(a.src); Pd, Nd = load(a.dst)
    ss, Rs, ts = sim(json.loads(Path(a.src_world).read_text()))
    sd, Rd, td = sim(json.loads(Path(a.dst_world).read_text()))
    # src sfm -> world -> dst sfm
    s0 = ss / sd; R0 = Rd.T @ Rs; t0 = Rd.T @ (ts - td) / sd
    to_w = lambda P: (sd * (Rd @ P.T)).T + td  # dst sfm -> world
    rng = np.random.default_rng(0)
    box = [float(x) for x in a.box.split(",")] if a.box else None
    hold = [float(x) for x in a.holdout_box.split(",")] if a.holdout_box else None
    excluded = {}
    if a.exclude_glb:
        import re
        import glb as glbmod
        G = glbmod.load(a.exclude_glb)
        ex = [glbmod.sample(T, 0.05)[0] for k, T in G.items() if re.search(a.exclude_re, k)]
        excluded["parts"] = sorted(k for k in G if re.search(a.exclude_re, k))
        if ex:
            et = cKDTree(np.concatenate(ex))
            to_w_src = lambda P: (ss * (Rs @ P.T)).T + ts  # src sfm -> world under its own fit
            ks = et.query(to_w_src(Ps), distance_upper_bound=a.exclude_pad)[0] > a.exclude_pad
            kd = et.query(to_w(Pd), distance_upper_bound=a.exclude_pad)[0] > a.exclude_pad
            excluded.update(src_removed=int((~ks).sum()), dst_removed=int((~kd).sum()))
            Ps, Ns, Pd, Nd = Ps[ks], Ns[ks], Pd[kd], Nd[kd]
    md = in_box(to_w(Pd), box) if box else np.ones(len(Pd), bool)
    for nb in a.not_box:
        md &= ~in_box(to_w(Pd), [float(x) for x in nb.split(",")])
    Pd_fit, Nd_fit = Pd[md], Nd[md]
    tree = cKDTree(Pd_fit)
    Pin = Ps
    if len(Pin) > a.max_pts:
        Pin = Pin[rng.choice(len(Pin), a.max_pts, replace=False)]
    # keep only src points whose initial position lies in the (expanded) box: the rest has no counterpart in dst
    X0 = (s0 * (R0 @ Pin.T)).T + t0
    if box:
        bx = list(box); pad = a.start_range + 0.6
        bx = [bx[0] - 0.6, bx[1] + 0.6, bx[2] - 0.6, bx[3] + 0.6, bx[4] - pad, bx[5] + pad]
        Pin = Pin[in_box(to_w(X0), bx)]
    up_sfm = Rd.T @ np.array([0, 0, 1.0])  # dst sfm direction of world up

    e1 = np.cross(up_sfm, [1.0, 0, 0]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0.1 else np.cross(up_sfm, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(up_sfm, e1)

    def run(s, R, t, dof, iters=None, dmax=None):
        """dof: rigid | sim | yaw (rotation about world up only + translation) | yawxy (yaw + horizontal shift: height held)"""
        hist = []
        sched = np.geomspace(dmax or a.dmax, a.dmin, iters or a.iters)
        for it, dm in enumerate(sched):
            X = (s * (R @ Pin.T)).T + t
            dist, j = tree.query(X, distance_upper_bound=dm / sd)
            m = np.isfinite(dist)
            if m.sum() < 500:
                return s, R, t, hist, False
            Xs, q, n = X[m], Pd_fit[j[m]], Nd_fit[j[m]]
            r = ((Xs - q) * n).sum(1)
            w = 1 / (1 + (r / (0.5 * dm / sd)) ** 2)  # point-to-plane, linearised, Cauchy weights
            cx = np.cross(Xs, n)
            if dof in ("rigid", "sim"):
                A = np.hstack([cx, n] + ([(Xs * n).sum(1)[:, None]] if dof == "sim" else []))
            elif dof == "yaw":
                A = np.hstack([(cx @ up_sfm)[:, None], n])
            else:
                A = np.stack([cx @ up_sfm, n @ e1, n @ e2], 1)
            sw = np.sqrt(w)
            x, *_ = np.linalg.lstsq(A * sw[:, None], -r * sw, rcond=None)
            ds = 1.0
            if dof in ("rigid", "sim"):
                om, dt = x[:3], x[3:6]
                ds = 1 + (x[6] if dof == "sim" else 0.0)
            elif dof == "yaw":
                om, dt = up_sfm * x[0], x[1:4]
            else:
                om, dt = up_sfm * x[0], e1 * x[1] + e2 * x[2]
            th = np.linalg.norm(om)
            dR = np.eye(3) if th < 1e-12 else _rodrigues(om / th, th)
            s, R, t = ds * s, dR @ R, ds * (dR @ t) + dt
            hist.append(dict(it=it, dmax_cm=dm * 100, n=int(m.sum()), p2plane_cm_median=float(np.median(np.abs(r)) * sd * 100)))
        return s, R, t, hist, True

    starts = []
    for dz in np.arange(-a.start_range, a.start_range + 1e-9, a.start_step):
        t_try = t0 + up_sfm * dz / sd
        s1, R1, t1, h1, ok1 = run(s0, R0, t_try, "yaw" if a.dof == "yaw" else "rigid")
        if not ok1:
            starts.append(dict(start_dz_m=float(dz), ok=False)); continue
        s2, R2, t2, h2, ok2 = run(s1, R1, t1, a.dof)
        last = h2[-1] if h2 else h1[-1]
        starts.append(dict(start_dz_m=float(dz), ok=ok2, n=last["n"], p2plane_cm_median=last["p2plane_cm_median"],
                           s=s2, R=R2, t=t2, history=h1 + h2))
    good = [x for x in starts if x.get("ok")]
    best = max(good, key=lambda x: x["n"] / (1 + x["p2plane_cm_median"]))
    s, R, t, hist = best["s"], best["R"], best["t"], best["history"]
    profile = []
    if a.profile_dz:
        p0, p1, ps = (float(x) for x in a.profile_dz.split(","))
        for dz in np.arange(p0, p1 + 1e-9, ps):
            sp, Rp, tp, hp, okp = run(s, R, t + up_sfm * dz / sd, "yawxy", iters=12, dmax=0.15)
            if not okp:
                profile.append(dict(dz_m=float(dz), ok=False)); continue
            Xp = (sp * (Rp @ Pin.T)).T + tp
            dist, j = tree.query(Xp, distance_upper_bound=0.05 / sd)
            mm = np.isfinite(dist)
            rr = np.abs(((Xp[mm] - Pd_fit[j[mm]]) * Nd_fit[j[mm]]).sum(1)) * sd * 100
            hz = mm & (np.abs(Nd_fit[np.minimum(j, len(Pd_fit) - 1)] @ up_sfm) > 0.9)
            rh = np.abs(((Xp[hz] - Pd_fit[j[hz]]) * Nd_fit[j[hz]]).sum(1)) * sd * 100
            profile.append(dict(dz_m=float(dz), ok=True, within5cm=int(mm.sum()), p2plane_cm_median=float(np.median(rr)),
                                horizontal_within5cm=int(hz.sum()),
                                horizontal_p2plane_cm_median=float(np.median(rh)) if hz.any() else None))

    def residual(boxv):
        X = (s * (R @ Ps.T)).T + t
        m = in_box(to_w(X), boxv)
        if m.sum() == 0:
            return None
        dist, j = cKDTree(Pd).query(X[m])
        n = Nd[j]
        pl = np.abs(((X[m] - Pd[j]) * n).sum(1)) * sd * 100
        return dict(points=int(m.sum()), p2plane_cm_median=float(np.median(pl)),
                    p2plane_cm_p90=float(np.percentile(pl, 90)), nearest_cm_median=float(np.median(dist) * sd * 100))

    d0 = np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)))
    out = dict(src=a.src, dst=a.dst, scale=float(s), R=R.tolist(), t=t.tolist(),
               note="dst_sfm = scale * R @ src_sfm + t",
               change_from_world_fits=dict(scale_ratio=float(s / s0), rot_deg=float(d0),
                                           shift_world_cm=float(np.linalg.norm(t - t0) * sd * 100)),
               fit=residual(box) if box else None, holdout=residual(hold) if hold else None, history=hist,
               starts=[{k: v for k, v in x.items() if k in ("start_dz_m", "ok", "n", "p2plane_cm_median")} for x in starts],
               overlap_centre_shift_vs_world_fits_m=(Rd @ (((s * R @ Pin.mean(0) + t) - (s0 * R0 @ Pin.mean(0) + t0)) * sd)).tolist(),
               overlap_points=len(Pin), dof=a.dof, excluded=excluded, profile_dz=profile)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("scale", "change_from_world_fits", "overlap_centre_shift_vs_world_fits_m", "fit",
                                          "holdout", "excluded")}, indent=1))
    for x in out["starts"]:
        print("start", x)
    for x in profile:
        print("profile", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})


if __name__ == "__main__":
    main()
