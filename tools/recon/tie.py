"""Register one dense piece onto another from IMAGE FEATURES seen by both (independent of the point-to-plane ICP).

Step 1, choose view pairs (both worlds roughly aligned by their world fits, within --gate):
  local/venv/bin/python tools/recon/tie.py pairs --src-ws A/ws --src-world A/world.json --src-points A/points.ply
      --src-frames 546-917 --dst-ws B/ws --dst-world B/world.json --dst-points B/points.ply --dir <work>
Step 2, learned matching (SuperPoint + LightGlue on MPS, the tracking work's fixed-shape tool; outside any sandbox that hides the GPU):
  local/venv/bin/python tools/track/learned_pairs.py match <work> --pairs pairs.txt --device mps
Step 3, solve:
  local/venv/bin/python tools/recon/tie.py solve --dir <work> (same --src-* / --dst-* as step 1)
      --src-up x,y,z --dst-up x,y,z [--gate 0.8]

Every matched keypoint is lifted to 3D with its piece's own dense cloud rendered into that view, so a match across pieces
is a 3D-3D correspondence in the two world frames; one per 4 cm voxel pair is kept (repeated views must not outvote
distinct places), and only those within --gate of the rough alignment. RANSAC over yaw + translation with the two up
vectors (2-point samples), then IRLS over the full 6-DOF rigid transform, so the final tilt comes from the features, not
from the up vectors. Moving gears cannot form a consensus: their rotation differs for every view pair. Reports the
transform (dst = R @ src + t, world metres), a free-scale variant (should be 1.000), residuals by place, the transform's
change without each large place, and pictures of the matched pairs.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from plyio import read_ply
from reproject import project, world_cameras


def depth_buffer(cam, P, scale=0.5):
    u, v, z, ok = project(cam, P)
    W, H = int(cam["w"] * scale), int(cam["h"] * scale)
    ui = np.clip((u[ok] * scale).astype(int), 0, W - 1)
    vi = np.clip((v[ok] * scale).astype(int), 0, H - 1)
    zb = np.full((H, W), np.inf, np.float32)
    np.minimum.at(zb, (vi, ui), z[ok].astype(np.float32))
    return zb


def lift(zb, kp, scale=0.5, rad=3, rel=0.02, need=5):
    """Depth at each keypoint: median of the nearest-surface pixels in a (2 rad + 1)^2 window of the half-size depth
    buffer; rejected where that surface covers less than half of the seen window (an edge) or varies by more than rel."""
    H, W = zb.shape
    d = np.arange(-rad, rad + 1)
    dy, dx = (a.ravel() for a in np.meshgrid(d, d, indexing="ij"))
    yy = np.clip((kp[:, 1:2] * scale).astype(int) + dy, 0, H - 1)
    xx = np.clip((kp[:, 0:1] * scale).astype(int) + dx, 0, W - 1)
    win = zb[yy, xx].astype(float)
    win[~np.isfinite(win)] = np.nan
    seen = np.isfinite(win).sum(1)
    out = np.full(len(kp), np.nan)
    rows = np.where(seen >= need)[0]
    if not len(rows):
        return out
    w = win[rows]
    near = np.where(w <= np.nanmin(w, axis=1, keepdims=True) * (1 + 3 * rel), w, np.nan)
    count = np.isfinite(near).sum(1)
    med = np.nanmedian(near, axis=1)
    good = (count >= need) & (count >= 0.5 * seen[rows]) & (np.nanstd(near, axis=1) <= rel * med)
    out[rows[good]] = med[good]
    return out


def unproject(cam, kp, z):
    fx, fy, cx, cy = cam["K"]
    rays = np.stack([(kp[:, 0] - cx) / fx, (kp[:, 1] - cy) / fy, np.ones(len(kp))], 1)
    return cam["C"] + (rays * z[:, None]) @ cam["R"]  # camera -> world: R^T x


def load_side(a, side):
    ws, world, ply, rng = (getattr(a, f"{side}_{k}") for k in ("ws", "world", "points", "frames"))
    cams = world_cameras(ws, world)
    lo, hi = (int(x) for x in rng.split("-")) if rng else (0, 10 ** 9)
    frames = [f for f in sorted(cams) if lo <= f <= hi]
    d = read_ply(ply)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= 0.3]
    return dict(ws=Path(ws), cams=cams, frames=frames, P=P)


def choose_pairs(a):
    A, B = load_side(a, "src"), load_side(a, "dst")
    rng = np.random.default_rng(0)
    sample = {}  # points each src view actually sees (nearest per 8 px cell)
    for f in A["frames"]:
        cam = A["cams"][f]
        u, v, z, ok = project(cam, A["P"])
        idx = np.where(ok)[0]
        cell = (v[idx] // 8).astype(int) * 10000 + (u[idx] // 8).astype(int)
        order = np.lexsort((z[idx], cell))
        vis = idx[order][np.unique(cell[order], return_index=True)[1]]
        sample[f] = A["P"][rng.choice(vis, min(1500, len(vis)), replace=False)] if len(vis) else np.zeros((0, 3))
    zb = {f: depth_buffer(B["cams"][f], B["P"], 0.25) for f in B["frames"]}
    pairs = []
    for fa in A["frames"]:
        S = sample[fa]
        if len(S) < 100:
            continue
        va = A["cams"][fa]["R"][2]
        score = []
        for fb in B["frames"]:
            cam = B["cams"][fb]
            cosang = float(va @ cam["R"][2])
            if cosang < np.cos(np.radians(75)):
                continue
            u, v, z, ok = project(cam, S)
            if ok.sum() < 50:
                continue
            Hq, Wq = zb[fb].shape
            d = zb[fb][np.minimum((v[ok] * 0.25).astype(int), Hq - 1), np.minimum((u[ok] * 0.25).astype(int), Wq - 1)]
            covis = float(np.mean(np.isfinite(d) & (np.abs(d - z[ok]) < 0.5)) * ok.mean())
            if covis > 0.04:
                score.append((covis * (0.5 + 0.5 * cosang), fb))
        score.sort(reverse=True)
        chosen = []
        for s, fb in score:
            if all(abs(fb - g) > 12 for g in chosen):
                chosen.append(fb)
            if len(chosen) == a.per_view:
                break
        pairs += [(fa, fb) for fb in chosen]
    out = Path(a.dir)
    for side, S, frames in (("a", A, {p[0] for p in pairs}), ("b", B, {p[1] for p in pairs})):
        (out / "images" / side).mkdir(parents=True, exist_ok=True)
        for f in frames:
            link = out / "images" / side / S["cams"][f]["name"]
            if not link.exists():
                link.symlink_to((S["ws"] / "images" / S["cams"][f]["name"]).resolve())
    (out / "pairs.txt").write_text("".join(f"a/f{fa:06d}.jpg b/f{fb:06d}.jpg\n" for fa, fb in pairs))
    print(f"{len(pairs)} pairs over {len({p[0] for p in pairs})} src and {len({p[1] for p in pairs})} dst views -> {out}")


def kabsch(P, Q, w=None, with_scale=False):
    """Q ~ s R P + t (weighted)."""
    w = np.ones(len(P)) if w is None else w
    w = w / w.sum()
    mp, mq = w @ P, w @ Q
    X, Y = P - mp, Q - mq
    U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (w @ (X ** 2).sum(1))) if with_scale else 1.0
    return s, R, mq - s * R @ mp


def rot_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def ransac_yaw(P, Q, up, tol=0.08, iters=100000, seed=0):
    """Q ~ Rz(theta) P + t with Rz about `up` (P already tilted so its up equals `up`). 2-point hypotheses."""
    rng = np.random.default_rng(seed)
    e1 = np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    F = np.stack([e1, e2, up])  # world -> (h1, h2, up)
    Pf, Qf = P @ F.T, Q @ F.T
    n = len(P)
    best, best_n = None, -1
    sub = rng.choice(n, min(n, 4000), replace=False)
    for _ in range(iters // 1000):
        i, j = rng.integers(0, n, (2, 1000))
        dp, dq = Pf[j, :2] - Pf[i, :2], Qf[j, :2] - Qf[i, :2]
        lp, lq = np.linalg.norm(dp, axis=1), np.linalg.norm(dq, axis=1)
        ok = (lp > 0.4) & (np.abs(lp - lq) < 2 * tol) & (np.abs((Pf[j, 2] - Pf[i, 2]) - (Qf[j, 2] - Qf[i, 2])) < 2 * tol)
        for k in np.where(ok)[0]:
            th = np.arctan2(dq[k, 1], dq[k, 0]) - np.arctan2(dp[k, 1], dp[k, 0])
            c, s = np.cos(th), np.sin(th)
            Rf = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            tf = (Qf[i[k]] + Qf[j[k]] - Rf @ (Pf[i[k]] + Pf[j[k]])) / 2
            cnt = int((np.linalg.norm(Pf[sub] @ Rf.T + tf - Qf[sub], axis=1) < tol).sum())
            if cnt > best_n:
                best_n, best = cnt, (Rf, tf)
    Rf, tf = best
    return F.T @ Rf @ F, F.T @ tf, best_n


def refine(P, Q, R, t, with_scale=False, schedule=(0.08, 0.06, 0.04, 0.03, 0.025, 0.02, 0.02, 0.02)):
    s = 1.0
    for tol in schedule:
        r = np.linalg.norm(s * P @ R.T + t - Q, axis=1)
        m = r < 2.5 * tol
        s, R, t = kabsch(P[m], Q[m], 1 / (1 + (r[m] / tol) ** 2), with_scale)
    return s, R, t, np.linalg.norm(s * P @ R.T + t - Q, axis=1)


def reproject_refine(A, B, P, Q, meta, R, t, with_scale, f_scale=2.0):
    """Refine dst = s R src + t in PIXELS over every gated match, both ways: src's 3D point (its own depth) reprojected
    into the dst view, and dst's into the src view. A match then never depends on the other side's depth (foreground
    fattening there cannot bias it), and with wide camera spans the relative scale is observable too."""
    ca = [A["cams"][int(f)] for f in meta[:, 0]]
    cb = [B["cams"][int(f)] for f in meta[:, 1]]
    Ra, Ca = np.array([c["R"] for c in ca]), np.array([c["C"] for c in ca])
    Rb, Cb = np.array([c["R"] for c in cb]), np.array([c["C"] for c in cb])
    Ka, Kb = np.array([c["K"] for c in ca]), np.array([c["K"] for c in cb])
    pa, qb = meta[:, 2:4], meta[:, 4:6]

    def pix(X, Rc, C, K):
        x = np.einsum("nij,nj->ni", Rc, X - C)
        z = np.maximum(x[:, 2], 0.05)
        return np.stack([K[:, 0] * x[:, 0] / z + K[:, 2], K[:, 1] * x[:, 1] / z + K[:, 3]], 1)

    def unpack(p):
        Rm = cv2.Rodrigues(p[:3])[0] @ R
        s = np.exp(p[6]) if with_scale else 1.0
        return Rm, p[3:6], s

    def resid(p):
        Rm, tm, s = unpack(p)
        fwd = pix(s * P @ Rm.T + tm, Rb, Cb, Kb) - qb
        back = pix((Q - tm) @ Rm / s, Ra, Ca, Ka) - pa
        return np.clip(np.concatenate([fwd.ravel(), back.ravel()]), -200, 200)

    from scipy.optimize import least_squares
    p0 = np.concatenate([np.zeros(3), t, [0.0] if with_scale else []])
    sol = least_squares(resid, p0, loss="cauchy", f_scale=f_scale, x_scale=[0.02] * 3 + [0.05] * 3 + ([0.01] if with_scale else []))
    Rm, tm, s = unpack(sol.x)
    r = resid(sol.x).reshape(2, -1, 2)
    e = np.linalg.norm(r, axis=2)  # 2 x n: forward, back
    return Rm, tm, float(s), e


def solve(a):
    A, B = load_side(a, "src"), load_side(a, "dst")
    work = Path(a.dir)
    pairs = [tuple(line.split()) for line in (work / "pairs.txt").read_text().splitlines() if line.strip()]
    kp, zb = {}, {}

    def features(name):
        side = A if name.startswith("a/") else B
        f = int(name[3:9])
        k = np.load(work / "learned" / (name.replace("/", "__")[:-4] + ".npz"))["keypoints"].astype(float)
        z = np.full(len(k), np.nan)
        valid = (k[:, 0] >= 0) & (k[:, 1] >= 0)
        buf = depth_buffer(side["cams"][f], side["P"])
        z[valid] = lift(buf, k[valid])
        X = np.full((len(k), 3), np.nan)
        g = np.isfinite(z)
        X[g] = unproject(side["cams"][f], k[g], z[g])
        return name, k, X

    names = sorted({n for p in pairs for n in p})
    with ThreadPoolExecutor(8) as pool:
        for name, k, X in pool.map(features, names):
            kp[name] = (k, X)
    P, Q, meta = [], [], []
    total = 0
    for x, y in pairs:
        h = hashlib.sha1(f"{x} {y}".encode()).hexdigest()[:16]
        f = work / "learned" / "pairs" / f"{h}.npy"
        if not f.exists():
            raise SystemExit(f"no matches for {x} {y}: run the matching step first")
        m = np.load(f)
        total += len(m)
        for i, j in m:
            Xa, Xb = kp[x][1][i], kp[y][1][j]
            if np.isfinite(Xa).all() and np.isfinite(Xb).all():
                P.append(Xa)
                Q.append(Xb)
                meta.append((int(x[3:9]), int(y[3:9]), *kp[x][0][i], *kp[y][0][j]))
    P, Q, meta = np.array(P), np.array(Q), np.array(meta, float)
    lifted = len(P)
    gate = np.linalg.norm(P - Q, axis=1) < a.gate
    P, Q, meta = P[gate], Q[gate], meta[gate]
    key = np.concatenate([np.floor(P / 0.04), np.floor(Q / 0.04)], 1).astype(np.int64)
    first = np.sort(np.unique(key, axis=0, return_index=True)[1])
    P, Q, meta = P[first], Q[first], meta[first]
    print(f"{len(pairs)} pairs, {total} learned matches, {lifted} with depth on both sides, "
          f"{int(gate.sum())} within {a.gate} m, {len(P)} unique")
    ua = np.array([float(x) for x in a.src_up.split(",")])
    ub = np.array([float(x) for x in a.dst_up.split(",")])
    ua, ub = ua / np.linalg.norm(ua), ub / np.linalg.norm(ub)
    R0 = rot_between(ua, ub)
    Ry, ty, n = ransac_yaw(P @ R0.T, Q, ub)
    print("ransac consensus:", n)
    _, R, t, r = refine(P, Q, Ry @ R0, ty)
    inl = r < 0.05
    ssim, Rs, ts, rs = refine(P, Q, R, t, with_scale=True)
    resid = Q[inl] - (P[inl] @ R.T + t)
    cells = np.floor(Q[inl] / 0.75).astype(int)
    uniq, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.ravel()
    places = [dict(centre=Q[inl][inv == k].mean(0).round(2).tolist(), n=int((inv == k).sum()),
                   mean_residual_cm=(resid[inv == k].mean(0) * 100).round(1).tolist(),
                   median_cm=round(float(np.median(np.linalg.norm(resid[inv == k], axis=1)) * 100), 1))
              for k in range(len(uniq)) if (inv == k).sum() >= 4]
    places.sort(key=lambda p: -p["n"])
    idx = np.where(inl)[0]
    loo = []
    for k in range(len(uniq)):
        if (inv == k).sum() < max(8, 0.08 * len(idx)):
            continue
        keep = np.ones(len(P), bool)
        keep[idx[inv == k]] = False
        _, Rk, tk, _ = refine(P[keep], Q[keep], R, t, schedule=(0.04, 0.03, 0.02, 0.02))
        c = P[inl].mean(0)
        loo.append(dict(without_place=(uniq[k] * 0.75 + 0.375).round(2).tolist(), n_removed=int((inv == k).sum()),
                        shift_at_centroid_cm=((Rk @ c + tk - R @ c - t) * 100).round(1).tolist(),
                        rot_change_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rk @ R.T) - 1) / 2, -1, 1))))))
    # bootstrap over src views (the views, not the points, are the independent samples)
    frames = meta[idx, 0].astype(int)
    uf = np.unique(frames)
    rng = np.random.default_rng(1)
    c = P[inl].mean(0)
    boot = []
    for _ in range(200):
        pick = rng.choice(uf, len(uf))
        ii = np.concatenate([idx[frames == f] for f in pick])
        _, Rb, tb = kabsch(P[ii], Q[ii], 1 / (1 + (r[ii] / 0.02) ** 2))
        boot.append(np.concatenate([(Rb @ c + tb - R @ c - t) * 100,
                                    [np.degrees(np.arccos(np.clip((np.trace(Rb @ R.T) - 1) / 2, -1, 1)))]]))
    boot = np.array(boot)
    res = dict(src=a.src_points, dst=a.dst_points, note="dst_world = R @ src_world + t (metres)", R=R.tolist(), t=t.tolist(),
               pairs=len(pairs), learned_matches=total, unique_gated=len(P), inliers=int(inl.sum()),
               residual_cm_median=float(np.median(r[inl]) * 100), residual_cm_p90=float(np.percentile(r[inl], 90) * 100),
               free_scale=float(ssim), free_scale_inliers=int((rs < 0.05).sum()),
               up_src=ua.tolist(), up_dst=ub.tolist(),
               up_src_mapped_vs_up_dst_deg=float(np.degrees(np.arccos(np.clip((R @ ua) @ ub, -1, 1)))),
               rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
               inlier_centroid_src=c.tolist(), inlier_centroid_dst=Q[inl].mean(0).tolist(),
               inlier_extent_m=np.ptp(Q[inl], axis=0).round(2).tolist(),
               bootstrap_shift_cm_std=boot[:, :3].std(0).round(2).tolist(), bootstrap_rot_deg_p68=float(np.percentile(boot[:, 3], 68)),
               places=places[:20], leave_one_place_out=loo,
               src_frames_with_inliers=sorted({int(f) for f in meta[idx, 0]}),
               dst_frames_with_inliers=sorted({int(f) for f in meta[idx, 1]}))
    reproj = {}
    for name, ws in (("rigid", False), ("similarity", True)):
        Rm, tm, s, e = reproject_refine(A, B, P, Q, meta, R, t, ws)
        good = (e[0] < 6) | (e[1] < 6)
        c = P[inl].mean(0)
        reproj[name] = dict(R=Rm.tolist(), t=tm.tolist(), s=s, matches_under_6px=int(good.sum()),
                            median_px_forward=float(np.median(e[0][good])), median_px_back=float(np.median(e[1][good])),
                            shift_vs_3d_at_centroid_cm=((s * Rm @ c + tm - R @ c - t) * 100).round(1).tolist(),
                            rot_vs_3d_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rm @ R.T) - 1) / 2, -1, 1)))),
                            extent_m=np.ptp(Q[good], axis=0).round(2).tolist(),
                            up_src_mapped_vs_up_dst_deg=float(np.degrees(np.arccos(np.clip((Rm @ ua) @ ub, -1, 1)))))
        print("reprojection", name, {k: v for k, v in reproj[name].items() if k not in ("R", "t")})
    res["reprojection"] = reproj
    (work / "tie.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez(work / "correspondences.npz", P=P, Q=Q, residual=r, inlier=inl, meta=meta)
    print(json.dumps({k: res[k] for k in ("inliers", "residual_cm_median", "residual_cm_p90", "free_scale",
                                          "up_src_mapped_vs_up_dst_deg", "rot_deg", "t", "inlier_extent_m",
                                          "inlier_centroid_dst", "bootstrap_shift_cm_std", "bootstrap_rot_deg_p68")}, indent=1))
    for p in places[:12]:
        print("place", p)
    for x in loo:
        print("loo", x)
    by_pair = {}
    for i in idx:
        by_pair.setdefault((int(meta[i, 0]), int(meta[i, 1])), []).append(i)
    for fa, fb in sorted(by_pair, key=lambda k: -len(by_pair[k]))[:6]:
        ia = cv2.imread(str(A["ws"] / "images" / A["cams"][fa]["name"]))
        ib = cv2.imread(str(B["ws"] / "images" / B["cams"][fb]["name"]))
        canvas = np.concatenate([ia, ib], axis=1)
        colours = [(0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0)]  # Okabe-Ito, BGR
        for j, i in enumerate(by_pair[(fa, fb)]):
            pa = (int(meta[i, 2]), int(meta[i, 3]))
            pb = (int(meta[i, 4]) + ia.shape[1], int(meta[i, 5]))
            cv2.circle(canvas, pa, 9, colours[j % 5], 3)
            cv2.circle(canvas, pb, 9, colours[j % 5], 3)
            cv2.line(canvas, pa, pb, colours[j % 5], 1, cv2.LINE_AA)
        cv2.putText(canvas, f"f{fa} | f{fb}: {len(by_pair[(fa, fb)])} inlier ties", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.imwrite(str(work / f"pair-f{fa}-f{fb}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def warp(a):
    """Overlay check of a registration: dst frame pixels -> dst depth -> src world (through the transform) -> the src
    frame's colour. Writes dst | warped src | checkerboard of both for a crop of the dst frame."""
    A, B = load_side(a, "src"), load_side(a, "dst")
    T = json.loads((Path(a.dir) / "tie.json").read_text())
    if a.model != "rigid":
        T = T["reprojection"][a.model.split("-")[1]]  # reprojection-rigid | reprojection-similarity
    R, t, s = np.array(T["R"]), np.array(T["t"]), T.get("s", 1.0)
    fa, fb = (int(x) for x in a.pair.split(","))
    x0, y0, x1, y1 = (int(x) for x in a.box.split(","))
    ca, cb = A["cams"][fa], B["cams"][fb]
    ia = cv2.imread(str(A["ws"] / "images" / ca["name"]))
    ib = cv2.imread(str(B["ws"] / "images" / cb["name"]))[y0:y1, x0:x1]
    gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    pix = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    z = lift(depth_buffer(cb, B["P"]), pix, rad=4, rel=0.03, need=6)
    good = np.where(np.isfinite(z))[0]
    X = (unproject(cb, pix[good], z[good]) - t) @ R / s      # src world = R^T (dst - t) / s
    u, v, za, ok = project(ca, X)
    za_buf = depth_buffer(ca, A["P"])
    vis = np.where(ok)[0]
    ref = lift(za_buf, np.stack([u[vis], v[vis]], 1), rad=4, rel=0.03, need=6)
    vis = vis[np.isfinite(ref) & (np.abs(ref - za[vis]) < 0.12)]  # seen by the src view too, not hidden there
    mapx = np.full(len(pix), -1, np.float32)
    mapy = np.full(len(pix), -1, np.float32)
    mapx[good[vis]], mapy[good[vis]] = u[vis], v[vis]
    h, w = y1 - y0, x1 - x0
    warped = cv2.remap(ia, mapx.reshape(h, w), mapy.reshape(h, w), cv2.INTER_LINEAR, borderValue=(60, 60, 60))
    warped[mapx.reshape(h, w) < 0] = (60, 60, 60)
    check = ib.copy()
    square = ((gx - x0) // 48 + (gy - y0) // 48) % 2 == 1
    use = square & (mapx.reshape(h, w) >= 0)
    check[use] = warped[use]
    out = np.concatenate([ib, np.full((h, 10, 3), 255, np.uint8), warped, np.full((h, 10, 3), 255, np.uint8), check], 1)
    out = cv2.resize(out, None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_CUBIC)
    for i, label in enumerate((f"B f{fb} (drive floor)", f"A f{fa} warped ({a.model})", "checkerboard of both")):
        cv2.putText(out, label, (int(i * (w + 10) * a.zoom) + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, label, (int(i * (w + 10) * a.zoom) + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(a.out, out.shape[1], "x", out.shape[0], f"covered {100 * np.mean(mapx >= 0):.0f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pairs", "solve", "warp"])
    for side in ("src", "dst"):
        ap.add_argument(f"--{side}-ws", required=True)
        ap.add_argument(f"--{side}-world", required=True)
        ap.add_argument(f"--{side}-points", required=True)
        ap.add_argument(f"--{side}-frames")
        ap.add_argument(f"--{side}-up", default="0,0,1")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--per-view", type=int, default=8)
    ap.add_argument("--gate", type=float, default=0.8)
    ap.add_argument("--pair", help="warp: src_frame,dst_frame")
    ap.add_argument("--box", help="warp: x0,y0,x1,y1 in the dst frame")
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--out", help="warp: output jpg")
    ap.add_argument("--model", default="rigid", choices=["rigid", "reprojection-rigid", "reprojection-similarity"])
    a = ap.parse_args()
    cv2.setNumThreads(1)
    {"pairs": choose_pairs, "solve": solve, "warp": warp}[a.step](a)


if __name__ == "__main__":
    main()
