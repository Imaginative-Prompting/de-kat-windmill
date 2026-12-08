"""Confirm (or reject) A-B registrations of IMG_2052 on things the fit did not choose: hold-outs, pixels, a height sweep.

  local/venv/bin/python tools/recon/confirm.py --a-points A/points-A.ply --b-points B/points-B.ply --a-world A/world.json
      --b-world B/world.json --a-ws A/ws --b-ws B/ws --candidate <candidate dir> [--candidate <dir> ...]
      --reg <register.json> ... --ties tie-A-to-B --fences tools/recon/picks/2052-fences.json
      --stair-box x0,x1,y0,y1,z0,z1 --out confirm.json --images review/recon

For every registration (drive world -> stage world: a similarity p_stage = M p_drive + t, M = scale x rotation), on sets
fixed in advance (3D nearest distances in stage metres: the clouds' stored normals are too noisy for point-to-plane, 56
deg apart between the pieces at the same spot):
  fence      the drive-floor fences picked on the frames: the stair cloud's points on them, to the drive cloud (no
             tie lies on a fence, so this is a true hold-out)
  low        the stair piece's own points below 6.8 m (where it looks down into the drive floor), to the drive cloud
  stair box  drive points inside the model's stage-door stair: all of them, and those with a stair surface within 10 cm
  ties       image-feature ties within 5 cm
  pixels     stair frames warped into drive frames through the registration: mean block correlation
Which way the shared surfaces face (planes fitted to the points): upright surfaces cannot fix a height, so only their
TEXTURE can. Height sweep (the first --candidate) at its height + dz, -0.6 .. +0.6 m (1 cm steps near zero):
  ties       refit yaw and horizontal shift on the feature ties, count those within 5 cm
  pixels     the same correlation
Stair hold-out explained (the first --candidate): the box's drive points drawn on a drive frame and in plan/side view
by their distance to the stair cloud; how low the stair cloud reaches in the box; a search over shifts of up to
+-0.4 m for a better point fit; and pixel correlation of the part both filmed, shifted and unshifted.
Sections: overlay.py north / east / top outside the stair and through it, for the first --candidate and each --reg.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from candidate import fit_level_3d
from drop import BLUE, ORANGE, cloud, font
from measure import inside
from regs import from_register, to_register
from reproject import project, world_cameras
from tie import depth_buffer, lift, rot_between, unproject

Z = np.array([0.0, 0.0, 1.0])
SKY, AMBER, PURPLE = (86, 180, 233), (230, 159, 0), (204, 121, 167)  # Okabe-Ito


def pct(x):
    return round(float(np.median(x) * 100), 1) if len(x) else None


def in_box(P, box):
    return ((P[:, 0] >= box[0]) & (P[:, 0] <= box[1]) & (P[:, 1] >= box[2]) & (P[:, 1] <= box[3])
            & (P[:, 2] >= box[4]) & (P[:, 2] <= box[5]))


def scale_of(M):
    return float(np.cbrt(np.linalg.det(M)))


def evaluate(M, t, PA, PB, tree_b, fences, low, box, P_t, Q_t):
    k = scale_of(M)                             # drive units x k = stage metres
    a_in_b = (PA - t) @ np.linalg.inv(M).T      # stage -> drive
    row = {}
    ta = cKDTree(a_in_b)
    for name, idx in fences.items():
        # from the stair side: what it has of this fence (within 15 cm), and how far that is from the drive surface
        near = np.where(np.isfinite(cKDTree(PB[idx]).query(a_in_b, distance_upper_bound=0.15 / k)[0]))[0]
        d = k * tree_b.query(a_in_b[near])[0] if len(near) else np.array([])
        row[f"fence: {name}"] = dict(drive_points=int(len(idx)), stair_points=int(len(near)), median_cm=pct(d),
                                     within_3cm=round(float((d < 0.03).mean()), 2) if len(near) else None)
    d = k * tree_b.query(a_in_b[low])[0]
    row["stair points below 6.8 m"] = dict(points=int(len(low)), median_cm=pct(d),
                                           within_3cm=round(float((d < 0.03).mean()), 2))
    m = np.where(in_box(PB @ M.T + t, box))[0]
    if len(m):
        d = k * ta.query(PB[m])[0]
        near = d < 0.10
        row["stair box"] = dict(drive_points=int(len(m)), median_cm_all=pct(d), shared=int(near.sum()),
                                median_cm_shared=pct(d[near]),
                                shared_within_3cm=round(float((d[near] < 0.03).mean()), 2) if near.any() else None)
    r = np.linalg.norm(Q_t @ M.T + t - P_t, axis=1)
    row["ties"] = dict(within_5cm=int((r < 0.05).sum()), median_cm=pct(r[r < 0.05]))
    return row


def facing(R, t, PA, PB, radius=0.06, n=3000):
    """Which way the surfaces both pieces see are facing (planes fitted to the drive points; only clearly planar ones)."""
    QB = PB @ R.T + t
    tb = cKDTree(QB)
    d, _ = tb.query(PA, distance_upper_bound=0.02)
    shared = np.where(np.isfinite(d))[0]
    pick = np.random.default_rng(0).choice(shared, min(n, len(shared)), replace=False)
    nz = []
    for nb in tb.query_ball_point(PA[pick], radius):
        if len(nb) < 12:
            continue
        X = QB[nb] - QB[nb].mean(0)
        w, V = np.linalg.eigh(X.T @ X)
        if w[0] < 0.2 * w[1]:
            nz.append(abs(V[2, 0]))
    nz = np.array(nz)
    return dict(shared_points=int(len(shared)), planes_fitted=int(len(nz)), level=round(float((nz > 0.9).mean()), 3),
                upright=round(float((nz < 0.3).mean()), 3), sloped=round(float(((nz >= 0.3) & (nz <= 0.9)).mean()), 3))


def tie_pairs(z, n=40):
    """(stair frame, drive frame, pixel box in the drive frame) for the frame pairs with the most tie inliers."""
    meta = z["meta"][z["inlier"]]
    keys, counts = np.unique(meta[:, :2].astype(int), axis=0, return_counts=True)
    out = []
    for fa, fb in keys[np.argsort(-counts)][:n]:
        px = meta[(meta[:, 0] == fa) & (meta[:, 1] == fb), 4:6]
        out.append((fa, fb, np.percentile(px, 2, axis=0) - 120, np.percentile(px, 98, axis=0) + 120))
    return out


def photo_scores(transforms, pairs, cams_a, cams_b, ws_a, ws_b, PB, keep=None, step=2, block=16):
    """Image correlation, independent of the dense stair cloud and of where the matched points lie: drive pixels (with
    the drive piece's own depth) looked up in the stair frame through each (R, t); mean zero-mean normalised correlation
    over small blocks. The same drive pixels for every transform (keep: mask on their 3D drive positions).
    -> [(blocks, mean)] in the transforms' order."""
    scores = [[] for _ in transforms]
    depth = {}
    for fa, fb, lo, hi in pairs:
        cam_a, cam_b = cams_a[int(fa)], cams_b[int(fb)]
        ia = cv2.imread(str(Path(ws_a) / "images" / cam_a["name"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        ib = cv2.imread(str(Path(ws_b) / "images" / cam_b["name"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        xs = np.arange(max(lo[0], 0), min(hi[0], ib.shape[1] - 1), step).astype(int)
        ys = np.arange(max(lo[1], 0), min(hi[1], ib.shape[0] - 1), step).astype(int)
        gx, gy = np.meshgrid(xs, ys)
        pix = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
        if int(fb) not in depth:
            depth[int(fb)] = depth_buffer(cam_b, PB)
        zb = lift(depth[int(fb)], pix, rad=4, rel=0.03, need=6)
        X = unproject(cam_b, pix[np.isfinite(zb)], zb[np.isfinite(zb)])
        maps, valid = [], keep(X) if keep else np.ones(len(X), bool)
        for R, t in transforms:
            u, v, _, ok = project(cam_a, X @ R.T + t)
            maps.append((u, v))
            valid = valid & ok
        use = np.zeros(len(pix), bool)
        use[np.where(np.isfinite(zb))[0][valid]] = True
        if use.sum() < 4 * block * block:
            continue
        grid = use.reshape(gx.shape)
        ref = ib[gy, gx]
        blocks = [(i, j) for i in range(0, grid.shape[0] - block + 1, block)
                  for j in range(0, grid.shape[1] - block + 1, block)
                  if grid[i:i + block, j:j + block].mean() >= 0.8
                  and ref[i:i + block, j:j + block][grid[i:i + block, j:j + block]].std() > 6]  # something to see
        for n, (u, v) in enumerate(maps):
            warped = np.zeros(len(pix), np.float32)
            warped[use] = map_coordinates(ia, [v[valid], u[valid]], order=1)
            warped = warped.reshape(gx.shape)
            for i, j in blocks:
                k = grid[i:i + block, j:j + block]
                p, q = ref[i:i + block, j:j + block][k], warped[i:i + block, j:j + block][k]
                p, q = p - p.mean(), q - q.mean()
                den = np.sqrt((p * p).sum() * (q * q).sum())
                scores[n].append(float((p * q).sum() / den) if den > 0 else 0.0)
    return [(len(v), round(float(np.mean(v)), 4)) for v in scores]


def sweep_plot(rows, path):
    W, H, L, B = 1400, 640, 90, 70
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dz = np.array([r["dz_m"] for r in rows])
    x = lambda v: L + (v - dz.min()) / (dz.max() - dz.min()) * (W - L - 30)
    y = lambda v: H - B - v * (H - B - 90)
    for v in np.round(np.arange(-0.6, 0.61, 0.1), 1) + 0.0:
        dr.line([(x(v), H - B), (x(v), H - B + 6)], fill=(0, 0, 0))
        dr.text((x(v) - 18, H - B + 10), f"{v:+.1f}" if v else "0", fill=(0, 0, 0), font=font(20))
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        dr.line([(L, y(v)), (W - 30, y(v))], fill=(222, 222, 222))
        dr.text((30, y(v) - 12), f"{v:.2f}", fill=(0, 0, 0), font=font(20))
    for key, colour, label, dy in (("ties_within_5cm", ORANGE, "image-feature ties within 5 cm (yaw and shift refitted)", 0),
                                   ("mean_ncc", BLUE, "pixel correlation, stair frames warped into drive frames", 28)):
        v = np.array([r[key] for r in rows], float)
        v /= v.max()
        pts = [(x(a), y(max(b, 0))) for a, b in zip(dz, v)]
        dr.line(pts, fill=colour, width=4)
        for p in pts:
            dr.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=colour)
        dr.line([(L + 30, 22 + dy), (L + 80, 22 + dy)], fill=colour, width=5)
        best = max(rows, key=lambda r: r[key])
        dr.text((L + 90, 10 + dy), f"{label}: peak {best[key]} at {best['dz_m']:+.2f} m", fill=(0, 0, 0), font=font(22))
    dr.text((W // 2 - 220, H - 32), "height offset from the registration (m); each curve / its peak", fill=(0, 0, 0),
            font=font(22))
    im.save(path)


def stair_pixels(R, t, PA, PB, cams_a, cams_b, ws_a, ws_b, box, shifts, min_z):
    """The part of the stair box both pieces filmed (above min_z): pixel correlation with the registration as it is and
    with the drive piece shifted. Unlike a point-to-cloud count it does not favour sliding into covered ground. Run
    from both sides: pixels with the drive piece's depth looked up in stair frames, and with the stair piece's depth
    (close to the stair, so much better there) looked up in drive frames."""
    top = list(box[:4]) + [min_z, box[5]]
    out = dict(above_z=min_z)
    Mi = np.linalg.inv(R)  # R may carry the drive piece's scale
    to_drive = lambda X, s=0.0: (X - (t + s)) @ Mi.T
    for side, ref_cams, ref_ws, P, other_cams, other_ws, transforms, keep, other_pts in (
            ("drive depth", cams_b, ws_b, PB, cams_a, ws_a, [(R, t + np.array(s)) for s in shifts],
             lambda X: in_box(X @ R.T + t, top), lambda X: X @ R.T + t),
            ("stair depth", cams_a, ws_a, PA, cams_b, ws_b, [(Mi, -Mi @ (t + np.array(s))) for s in shifts],
             lambda X: in_box(X, top), to_drive)):
        X = P[keep(P)][::4]
        Y = other_pts(X)
        rank = lambda cams, Q: sorted(cams, key=lambda f: -project(cams[f], Q)[3].sum())
        ref = [f for f in rank(ref_cams, X) if project(ref_cams[f], X)[3].sum() > 0.2 * len(X)][:120:8]
        other = [f for f in rank(other_cams, Y) if project(other_cams[f], Y)[3].sum() > 0.2 * len(Y)][:60:6]
        pairs = []
        for fb in ref:
            u, v, _, ok = project(ref_cams[fb], X)
            px = np.stack([u[ok], v[ok]], 1)
            pairs += [(fa, fb, np.percentile(px, 2, axis=0), np.percentile(px, 98, axis=0)) for fa in other]
        scores = photo_scores(transforms, pairs, other_cams, ref_cams, other_ws, ref_ws, P, keep=keep)
        out[side] = dict(reference_frames=len(ref), other_frames=len(other),
                         shifts=[dict(shift_m=list(s), blocks=n, mean_correlation=c) for s, (n, c) in zip(shifts, scores)])
    return out


def stair_explain(R, t, PA, PB, cams_b, ws_b, box, path):
    """Why a drive-point hold-out inside the stair can read tens of cm: the box's drive points by their distance to the
    stair cloud (drawn on a drive frame, in plan and from the side), and whether any shift fits them better."""
    ta = cKDTree(PA)
    idx = np.where(in_box(PB @ R.T + t, box))[0]
    q = PB[idx] @ R.T + t
    d, _ = ta.query(q)
    cls = np.where(d <= 0.05, 0, np.where(d <= 0.30, 1, 2))
    share = [round(float((cls == k).mean()), 3) for k in range(3)]
    sub = q[np.random.default_rng(0).choice(len(q), min(4000, len(q)), replace=False)]
    offs = np.arange(-0.4, 0.401, 0.05)
    hits = np.zeros((len(offs),) * 3, int)
    for i, dx in enumerate(offs):
        for j, dy in enumerate(offs):
            for k, dz in enumerate(offs):
                near, _ = ta.query(sub + (dx, dy, dz), distance_upper_bound=0.03)
                hits[i, j, k] = int(np.isfinite(near).sum())
    best = np.unravel_index(int(hits.argmax()), hits.shape)
    zero = int(np.argmin(np.abs(offs)))
    shift = [round(float(offs[i]), 2) + 0.0 for i in best]
    info = dict(box=box, drive_points=int(len(idx)), median_cm=pct(d), within_5cm=share[0], from_5_to_30cm=share[1],
                beyond_30cm=share[2], median_cm_of_those_within_5cm=pct(d[cls == 0]), shifts_searched_m=0.4,
                best_shift_m=shift, within_3cm_at_best=int(hits[best]), within_3cm_unshifted=int(hits[zero, zero, zero]),
                sample=int(len(sub)))

    ranked = sorted(cams_b, key=lambda f: -project(cams_b[f], PB[idx[::8]])[3].sum())
    chosen, seen = None, np.array([], int)
    for f in ranked[:30:2]:
        u, v, depth, ok = project(cams_b[f], PB[idx])
        zb = depth_buffer(cams_b[f], PB)
        vis = np.where(ok)[0]
        row = np.minimum((v[vis] * 0.5).astype(int), zb.shape[0] - 1)  # as depth_buffer indexes (odd widths)
        col = np.minimum((u[vis] * 0.5).astype(int), zb.shape[1] - 1)
        vis = vis[depth[vis] <= zb[row, col] * 1.03]
        if len(vis) > len(seen):
            chosen, seen = f, vis
    cam = cams_b[chosen]
    photo = Image.open(Path(ws_b) / "images" / cam["name"]).convert("RGB")
    dr = ImageDraw.Draw(photo)
    u, v, _, _ = project(cam, PB[idx])
    for k, colour in ((2, PURPLE), (1, AMBER), (0, SKY)):
        for i in seen[cls[seen] == k]:
            dr.ellipse([u[i] - 3, v[i] - 3, u[i] + 3, v[i] + 3], fill=colour)
    photo = photo.resize((1280, 720), Image.LANCZOS)

    def ortho(i, j, label):
        pad = 20
        im = Image.new("RGB", (540, 720), (255, 255, 255))
        g = ImageDraw.Draw(im)
        lo = np.array([box[2 * i], box[2 * j]])
        hi = np.array([box[2 * i + 1], box[2 * j + 1]])
        k = min((im.width - 2 * pad) / (hi - lo)[0], (im.height - 90) / (hi - lo)[1])
        at = lambda p: (pad + (p[:, 0] - lo[0]) * k, (im.height + (hi - lo)[1] * k) / 2 - (p[:, 1] - lo[1]) * k)
        # the stair piece first and wider: where a drive point sits on it, a black rim shows round the colour
        for pts, colour, r in ((PA[in_box(PA, box)][:, [i, j]], (0, 0, 0), 3), (q[cls == 2][:, [i, j]], PURPLE, 1.5),
                               (q[cls == 1][:, [i, j]], AMBER, 1.5), (q[cls == 0][:, [i, j]], SKY, 1.5)):
            xs, ys = at(pts)
            step = max(1, len(pts) // 15000)
            for a, b in zip(xs[::step], ys[::step]):
                g.ellipse([a - r, b - r, a + r, b + r], fill=colour)
        g.rectangle([pad - 4, at(hi[None])[1][0] - 4, pad + (hi - lo)[0] * k + 4, at(lo[None])[1][0] + 4], outline=(160, 160, 160))
        g.text((pad, 8), label, fill=(0, 0, 0), font=font(20))
        return im

    plan, side = ortho(0, 1, "plan (east right, north up)"), ortho(0, 2, "from the south (up is up)")
    sheet = Image.new("RGB", (photo.width + plan.width + side.width, 720 + 96), (255, 255, 255))
    for im, left in ((photo, 0), (plan, photo.width), (side, photo.width + plan.width)):
        sheet.paste(im, (left, 0))
    g = ImageDraw.Draw(sheet)
    y = 726
    for colour, text in ((SKY, f"{share[0]:.0%} of the drive points in the stair box: the stair piece has the same surface (within 5 cm)"),
                         (AMBER, f"{share[1]:.0%}: 5 to 30 cm from the stair piece"),
                         (PURPLE, f"{share[2]:.0%}: nothing of the stair piece within 30 cm (it never saw them). "
                                  "Black in the two views: the stair piece's own points")):
        g.rectangle([14, y + 4, 34, y + 22], fill=colour)
        g.text((46, y + 2), text, fill=(0, 0, 0), font=font(22))
        y += 30
    g.text((14, 8), f"drive frame f{chosen}", fill=(255, 255, 255), font=font(24))
    sheet.save(path)
    info["frame"] = int(chosen)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("a-points", "b-points", "a-world", "b-world", "a-ws", "b-ws", "ties", "fences", "stair-box", "out", "images"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--reg", action="append", default=[])
    a = ap.parse_args()
    cv2.setNumThreads(1)
    PA, _ = cloud(a.a_points)
    PB, _ = cloud(a.b_points)
    tree_b = cKDTree(PB)
    cams = world_cameras(a.b_ws, a.b_world)
    cams_a = world_cameras(a.a_ws, a.a_world)
    box = [float(v) for v in a.stair_box.split(",")]
    z = np.load(Path(a.ties) / "correspondences.npz")
    P_t, Q_t = z["P"], z["Q"]
    fences = {}
    for name, (f, poly) in json.loads(Path(a.fences).read_text())["fences"].items():
        cam = cams[int(f)]
        u, v, depth, ok = project(cam, PB)
        idx = np.where(ok)[0]
        idx = idx[inside(poly, u[idx], v[idx])]
        cell = (v[idx] // 6).astype(int) * 10000 + (u[idx] // 6).astype(int)
        order = np.lexsort((depth[idx], cell))
        vis = idx[order][np.unique(cell[order], return_index=True)[1]]
        fences[name] = vis[depth[vis] < np.median(depth[vis]) + 0.35]  # the fence, not what shows between its slats
    low = np.where(PA[:, 2] < 6.8)[0]
    inliers = Q_t[z["inlier"]]
    ties_on = {k: int(np.isfinite(cKDTree(PB[v]).query(inliers, distance_upper_bound=0.15)[0]).sum())
               for k, v in fences.items()}  # 0 = the fit never used that fence: a true hold-out
    print("tie inliers on each fence:", ties_on)

    regs = []  # (name, M, t) with p_stage = M p_drive + t
    for d in a.candidate:
        T = json.loads((Path(d) / "candidate.json").read_text())["drive_to_candidate"]
        regs.append((Path(d).name, float(T.get("scale", 1.0)) * np.array(T["R"]), np.array(T["t"])))
    first = json.loads((Path(a.candidate[0]) / "candidate.json").read_text())["drive_to_candidate"]
    up_b = np.array(first["up_drive"])
    for path in a.reg:
        s, R, t = from_register(path, a.a_world, a.b_world)  # p_drive = s R p_stage + t
        regs.append((Path(path).stem, R.T / s, -R.T @ t / s))
    regs.append(("no registration (the two world fits)", np.eye(3), np.zeros(3)))

    result = dict(registrations={}, tie_inliers_on_fences=ties_on)
    pairs = tie_pairs(z)
    pixels = photo_scores([(R, t) for _, R, t in regs], pairs, cams_a, cams, a.a_ws, a.b_ws, PB)
    for (name, R, t), (blocks, ncc) in zip(regs, pixels):
        row = evaluate(R, t, PA, PB, tree_b, fences, low, box, P_t, Q_t)
        row["pixels"] = dict(blocks=blocks, mean_correlation=ncc)
        row["drive_scale"] = round(scale_of(R), 4)
        row["drive_up_off_vertical_deg"] = round(float(np.degrees(np.arccos(np.clip((R @ up_b)[2] / scale_of(R), -1, 1)))), 2)
        # how much higher than the first candidate this registration puts the drive piece, where the two overlap
        row["height_vs_first_cm"] = round(float(np.median(Q_t @ R[2] + t[2] - Q_t @ regs[0][1][2] - regs[0][2][2]) * 100), 1)
        result["registrations"][name] = row
        print(f"== {name}")
        for k, v in row.items():
            print(f"   {k}: {v}")

    name0, R, t = regs[0]
    result["shared_surfaces_face"] = facing(R, t, PA, PB)
    print("shared surfaces face:", result["shared_surfaces_face"])
    dzs = np.unique(np.round(np.concatenate([np.arange(-0.6, 0.601, 0.05), np.arange(-0.08, 0.081, 0.01)]), 3)) + 0.0
    R0 = rot_between(up_b, Z)
    rows = []
    for dz, (blocks, ncc) in zip(dzs, photo_scores([(R, t + dz * Z) for dz in dzs], pairs, cams_a, cams, a.a_ws, a.b_ws, PB)):
        _, _, rt = fit_level_3d(P_t, scale_of(R) * Q_t, R0, np.radians(first["yaw_deg"]), tz=float(t[2] + dz))
        rows.append(dict(dz_m=float(dz), blocks=blocks, mean_ncc=ncc, ties_within_5cm=int((rt < 0.05).sum())))
        print(f"   dz {dz:+.2f}: ties {rows[-1]['ties_within_5cm']:4d}  correlation {ncc:+.3f} ({blocks} blocks)")
    result["height_sweep"] = dict(around=name0, rows=rows)
    images = Path(a.images)
    images.mkdir(parents=True, exist_ok=True)
    sweep_plot(rows, images / "2052-height-sweep.png")

    hold = result["stair_holdout"] = stair_explain(R, t, PA, PB, cams, a.b_ws, box, images / "2052-stair-holdout.jpg")
    print("stair hold-out:", hold)
    za = PA[in_box(PA, box), 2]
    hold["stair_piece_points"] = dict(total=int(len(za)), lowest_1pct_z=round(float(np.percentile(za, 1)), 2))
    drive_z = (PB[in_box(PB @ R.T + t, box)] @ R.T + t)[:, 2]
    hold["drive_points_below_the_stair_piece"] = round(float((drive_z < np.percentile(za, 1)).mean()), 3)
    shifts = [(0.0, 0.0, 0.0), tuple(hold["best_shift_m"])] + [tuple(float(s) * np.eye(3)[i] + 0.0) for i in range(3)
                                                              for s in (-0.2, -0.1, 0.1, 0.2)]
    hold["pixels"] = stair_pixels(R, t, PA, PB, cams_a, cams, a.a_ws, a.b_ws, box, shifts, 6.5)
    print("stair piece in the box:", hold["stair_piece_points"], "drive points below it:", hold["drive_points_below_the_stair_piece"])
    for side in ("drive depth", "stair depth"):
        for row in hold["pixels"][side]["shifts"]:
            print(f"   upper stair ({side}) shifted {np.round(row['shift_m'], 2)}: correlation {row['mean_correlation']:+.3f} ({row['blocks']} blocks)")

    # sections, in the stage frame
    views = dict(north=("north", "-5,1,5.2,8.2", "-0.8,0.4"), east=("east", "-2.5,2.5,5.2,8.2", "-2.0,-1.2"),
                 top=("top", "-4.5,0,-2.5,2.5", "7.2,7.4"), stair=("north", "-4.5,-1.0,5.2,8.0", "1.4,2.2"))
    shown = [regs[0]] + regs[len(a.candidate):-1]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for name, R, t in shown:
        k = scale_of(R)
        reg = to_register(1.0 / k, R.T / k, -R.T @ t / k ** 2, a.a_world, a.b_world)
        rpath = Path(a.out).parent / f"reg-{name}.json"
        rpath.write_text(json.dumps(reg) + "\n")
        for key, (view, vbox, slab) in views.items():
            subprocess.run([sys.executable, str(Path(__file__).with_name("overlay.py")), a.a_points, a.b_points, "--out",
                            str(images / f"2052-section-{key}-{name}.png"), "--view", view, f"--box={vbox}", f"--slab={slab}",
                            "--b-transform", str(rpath), "--b-world", a.b_world, "--a-world", a.a_world, "--px", "0.005"],
                           check=True, capture_output=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print("->", a.out)


if __name__ == "__main__":
    main()
