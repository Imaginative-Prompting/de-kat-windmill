"""Checks on a candidate camera file from candidate.py, each against the release it would replace:
  0 the file matches its transform (ypr/rvec/tvec/pos agree; drive pixels unchanged by the move; piece A = its SfM).
  1 floor-1 is level: (a) the plank patch picked on the frames (drop.py's growth, its own plane); (b) a map of the whole
    drive floor, one value per 25 cm cell (the most common up-facing surface within +-30 cm, wide enough that a tilted
    floor still shows its tilt), robust plane through the cells.
  2 vertical lines are vertical in drive-floor frames (gravity.py's solve, in six stretches of the walk), with pictures:
    each detected near-vertical edge against the vertical the camera pose predicts there.
  3 the walk is continuous: the largest steps between consecutive frames.
  4 the phone's height above floor-1 along the drive floor.

  local/venv/bin/python tools/recon/check_candidate.py --candidate local/track/2052/world-candidate-r13-v3
      --release local/track/2052/release-current/cameras.json --a-ws $D/A/ws --a-world $D/A/world-stage.json
      --b-ws $D/B/ws --b-world $D/B/world-drive.json --b-points $D/B/points-B.ply
      --floor-picks tools/recon/picks/2052-floor1.json --images review/recon
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from drop import BLUE, ORANGE, angle, cloud, floor_plane, font
from gravity import segments, solve
from reproject import world_cameras

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track"))
from align import camera_ypr  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])


def tilt_of(n):
    return angle(n, Z), float(np.degrees(np.arctan2(n[0], n[1])) % 360)  # degrees off level; compass bearing of the lean


def floor_map(P, N, band_centre, band=0.30, cell=0.25):
    sel = (np.abs(N @ Z) > 0.95) & (np.abs(P[:, 2] - band_centre) < band)
    q = P[sel]
    key = np.floor(q[:, :2] / cell).astype(int)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    cells = []
    for k in range(len(uniq)):
        h = np.sort(q[order[starts[k]:starts[k + 1]], 2])
        if len(h) < 40:
            continue
        j = np.searchsorted(h, h + 0.02) - np.arange(len(h))  # densest 2 cm window
        i = int(np.argmax(j))
        if j[i] < max(30, 0.3 * len(h)):
            continue
        cells.append((*(uniq[k] + 0.5) * cell, float(np.median(h[i:i + j[i]])), int(j[i])))
    return np.array(cells)


def robust_fit(X, y, tol, iters=30):
    w = np.ones(len(y))
    for _ in range(iters):
        sw = np.sqrt(w)
        p = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        r = y - X @ p
        w = 1 / (1 + (r / tol) ** 2)
    return p, r


def robust_plane(c):
    X = np.c_[c[:, 0], c[:, 1], np.ones(len(c))]
    w = np.ones(len(c))
    for tol in (0.10, 0.06, 0.04, 0.03, 0.025, 0.02, 0.02, 0.02):
        sw = np.sqrt(w)
        p = np.linalg.lstsq(X * sw[:, None], c[:, 2] * sw, rcond=None)[0]
        r = c[:, 2] - X @ p
        w = np.where(np.abs(r) < 3 * tol, 1 / (1 + (r / tol) ** 2), 0)
    n = np.array([-p[0], -p[1], 1.0])
    return n / np.linalg.norm(n), p, r


def map_image(c, plane_p, title, path_xy, origin_h, out):
    px = 110  # pixels per metre
    x0, x1, y0, y1 = -4.5, 4.5, -4.5, 4.5
    im = Image.new("RGB", (int((x1 - x0) * px), int((y1 - y0) * px) + 90), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    xy = lambda x, y: ((x - x0) * px, (y1 - y) * px + 90)
    for x, y, h, _ in c:
        d = np.clip((h - origin_h) / 0.10, -1, 1)
        end = np.array(ORANGE if d > 0 else BLUE, float)
        col = tuple((np.array([238, 238, 238]) * (1 - abs(d)) + end * abs(d)).astype(int))
        dr.rectangle([xy(x - 0.12, y + 0.12), xy(x + 0.12, y - 0.12)], fill=col)
    for p in path_xy:
        a, b = xy(*p)
        dr.ellipse([a - 1.5, b - 1.5, a + 1.5, b + 1.5], fill=(0, 0, 0))
    cx, cy = xy(0, 0)
    dr.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline=(0, 0, 0), width=3)
    dr.text((10, 8), title, fill=(0, 0, 0), font=font(24))
    dr.text((10, 40), f"cell height minus {origin_h:.2f} m: blue -10 cm, grey 0, orange +10 cm. North up. Black: phone path, "
                      "ring: shaft.", fill=(0, 0, 0), font=font(18))
    n, bearing = np.array([-plane_p[0], -plane_p[1], 1.0]), None
    n /= np.linalg.norm(n)
    tilt, bearing = tilt_of(n)
    dr.text((10, 64), f"plane through the cells: {tilt:.2f} deg off level; at the shaft {plane_p[2]:.3f} m", fill=(0, 0, 0),
            font=font(18))
    im.save(out)


def line_normals(img_path, cam):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    L = segments(gray, 60.0)
    fx, fy, cx, cy = cam["K"]
    p1 = np.stack([(L[:, 0] - cx) / fx, (L[:, 1] - cy) / fy, np.ones(len(L))], 1)
    p2 = np.stack([(L[:, 2] - cx) / fx, (L[:, 3] - cy) / fy, np.ones(len(L))], 1)
    m = np.cross(p1, p2)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return L, m, np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) / 100


def up_of(normals, frames, rot, boot=200):
    M = np.concatenate([normals[f][1] @ rot[f] for f in frames])
    w = np.concatenate([normals[f][2] for f in frames])
    owner = np.concatenate([np.full(len(normals[f][1]), k) for k, f in enumerate(frames)])
    u, inl, _ = solve(M, w, (0, 0, 1.0), (15, 10, 7, 5, 3, 2, 1.5, 1.2, 1, 1))
    rng = np.random.default_rng(0)
    B = [solve(M, w * np.bincount(rng.integers(0, len(frames), len(frames)), minlength=len(frames))[owner], u,
               (2, 1.5, 1.2, 1, 1))[0] for _ in range(boot)]
    spread = np.degrees(np.arccos(np.clip(np.array(B) @ u, -1, 1)))
    return u, int(inl.sum()), float(np.percentile(spread, 95))


def deviation(L, cam_K, R_cw):
    """Signed angle (deg) of each segment from the vertical the pose predicts at its midpoint."""
    fx, fy, cx, cy = cam_K
    v = R_cw @ Z  # world up in camera coords; its vanishing point
    mid = (L[:, :2] + L[:, 2:]) / 2
    d = np.stack([fx * v[0] - (mid[:, 0] - cx) * v[2], fy * v[1] - (mid[:, 1] - cy) * v[2]], 1)  # towards the VP
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s = L[:, 2:] - L[:, :2]
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    cross = d[:, 0] * s[:, 1] - d[:, 1] * s[:, 0]
    dot = (d * s).sum(1)
    return np.degrees(np.arctan(cross / np.where(np.abs(dot) < 1e-9, 1e-9, dot))), d, mid


def line_panel(img_path, cam, R_cw, L, keep, label):
    img = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(img)
    dev, d, mid = deviation(L[keep], cam["K"], R_cw)
    for s, dd, m in zip(L[keep], d, mid):
        half = np.hypot(s[2] - s[0], s[3] - s[1]) * 0.75
        dr.line([tuple(m - dd * half), tuple(m + dd * half)], fill=BLUE, width=3)
        dr.line([tuple(s[:2]), tuple(s[2:])], fill=ORANGE, width=3)
    text = f"{label}: median {np.median(np.abs(dev)):.1f} deg over {len(dev)} edges"
    dr.rectangle([0, 0, 40 + dr.textlength(text, font=font(36)), 60], fill=(0, 0, 0))
    dr.text((20, 10), text, fill=(255, 255, 255), font=font(36))
    return img, float(np.median(np.abs(dev)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--release", required=True)
    for k in ("a-ws", "a-world", "b-ws", "b-world", "b-points", "floor-picks", "images"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    cand_dir, out = Path(a.candidate), Path(a.images)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cand_dir / "candidate.json").read_text())
    R, t = np.array(meta["drive_to_candidate"]["R"]), np.array(meta["drive_to_candidate"]["t"])
    scale = float(meta["drive_to_candidate"].get("scale", 1.0))  # p_candidate = scale R p_drive + t
    floor_z = meta["floor1_z"]
    cand = {r["frame"]: r for r in json.loads((cand_dir / "cameras.json").read_text())["frames"]}
    rel = {r["frame"]: r for r in json.loads(Path(a.release).read_text())["frames"]}
    P, N = cloud(a.b_points)
    cams = world_cameras(a.b_ws, a.b_world)
    picks = json.loads(Path(a.floor_picks).read_text())["frames"]
    up_b = np.array(meta["drive_to_candidate"]["up_drive"])
    result = {}

    # 0: the file says what the transform says
    rot_of = lambda r: cv2.Rodrigues(np.array(r["rvec"], float))[0]
    rows = [r for r in cand.values() if r.get("rvec") and r.get("pos")]
    ypr_err = max(float(np.abs((np.array(camera_ypr(rot_of(r))) - r["ypr"] + 180) % 360 - 180).max()) for r in rows)
    tvec_err = max(float(np.linalg.norm(-rot_of(r) @ r["pos"] - r["tvec"])) for r in rows)
    sample = P[::997]
    worst = 0.0
    for f, r1 in cand.items():  # a drive pixel must not move when the camera and the point move together
        r0 = rel.get(f)
        if r1.get("recon_source") != "release drive pose, moved" or not (r0 and r0.get("rvec")):
            continue
        x0 = sample @ rot_of(r0).T + r0["tvec"]
        x1 = (scale * sample @ R.T + t) @ rot_of(r1).T + r1["tvec"]
        ok = (x0[:, 2] > 0.3) & (np.abs(x0[:, 0]) < 1.15 * x0[:, 2]) & (np.abs(x0[:, 1]) < 0.65 * x0[:, 2])
        if ok.any():
            worst = max(worst, float(r1["K"][0][0] * np.abs(x0[ok, :2] / x0[ok, 2:] - x1[ok, :2] / x1[ok, 2:]).max()))
    stage = world_cameras(a.a_ws, a.a_world)
    off = [float(np.linalg.norm(stage[f]["C"] - cand[f]["pos"])) for f in stage if 467 <= f <= 975]
    result["poses"] = dict(rows=len(rows), ypr_vs_rvec_deg=ypr_err, tvec_vs_centre_m=tvec_err,
                           drive_pixel_change_px=worst, piece_a_vs_its_workspace_m=max(off), piece_a_views=len(off))
    print("poses:", result["poses"])
    if ypr_err > 0.01 or tvec_err > 1e-4 or worst > 0.1 or max(off) > 1e-4:
        raise SystemExit("the candidate file does not match its transform")

    # 1a: the picked plank patch, its own plane
    nF, cF, info, idx = floor_plane(P, N, cams, picks, up_b)
    for name, M, v, k in (("release", np.eye(3), np.zeros(3), 1.0), ("candidate", R, t, scale)):
        n = M @ nF
        q = k * P[idx] @ M.T + v
        tilt, bearing = tilt_of(n)
        result[f"patch_{name}"] = dict(tilt_deg=round(tilt, 2), lean_bearing=round(bearing),
                                       median_z=round(float(np.median(q[:, 2])), 3),
                                       z_p10_p90=np.percentile(q[:, 2], [10, 90]).round(3).tolist())
        print(f"floor patch, {name:9s}: {result[f'patch_{name}']}")

    # 1b: the whole drive floor; the phone's path from f1128 on (before that the camera is still coming down the stair), without
    # the views where the phone points steeply down and so is held lower
    walk = [f for f in range(1128, 2042) if cand[f].get("reliable") and cand[f]["ypr"][1] > -40]
    path = {name: np.array([c[f]["pos"] for f in walk]) for name, c in (("release", rel), ("candidate", cand))}
    for name, M, v, centre, k in (("release", np.eye(3), np.zeros(3), 5.20, 1.0), ("candidate", R, t, floor_z, scale)):
        Q, Nq = k * P @ M.T + v, N @ M.T
        cells = floor_map(Q, Nq, centre)
        n, p, r = robust_plane(cells)
        inl = np.abs(r) < 0.05
        tilt, bearing = tilt_of(n)
        result[f"floor_map_{name}"] = dict(
            cells=len(cells), cells_within_5cm_of_plane=int(inl.sum()), tilt_deg=round(tilt, 2), lean_bearing=round(bearing),
            height_at_shaft=round(float(p[2]), 3), rms_cm=round(float(np.sqrt(np.mean(r[inl] ** 2)) * 100), 1),
            x_range=[round(float(cells[inl, 0].min()), 1), round(float(cells[inl, 0].max()), 1)],
            y_range=[round(float(cells[inl, 1].min()), 1), round(float(cells[inl, 1].max()), 1)],
            share_of_cells_within_3cm_of_level=round(float(np.mean(np.abs(cells[inl, 2] - np.median(cells[inl, 2])) < 0.03)), 2))
        print(f"floor map,   {name:9s}: {result[f'floor_map_{name}']}")
        map_image(cells, p, f"IMG_2052 drive floor, {name.upper()} frame", path[name][:, :2], floor_z, out / f"2052-floor-map-{name}.png")
        # against a LEVEL reference: a level frame leaves no slope; the phone is held higher when it tilts up
        height = path[name][:, 2] - (floor_z if name == "candidate" else 5.29)
        el = np.array([cand[f]["ypr"][1] for f in walk])
        p, resid = robust_fit(np.c_[path[name][:, :2], el, np.ones(len(walk))], height, 0.05)
        result[f"phone_above_floor_{name}"] = dict(
            reference_z=floor_z if name == "candidate" else 5.29, median_m=round(float(np.median(height)), 3),
            p10_p90_m=np.percentile(height, [10, 90]).round(3).tolist(),
            slope_cm_per_m_east_north=(p[:2] * 100).round(1).tolist(), cm_per_10deg_tilt=round(float(p[2] * 1000), 1),
            median_residual_cm=round(float(np.median(np.abs(resid)) * 100), 1))
        print(f"phone above floor, {name:9s}: {result[f'phone_above_floor_{name}']}")
    a_img, b_img = (Image.open(out / f"2052-floor-map-{n}.png") for n in ("release", "candidate"))
    both = Image.new("RGB", (a_img.width * 2 + 20, a_img.height), (0, 0, 0))
    both.paste(a_img, (0, 0))
    both.paste(b_img, (a_img.width + 20, 0))
    both.save(out / "2052-floor-map.png")

    # 2: vertical lines in drive frames
    frames = [f for f in sorted(cams) if 998 <= f <= 2041 and cand[f].get("reliable")]
    normals = {f: line_normals(Path(a.b_ws) / "images" / cams[f]["name"], cams[f]) for f in frames}
    rot = dict(candidate={f: cams[f]["R"] @ R.T for f in frames}, release={f: cams[f]["R"] for f in frames})
    for f in frames:  # the workspace rotations must be the file's rotations
        for name, c in (("candidate", cand), ("release", rel)):
            d = cv2.Rodrigues(np.array(c[f]["rvec"], float))[0] @ rot[name][f].T
            if np.degrees(np.linalg.norm(cv2.Rodrigues(d)[0])) > 0.5:
                raise SystemExit(f"f{f}: workspace pose differs from the {name} file by more than 0.5 deg")
    stretches = [frames[i:j] for i, j in zip(*(np.linspace(0, len(frames), 7).astype(int)[k] for k in (slice(0, 6), slice(1, 7))))]
    result["vertical_lines"] = []
    for part in [frames] + stretches:
        row = dict(frames=f"f{part[0]}-{part[-1]}", views=len(part))
        for name in ("release", "candidate"):
            u, n, p95 = up_of(normals, part, rot[name])
            row[name] = dict(tilt_deg=round(angle(u, Z), 2), segments=n, boot_p95_deg=round(p95, 2))
        result["vertical_lines"].append(row)
        print("vertical lines", row)

    # pictures: the stretch's view with the most vertical edges, four stretches apart
    panels = []
    for part in (stretches[0], stretches[2], stretches[3], stretches[5]):
        best = max(part, key=lambda f: int((np.abs(deviation(normals[f][0], cams[f]["K"], rot["candidate"][f])[0]) < 2).sum()))
        L = normals[best][0]
        keep = np.abs(deviation(L, cams[best]["K"], rot["candidate"][best])[0]) < 6
        keep &= np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) > 90
        img = Path(a.b_ws) / "images" / cams[best]["name"]
        pair = [line_panel(img, cams[best], rot[n][best], L, keep, f"f{best} {n}")[0] for n in ("release", "candidate")]
        row = Image.new("RGB", (pair[0].width * 2 + 16, pair[0].height), (255, 255, 255))
        row.paste(pair[0], (0, 0))
        row.paste(pair[1], (pair[0].width + 16, 0))
        row.save(out / f"2052-verticals-f{best}.jpg", quality=90)
        panels.append(str(out / f"2052-verticals-f{best}.jpg"))
    result["vertical_pictures"] = panels

    # 3: continuity
    for name, c in (("release", rel), ("candidate", cand)):
        f = [k for k in sorted(c) if c[k].get("pos")]
        steps = np.array([np.linalg.norm(np.subtract(c[j]["pos"], c[i]["pos"])) / max(j - i, 1) for i, j in zip(f, f[1:])])
        order = np.argsort(-steps)[:4]
        result[f"continuity_{name}"] = dict(median_cm=round(float(np.median(steps) * 100), 1),
                                            p99_cm=round(float(np.percentile(steps, 99) * 100), 1),
                                            largest=[[f"f{f[i]}-{f[i+1]}", round(float(steps[i] * 100), 1)] for i in order])
        print(f"continuity {name:9s}: {result[f'continuity_{name}']}")
    (cand_dir / "checks.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
